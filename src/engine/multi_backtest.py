"""
多标的组合回测 —— 把单只股票的策略信号组合成一个资产组合。

和 BacktestEngine 的区别:
    BacktestEngine    一次只持有一只股票, 全仓进全仓出
    MultiAssetBacktester
                      同时持有多只股票, 每个交易日计算目标权重,
                      按目标权重调仓, 组合净值由所有持仓共同决定

组合层要处理的事情:
- 多个标的数据按日期对齐 (取交集, 避免不同上市日期带来的空档)
- 每个标的各自跑策略, 得到该标的的持仓状态 (1=持有 / 0=空仓)
- 按分配规则把资金分给"当前应该持有"的标的
- 调仓: 先卖后买, 计算手续费/滑点, 记录成交
- 每日 mark-to-market, 输出净值曲线和权重变化

分配规则:
- equal     : 所有信号为 1 的标的等权
- momentum  : 在信号为 1 的标的中, 按过去 N 日涨幅排序, 取前 top_n 只

执行模型和单标的引擎保持一致: 当日收盘信号, 当日收盘成交。
这是简化处理, 严格回测应该次日开盘成交。
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .broker import Broker


@dataclass
class PortfolioResult:
    """组合回测结果"""
    equity_df: pd.DataFrame          # date, cash, position_value, equity
    weights_df: pd.DataFrame         # date + 每个标的的权重
    trades_df: pd.DataFrame          # 成交记录 (每笔买卖)
    per_symbol: pd.DataFrame         # 每个标的的盈亏贡献
    correlation: pd.DataFrame        # 日收益率相关矩阵
    summary: dict
    config: dict = field(default_factory=dict)
    prices: pd.DataFrame = None      # 对齐后的收盘价（收益归因用）


class MultiAssetBacktester:
    """
    多标的组合回测引擎。

    用法:
        bt = MultiAssetBacktester(initial_capital=100000)
        result = bt.run(data_dict, signal_dict,
                        alloc="equal", rebalance_days=5)
        print(result.summary)
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.00025,
        min_commission: float = 5.0,
        stamp_duty_rate: float = 0.001,
        transfer_fee_rate: float = 0.00001,
        slippage: float = 0.001,
        rebalance_days: int = 5,
        min_weight_change: float = 0.02,
        limit_check: bool = True,
        max_participation: float = 0.10,
        align: str = "union",
        exec_mode: str = "close",
        st_symbols=None,
        slippage_model: str = "fixed",
        impact_coeff: float = 0.01,
        max_impact: float = 0.05,
        t_plus_one: bool = True,
    ):
        self.initial_capital = initial_capital
        self.broker = Broker(
            commission_rate=commission_rate,
            min_commission=min_commission,
            slippage=slippage,
            stamp_duty_rate=stamp_duty_rate,
            transfer_fee_rate=transfer_fee_rate,
            slippage_model=slippage_model,
            impact_coeff=impact_coeff,
            max_impact=max_impact,
        )
        # T+1 开关。日线、每天只在收盘调一次仓时，买入和卖出不会发生在
        # 同一天（循环里先卖后买），所以这个开关在当前模型里通常看不出
        # 差异；保留它是为了让假设阶梯能显式地跑一遍、而不是只在文档里说。
        self.t_plus_one = t_plus_one
        self.rebalance_days = max(1, rebalance_days)
        self.min_weight_change = min_weight_change
        self.limit_check = limit_check
        self.max_participation = max(0.0, max_participation)
        self.align = align
        if exec_mode not in ("close", "next_open"):
            raise ValueError("exec_mode 只能是 close 或 next_open")
        self.exec_mode = exec_mode
        # ST 股名单（代码集合）；为空时按普通股票处理
        self.st_symbols = set(st_symbols or ())

    @staticmethod
    def limit_prices(prev_close, pct):
        """按前收和涨跌幅算涨跌停价，并按交易所规则取整到 0.01 元。

        A 股的涨跌停价不是 prev_close × (1 ± pct) 的原值，而是四舍五入
        到分。比如前收 3.33、主板 +10%，理论价 3.663，实际涨停价是 3.66。
        不做这一步的话，3.66 的收盘价会被算成 +9.91%，漏掉一次涨停拦截。
        """
        up = np.floor(prev_close * (1.0 + pct) * 100.0 + 0.5) / 100.0
        down = np.floor(prev_close * (1.0 - pct) * 100.0 + 0.5) / 100.0
        return up, down

    def _liquidity_amount(self, amount, symbol, i):
        """流动性上限用的成交额。

        收盘成交模式用当天的成交额；次日开盘模式在开盘时还不知道当天
        会成交多少，只能用前一天的成交额，否则就是用未来信息限制当下
        的订单。
        """
        j = i - 1 if self.exec_mode == "next_open" else i
        if j < 0:
            return float("nan")
        return amount[symbol].iloc[j]

    @staticmethod
    def limit_pct(symbol: str, is_st: bool = False) -> float:
        """按板块和 ST 状态推断涨跌停幅度。

        主板 ST 为 ±5%；创业板/科创板 ST 仍是 ±20%；北交所 ±30%。
        历史 ST 状态会变化，回测里由调用方给出 st_symbols，拿不到就按普通股处理。
        """
        if symbol.startswith(("300", "301", "688")):
            return 0.20
        if symbol.startswith(("4", "8")):
            return 0.30
        return 0.05 if is_st else 0.10

    # ------------------------------------------------------------------
    # 数据准备
    # ------------------------------------------------------------------

    def _align(
        self,
        data: Dict[str, pd.DataFrame],
        signals: Dict[str, pd.Series],
    ):
        """把多个标的的收盘价和信号对齐到同一组交易日。

        Returns:
            dates:      DatetimeIndex (区间内所有交易日)
            prices:     DataFrame, 列=标的, 行=日期 (停牌日沿用前收)
            sig_panel:  DataFrame, 列=标的, 行=日期, 值 0/1
            tradable:   DataFrame, 列=标的, 行=日期, True=当天有成交
            amount:     DataFrame, 成交额 (缺失时为 NaN)

        对齐方式:
            union  —— 取所有标的日期并集, 只保留"所有标的都已上市"的区间。
                      某只标的当天没有数据 = 停牌, tradable=False。
            intersection —— 只取所有标的都有数据的日子 (旧行为, 看不到停牌)。
        """
        if not data:
            raise ValueError("data 为空")

        price_series = {}
        open_series = {}
        sig_series = {}
        amount_series = {}
        tradable_series = {}

        for symbol, df in data.items():
            if "date" not in df.columns or "close" not in df.columns:
                raise ValueError(f"{symbol} 缺少 date/close 列")

            work = df.copy()
            if "volume" not in work.columns:
                work["volume"] = 1.0
            if "amount" not in work.columns:
                work["amount"] = np.nan

            if "open" not in work.columns:
                work["open"] = work["close"]
            work = work.set_index("date").sort_index()
            price_series[symbol] = work["close"]
            open_series[symbol] = work["open"]
            amount_series[symbol] = work["amount"].astype(float)

            # 有这一行且成交量大于 0 才算可交易; 停牌日通常没有行
            tradable_series[symbol] = (
                (work["volume"].astype(float) > 0) & work["close"].notna()
            )

            sig = signals.get(symbol)
            if sig is None:
                raise ValueError(f"{symbol} 没有对应信号")

            # 策略返回的 signal 是 RangeIndex, 转成日期索引再对齐
            sig = pd.Series(np.asarray(sig), index=price_series[symbol].index).astype(int)
            sig_series[symbol] = sig

        if self.align == "intersection":
            dates = None
            for s in price_series.values():
                dates = s.index if dates is None else dates.intersection(s.index)
            dates = dates.sort_values()
        else:
            first = max(s.index.min() for s in price_series.values())
            last = min(s.index.max() for s in price_series.values())
            all_dates = sorted(set().union(*[set(s.index) for s in price_series.values()]))
            dates = pd.DatetimeIndex([d for d in all_dates if first <= d <= last])

        if len(dates) == 0:
            raise ValueError("各标的数据没有重叠的交易日")

        prices = pd.DataFrame(
            {sym: s.reindex(dates) for sym, s in price_series.items()},
            index=dates,
        ).ffill()

        opens = pd.DataFrame(
            {sym: s.reindex(dates) for sym, s in open_series.items()},
            index=dates,
        ).ffill()

        tradable = pd.DataFrame(
            {sym: t.reindex(dates).fillna(False) for sym, t in tradable_series.items()},
            index=dates,
        ).astype(bool)

        amount = pd.DataFrame(
            {sym: a.reindex(dates) for sym, a in amount_series.items()},
            index=dates,
        )

        sig_panel = pd.DataFrame(
            {sym: s.reindex(dates).ffill().fillna(0).astype(int)
             for sym, s in sig_series.items()},
            index=dates,
        )

        return dates, prices, opens, sig_panel, tradable, amount

    # ------------------------------------------------------------------
    # 目标权重
    # ------------------------------------------------------------------

    def _target_weights(
        self,
        i: int,
        symbols,
        prices: pd.DataFrame,
        sig_panel: pd.DataFrame,
        alloc: str,
        top_n: int,
        momentum_window: int,
        tradable: pd.DataFrame,
        sig_idx: int = None,
        exec_prices: pd.DataFrame = None,
    ) -> Dict[str, float]:
        """计算第 i 个交易日的目标权重 (权重和 <= 1, 剩余为现金)

        sig_idx 是信号所在行：收盘成交模式等于 i；次日开盘模式是 i-1。
        exec_prices 是实际成交价面板（收盘价或开盘价），用于判断当天
        能不能买到。停牌或当天没有价格的标的不进入目标组合。
        """
        sig_idx = i if sig_idx is None else sig_idx
        exec_prices = prices if exec_prices is None else exec_prices

        active = [
            s for s in symbols
            if sig_panel[s].iloc[sig_idx] == 1
            and bool(tradable[s].iloc[i])
            and pd.notna(exec_prices[s].iloc[i])
        ]

        if alloc == "momentum" and len(active) > 1 and momentum_window > 1:
            if sig_idx >= momentum_window:
                scores = {
                    s: prices[s].iloc[sig_idx] / prices[s].iloc[sig_idx - momentum_window] - 1
                    for s in active
                    if pd.notna(prices[s].iloc[sig_idx - momentum_window])
                    and prices[s].iloc[sig_idx - momentum_window] > 0
                }
                active = [s for s in active if s in scores]
                active = sorted(active, key=lambda s: scores[s], reverse=True)
            if top_n > 0:
                active = active[:top_n]

        if not active:
            return {}

        # Phase 27: 外部优化器给出的权重表。权重只对当天可交易的
        # 标的生效；总和超过 1 时归一化，剩余部分留作现金。
        if alloc == "custom":
            cw = getattr(self, "_custom_weights", None)
            if cw is None:
                return {}
            date = prices.index[sig_idx]
            if date not in cw.index:
                return {}
            row = cw.loc[date]
            w = {}
            for s in active:
                val = row.get(s, 0.0)
                if pd.notna(val) and float(val) > 1e-12:
                    w[s] = float(val)
            total = sum(w.values())
            if total > 1.0:
                w = {s: v / total for s, v in w.items()}
            return w

        w = 1.0 / len(active)
        return {s: w for s in active}

    # ------------------------------------------------------------------
    # 回测主循环
    # ------------------------------------------------------------------

    def run(
        self,
        data: Dict[str, pd.DataFrame],
        signals: Dict[str, pd.Series],
        alloc: str = "equal",
        top_n: int = 0,
        momentum_window: int = 20,
        strategy_name: str = "",
        custom_weights: Optional[pd.DataFrame] = None,
    ) -> PortfolioResult:
        """
        alloc="custom" 时用 custom_weights：index=日期, columns=代码。
        当前行由调仓日所在的信号行决定（next_open 模式是 i-1）。
        """
        self._custom_weights = custom_weights
        dates, prices, opens, sig_panel, tradable, amount = self._align(data, signals)
        symbols = list(prices.columns)

        # 涨跌停判断: 收盘模式看收盘价相对前收; 次日开盘模式看开盘价相对前收。
        # 涨跌停价按 0.01 元取整后再比较，和交易所的口径一致。
        exec_px = opens if self.exec_mode == "next_open" else prices
        prev_close = prices.shift(1)
        limit_up_panel = pd.DataFrame(False, index=dates, columns=symbols)
        limit_down_panel = pd.DataFrame(False, index=dates, columns=symbols)
        if self.limit_check and len(prices) > 1:
            for s in symbols:
                lim = self.limit_pct(s, s in self.st_symbols)
                up, down = self.limit_prices(prev_close[s], lim)
                limit_up_panel[s] = exec_px[s] >= up - 1e-9
                limit_down_panel[s] = exec_px[s] <= down + 1e-9

        cash = self.initial_capital
        shares = {s: 0 for s in symbols}
        buy_date = {s: None for s in symbols}
        flow = {s: 0.0 for s in symbols}      # 每个标的的累计现金流 (买入为负, 卖出为正)

        equity_records = []
        weight_records = []
        trades = []

        prev_target_set = set()
        n_rebalances = 0
        traded_notional = 0.0
        blocked_limit = 0
        blocked_suspension = 0
        blocked_liquidity = 0

        first_trade_day = 1 if self.exec_mode == "next_open" else 0

        for i, date in enumerate(dates):
            px = prices.iloc[i]
            epx = opens.iloc[i] if self.exec_mode == "next_open" else px
            sig_idx = i - 1 if self.exec_mode == "next_open" else i

            # ---- 1. 用当日收盘价估值 ----
            position_value = sum(shares[s] * px[s] for s in symbols)
            equity = cash + position_value

            # ---- 2. 目标权重 ----
            if self.exec_mode == "next_open" and i == 0:
                targets = {}
            else:
                targets = self._target_weights(
                    i, symbols, prices, sig_panel,
                    alloc=alloc, top_n=top_n, momentum_window=momentum_window,
                    tradable=tradable,
                    sig_idx=sig_idx,
                    exec_prices=opens if self.exec_mode == "next_open" else prices,
                )
            target_set = set(targets)

            # 定期调仓, 或者持仓集合发生变化时立即调仓
            should_rebalance = (
                i == first_trade_day
                or (i >= first_trade_day and i % self.rebalance_days == 0)
                or target_set != prev_target_set
            )

            # 次日开盘成交时，调仓规模用"开盘价"估值的组合净值。
            # 开盘价是成交时刻已知的，不算未来信息；用当天收盘价才是
            # 提前知道了当天结果。
            if self.exec_mode == "next_open" and i > 0:
                sizing_equity = cash + sum(
                    shares[s] * opens[s].iloc[i] for s in symbols
                )
            else:
                sizing_equity = equity

            if should_rebalance and sizing_equity > 0:
                n_rebalances += 1
                target_value = {s: sizing_equity * w for s, w in targets.items()}
                threshold = self.min_weight_change * sizing_equity

                # ---- 3a. 先卖: 释放现金, 同时满足 T+1 ----
                for s in symbols:
                    cur_val = shares[s] * epx[s]
                    tgt_val = target_value.get(s, 0.0)
                    delta = cur_val - tgt_val
                    exiting = s not in target_value

                    # 调仓的小差额可以忽略; 但退出组合必须清仓,
                    # 否则不到 2% 的尾巴会一直留在账上, 越积越多
                    if not exiting and delta <= threshold:
                        continue
                    if exiting and cur_val <= 0:
                        continue
                    if self.t_plus_one and buy_date[s] == date:
                        continue                      # 今天买的, T+1 不能卖
                    if not bool(tradable[s].iloc[i]):
                        blocked_suspension += 1       # 停牌, 卖不出去
                        continue
                    if bool(limit_down_panel[s].iloc[i]):
                        blocked_limit += 1            # 跌停, 没有买盘
                        continue

                    # 流动性上限用的成交额 (次日开盘模式用前一日)
                    liq_amt = self._liquidity_amount(amount, s, i)
                    daily_amt = (float(liq_amt)
                                 if pd.notna(liq_amt) and liq_amt > 0 else None)

                    # 股数按"固定滑点 + 预计冲击"倒推, 参与率先按未限额股数估
                    part_est = self.broker.participation(
                        int(delta / epx[s]), epx[s], daily_amt)
                    slip_est = (self.broker.slippage
                                + self.broker.impact_rate(part_est))
                    sell_shares = int(delta / (epx[s] * (1 - slip_est)))
                    sell_shares = min(sell_shares, shares[s])
                    sell_shares = (sell_shares // self.broker.lot_size) * self.broker.lot_size
                    if sell_shares <= 0:
                        continue

                    # 流动性约束: 单日最多吃掉成交额的一部分
                    if (self.max_participation > 0
                            and daily_amt is not None):
                        cap = int(liq_amt * self.max_participation
                                  / epx[s] // self.broker.lot_size) * self.broker.lot_size
                        if sell_shares > cap:
                            sell_shares = cap
                            blocked_liquidity += 1
                        if sell_shares <= 0:
                            continue

                    fill = self.broker.execute_sell(
                        epx[s], sell_shares, daily_amount=daily_amt)
                    cash += fill.net_amount
                    shares[s] -= sell_shares
                    flow[s] += fill.net_amount
                    traded_notional += fill.price * fill.shares

                    trades.append({
                        "date": date,
                        "symbol": s,
                        "side": "SELL",
                        "shares": fill.shares,
                        "price": round(fill.price, 4),
                        "ref_price": round(fill.ref_price, 4),
                        "notional": round(fill.notional, 2),
                        "commission": round(fill.commission, 2),
                        "stamp_duty": round(fill.stamp_duty, 2),
                        "transfer_fee": round(fill.transfer_fee, 2),
                        "slippage": round(fill.slippage_cost, 2),
                        "fee": round(fill.explicit_cost, 2),
                        "participation": round(fill.participation, 6),
                        "impact_bps": round(fill.impact_rate * 10000, 2),
                    })

                # ---- 3b. 再买: 用可用现金补到目标权重 ----
                for s, tgt_val in target_value.items():
                    cur_val = shares[s] * epx[s]
                    delta = tgt_val - cur_val
                    if delta <= threshold or cash <= 0:
                        continue
                    if not bool(tradable[s].iloc[i]):
                        blocked_suspension += 1       # 停牌, 买不进来
                        continue
                    if bool(limit_up_panel[s].iloc[i]):
                        blocked_limit += 1            # 涨停, 没有卖盘
                        continue

                    # 流动性上限用的成交额；平方根模型还要用它估冲击
                    liq_amt = self._liquidity_amount(amount, s, i)
                    daily_amt = (float(liq_amt)
                                 if pd.notna(liq_amt) and liq_amt > 0 else None)

                    budget = min(delta, cash)
                    buy_shares = self.broker.calc_shares(
                        budget, epx[s], 1.0, daily_amount=daily_amt)

                    # 流动性约束: 单日最多吃掉成交额的一部分
                    if (self.max_participation > 0
                            and daily_amt is not None):
                        cap = int(liq_amt * self.max_participation
                                  / epx[s] // self.broker.lot_size) * self.broker.lot_size
                        if buy_shares > cap:
                            buy_shares = cap
                            blocked_liquidity += 1
                    if buy_shares <= 0:
                        continue

                    fill = self.broker.execute_buy(
                        epx[s], buy_shares, daily_amount=daily_amt)
                    if fill.net_amount > cash:
                        continue                      # 资金不够 (最低佣金导致)

                    cash -= fill.net_amount
                    shares[s] += buy_shares
                    buy_date[s] = date
                    flow[s] -= fill.net_amount
                    traded_notional += fill.price * fill.shares

                    trades.append({
                        "date": date,
                        "symbol": s,
                        "side": "BUY",
                        "shares": fill.shares,
                        "price": round(fill.price, 4),
                        "ref_price": round(fill.ref_price, 4),
                        "notional": round(fill.notional, 2),
                        "commission": round(fill.commission, 2),
                        "stamp_duty": round(fill.stamp_duty, 2),
                        "transfer_fee": round(fill.transfer_fee, 2),
                        "slippage": round(fill.slippage_cost, 2),
                        "fee": round(fill.explicit_cost, 2),
                        "participation": round(fill.participation, 6),
                        "impact_bps": round(fill.impact_rate * 10000, 2),
                    })

                prev_target_set = target_set

            # ---- 4. 收盘再估值一次, 记录净值与权重 ----
            position_value = sum(shares[s] * px[s] for s in symbols)
            equity = cash + position_value

            equity_records.append({
                "date": date,
                "cash": round(cash, 2),
                "position_value": round(position_value, 2),
                "equity": round(equity, 2),
            })

            weights = {"date": date}
            for s in symbols:
                weights[s] = round(shares[s] * px[s] / equity, 4) if equity > 0 else 0.0
            weight_records.append(weights)

        # ------------------------------------------------------------------
        # 结果整理
        # ------------------------------------------------------------------
        equity_df = pd.DataFrame(equity_records)
        weights_df = pd.DataFrame(weight_records).fillna(0.0)

        # 等权买入持有基准 (初始资金平均买入所有标的, 不再调仓)
        bench_series = self.initial_capital * (
            prices / prices.iloc[0]
        ).mean(axis=1)
        equity_df["benchmark"] = bench_series.values

        last_px = prices.iloc[-1]
        per_symbol_rows = []
        for s in symbols:
            last_val = shares[s] * last_px[s]
            contribution = flow[s] + last_val
            per_symbol_rows.append({
                "symbol": s,
                "final_shares": shares[s],
                "final_value": round(last_val, 2),
                "contribution": round(contribution, 2),
            })
        per_symbol = pd.DataFrame(per_symbol_rows)
        per_symbol["contribution_pct"] = (
            per_symbol["contribution"] / self.initial_capital * 100
        ).round(2)

        returns = prices.pct_change().dropna()
        correlation = returns.corr()

        equity_series = equity_df.set_index("date")["equity"]
        bench_series = equity_df.set_index("date")["benchmark"]

        summary = self._summary(
            equity_series, bench_series, correlation,
            n_rebalances=n_rebalances,
            n_trades=len(trades),
            traded_notional=traded_notional,
            blocked_limit=blocked_limit,
            blocked_suspension=blocked_suspension,
            blocked_liquidity=blocked_liquidity,
        )

        config = {
            "symbols": symbols,
            "strategy": strategy_name,
            "alloc": alloc,
            "top_n": top_n,
            "momentum_window": momentum_window,
            "rebalance_days": self.rebalance_days,
            "initial_capital": self.initial_capital,
            "limit_check": self.limit_check,
            "max_participation": self.max_participation,
            "exec_mode": self.exec_mode,
            "st_symbols": len(self.st_symbols),
            "align": self.align,
            "slippage_model": self.broker.slippage_model,
            "impact_coeff": self.broker.impact_coeff,
            "max_impact": self.broker.max_impact,
            "t_plus_one": self.t_plus_one,
            "commission_rate": self.broker.commission_rate,
            "min_commission": self.broker.min_commission,
            "stamp_duty_rate": self.broker.stamp_duty_rate,
            "transfer_fee_rate": self.broker.transfer_fee_rate,
            "slippage": self.broker.slippage,
        }

        return PortfolioResult(
            equity_df=equity_df,
            weights_df=weights_df,
            trades_df=pd.DataFrame(trades),
            per_symbol=per_symbol,
            correlation=correlation,
            summary=summary,
            config=config,
            prices=prices,
        )

    # ------------------------------------------------------------------
    # 绩效指标
    # ------------------------------------------------------------------

    def _summary(
        self,
        equity: pd.Series,
        benchmark: pd.Series,
        correlation: pd.DataFrame,
        n_rebalances: int,
        n_trades: int,
        traded_notional: float,
        blocked_limit: int = 0,
        blocked_suspension: int = 0,
        blocked_liquidity: int = 0,
    ) -> dict:
        from ..analysis.metrics import (
            annualized_alpha,
            annualized_return,
            annualized_volatility,
            beta,
            daily_returns,
            information_ratio,
            max_drawdown,
            sharpe_ratio,
            tracking_error,
        )

        rets = daily_returns(equity)
        dd = max_drawdown(equity)
        bench_rets = daily_returns(benchmark)

        # 相关系数矩阵去掉对角线后取平均
        if len(correlation) > 1:
            mask = ~np.eye(len(correlation), dtype=bool)
            avg_corr = float(correlation.values[mask].mean())
        else:
            avg_corr = 0.0

        return {
            "start": str(equity.index[0])[:10],
            "end": str(equity.index[-1])[:10],
            "n_days": len(equity),
            "initial_capital": round(self.initial_capital, 2),
            "final_equity": round(float(equity.iloc[-1]), 2),
            "total_return_pct": round(
                (equity.iloc[-1] / equity.iloc[0] - 1) * 100, 2),
            "annual_return_pct": round(annualized_return(equity), 2),
            "annual_volatility_pct": round(annualized_volatility(rets), 2),
            "sharpe_ratio": round(sharpe_ratio(equity), 2),
            "max_drawdown_pct": dd["max_dd"],
            "max_dd_duration_days": dd["duration_days"],
            "benchmark_return_pct": round(
                (benchmark.iloc[-1] / benchmark.iloc[0] - 1) * 100, 2),
            "benchmark_volatility_pct": round(annualized_volatility(bench_rets), 2),
            "excess_return_pct": round(
                (equity.iloc[-1] / equity.iloc[0]
                 - benchmark.iloc[-1] / benchmark.iloc[0]) * 100, 2),
            "beta": round(beta(rets, bench_rets), 2),
            "alpha_pct": round(annualized_alpha(rets, bench_rets), 2),
            "tracking_error_pct": round(tracking_error(rets, bench_rets), 2),
            "information_ratio": round(information_ratio(rets, bench_rets), 2),
            "avg_pairwise_corr": round(avg_corr, 3),
            "n_rebalances": n_rebalances,
            "n_trades": n_trades,
            "turnover_x": round(traded_notional / equity.mean(), 2),
            "blocked_limit": blocked_limit,
            "blocked_suspension": blocked_suspension,
            "blocked_liquidity": blocked_liquidity,
        }


def format_report(result: PortfolioResult) -> str:
    """把组合回测结果格式化成终端报告"""
    s = result.summary
    cfg = result.config

    lines = []
    lines.append("=" * 62)
    lines.append("  组合回测结果")
    lines.append("=" * 62)
    lines.append(f"  区间:       {s['start']} ~ {s['end']}  ({s['n_days']} 个交易日)")
    lines.append(f"  标的:       {', '.join(cfg['symbols'])}")
    lines.append(f"  策略:       {cfg['strategy']}")
    lines.append(f"  分配规则:   {cfg['alloc']}"
                 + (f" (top {cfg['top_n']})" if cfg['alloc'] == 'momentum' else ""))
    lines.append(f"  调仓周期:   {cfg['rebalance_days']} 个交易日")
    lines.append(f"  成交价:     {'次日开盘' if cfg.get('exec_mode') == 'next_open' else '当日收盘'}"
                 + (f"，ST 名单 {cfg['st_symbols']} 只" if cfg.get('st_symbols') else ""))
    lines.append(
        "  成交约束:   "
        + ("涨跌停检查开" if cfg.get("limit_check", True) else "涨跌停检查关")
        + f"，单日成交额上限 {cfg.get('max_participation', 0.1):.0%}"
        + ("，停牌不成交" if cfg.get("align") == "union" else "")
    )
    lines.append("")
    lines.append(f"  初始资金:   {s['initial_capital']:>14,.2f}")
    lines.append(f"  最终净值:   {s['final_equity']:>14,.2f}")
    lines.append(f"  总收益率:   {s['total_return_pct']:>+13.2f}%")
    lines.append(f"  年化收益:   {s['annual_return_pct']:>+13.2f}%")
    lines.append(f"  年化波动:   {s['annual_volatility_pct']:>13.2f}%")
    lines.append(f"  夏普比率:   {s['sharpe_ratio']:>14.2f}")
    lines.append(f"  最大回撤:   {s['max_drawdown_pct']:>+13.2f}%")
    lines.append(f"  回撤持续:   {s['max_dd_duration_days']:>13d} 天")
    lines.append("")
    lines.append(f"  等权基准收益: {s['benchmark_return_pct']:>+11.2f}%")
    lines.append(f"  超额收益:     {s['excess_return_pct']:>+11.2f}%")
    lines.append(f"  Beta:         {s['beta']:>11.2f}")
    lines.append(f"  Alpha(年化):  {s['alpha_pct']:>+11.2f}%")
    lines.append(f"  跟踪误差:     {s['tracking_error_pct']:>11.2f}%")
    lines.append(f"  信息比率:     {s['information_ratio']:>11.2f}")
    lines.append(f"  平均相关系数: {s['avg_pairwise_corr']:>11.3f}")
    lines.append("")
    lines.append(f"  调仓次数:   {s['n_rebalances']}")
    lines.append(f"  成交笔数:   {s['n_trades']}")
    lines.append(f"  换手倍数:   {s['turnover_x']:.2f}x (累计成交额 / 平均净值)")
    lines.append(
        f"  被拦下的交易: 涨跌停 {s.get('blocked_limit', 0)} 次 / "
        f"停牌 {s.get('blocked_suspension', 0)} 次 / "
        f"流动性 {s.get('blocked_liquidity', 0)} 次"
    )

    lines.append("")
    lines.append("-" * 62)
    lines.append("  各标的贡献 (期末市值 + 累计现金流)")
    lines.append("-" * 62)
    lines.append(f"  {'标的':<10}{'期末市值':>14}{'贡献':>14}{'占比':>10}")
    for _, row in result.per_symbol.sort_values(
            "contribution", ascending=False).iterrows():
        lines.append(
            f"  {row['symbol']:<10}{row['final_value']:>14,.2f}"
            f"{row['contribution']:>14,.2f}{row['contribution_pct']:>9.2f}%"
        )

    return "\n".join(lines)
