#!/usr/bin/env python3
"""
Quant Learning —— 迷你 A 股回测框架

一个用于学习量化交易策略的渐进式项目。
从数据获取开始，逐步构建完整的回测系统。

用法:
    # 下载股票数据
    python main.py fetch 000001
    python main.py fetch 600519 --start 20200101 --end 20241231

    # 查看已下载的数据
    python main.py list

    # 查看单只股票概况
    python main.py info 000001
"""

import argparse
import sys
import os

import pandas as pd

# 确保 src 在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.fetcher import fetch_stock_daily
from src.data.cleaner import clean_data, add_returns
from src.data.storage import save_csv, load_csv, list_stocks
from src.strategy import STRATEGY_REGISTRY
from src.engine import BacktestEngine, MultiAssetBacktester, format_report
from src.analysis import (
    compute_all, plot_equity_curve, plot_trade_signals,
    plot_portfolio, plot_correlation,
)
from src.analysis.optimizer import grid_search as gs, walk_forward as wf
from src.risk import StopManager
from src.analysis.report import generate_report
from src.analysis.factor_research import (
    compute_forward_returns, compute_ic, quantile_returns, quantile_summary,
    make_factors, format_ic_report,
)
from src.analysis.factor_visualize import plot_ic, plot_quantiles
from src.analysis.neutralize import (
    neutralize_factor, size_exposure, industry_exposure,
)
from src.data.meta import load_industry, float_mktcap, log_size
from src.strategy.factor_selection import (
    DEFAULT_FACTORS, composite_score, ic_weighted_score, select_top,
    signals_from_selection, selection_turnover,
)
from src.analysis.portfolio_opt import (
    METHODS, rolling_optimized_weights, weight_summary,
)
from src.analysis.factor_timing import (
    EXPOSURE_MODES as TIMING_EXPOSURES,
    METHODS as TIMING_METHODS,
    apply_timing,
    format_timing_report,
    matched_constant,
    selection_weights,
    timing_score,
    timing_signal,
    timing_stats,
)
from src.analysis.equity_timing import (
    daily_returns,
    drawdown_exposure,
    exposure_stats,
    format_exposure_report,
    ma_exposure,
    matched_exposure,
    vol_target_exposure,
)
from src.analysis.backtest_assumptions import (
    format_ladder_report,
    plot_ladder,
    run_ladder,
    save_ladder_csv,
)


def cmd_fetch(args):
    """下载股票数据"""
    df = fetch_stock_daily(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        adjust=args.adjust,
    )
    # 保存原始数据
    save_csv(df, args.symbol, processed=False)

    # 清洗并保存
    df_clean = clean_data(df)
    df_clean = add_returns(df_clean)
    save_csv(df_clean, args.symbol, processed=True)

    # 简要预览
    print(f"\n数据预览 ({args.symbol}):")
    print(f"  最早日期: {df_clean['date'].min().date()}")
    print(f"  最晚日期: {df_clean['date'].max().date()}")
    print(f"  停牌天数: {df_clean['suspended'].sum()}")
    print(f"  累计收益: {df_clean['cum_ret'].iloc[-1] - 1:+.2%}")


def cmd_list(args):
    """列出已下载的股票"""
    raw = list_stocks(processed=False)
    proc = list_stocks(processed=True)
    print("已下载的股票:")
    print(f"  原始数据 ({len(raw)} 只): {', '.join(raw) if raw else '(无)'}")
    print(f"  清洗数据 ({len(proc)} 只): {', '.join(proc) if proc else '(无)'}")


def cmd_info(args):
    """查看单只股票概况"""
    df = load_csv(args.symbol, processed=True)
    print(f"\n===== {args.symbol} 数据概况 =====")
    print(f"日期范围: {df['date'].min().date()} ~ {df['date'].max().date()}")
    print(f"交易日数: {len(df)}")
    print(f"停牌天数: {df['suspended'].sum()}")
    print(f"\n价格统计:")
    print(f"  收盘价: 最低 {df['close'].min():.2f} / 最高 {df['close'].max():.2f} / 最新 {df['close'].iloc[-1]:.2f}")
    print(f"  日均成交量: {df['volume'].mean():,.0f} 手")
    print(f"\n收益统计:")
    print(f"  日均收益率: {df['ret'].mean():.4%}")
    print(f"  日收益率标准差: {df['ret'].std():.4%}")
    print(f"  累计收益: {df['cum_ret'].iloc[-1] - 1:+.2%}")
    print(f"  最大单日涨幅: {df['ret'].max():.2%}")
    print(f"  最大单日跌幅: {df['ret'].min():.2%}")


def cmd_signal(args):
    """运行策略并显示信号统计"""
    df = load_csv(args.symbol, processed=True)

    # 查找策略类
    strategy_cls = STRATEGY_REGISTRY.get(args.strategy)
    if strategy_cls is None:
        print(f"未知策略: {args.strategy}")
        print(f"可用策略: {', '.join(STRATEGY_REGISTRY.keys())}")
        return

    # 解析额外参数（如 --param fast=5 --param slow=20）
    params = {}
    if args.param:
        for p in args.param:
            key, val = p.split("=")
            # 自动转换数值参数
            try:
                val = float(val)
                if val == int(val):
                    val = int(val)
            except ValueError:
                pass
            params[key] = val

    # 实例化策略并运行
    strategy = strategy_cls(**params)
    print(f"\n策略: {strategy.describe()}")
    print(f"标的: {args.symbol}")

    signals = strategy.run(df)

    # 信号统计
    stats = strategy.signal_stats()
    print(f"\n===== 信号统计 =====")
    print(f"  总 bar 数: {stats['total_bars']}")
    print(f"  买入信号: {stats['buy_signals']} ({stats['buy_ratio']})")
    print(f"  卖出信号: {stats['sell_signals']}")
    print(f"  完整交易对: {stats['trade_count']}")

    # 最近几次交易信号
    trade_dates = df["date"][signals != 0]
    print(f"\n最近 10 个交易日信号:")
    recent = df[signals != 0].tail(10)
    for _, row in recent.iterrows():
        sig = "买入 ▲" if signals[row.name] == 1 else "卖出 ▼"
        print(f"  {row['date'].date()}  {sig}  收盘价: {row['close']:.2f}")


def cmd_backtest(args):
    """运行回测"""
    df = load_csv(args.symbol, processed=True)

    strategy_cls = STRATEGY_REGISTRY.get(args.strategy)
    if strategy_cls is None:
        print(f"未知策略: {args.strategy}")
        print(f"可用策略: {', '.join(STRATEGY_REGISTRY.keys())}")
        return

    # 解析策略参数
    params = {}
    if args.param:
        for p in args.param:
            key, val = p.split("=")
            try:
                val = float(val)
                if val == int(val):
                    val = int(val)
            except ValueError:
                pass
            params[key] = val

    # 生成信号
    strategy = strategy_cls(**params)
    signals = strategy.run(df)

    # 止损止盈设置
    stop_mgr = StopManager(
        stop_loss_pct=args.stop_loss / 100 if args.stop_loss else 0,
        take_profit_pct=args.take_profit / 100 if args.take_profit else 0,
    )

    # 运行回测
    engine = BacktestEngine(
        initial_capital=args.capital,
        position_pct=args.position,
        stop_manager=stop_mgr,
    )
    result = engine.run(
        df, signals,
        symbol=args.symbol,
        strategy_name=strategy.describe(),
    )

    # 输出结果
    s = result.summary
    print(f"\n{'='*50}")
    print(f"  回测结果")
    print(f"{'='*50}")
    print(f"  策略: {result.strategy_name}")
    print(f"  标的: {result.symbol}")
    print(f"  初始资金: {s['initial_capital']:,.2f}")
    print(f"  最终净值: {s['final_equity']:,.2f}")
    print(f"  总收益率: {s['total_return_pct']:+.2f}%")
    print(f"  交易次数: {s['n_trades']}")
    print(f"  胜率:     {s['win_rate']:.1f}%")
    print(f"  总盈亏:   {s['total_pnl']:+,.2f}")

    # 最近几笔交易
    trades = result.trades_df
    if len(trades) > 0:
        print(f"\n  最近 5 笔交易:")
        for _, t in trades.tail(5).iterrows():
            print(f"    {t['entry_date'].date()} → {t['exit_date'].date()}  "
                  f"{t['pnl']:+,.2f}  ({t['pnl_pct']:+.1f}%)")

    # 完整绩效分析
    if args.analyze:
        metrics = compute_all(result)
        print(f"\n{'='*50}")
        print(f"  绩效指标")
        print(f"{'='*50}")
        print(f"  年化收益率:   {metrics['annual_return_pct']:+.2f}%")
        print(f"  年化波动率:   {metrics['annual_volatility_pct']:.2f}%")
        print(f"  夏普比率:     {metrics['sharpe_ratio']:.2f}")
        print(f"  最大回撤:     {metrics['max_drawdown_pct']:+.1f}%")
        print(f"  回撤持续:     {metrics['max_dd_duration_days']} 天")
        print(f"  Calmar 比率:  {metrics['calmar_ratio']:.2f}")
        print(f"  盈亏比:       {metrics['profit_factor']:.2f}")
        print(f"  平均盈亏:     {metrics['avg_trade_pnl_pct']:+.2f}%")

        chart1 = plot_equity_curve(
            result.equity_df, df, title=f"{result.strategy_name} @ {result.symbol}"
        )
        chart2 = plot_trade_signals(
            df, result.trades_df,
            title=f"{result.strategy_name} @ {result.symbol}"
        )
        print(f"\n  图表已保存: {chart1}")
        print(f"  图表已保存: {chart2}")


def cmd_optimize(args):
    """参数优化"""
    df = load_csv(args.symbol, processed=True)

    strategy_cls = STRATEGY_REGISTRY.get(args.strategy)
    if strategy_cls is None:
        print(f"未知策略: {args.strategy}")
        return

    # 解析参数范围: "fast=5,10,15;slow=20,30,60"
    param_grid = {}
    for part in args.params.split(";"):
        key, vals = part.split("=")
        param_grid[key.strip()] = [int(v) for v in vals.split(",")]

    if args.mode == "grid":
        print(f"\n网格搜索: {strategy_cls.__name__} @ {args.symbol}")
        print(f"参数空间: {param_grid}")

        result_df = gs(df, strategy_cls, param_grid, metric="sharpe")

        if len(result_df) == 0:
            print("无有效结果")
            return

        print(f"\n{'='*70}")
        print(f"  Top 10 参数组合（按夏普排序）")
        print(f"{'='*70}")
        cols = list(param_grid.keys()) + ["total_return_pct", "sharpe", "max_dd_pct", "n_trades"]
        print(result_df[cols].head(10).to_string(index=False))

    elif args.mode == "walkforward":
        print(f"\n滚动优化: {strategy_cls.__name__} @ {args.symbol}")
        print(f"参数空间: {param_grid}")

        result_df = wf(df, strategy_cls, param_grid, metric="sharpe")

        if len(result_df) == 0:
            print("数据不足，无法执行滚动优化")
            return

        print(f"\n{'='*90}")
        print(f"  滚动窗口结果")
        print(f"{'='*90}")
        show_cols = ["fold", "test_period"] + [f"best_{k}" for k in param_grid] + \
                    ["train_sharpe", "test_sharpe", "test_return", "test_max_dd"]
        available = [c for c in show_cols if c in result_df.columns]
        print(result_df[available].to_string(index=False))
        metrics = compute_all(result)
        print(f"\n{'='*50}")
        print(f"  绩效指标")
        print(f"{'='*50}")
        print(f"  年化收益率:   {metrics['annual_return_pct']:+.2f}%")
        print(f"  年化波动率:   {metrics['annual_volatility_pct']:.2f}%")
        print(f"  夏普比率:     {metrics['sharpe_ratio']:.2f}")
        print(f"  最大回撤:     {metrics['max_drawdown_pct']:+.1f}%")
        print(f"  回撤持续:     {metrics['max_dd_duration_days']} 天")
        print(f"  Calmar 比率:  {metrics['calmar_ratio']:.2f}")
        print(f"  盈亏比:       {metrics['profit_factor']:.2f}")
        print(f"  平均盈亏:     {metrics['avg_trade_pnl_pct']:+.2f}%")

        # 生成图表
        chart1 = plot_equity_curve(
            result.equity_df, df, title=f"{result.strategy_name} @ {result.symbol}"
        )
        chart2 = plot_trade_signals(
            df, result.trades_df,
            title=f"{result.strategy_name} @ {result.symbol}"
        )
        print(f"\n  图表已保存: {chart1}")
        print(f"  图表已保存: {chart2}")


def cmd_compare(args):
    """多策略对比"""
    strategies = args.strategies.split(",")
    df = load_csv(args.symbol, processed=True)
    results = []

    print(f"\n多策略对比: {args.symbol}")
    print(f"{'='*60}")

    for sname in strategies:
        sname = sname.strip()
        strategy_cls = STRATEGY_REGISTRY.get(sname)
        if strategy_cls is None:
            print(f"  未知策略: {sname}，跳过")
            continue

        # 解析参数
        params = {}
        if args.param:
            for p in args.param:
                key, val = p.split("=")
                try:
                    val = float(val)
                    if val == int(val):
                        val = int(val)
                except ValueError:
                    pass
                params[key] = val

        strategy = strategy_cls(**params)
        signals = strategy.run(df)
        engine = BacktestEngine(initial_capital=args.capital)
        result = engine.run(df, signals, symbol=args.symbol, strategy_name=strategy.describe())
        results.append(result)

        m = result.summary
        print(f"  {strategy.describe():40s}  {m['total_return_pct']:+7.2f}%  "
              f"胜率:{m['win_rate']:5.1f}%  交易:{m['n_trades']:2d}次")

    if len(results) > 1:
        report = generate_report(results, save=True)
        print(report)


def _parse_params(param_list):
    """解析 --param key=value（可多次使用）"""
    params = {}
    if not param_list:
        return params
    for p in param_list:
        key, val = p.split("=")
        try:
            val = float(val)
            if val == int(val):
                val = int(val)
        except ValueError:
            pass
        params[key] = val
    return params


def cmd_fetch_all(args):
    """批量下载多只股票"""
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    print(f"\n批量下载 {len(symbols)} 只股票: {', '.join(symbols)}")

    ok, failed = [], []
    for symbol in symbols:
        try:
            df = fetch_stock_daily(
                symbol=symbol, start_date=args.start,
                end_date=args.end, adjust=args.adjust,
            )
            save_csv(df, symbol, processed=False)
            df = add_returns(clean_data(df))
            save_csv(df, symbol, processed=True)
            ok.append(symbol)
        except Exception as e:
            print(f"  [FAIL] {symbol}: {e}")
            failed.append(symbol)

    print(f"\n完成: 成功 {len(ok)} 只, 失败 {len(failed)} 只")
    if failed:
        print(f"  失败: {', '.join(failed)}")


def cmd_universe(args):
    """选股票池：全市场快照 → 按流通市值取前 N → 可选下载历史"""
    from src.data.universe import build_universe, save_universe
    from src.data.meta import save_industry

    print(f"\n选池: 全市场快照 → 流通市值前 {args.top} 只")
    try:
        pool = build_universe(top_n=args.top)
    except Exception as e:                       # noqa: BLE001
        print(f"[FAIL] 选池失败: {e}")
        print("  接口限流时可以隔几分钟再试；已有股票池文件仍然可用。")
        return

    path = save_universe(pool)
    print(f"[universe] 已保存: {path} ({len(pool)} 只)")

    by_amount = "rank_by" in pool.columns and (pool["rank_by"] == "amount").any()
    show = pool.head(20)
    metric = "成交额(亿)" if by_amount else "流通市值(亿)"
    print(f"\n{'代码':<8}{'名称':<10}{'行业':<12}{metric:>12}")
    print("-" * 44)
    for _, row in show.iterrows():
        if by_amount:
            val = row.get("amount", 0) / 1e8 if pd.notna(row.get("amount")) else 0
        else:
            val = row["float_mktcap"] / 1e8 if pd.notna(row["float_mktcap"]) else 0
        print(f"{row['symbol']:<8}{row['name']:<10}"
              f"{str(row['industry'] or '-'):<12}{val:>12.0f}")
    if by_amount:
        print("(东财快照限流，本次按当日成交额排序选池)")
    if len(pool) > len(show):
        print(f"... 其余 {len(pool) - len(show)} 只略")

    # 行业信息顺手合并进行业表
    if pool["industry"].notna().any():
        ind = pool.set_index("symbol")["industry"].dropna()
        names = pool.set_index("symbol")["name"]
        p = save_industry(ind, names=names)
        print(f"[universe] 行业表已更新: {p}")

    if not args.fetch:
        print("\n提示: 加 --fetch 可以顺便下载这些股票的历史行情")
        return

    symbols = list(pool["symbol"])
    print(f"\n开始下载 {len(symbols)} 只股票的历史...")
    ok, failed = [], []
    for i, symbol in enumerate(symbols, 1):
        try:
            df = fetch_stock_daily(symbol=symbol, start_date=args.start,
                                   end_date=args.end, adjust=args.adjust)
            save_csv(df, symbol, processed=False)
            save_csv(add_returns(clean_data(df)), symbol, processed=True)
            ok.append(symbol)
        except Exception as e:                   # noqa: BLE001
            print(f"  [FAIL] {symbol}: {e}")
            failed.append(symbol)
        if i % 10 == 0:
            print(f"  进度 {i}/{len(symbols)}")

    print(f"\n完成: 成功 {len(ok)} 只, 失败 {len(failed)} 只")
    if ok:
        print("  下一步: python main.py factor --symbols "
              + ",".join(ok[:20]) + ("... " if len(ok) > 20 else ""))


def cmd_portfolio(args):
    """多标的组合回测"""
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 2:
        print("组合回测至少需要 2 只股票")
        return

    strategy_cls = STRATEGY_REGISTRY.get(args.strategy)
    if strategy_cls is None:
        print(f"未知策略: {args.strategy}")
        print(f"可用策略: {', '.join(STRATEGY_REGISTRY.keys())}")
        return

    params = _parse_params(args.param)
    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    data, signals = {}, {}
    missing = []

    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            missing.append(symbol)
            continue

        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        if len(df) < 60:
            print(f"[WARN] {symbol} 在区间内只有 {len(df)} 条数据")
            continue

        data[symbol] = df
        strategy = strategy_cls(**params)
        signals[symbol] = strategy.run(df)

    if missing:
        print(f"\n缺少数据: {', '.join(missing)}")
        print(f"先运行: python main.py fetch-all {','.join(missing)} "
              f"--start {args.start} --end {args.end}")
        return

    if len(data) < 2:
        print("可用标的不够, 无法组合回测")
        return

    strategy_name = strategy_cls(**params).describe()

    exec_label = "次日开盘" if args.exec_mode == "next_open" else "当日收盘"
    print(f"\n组合回测: {len(data)} 只标的, {strategy_name}")
    print(f"区间: {args.start} ~ {args.end}, 调仓周期: {args.rebalance} 日, "
          f"成交价: {exec_label}")
    if args.slip_model == "sqrt":
        print(f"滑点模型: 平方根冲击, 系数 {args.impact_coeff}, "
              f"上限 {args.max_impact * 100:.1f}%")

    # ST 名单从文件读；--exec / --st-file 以前只加到了参数表，没有传进
    # 回测器，命令行实际一直按默认的收盘成交跑。
    st_symbols = set()
    if args.st_file:
        from src.data import st_symbols_from_file
        st_symbols = st_symbols_from_file(args.st_file)
        print(f"ST 名单: {len(st_symbols)} 只 ({args.st_file})")

    engine = MultiAssetBacktester(
        initial_capital=args.capital,
        rebalance_days=args.rebalance,
        limit_check=not args.no_limit,
        max_participation=args.max_participation,
        align=args.align,
        exec_mode=args.exec_mode,
        st_symbols=st_symbols,
        slippage_model=args.slip_model,
        impact_coeff=args.impact_coeff,
        max_impact=args.max_impact,
    )
    result = engine.run(
        data, signals,
        alloc=args.alloc,
        top_n=args.top,
        momentum_window=args.momentum_window,
        strategy_name=strategy_name,
    )

    print("\n" + format_report(result))

    if args.attribution:
        from src.analysis.attribution import (
            brinson_attribution, contribution_summary,
            daily_contributions, format_attribution_report,
        )
        daily = daily_contributions(result.prices, result.weights_df,
                                    result.equity_df)
        summary = contribution_summary(daily, result.weights_df)
        industry = load_industry()
        br = brinson_attribution(result.prices, result.weights_df,
                                 industry if len(industry) else None)
        print("\n" + format_attribution_report(summary, br, daily))

    if args.factor_attribution:
        from src.analysis.factor_model import (
            build_factor_returns, estimate_exposures,
            out_of_sample_attribution,
            factor_contribution, format_factor_report,
        )
        from src.data.meta import float_mktcap

        # 市值只用于 SMB 因子; 成交额/换手率缺失时自动降级成两因子
        _, _, turnover, amount = _load_universe(
            list(result.prices.columns), start, end)
        cap = None
        if amount is not None and turnover is not None:
            cap = float_mktcap(amount, turnover)

        fr = build_factor_returns(result.prices, mktcap=cap,
                                  mom_window=args.factor_mom)
        eq = result.equity_df.copy()
        eq["date"] = pd.to_datetime(eq["date"])
        port_ret = eq.set_index("date")["equity"].pct_change()

        if args.factor_oos:
            model, contrib = out_of_sample_attribution(
                port_ret, fr, split=args.factor_oos)
        else:
            model = estimate_exposures(
                port_ret, fr, window=args.factor_window or None)
            contrib = factor_contribution(model)
        print("\n" + format_factor_report(model, contrib))

    if args.costs:
        from src.analysis.costs import cost_breakdown, format_cost_report
        print("\n" + format_cost_report(cost_breakdown(result.trades_df)))

    print("\n" + "-" * 62)
    print("  日收益率相关矩阵")
    print("-" * 62)
    print(result.correlation.round(2).to_string())

    if args.analyze:
        for path in plot_portfolio(result):
            print(f"\n  图表已保存: {path}")
        path = plot_correlation(result)
        if path:
            print(f"  图表已保存: {path}")

    return result


def cmd_factor_tune(args):
    """IC 窗口的 walk-forward 样本外调参 (v0.20)"""
    from src.strategy.factor_selection import DEFAULT_FACTORS
    from src.strategy.ic_tuning import (
        format_tuning_report,
        make_param_grid,
        summarize_tuning,
        walk_forward_tune,
    )

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 5:
        print("walk-forward 调参至少需要 5 只标的（横截面 IC 才有意义）")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    close, volume, turnover, _ = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只，至少需要 5 只")
        return

    try:
        periods = [int(x) for x in args.grid_periods.split(",") if x.strip()]
        windows = [int(x) for x in args.grid_windows.split(",") if x.strip()]
        grid = make_param_grid(periods, windows)
    except ValueError as e:
        print(f"参数网格有误: {e}")
        return

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    print(f"\nIC 窗口调参: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}")
    print(f"网格: ic_period {periods} × ic_window {windows} "
          f"= {len(grid)} 组; {args.folds} 折, {args.mode} 训练窗口")
    print(f"挑选标准: 训练段 {args.criterion.upper()}; "
          f"评估: {args.period} 日前向收益 RankIC")

    try:
        rows = walk_forward_tune(
            close, grid,
            n_folds=args.folds,
            initial_train=args.initial_train,
            mode=args.mode,
            volume=volume,
            turnover=turnover,
            factors=names,
            eval_period=args.period,
            criterion=args.criterion,
        )
    except ValueError as e:
        print(f"调参失败: {e}")
        return

    summary = summarize_tuning(rows)
    print("\n" + format_tuning_report(rows, summary, criterion=args.criterion))

    if summary["distinct_params"] > 1:
        print("\n  注意: 参数在不同折之间跳变，说明训练段的最优窗口不稳定；")
        print("  样本外提升要结合折数和数据长度看，只有 3 折时不足以定论。")

    return rows


def cmd_factor_sensitivity(args):
    """IC 期限敏感性: 信号期限 × 评估期限 (v0.21)"""
    from src.analysis.factor_research import compute_forward_returns, make_factors
    from src.strategy.factor_selection import DEFAULT_FACTORS
    from src.analysis.ic_sensitivity import (
        analyze_grid,
        analyze_horizons,
        format_sensitivity_report,
        ic_stats,
        sign_consistency,
        subperiod_ic,
    )

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 5:
        print("期限敏感性至少需要 5 只标的（横截面 IC 才有意义）")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    close, volume, turnover, _ = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只，至少需要 5 只")
        return

    def _ints(text, name):
        try:
            vals = [int(x) for x in text.split(",") if x.strip()]
        except ValueError:
            raise ValueError(f"{name} 必须是逗号分隔的整数")
        if not vals or any(v <= 0 for v in vals):
            raise ValueError(f"{name} 必须是正整数")
        return vals

    try:
        horizons = _ints(args.horizons, "--horizons")
        lookbacks = _ints(args.lookbacks, "--lookbacks")
    except ValueError as e:
        print(f"参数有误: {e}")
        return

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    print(f"\nIC 期限敏感性: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}")
    print(f"评估期限: {horizons} 日; 信号期限: {lookbacks} 日 "
          f"({args.kind})")

    try:
        horizon_stats = analyze_horizons(
            close, factors=names, horizons=horizons,
            volume=volume, turnover=turnover,
        )
        grid_stats = analyze_grid(
            close, lookbacks=lookbacks, horizons=horizons, kind=args.kind,
        )
    except ValueError as e:
        print(f"计算失败: {e}")
        return

    # 分段稳定性: 每个因子在固定的评估期限上切 args.segments 段
    library = make_factors(close, volume=volume, turnover=turnover)
    fwd_eval = compute_forward_returns(close, periods=args.stability_horizon)
    stability = {}
    for name in names:
        segs = subperiod_ic(library[name], fwd_eval,
                            n_segments=args.segments)
        full = ic_stats(library[name], fwd_eval,
                        nw_lags=args.stability_horizon - 1).mean_ic
        stability[name] = {
            "full": full,
            "segments": segs,
            "consistency": sign_consistency(segs, full),
        }

    print("\n" + format_sensitivity_report(
        horizon_stats, grid_stats, lookbacks, horizons,
        stability=stability, kind=args.kind,
    ))
    return horizon_stats, grid_stats, stability


def cmd_factor_inference(args):
    """IC 显著性：Newey-West vs block bootstrap (v0.22)"""
    from src.analysis.factor_research import (
        compute_forward_returns,
        compute_ic,
        make_factors,
    )
    from src.strategy.factor_selection import DEFAULT_FACTORS
    from src.analysis.ic_inference import (
        compare_inference,
        format_inference_report,
    )

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 5:
        print("IC 推断至少需要 5 只标的（横截面 IC 才有意义）")
        return

    try:
        horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    except ValueError:
        print("--horizons 必须是逗号分隔的整数")
        return
    if not horizons or any(h <= 0 for h in horizons):
        print("--horizons 必须是正整数")
        return
    if args.n_boot <= 0:
        print("--n-boot 必须是正整数")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    close, volume, turnover, _ = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只，至少需要 5 只")
        return

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    library = make_factors(close, volume=volume, turnover=turnover)
    unknown = [n for n in names if n not in library]
    if unknown:
        print(f"未知因子: {', '.join(unknown)}")
        return

    print(f"\nIC 显著性对照: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}")
    print(f"评估期限: {horizons} 日; bootstrap: {args.method}, "
          f"{args.n_boot} 次, seed={args.seed}")

    results = {}
    for name in names:
        for h in horizons:
            fwd = compute_forward_returns(close, periods=h)
            ic = compute_ic(library[name], fwd).ic_series.dropna()
            results[(name, h)] = compare_inference(
                ic,
                lags=h - 1,
                block_size=args.block_size if args.block_size > 0 else None,
                block_method=args.block_method,
                n_boot=args.n_boot,
                seed=args.seed,
                method=args.method,
            )

    print("\n" + format_inference_report(results, names, horizons))
    return results


def cmd_factor_blocklength(args):
    """Politis-White 自动块长 (v0.23)"""
    from src.analysis.factor_research import (
        compute_forward_returns,
        compute_ic,
        make_factors,
    )
    from src.strategy.factor_selection import DEFAULT_FACTORS
    from src.analysis.block_length import (
        politi_white_block_length,
        sample_acf,
    )
    from src.analysis.ic_inference import (
        bootstrap_se_curve,
        coverage_simulation,
        format_coverage_report,
    )

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 5:
        print("IC 推断至少需要 5 只标的（横截面 IC 才有意义）")
        return

    try:
        horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    except ValueError:
        print("--horizons 必须是逗号分隔的整数")
        return
    if not horizons or any(h <= 0 for h in horizons):
        print("--horizons 必须是正整数")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    close, volume, turnover, _ = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只，至少需要 5 只")
        return

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)
    library = make_factors(close, volume=volume, turnover=turnover)
    unknown = [n for n in names if n not in library]
    if unknown:
        print(f"未知因子: {', '.join(unknown)}")
        return

    print(f"\nPolitis-White 自动块长: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}; 评估期限: {horizons} 日")

    rows = []
    first_ic = None
    for name in names:
        for h in horizons:
            fwd = compute_forward_returns(close, periods=h)
            ic = compute_ic(library[name], fwd).ic_series.dropna()
            pw = politi_white_block_length(ic)
            acf = sample_acf(ic, max(h, 20))
            rows.append((name, h, ic, pw, acf))
            if first_ic is None:
                first_ic = (name, h, ic, pw)

    print("\n" + "=" * 84)
    print(f"  {'因子':<14}{'h':>3}{'n':>6}{'m_hat':>6}{'M':>5}"
          f"{'b_SB':>7}{'b_CB':>7}{'rho1':>8}{'rho5':>8}{'rho20':>8}")
    print("  " + "-" * 80)
    for name, h, ic, pw, acf in rows:
        def rho(k):
            return acf[k] if k < acf.size else float("nan")
        print(f"  {name:<14}{h:>3}{pw.n:>6}{pw.m_hat:>6}{pw.max_lag:>5}"
              f"{pw.b_sb:>7.1f}{pw.b_cb:>7.1f}"
              f"{rho(1):>8.3f}{rho(5):>8.3f}{rho(20):>8.3f}")
    print("=" * 84)
    print("  读法: b_SB/b_CB 是序列自身自相关允许的最优块长；")
    print("        它明显小于评估期限时，按 horizon 取块长是保守的。")

    if args.curve and first_ic is not None:
        name, h, ic, pw = first_ic
        sizes = sorted(set([1, 2, 3, 5, 10, 20, 40,
                            int(round(pw.b_sb)), int(round(pw.b_cb))]))
        sizes = [s for s in sizes if 1 <= s <= max(len(ic), 1)]
        curve = bootstrap_se_curve(ic, sizes, n_boot=args.n_boot,
                                   seed=args.seed)
        print(f"\n块长-SE 曲线（{name} @ {h} 日，PW 选 {pw.b_sb:.1f}）")
        print(f"  {'L':>4}{'SE':>10}{'t':>9}{'95% CI':>24}")
        print("  " + "-" * 46)
        for row in curve:
            print(f"  {int(row['block_size']):>4}{row['se']:>10.4f}"
                  f"{row['t']:>9.2f}"
                  f"{'[%+.4f,%+.4f]' % (row['ci_low'], row['ci_high']):>24}")

    if args.simulate:
        sim = coverage_simulation(
            rho=args.rho, n=args.sim_n, reps=args.sim_reps,
            n_boot=max(100, args.n_boot // 2), seed=args.seed,
        )
        print("\n" + format_coverage_report(sim))

    return rows


def cmd_factor_decay(args):
    """因子衰减与持有期 (v0.25)"""
    from src.analysis.factor_research import make_factors
    from src.strategy.factor_selection import DEFAULT_FACTORS
    from src.analysis.factor_decay import (
        format_decay_report,
        holding_period_table,
        ic_half_life,
    )

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 5:
        print("因子衰减至少需要 5 只标的（横截面才有意义）")
        return

    try:
        horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    except ValueError:
        print("--horizons 必须是逗号分隔的整数")
        return
    if not horizons or any(h <= 0 for h in horizons):
        print("--horizons 必须是正整数")
        return
    if not 0 < args.top_frac < 0.5:
        print("--top-frac 必须在 (0, 0.5) 之间")
        return
    if args.cost_bps < 0:
        print("--cost-bps 不能为负")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    close, volume, turnover, _ = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只，至少需要 5 只")
        return

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    library = make_factors(close, volume=volume, turnover=turnover)
    unknown = [n for n in names if n not in library]
    if unknown:
        print(f"未知因子: {', '.join(unknown)}")
        return

    print(f"\n因子衰减: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}; 持有期: {horizons} 日")

    tables = {}
    half_lives = {}
    for name in names:
        tables[name] = holding_period_table(
            library[name], close, horizons=horizons,
            top_frac=args.top_frac, cost_bps=args.cost_bps,
            n_quantiles=args.quantiles,
        )
        hl = ic_half_life(tables[name][["mean_ic"]])
        half_lives[name] = hl

    print("\n" + format_decay_report(tables, cost_bps=args.cost_bps,
                                     top_frac=args.top_frac))

    print("\n  IC 半衰期（按给定持有期序列线性插值）")
    for name in names:
        hl = half_lives[name]
        text = f"{hl:.1f} 个交易日" if hl is not None else "未衰减到一半"
        print(f"    {name:<16}{text}")

    return tables


def cmd_factor_band(args):
    """调仓缓冲带 (v0.26)"""
    from src.analysis.factor_research import make_factors
    from src.strategy.factor_selection import DEFAULT_FACTORS
    from src.analysis.trade_band import band_comparison, format_band_report

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 5:
        print("调仓缓冲带至少需要 5 只标的")
        return

    try:
        bands = [float(x) for x in args.bands.split(",") if x.strip()]
    except ValueError:
        print("--bands 必须是逗号分隔的数字")
        return
    if not bands or any(b < 1.0 for b in bands):
        print("--bands 必须都 >= 1.0（1.0 表示无缓冲）")
        return
    if args.holding <= 0:
        print("--holding 必须是正整数")
        return
    if not 0 < args.top_frac < 0.5:
        print("--top-frac 必须在 (0, 0.5) 之间")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    close, volume, turnover, _ = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只，至少需要 5 只")
        return

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    library = make_factors(close, volume=volume, turnover=turnover)
    unknown = [n for n in names if n not in library]
    if unknown:
        print(f"未知因子: {', '.join(unknown)}")
        return

    print(f"\n调仓缓冲带: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"持有期 {args.holding} 日, 多空各 {args.top_frac:.0%}, "
          f"单边成本 {args.cost_bps:.1f} bp")

    tables = {}
    for name in names:
        tables[name] = band_comparison(
            library[name], close,
            holding_days=args.holding,
            top_frac=args.top_frac,
            bands=bands,
            cost_bps=args.cost_bps,
        )

    print("\n" + format_band_report(tables, args.holding,
                                    cost_bps=args.cost_bps))
    return tables


def cmd_factor_portfolio(args):
    """多因子选股 → 组合回测"""
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 2:
        print("多因子组合至少需要 2 只股票")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    # 原始表保留 open，next_open 模式要用开盘价成交
    data = {}
    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            print(f"缺少数据: {symbol}，先运行 fetch-all")
            return
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        if len(df) < 60:
            print(f"[WARN] {symbol} 在区间内只有 {len(df)} 条数据，跳过")
            continue
        data[symbol] = df

    if len(data) < 2:
        print("可用标的不够，无法组合回测")
        return

    close = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["close"] for s, df in data.items()
    }).sort_index()
    volume = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["volume"] for s, df in data.items()
    }).sort_index()
    turnover = None
    if all("turnover" in df.columns for df in data.values()):
        turnover = pd.DataFrame({
            s: df.set_index(pd.to_datetime(df["date"]))["turnover"]
            for s, df in data.items()
        }).sort_index()

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    # ---- v0.19: 预处理选项 (缩尾 / 行业 / 市值 / 正交化) ----
    neutralize = {x.strip() for x in (args.neutralize or "").split(",") if x.strip()}
    bad = neutralize - {"industry", "size"}
    if bad:
        print(f"未知的中性化项: {', '.join(sorted(bad))}（可用 industry,size）")
        return

    industry = None
    log_mktcap = None

    if "industry" in neutralize:
        industry = load_industry(args.industry_file)
        known = int(industry.notna().sum()) if hasattr(industry, "notna") else 0
        print(f"[中性化] 行业分类: {known} 只有行业信息"
              + (f"（{args.industry_file}）" if args.industry_file else ""))

    if "size" in neutralize:
        if turnover is None:
            print("市值中性化需要 turnover 列，当前数据不完整")
            return
        amounts = pd.DataFrame({
            s: df.set_index(pd.to_datetime(df["date"]))["amount"]
            for s, df in data.items()
        }).sort_index()
        log_mktcap = log_size(float_mktcap(amounts, turnover))
        print(f"[中性化] 流通市值 = 成交额 / 换手率，"
              f"{log_mktcap.notna().sum().sum()} 个有效点")

    if args.winsorize or neutralize or args.orthogonalize:
        steps = []
        if args.winsorize:
            steps.append("缩尾")
        if "industry" in neutralize:
            steps.append("行业中性")
        if "size" in neutralize:
            steps.append("市值中性")
        if args.orthogonalize:
            steps.append("正交化")
        print(f"[预处理] {' → '.join(steps)}；正交化顺序: {', '.join(names)}")

    weights = None
    if args.weights:
        vals = [float(x) for x in args.weights.split(",") if x.strip()]
        if len(vals) != len(names):
            print(f"--weights 需要 {len(names)} 个值（和 --factors 一一对应）")
            return
        weights = dict(zip(names, vals))

    try:
        if args.weight_mode == "ic":
            score = ic_weighted_score(
                close, volume, turnover,
                factors=names,
                ic_period=args.ic_period or args.period,
                ic_window=args.ic_window,
                winsorize=args.winsorize,
                industry=industry,
                log_mktcap=log_mktcap,
                orthogonalize=args.orthogonalize,
            )
        else:
            score = composite_score(close, volume, turnover,
                                    factors=names, weights=weights,
                                    winsorize=args.winsorize,
                                    industry=industry,
                                    log_mktcap=log_mktcap,
                                    orthogonalize=args.orthogonalize)
    except ValueError as e:
        print(e)
        return

    print(f"\n多因子选股: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}"
          + ("  权重: 滚动 IC 自适应" if args.weight_mode == "ic"
             else (f"  权重: {weights}" if weights else "  (等权)")))
    if args.weight_mode == "ic":
        print(f"      IC 估计: {args.ic_period or args.period} 日前向收益, "
              f"rolling {args.ic_window} 个 IC, 不用未来信息")

    # ---- 诊断: 合成分数本身有没有信息 ----
    fwd = compute_forward_returns(close, periods=args.period)
    ic = compute_ic(score, fwd)
    if ic.n_samples:
        print(f"[因子诊断] 合成分数 vs {args.period} 日前向收益: "
              f"mean IC={ic.mean_ic:+.4f}, ICIR={ic.icir:.3f}, "
              f"t={ic.t_stat:.2f}, 胜率={ic.positive_ratio:.0%}, "
              f"n={ic.n_samples}")
    else:
        print(f"[因子诊断] 有效样本不足，无法计算 IC")

    # 单因子 IC 对照，方便看合成是否有意义
    from src.analysis.factor_research import make_factors
    library = make_factors(close, volume, turnover)
    for name in names:
        one = compute_ic(library[name], fwd)
        if one.n_samples:
            print(f"            {name:<14} IC={one.mean_ic:+.4f} "
                  f"ICIR={one.icir:+.3f} t={one.t_stat:+.2f}")

    # ---- 选股 ----
    selected = select_top(score, top_n=args.top,
                          rebalance_days=args.rebalance,
                          min_score=args.min_score)
    stats = selection_turnover(selected)
    print(f"[选股] 每 {args.rebalance} 个交易日重排一次，取前 {args.top} 只；"
          f"平均持仓 {stats['avg_names']:.1f} 只，"
          f"持仓变化 {stats['changed_days']} 次"
          + (f"（平均换手 {stats['avg_change_pct']:.0%}）"
             if stats['changed_days'] else ""))
    if stats['changed_days'] == 0:
        print("[选股] 整个区间没有建仓：检查因子窗口是否小于数据长度")
        return

    last = selected.index[-1]
    held = list(selected.columns[selected.loc[last].to_numpy()])
    if held:
        print(f"[选股] 期末持仓: {', '.join(held)}")

    signals = signals_from_selection(selected, data)

    st_symbols = set()
    if args.st_file:
        from src.data import st_symbols_from_file
        st_symbols = st_symbols_from_file(args.st_file)
        print(f"ST 名单: {len(st_symbols)} 只 ({args.st_file})")

    engine = MultiAssetBacktester(
        initial_capital=args.capital,
        rebalance_days=args.rebalance,
        limit_check=not args.no_limit,
        max_participation=args.max_participation,
        align=args.align,
        exec_mode=args.exec_mode,
        st_symbols=st_symbols,
        slippage_model=args.slip_model,
        impact_coeff=args.impact_coeff,
        max_impact=args.max_impact,
    )
    result = engine.run(
        data, signals,
        alloc="equal",
        strategy_name=f"factor({','.join(names)}) top{args.top}",
    )
    print("\n" + format_report(result))

    if args.costs:
        from src.analysis.costs import cost_breakdown, format_cost_report
        print("\n" + format_cost_report(cost_breakdown(result.trades_df)))

    return result


def resolve_symbols(symbols_arg, universe_path):
    """--symbols 逗号列表，或 --universe CSV（至少含 symbol 列）"""
    symbols = [s.strip() for s in (symbols_arg or "").split(",") if s.strip()]
    if not symbols and universe_path:
        pool = pd.read_csv(universe_path, dtype={"symbol": str},
                           encoding="utf-8-sig")
        symbols = [str(s).zfill(6) for s in pool["symbol"].tolist()]
    return symbols


def filter_full_range(data, start, end, min_rows=1400):
    """只保留覆盖整个区间的标的（Phase 29 的口径）

    次新股会把所有股票的共同交易日拖到它的上市日之后；长期停牌复牌
    当天的跳空又会被当成策略收益（盐湖股份 2021-08-10 就是例子）。
    这两类标的和假设本身无关，单独剔除。
    """
    total = len(data)
    kept = {
        s: df for s, df in data.items()
        if pd.to_datetime(df["date"].iloc[0]) <= start + pd.Timedelta(days=10)
        and pd.to_datetime(df["date"].iloc[-1]) >= end - pd.Timedelta(days=10)
        and len(df) >= min_rows
    }
    if len(kept) < total:
        print(f"[过滤] 剔除 {total - len(kept)} 只区间不完整或长期停牌的标的")
    return kept


def cmd_assumptions(args):
    """回测假设阶梯：同一套信号，逐层加上执行假设"""
    symbols = resolve_symbols(args.symbols, args.universe)
    if len(symbols) < 2:
        print("至少需要 2 只股票（用 --symbols 或 --universe 指定）")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    data = {}
    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            continue
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        if len(df) < 60:
            continue
        data[symbol] = df

    data = filter_full_range(data, start, end)

    if len(data) < 2:
        print("可用标的不够（先确认 processed 数据已下载）")
        return

    close = pd.DataFrame({
        s: df.set_index("date")["close"] for s, df in data.items()
    }).sort_index()
    volume = pd.DataFrame({
        s: df.set_index("date")["volume"] for s, df in data.items()
    }).sort_index()
    turnover = None
    if all("turnover" in df.columns for df in data.values()):
        turnover = pd.DataFrame({
            s: df.set_index("date")["turnover"] for s, df in data.items()
        }).sort_index()

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    score = composite_score(close, volume, turnover, factors=names)
    selected = select_top(score, top_n=args.top,
                          rebalance_days=args.rebalance)
    stats = selection_turnover(selected)
    signals = signals_from_selection(selected, data)

    print(f"\n回测假设阶梯: {len(data)} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}，每 {args.rebalance} 个交易日取前 "
          f"{args.top} 只，平均持仓 {stats['avg_names']:.1f} 只")

    ladder = run_ladder(
        data, signals,
        rebalance_days=args.rebalance,
        initial_capital=args.capital,
        progress=print,
    )
    print("\n" + format_ladder_report(ladder))

    out = args.output or os.path.join(
        "data", "reports",
        f"assumptions_{pd.Timestamp.now():%Y%m%d_%H%M}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_ladder_csv(ladder, out)
    print(f"\n[done] 阶梯明细已保存: {out}")

    if args.chart:
        os.makedirs(os.path.dirname(args.chart) or ".", exist_ok=True)
        plot_ladder(ladder, args.chart)
        print(f"[done] 净值曲线已保存: {args.chart}")
    return ladder


def exposure_return_split(result, exposure):
    """用 always 组合的日收益，看择时持仓/空仓日各自的平均收益 (bp)

    择时在空仓日放弃的就是这个收益。如果空仓日的平均收益是正的,
    说明它躲开的不是下跌, 而是上涨。
    """
    eq = result.equity_df.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    ret = eq.set_index("date")["equity"].pct_change(fill_method=None)
    exp = exposure.reindex(ret.index).fillna(0.0)
    in_mask = exp > 0.5
    out_mask = ~in_mask

    in_bp = ret[in_mask].mean() * 10000 if in_mask.any() else float("nan")
    out_bp = ret[out_mask].mean() * 10000 if out_mask.any() else float("nan")
    return in_bp, out_bp


def cmd_factor_timing(args):
    """因子择时：用滚动 IC 决定每期是否持仓 (Phase 28)"""
    symbols = resolve_symbols(args.symbols, getattr(args, "universe", None))
    if len(symbols) < 2:
        print("因子择时至少需要 2 只股票（用 --symbols 或 --universe 指定）")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    data = {}
    missing = 0
    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            missing += 1
            continue
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        if len(df) < 60:
            print(f"[WARN] {symbol} 在区间内只有 {len(df)} 条数据，跳过")
            continue
        data[symbol] = df

    if missing:
        print(f"[WARN] {missing} 只标的没有本地数据，已跳过")

    if getattr(args, "universe", None):
        data = filter_full_range(data, start, end)

    if len(data) < 2:
        print("可用标的不够，无法回测")
        return

    close = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["close"] for s, df in data.items()
    }).sort_index()
    volume = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["volume"] for s, df in data.items()
    }).sort_index()
    turnover = None
    if all("turnover" in df.columns for df in data.values()):
        turnover = pd.DataFrame({
            s: df.set_index(pd.to_datetime(df["date"]))["turnover"]
            for s, df in data.items()
        }).sort_index()

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    try:
        score = composite_score(close, volume, turnover,
                                factors=names, winsorize=args.winsorize,
                                orthogonalize=args.orthogonalize)
    except ValueError as e:
        print(e)
        return

    horizon = args.horizon or args.rebalance
    fwd = compute_forward_returns(close, periods=horizon)
    ic_res = compute_ic(score, fwd)
    if not ic_res.n_samples:
        print("IC 样本不足，无法择时")
        return

    print(f"\n因子择时: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}")
    print(f"IC ({horizon} 日前向收益): mean={ic_res.mean_ic:+.4f}, "
          f"ICIR={ic_res.icir:+.3f}, t={ic_res.t_stat:+.2f}, "
          f"胜率={ic_res.positive_ratio:.0%}, n={ic_res.n_samples}")

    selected = select_top(score, top_n=args.top,
                          rebalance_days=args.rebalance,
                          min_score=args.min_score)
    base_weights = selection_weights(selected)
    signals = signals_from_selection(selected, data)

    methods = [args.method]
    if args.compare:
        methods = [m for m in ("sign", "icir", "trend", "raw")
                   if m not in methods]
        methods = [args.method] + methods
    if args.exposure_compare:
        # 敞口模式对照固定在同一择时方法下，避免 4×4 组合刷屏
        methods = [args.method]
    exposures = (list(TIMING_EXPOSURES) if args.exposure_compare
                 else [args.exposure])

    def run_weights(weights, label):
        engine = MultiAssetBacktester(
            initial_capital=args.capital,
            rebalance_days=args.rebalance,
            limit_check=not args.no_limit,
            max_participation=args.max_participation,
            align=args.align,
            exec_mode=args.exec_mode,
            slippage_model=args.slip_model,
            impact_coeff=args.impact_coeff,
            max_impact=args.max_impact,
        )
        return engine.run(data, signals, alloc="custom",
                          custom_weights=weights, strategy_name=label)

    # 基准：永远满仓的因子选股
    base_res = run_weights(base_weights, "timing:none")
    base_s = base_res.summary

    rows = [("always", 1.0, 0, 1.0, 0.0, ic_res.mean_ic, float("nan"),
             ic_res.positive_ratio, float("nan"), float("nan"), base_s)]

    # 对照: 恒定 50% 敞口。它不是择时, 只是把仓位砍半。
    # 如果某个择时方法的收益和它差不多, 那这个方法就没有提供方向信息。
    if args.compare or args.exposure_compare:
        half_exp = pd.Series(0.5, index=base_weights.index)
        half_res = run_weights(apply_timing(base_weights, half_exp),
                               "timing:half")
        rows.append(("half", 0.5, 0, 0.5, 0.0, float("nan"), float("nan"),
                     float("nan"), float("nan"), float("nan"),
                     half_res.summary))

    for method in methods:
        score_series = timing_score(
            ic_res.ic_series, method=method,
            fast=args.fast, slow=args.slow,
            lag=horizon + 1,          # IC_t 要 t+h 才可得
        )
        for mode in exposures:
            exposure = timing_signal(
                ic_res.ic_series, method=method,
                fast=args.fast, slow=args.slow,
                threshold=args.threshold,
                lag=horizon + 1,
                exposure=mode,
                scale=args.exposure_scale,
                window=args.exposure_window,
            )
            st = timing_stats(ic_res.ic_series, exposure,
                              method=method, fast=args.fast,
                              slow=args.slow, threshold=args.threshold)
            label = (method if len(exposures) == 1 and
                     mode == args.exposure else f"{method}/{mode}")
            timed_res = run_weights(apply_timing(base_weights, exposure),
                                    f"timing:{label}")
            in_bp, out_bp = exposure_return_split(base_res, exposure)
            rows.append((label, st.in_market_pct, st.switches,
                         st.avg_exposure, st.exposure_turnover,
                         st.ic_in, st.ic_out, st.hit_rate,
                         in_bp, out_bp, timed_res.summary))
            print("\n" + format_timing_report(st))

            # 公平对照: 同样的平均仓位, 但整段不变。
            # 跑不过它 → 信号只是改变了平均仓位, 没有方向信息。
            const_exp = matched_constant(exposure, score_series)
            const_res = run_weights(
                apply_timing(base_weights, const_exp),
                f"timing:const:{label}")
            rows.append((f"{label} =const", st.in_market_pct, 0,
                         st.avg_exposure, 0.0, float("nan"),
                         float("nan"), float("nan"),
                         float("nan"), float("nan"),
                         const_res.summary))

    if args.exposure_compare:
        print(f"\n[对比] 同一方法 {args.method}，不同敞口模式 (调仓 "
              f"{args.rebalance} 日, 持有 {args.top} 只, 前视期 {horizon} 日)")
        print("  连续模式下面的 =const 行是同样平均仓位的恒定敞口对照")
    elif args.compare:
        methods_label = " / ".join(methods)
        print(f"\n[对比] 同一批选股，不同择时方法 (调仓 {args.rebalance} 日, "
              f"持有 {args.top} 只, 前视期 {horizon} 日)")
        print(f"  方法列表: {methods_label}")
    else:
        print(f"\n[结果] 方法 {args.method} 与永远满仓对照")

    header = (f"  {'方法':<14} {'持仓%':>6} {'均敞口':>6} {'变化':>6} "
              f"{'切换':>4} {'IC持仓':>8} {'IC空仓':>8} {'命中':>6} "
              f"{'持仓bp':>7} {'空仓bp':>7} {'总收益%':>8} {'年化%':>7} "
              f"{'回撤%':>7} {'Sharpe':>7} {'换手x':>7} {'交易':>5}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for (method, in_mkt, switches, avg_exp, exp_turn, ic_in, ic_out, hit,
         in_bp, out_bp, s) in rows:
        avg_s = "  -- " if pd.isna(avg_exp) else f"{avg_exp:.0%}"
        turn_s = "  -- " if pd.isna(exp_turn) else f"{exp_turn:.1f}"
        ic_in_s = "  --  " if pd.isna(ic_in) else f"{ic_in:+.4f}"
        ic_out_s = "  --  " if pd.isna(ic_out) else f"{ic_out:+.4f}"
        hit_s = "  --  " if pd.isna(hit) else f"{hit:.0%}"
        in_bp_s = "  --  " if pd.isna(in_bp) else f"{in_bp:+.1f}"
        out_bp_s = "  --  " if pd.isna(out_bp) else f"{out_bp:+.1f}"
        print(f"  {method:<14} {in_mkt:>6.0%} {avg_s:>6} {turn_s:>6} "
              f"{switches:>4} {ic_in_s:>8} "
              f"{ic_out_s:>8} {hit_s:>6} {in_bp_s:>7} {out_bp_s:>7} "
              f"{s['total_return_pct']:>8.2f} {s['annual_return_pct']:>7.2f} "
              f"{s['max_drawdown_pct']:>7.2f} {s['sharpe_ratio']:>7.2f} "
              f"{s['turnover_x']:>7.1f} {s['n_trades']:>5}")

    print(f"\n  基准 (等权买入持有): {base_s['benchmark_return_pct']:+.2f}%")

    return base_res


def cmd_equity_timing(args):
    """净值择时：用策略自己的净值曲线决定仓位 (Phase 32)

    先跑一个永远满仓的因子选股组合，拿到日净值曲线；再分别用
    均线、波动率目标、回撤控制三种流行说法生成敞口，乘回原来的
    选股权重上重跑回测。每种信号都附一行"同样平均仓位的恒定
    敞口"作为对照。
    """
    symbols = resolve_symbols(args.symbols, getattr(args, "universe", None))
    if len(symbols) < 2:
        print("净值择时至少需要 2 只股票（用 --symbols 或 --universe 指定）")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    data = {}
    missing = 0
    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            missing += 1
            continue
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        if len(df) < 60:
            print(f"[WARN] {symbol} 在区间内只有 {len(df)} 条数据，跳过")
            continue
        data[symbol] = df

    if missing:
        print(f"[WARN] {missing} 只标的没有本地数据，已跳过")
    if getattr(args, "universe", None):
        data = filter_full_range(data, start, end)
    if len(data) < 2:
        print("可用标的不够，无法回测")
        return

    close = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["close"]
        for s, df in data.items()
    }).sort_index()
    volume = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["volume"]
        for s, df in data.items()
    }).sort_index()
    turnover = None
    if all("turnover" in df.columns for df in data.values()):
        turnover = pd.DataFrame({
            s: df.set_index(pd.to_datetime(df["date"]))["turnover"]
            for s, df in data.items()
        }).sort_index()

    names = [f.strip() for f in args.factors.split(",") if f.strip()] \
        if args.factors else list(DEFAULT_FACTORS)

    try:
        score = composite_score(close, volume, turnover,
                                factors=names, winsorize=args.winsorize,
                                orthogonalize=args.orthogonalize)
    except ValueError as e:
        print(e)
        return

    selected = select_top(score, top_n=args.top,
                          rebalance_days=args.rebalance,
                          min_score=args.min_score)
    base_weights = selection_weights(selected)
    signals = signals_from_selection(selected, data)

    def run_weights(weights, label):
        engine = MultiAssetBacktester(
            initial_capital=args.capital,
            rebalance_days=args.rebalance,
            limit_check=not args.no_limit,
            max_participation=args.max_participation,
            align=args.align,
            exec_mode=args.exec_mode,
            slippage_model=args.slip_model,
            impact_coeff=args.impact_coeff,
            max_impact=args.max_impact,
        )
        return engine.run(data, signals, alloc="custom",
                          custom_weights=weights, strategy_name=label)

    print(f"\n净值择时: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"因子: {', '.join(names)}  调仓 {args.rebalance} 日, "
          f"持有 {args.top} 只")

    base_res = run_weights(base_weights, "equity-timing:always")
    base_s = base_res.summary

    eq = base_res.equity_df.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    equity = eq.set_index("date")["equity"].astype(float)
    rets = daily_returns(equity)

    ma_w = args.ma_window
    vol_w = args.vol_window
    target = args.target_vol
    dd_thr = args.dd_threshold

    candidates = [
        (f"ma{ma_w}", ma_exposure(equity, ma_w)),
        (f"ma{ma_w}/half", ma_exposure(equity, ma_w, below=0.5)),
        (f"ma{ma_w * 3}", ma_exposure(equity, ma_w * 3)),
        (f"vol{vol_w}@{target:.0%}",
         vol_target_exposure(rets, vol_w, target)),
        (f"vol{vol_w * 3}@{target:.0%}",
         vol_target_exposure(rets, vol_w * 3, target)),
        (f"dd{dd_thr:.0%}/cut{args.dd_cut:.0%}",
         drawdown_exposure(equity, dd_thr, args.dd_cut)),
    ]

    rows = [("always", None, base_s)]
    for name, exp in candidates:
        st = exposure_stats(exp, name)
        print("\n" + format_exposure_report(st))
        res = run_weights(apply_timing(base_weights, exp), f"equity:{name}")
        rows.append((name, st, res.summary))

        const = matched_exposure(exp)
        cst = exposure_stats(const, name + " =const")
        cres = run_weights(apply_timing(base_weights, const),
                           f"equity:const:{name}")
        rows.append((name + " =const", cst, cres.summary))

    print(f"\n[对比] 用策略自身净值做择时 (调仓 {args.rebalance} 日, "
          f"持有 {args.top} 只, 信号全部 shift(1))")
    print("  带 =const 的行是同样平均仓位的恒定敞口，跑不过它就说明"
          "信号没有方向信息")

    header = (f"  {'信号':<16} {'均敞口':>6} {'切换':>4} {'总收益%':>8} "
              f"{'年化%':>7} {'回撤%':>7} {'Sharpe':>7} {'换手x':>7} "
              f"{'交易':>5}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, st, s in rows:
        avg_s = "  -- " if st is None else f"{st.avg_exposure:.0%}"
        sw_s = "  --" if st is None else f"{st.switches:>4}"
        print(f"  {name:<16} {avg_s:>6} {sw_s:>4} "
              f"{s['total_return_pct']:>8.2f} "
              f"{s['annual_return_pct']:>7.2f} "
              f"{s['max_drawdown_pct']:>7.2f} "
              f"{s['sharpe_ratio']:>7.2f} "
              f"{s['turnover_x']:>7.1f} {s['n_trades']:>5}")

    print(f"\n  基准 (等权买入持有): {base_s['benchmark_return_pct']:+.2f}%")
    return base_res


def cmd_factor_optimize(args):
    """组合权重优化 → 组合回测 (Phase 27)"""
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    if len(symbols) < 2:
        print("组合优化至少需要 2 只股票")
        return

    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    data = {}
    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            print(f"缺少数据: {symbol}，先运行 fetch-all")
            return
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        if len(df) < 60:
            print(f"[WARN] {symbol} 在区间内只有 {len(df)} 条数据，跳过")
            continue
        data[symbol] = df

    if len(data) < 2:
        print("可用标的不够，无法组合回测")
        return

    close = pd.DataFrame({
        s: df.set_index(pd.to_datetime(df["date"]))["close"]
        for s, df in data.items()
    }).sort_index()
    returns = close.pct_change()

    # 信号按每只股票自己的日期序列构造，引擎的 _align 会逐标的对齐；
    # 统一用 close.index 会因为停牌/上市时间不同而长度不匹配。
    signals = {
        s: pd.Series(1.0, index=pd.to_datetime(df["date"]))
        for s, df in data.items()
    }

    st_symbols = set()
    if args.st_file:
        from src.data import st_symbols_from_file
        st_symbols = st_symbols_from_file(args.st_file)
        print(f"ST 名单: {len(st_symbols)} 只 ({args.st_file})")

    methods = list(METHODS) if args.compare else [args.method]
    results = {}

    print(f"\n组合优化: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"协方差: {args.cov_method}  回看 {args.lookback} 日  "
          f"每 {args.rebalance} 日调仓  单票上限 {args.max_weight:.0%}  "
          f"换手惩罚 {args.turnover_penalty:.0%}")

    for method in methods:
        weights = rolling_optimized_weights(
            returns,
            rebalance_days=args.rebalance,
            lookback=args.lookback,
            method=method,
            max_weight=args.max_weight,
            turnover_penalty=args.turnover_penalty,
            cov_method=args.cov_method,
        )
        stats = weight_summary(weights)

        engine = MultiAssetBacktester(
            initial_capital=args.capital,
            rebalance_days=args.rebalance,
            limit_check=not args.no_limit,
            max_participation=args.max_participation,
            align=args.align,
            exec_mode=args.exec_mode,
            st_symbols=st_symbols,
            slippage_model=args.slip_model,
            impact_coeff=args.impact_coeff,
            max_impact=args.max_impact,
        )
        result = engine.run(
            data, signals,
            alloc="custom",
            custom_weights=weights,
            strategy_name=f"opt({method})",
        )
        results[method] = (result, weights, stats)

        sm = result.summary
        print(f"[{method:<10}] 年化 {sm['annual_return_pct']:+7.2f}%  "
              f"总收益 {sm['total_return_pct']:+8.2f}%  "
              f"MDD {sm['max_drawdown_pct']:6.2f}%  "
              f"Sharpe {sm['sharpe_ratio']:+.2f}  "
              f"有效持仓 {stats['effective_n']:.1f}  "
              f"换手 {stats['avg_turnover']:.1%}  "
              f"交易 {sm.get('n_trades', 0)} 次")

    # ---- 汇总表 ----
    if len(methods) > 1:
        print("\n方法         年化     总收益     MDD    Sharpe  有效持仓  平均换手")
        print("-" * 72)
        for method in methods:
            sm = results[method][0].summary
            stats = results[method][2]
            print(f"{method:<12} {sm['annual_return_pct']:+7.2f}% "
                  f"{sm['total_return_pct']:+8.2f}% "
                  f"{sm['max_drawdown_pct']:6.2f}% "
                  f"{sm['sharpe_ratio']:+7.2f} "
                  f"{stats['effective_n']:8.1f} "
                  f"{stats['avg_turnover']:8.1%}")

    # ---- 期末持仓 ----
    last_method = methods[-1]
    weights = results[last_method][1]
    last = weights.iloc[-1]
    held = last[last > 1e-9].sort_values(ascending=False)
    if len(held) and args.top_weights > 0:
        shown = held.head(args.top_weights)
        print(f"\n[{last_method}] 期末前 {len(shown)} 大权重:")
        for name, w in shown.items():
            print(f"    {name}  {w:6.2%}")

    if args.costs:
        from src.analysis.costs import cost_breakdown, format_cost_report
        last_result = results[last_method][0]
        print("\n" + format_cost_report(cost_breakdown(last_result.trades_df)))

    return results


def _load_universe(symbols, start, end):
    """把多只股票的 CSV 拼成宽表 (index=日期, columns=代码)"""
    fields = {"close": {}, "volume": {}, "turnover": {}, "amount": {}}
    missing = []

    for symbol in symbols:
        try:
            df = load_csv(symbol, processed=True)
        except FileNotFoundError:
            missing.append(symbol)
            continue

        df = df[(df["date"] >= start) & (df["date"] <= end)]
        if df.empty:
            missing.append(symbol)
            continue

        df = df.set_index("date")
        for name in fields:
            if name in df.columns:
                fields[name][symbol] = df[name]

    if missing:
        print(f"[WARN] 跳过无数据的标的: {', '.join(missing)}")

    close = pd.DataFrame(fields["close"]).sort_index()
    volume = pd.DataFrame(fields["volume"]).sort_index() if fields["volume"] else None
    turnover = pd.DataFrame(fields["turnover"]).sort_index() if fields["turnover"] else None
    amount = pd.DataFrame(fields["amount"]).sort_index() if fields["amount"] else None
    return close, volume, turnover, amount


def cmd_factor(args):
    """因子 IC 分析与分层回测"""
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)

    close, volume, turnover, amount = _load_universe(symbols, start, end)
    if close.shape[1] < 5:
        print(f"可用标的只有 {close.shape[1]} 只, IC 分析至少需要 5 只")
        return

    print(f"\n因子研究: {close.shape[1]} 只标的, "
          f"{close.index[0].date()} ~ {close.index[-1].date()}, "
          f"持有期 {args.period} 日")

    factors = make_factors(close, volume, turnover)
    if args.factors:
        wanted = [f.strip() for f in args.factors.split(",")]
        unknown = [f for f in wanted if f not in factors]
        if unknown:
            print(f"未知因子: {', '.join(unknown)}")
            print(f"可用因子: {', '.join(factors.keys())}")
            return
        factors = {k: factors[k] for k in wanted}

    fwd = compute_forward_returns(close, periods=args.period)

    # ---------------- 中性化准备（v0.9 Phase 9） ----------------
    industry = None
    logcap_s = None
    if args.neutralize:
        parts = [p.strip() for p in args.neutralize.split(",") if p.strip()]
        unknown = [p for p in parts if p not in ("industry", "size")]
        if unknown:
            print(f"未知的中性化项: {', '.join(unknown)}（可选 industry,size）")
            return

        if "industry" in parts:
            industry = load_industry(args.industry_file)
            covered = industry.reindex(close.columns).notna().sum()
            print(f"[中性化] 行业分类: 覆盖 {covered}/{close.shape[1]} 只标的"
                  f"（{args.industry_file or 'data/meta/industry.csv'}）")
            if covered == 0:
                print("[中性化] 行业表为空, 跳过行业中性化")
                parts.remove("industry")

        if "size" in parts:
            if amount is None or turnover is None:
                print("[中性化] 缺成交额/换手率字段, 跳过市值中性化")
            else:
                mktcap = float_mktcap(amount, turnover)
                logcap_s = log_size(mktcap)
                valid = logcap_s.notna().sum().sum()
                print(f"[中性化] 市值由 成交额/换手率 反推, 有效格点 {valid}")

    results = {}
    qsummaries = {}
    for name, fac in factors.items():
        r = compute_ic(fac, fwd, method=args.method)
        r.periods = args.period
        results[name] = r
        if args.quantiles:
            qret = quantile_returns(fac, fwd, n_quantiles=args.quantiles)
            qsummaries[name] = quantile_summary(
                qret, holding_period=args.period)

    print("\n" + format_ic_report(results, qsummaries))

    # ---------------- 中性化前后对比 ----------------
    if args.neutralize and (industry is not None or logcap_s is not None):
        print("\n" + "=" * 62)
        print("  中性化前后 IC 对比")
        print("=" * 62)
        print(f"{'因子':<16}{'原始 IC':>10}{'中性 IC':>10}"
              f"{'原始市值暴露':>14}{'中性市值暴露':>14}")
        print("-" * 62)

        for name, fac in factors.items():
            raw_exp = (size_exposure(fac, logcap_s)
                       if logcap_s is not None else float("nan"))
            neu = neutralize_factor(
                fac, industry=industry, log_mktcap=logcap_s,
                winsorize=(args.winsor_lower, args.winsor_upper))
            neu_exp = (size_exposure(neu, logcap_s)
                       if logcap_s is not None else float("nan"))
            rn = compute_ic(neu, fwd, method=args.method)
            print(f"{name:<16}{results[name].mean_ic:>10.4f}"
                  f"{rn.mean_ic:>10.4f}{raw_exp:>14.0%}{neu_exp:>14.0%}")

        print("-" * 62)
        print("  市值暴露 = 因子与 ln(流通市值) 的横截面相关系数日均值")
        print("  中性化后应该接近 0; IC 掉得越多, 说明原来的 IC 越依赖行业/市值")

        if industry is not None:
            print("\n  中性化后行业暴露（行业内平均 z 值, 应接近 0）:")
            neu_all = neutralize_factor(
                factors[next(iter(factors))], industry=industry,
                log_mktcap=logcap_s,
                winsorize=(args.winsor_lower, args.winsor_upper))
            exp = industry_exposure(neu_all, industry)
            for ind_name, val in exp.items():
                print(f"    {ind_name:<10}{val:+.3f}")

    if args.analyze:
        for name, r in results.items():
            for path in plot_ic(r, holdings=args.period, title=name):
                print(f"\n  图表已保存: {path}")
            if args.quantiles:
                qret = quantile_returns(factors[name], fwd, args.quantiles)
                for path in plot_quantiles(qret, holdings=args.period, title=name):
                    print(f"  图表已保存: {path}")



def build_parser():
    """构造命令行解析器（独立出来，便于测试 CLI 参数到回测器的传递）。"""
    parser = argparse.ArgumentParser(
        description="Quant Learning - 迷你A股回测框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py fetch 000001            # 下载平安银行全部历史数据
  python main.py fetch 600519 --start 20230101  # 下载茅台从2023年起的数据
  python main.py list                    # 列出已下载的股票
  python main.py info 000001             # 查看平安银行数据概况
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # fetch 命令
    p_fetch = subparsers.add_parser("fetch", help="下载股票数据")
    p_fetch.add_argument("symbol", help="股票代码（如 000001, 600519）")
    p_fetch.add_argument("--start", default="20100101", help="起始日期 YYYYMMDD（默认 20100101）")
    p_fetch.add_argument("--end", default="20251231", help="结束日期 YYYYMMDD（默认 20251231）")
    p_fetch.add_argument("--adjust", default="qfq", choices=["qfq", "hfq", ""],
                          help="复权方式: qfq=前复权(默认), hfq=后复权, 空=不复权")

    # list 命令
    subparsers.add_parser("list", help="列出已下载的股票")

    # info 命令
    p_info = subparsers.add_parser("info", help="查看股票数据概况")
    p_info.add_argument("symbol", help="股票代码")

    # signal 命令
    p_signal = subparsers.add_parser("signal", help="运行策略查看信号")
    p_signal.add_argument("strategy", choices=list(STRATEGY_REGISTRY.keys()),
                          help="策略名称")
    p_signal.add_argument("symbol", help="股票代码")
    p_signal.add_argument("--param", "-p", action="append",
                          help="策略参数，格式 key=value（可多次使用）")

    # backtest 命令
    p_bt = subparsers.add_parser("backtest", help="运行回测")
    p_bt.add_argument("strategy", choices=list(STRATEGY_REGISTRY.keys()),
                      help="策略名称")
    p_bt.add_argument("symbol", help="股票代码")
    p_bt.add_argument("--param", "-p", action="append",
                      help="策略参数，格式 key=value")
    p_bt.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_bt.add_argument("--position", type=float, default=1.0,
                      help="仓位比例（默认 1.0 = 全仓）")
    p_bt.add_argument("--analyze", "-a", action="store_true",
                      help="计算完整绩效指标并生成图表")
    p_bt.add_argument("--stop-loss", type=float, default=0,
                      help="止损比例（%%，如 5 = 亏5%%平仓）")
    p_bt.add_argument("--take-profit", type=float, default=0,
                      help="止盈比例（%%，如 15 = 赚15%%平仓）")

    # optimize 命令
    p_opt = subparsers.add_parser("optimize", help="参数优化")
    p_opt.add_argument("mode", choices=["grid", "walkforward"],
                       help="grid=网格搜索, walkforward=滚动优化")
    p_opt.add_argument("strategy", choices=list(STRATEGY_REGISTRY.keys()),
                       help="策略名称")
    p_opt.add_argument("symbol", help="股票代码")
    p_opt.add_argument("--params", "-p", required=True,
                       help="参数范围，格式 key=1,2,3;key2=10,20，分号分隔")

    # compare 命令
    p_cmp = subparsers.add_parser("compare", help="多策略对比")
    p_cmp.add_argument("symbol", help="股票代码")
    p_cmp.add_argument("--strategies", "-s", required=True,
                       help="策略列表，逗号分隔，如 ma_cross,macd,rsi")
    p_cmp.add_argument("--param", "-p", action="append",
                       help="策略参数（所有策略共用）")
    p_cmp.add_argument("--capital", type=float, default=100000,
                       help="初始资金")

    # fetch-all 命令
    p_fa = subparsers.add_parser("fetch-all", help="批量下载多只股票")
    p_fa.add_argument("symbols", help="股票代码列表，逗号分隔")
    p_fa.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fa.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")
    p_fa.add_argument("--adjust", default="qfq", choices=["qfq", "hfq", ""],
                      help="复权方式: qfq=前复权(默认)")

    # portfolio 命令
    p_pf = subparsers.add_parser("portfolio", help="多标的组合回测")
    p_pf.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_pf.add_argument("--strategy", default="ma_cross",
                      choices=list(STRATEGY_REGISTRY.keys()),
                      help="每个标的使用的策略")
    p_pf.add_argument("--param", "-p", action="append",
                      help="策略参数，格式 key=value")
    p_pf.add_argument("--alloc", choices=["equal", "momentum"], default="equal",
                      help="equal=等权, momentum=动量排序取前 N")
    p_pf.add_argument("--top", type=int, default=3,
                      help="momentum 模式持有几只（默认 3）")
    p_pf.add_argument("--momentum-window", type=int, default=20,
                      help="动量回看天数（默认 20）")
    p_pf.add_argument("--rebalance", type=int, default=5,
                      help="调仓周期，交易日（默认 5）")
    p_pf.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_pf.add_argument("--no-limit", action="store_true",
                      help="关闭涨跌停成交约束")
    p_pf.add_argument("--max-participation", type=float, default=0.10,
                      help="单日最多吃掉成交额的比例（默认 0.10，0=不限制）")
    p_pf.add_argument("--slip-model", choices=["fixed", "sqrt"], default="fixed",
                      help="滑点模型：fixed 固定比例（默认）| sqrt 平方根冲击")
    p_pf.add_argument("--impact-coeff", type=float, default=0.01,
                      help="平方根冲击系数（默认 0.01，参与率 100%% 时冲击 1%%）")
    p_pf.add_argument("--max-impact", type=float, default=0.05,
                      help="单笔冲击成本上限（默认 0.05）")
    p_pf.add_argument("--exec", dest="exec_mode", choices=["close", "next_open"],
                      default="close", help="成交价：当日收盘 / 次日开盘")
    p_pf.add_argument("--st-file", help="ST 股票代码文件（一行一个，用于 ±5%% 涨跌停）")
    p_pf.add_argument("--align", choices=["union", "intersection"],
                      default="union",
                      help="日期对齐：union 会保留停牌日（默认），intersection 只取共同交易日")
    p_pf.add_argument("--start", default="20190101",
                      help="起始日期 YYYYMMDD")
    p_pf.add_argument("--end", default="20241231",
                      help="结束日期 YYYYMMDD")
    p_pf.add_argument("--analyze", "-a", action="store_true",
                      help="生成净值和权重图表")
    p_pf.add_argument("--attribution", action="store_true",
                      help="打印收益归因（个券贡献 + Brinson）")
    p_pf.add_argument("--factor-attribution", action="store_true",
                      help="把组合收益回归到自建 MKT/SMB/MOM 三因子")
    p_pf.add_argument("--factor-mom", type=int, default=20,
                      help="动量因子的回看天数（默认 20）")
    p_pf.add_argument("--factor-window", type=int, default=0,
                      help="滚动 beta 的窗口长度（默认 0 = 不滚动）")
    p_pf.add_argument("--factor-oos", type=float, default=0.0,
                      help="样本外分解：前半段占比，例如 0.5（默认 0 = 不做）")
    p_pf.add_argument("--costs", action="store_true",
                      help="打印交易成本拆分（佣金/印花税/过户费/滑点）")

    # factor 命令
    p_fa2 = subparsers.add_parser("factor", help="因子 IC 分析与分层回测")
    p_fa2.add_argument("--symbols", required=True,
                       help="股票代码列表，逗号分隔")
    p_fa2.add_argument("--factors", default="",
                       help="要分析的因子，逗号分隔（默认全部）")
    p_fa2.add_argument("--period", type=int, default=5,
                       help="未来收益的持有期，交易日（默认 5）")
    p_fa2.add_argument("--method", choices=["spearman", "pearson"],
                       default="spearman", help="相关系数类型（默认 rank IC）")
    p_fa2.add_argument("--quantiles", type=int, default=5,
                       help="分层数量（默认 5，0 表示不分层）")
    p_fa2.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fa2.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")
    p_fa2.add_argument("--neutralize", default="",
                       help="中性化: industry,size (逗号分隔, 默认不做)")
    p_fa2.add_argument("--industry-file", default=None,
                       help="行业分类 CSV (默认 data/meta/industry.csv)")
    p_fa2.add_argument("--winsor-lower", type=float, default=0.01,
                       help="缩尾下分位 (默认 0.01)")
    p_fa2.add_argument("--winsor-upper", type=float, default=0.99,
                       help="缩尾上分位 (默认 0.99)")
    p_fa2.add_argument("--analyze", "-a", action="store_true",
                       help="生成 IC 和分层图表")

    # factor-portfolio 命令
    p_fp = subparsers.add_parser("factor-portfolio",
                                 help="多因子选股 + 组合回测")
    p_fp.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_fp.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_fp.add_argument("--weights", default="",
                      help="因子权重，逗号分隔（默认等权）")
    p_fp.add_argument("--weight-mode", choices=["equal", "ic"],
                      default="equal",
                      help="因子加权方式：equal 固定权重 / ic 滚动 IC 自适应")
    p_fp.add_argument("--ic-window", type=int, default=60,
                      help="IC 加权用的滚动窗口，交易日（默认 60）")
    p_fp.add_argument("--ic-period", type=int, default=0,
                      help="估计 IC 用的前向收益期（默认与 --period 相同）")
    p_fp.add_argument("--top", type=int, default=3,
                      help="每期持有几只（默认 3）")
    p_fp.add_argument("--rebalance", type=int, default=10,
                      help="调仓周期，交易日（默认 10）")
    p_fp.add_argument("--period", type=int, default=5,
                      help="IC 诊断用的前向收益期（默认 5 日）")
    p_fp.add_argument("--min-score", type=float, default=None,
                      help="合成分数下限（默认不设）")
    p_fp.add_argument("--winsorize", action="store_true",
                      help="每日分位缩尾（1%%/99%%）")
    p_fp.add_argument("--neutralize", default="",
                      help="中性化项，逗号分隔：industry,size")
    p_fp.add_argument("--industry-file",
                      help="行业分类 CSV（默认 data/meta/industry.csv）")
    p_fp.add_argument("--orthogonalize", action="store_true",
                      help="按 --factors 顺序逐日正交化后再合成")
    p_fp.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_fp.add_argument("--no-limit", action="store_true",
                      help="关闭涨跌停拦截")
    p_fp.add_argument("--max-participation", type=float, default=0.10,
                      help="单日成交额占比上限（默认 0.10）")
    p_fp.add_argument("--slip-model", choices=["fixed", "sqrt"],
                      default="fixed", help="滑点模型")
    p_fp.add_argument("--impact-coeff", type=float, default=0.01,
                      help="平方根冲击系数")
    p_fp.add_argument("--max-impact", type=float, default=0.05,
                      help="冲击率上限")
    p_fp.add_argument("--exec", dest="exec_mode",
                      choices=["close", "next_open"], default="next_open",
                      help="成交价（默认次日开盘）")
    p_fp.add_argument("--st-file", help="ST 股票代码文件")
    p_fp.add_argument("--align", choices=["union", "intersection"],
                      default="union", help="多标的数据对齐方式")
    p_fp.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fp.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")
    p_fp.add_argument("--costs", action="store_true",
                      help="打印交易成本拆分")

    # assumptions 命令 (Phase 29): 同一个策略逐层加执行假设
    p_as = subparsers.add_parser(
        "assumptions", help="回测假设阶梯（逐层加成本/滑点/T+1/成交约束）")
    p_as.add_argument("--symbols",
                      help="股票代码列表，逗号分隔")
    p_as.add_argument("--universe",
                      help="股票池 CSV（含 symbol 列），与 --symbols 二选一")
    p_as.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_as.add_argument("--top", type=int, default=10,
                      help="每期持有几只（默认 10）")
    p_as.add_argument("--rebalance", type=int, default=10,
                      help="调仓周期，交易日（默认 10）")
    p_as.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_as.add_argument("--start", default="20190101",
                      help="起始日期 YYYYMMDD")
    p_as.add_argument("--end", default="20241231",
                      help="结束日期 YYYYMMDD")
    p_as.add_argument("--output",
                      help="明细 CSV 路径（默认 data/reports/assumptions_*.csv）")
    p_as.add_argument("--chart",
                      help="净值曲线 PNG 路径（给了才画）")

    # factor-timing 命令 (Phase 28): 用滚动 IC 决定每期是否持仓
    p_fm = subparsers.add_parser("factor-timing",
                                 help="因子择时：滚动 IC 决定持仓/空仓")
    p_fm.add_argument("--symbols",
                      help="股票代码列表，逗号分隔（与 --universe 二选一）")
    p_fm.add_argument("--universe",
                      help="股票池 CSV（含 symbol 列），与 --symbols 二选一")
    p_fm.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_fm.add_argument("--method", choices=list(TIMING_METHODS),
                      default="sign",
                      help="择时方法（默认 sign: IC 均值 > 阈值）")
    p_fm.add_argument("--fast", type=int, default=20,
                      help="短期 IC 窗口（默认 20）")
    p_fm.add_argument("--slow", type=int, default=60,
                      help="trend 方法的长期窗口（默认 60）")
    p_fm.add_argument("--threshold", type=float, default=0.0,
                      help="择时分数阈值（默认 0）")
    p_fm.add_argument("--horizon", type=int, default=0,
                      help="IC 前向收益期（默认与 --rebalance 相同）")
    p_fm.add_argument("--top", type=int, default=3,
                      help="每期持有几只（默认 3）")
    p_fm.add_argument("--rebalance", type=int, default=5,
                      help="调仓周期，交易日（默认 5）")
    p_fm.add_argument("--min-score", type=float, default=None,
                      help="合成分数下限（默认不设）")
    p_fm.add_argument("--winsorize", action="store_true",
                      help="每日分位缩尾（1%%/99%%）")
    p_fm.add_argument("--orthogonalize", action="store_true",
                      help="按 --factors 顺序逐日正交化后再合成")
    p_fm.add_argument("--compare", action="store_true",
                      help="同时跑 sign/icir/trend/raw 四种方法对照")
    p_fm.add_argument("--exposure", choices=list(TIMING_EXPOSURES),
                      default="binary",
                      help="敞口模式（默认 binary: 满仓/空仓；"
                           "linear/tanh/rank 为连续敞口）")
    p_fm.add_argument("--exposure-window", type=int, default=60,
                      help="标准化/分位的滚动窗口（默认 60）")
    p_fm.add_argument("--exposure-scale", type=float, default=None,
                      help="固定标准化尺度（默认用分数自身的滚动标准差）")
    p_fm.add_argument("--exposure-compare", action="store_true",
                      help="在同一方法下对比 binary/linear/tanh/rank，"
                           "每种连续模式附均值匹配对照")
    p_fm.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_fm.add_argument("--no-limit", action="store_true",
                      help="关闭涨跌停拦截")
    p_fm.add_argument("--max-participation", type=float, default=0.10,
                      help="单日成交额占比上限（默认 0.10）")
    p_fm.add_argument("--slip-model", choices=["fixed", "sqrt"],
                      default="fixed", help="滑点模型")
    p_fm.add_argument("--impact-coeff", type=float, default=0.01,
                      help="平方根冲击系数")
    p_fm.add_argument("--max-impact", type=float, default=0.05,
                      help="冲击率上限")
    p_fm.add_argument("--exec", dest="exec_mode",
                      choices=["close", "next_open"], default="next_open",
                      help="成交价（默认次日开盘）")
    p_fm.add_argument("--align", choices=["union", "intersection"],
                      default="union", help="多标的数据对齐方式")
    p_fm.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fm.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # equity-timing 命令 (Phase 32): 用策略自身净值做择时
    p_et = subparsers.add_parser(
        "equity-timing",
        help="净值择时：均线 / 波动率目标 / 回撤控制",
    )
    p_et.add_argument("--symbols",
                      help="股票代码列表，逗号分隔（与 --universe 二选一）")
    p_et.add_argument("--universe",
                      help="股票池 CSV（含 symbol 列），与 --symbols 二选一")
    p_et.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_et.add_argument("--top", type=int, default=3,
                      help="每期持有几只（默认 3）")
    p_et.add_argument("--rebalance", type=int, default=5,
                      help="调仓周期，交易日（默认 5）")
    p_et.add_argument("--min-score", type=float, default=None,
                      help="合成分数下限（默认不设）")
    p_et.add_argument("--winsorize", action="store_true",
                      help="每日分位缩尾（1%%/99%%）")
    p_et.add_argument("--orthogonalize", action="store_true",
                      help="按 --factors 顺序逐日正交化后再合成")
    p_et.add_argument("--ma-window", type=int, default=20,
                      help="净值均线窗口（默认 20）")
    p_et.add_argument("--vol-window", type=int, default=20,
                      help="已实现波动窗口（默认 20）")
    p_et.add_argument("--target-vol", type=float, default=0.15,
                      help="波动率目标，年化（默认 0.15）")
    p_et.add_argument("--dd-threshold", type=float, default=0.10,
                      help="回撤减仓阈值（默认 0.10）")
    p_et.add_argument("--dd-cut", type=float, default=0.5,
                      help="回撤期敞口（默认 0.5 = 减半）")
    p_et.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_et.add_argument("--no-limit", action="store_true",
                      help="关闭涨跌停拦截")
    p_et.add_argument("--max-participation", type=float, default=0.10,
                      help="单日成交额占比上限（默认 0.10）")
    p_et.add_argument("--slip-model", choices=["fixed", "sqrt"],
                      default="fixed", help="滑点模型")
    p_et.add_argument("--impact-coeff", type=float, default=0.01,
                      help="平方根冲击系数")
    p_et.add_argument("--max-impact", type=float, default=0.05,
                      help="冲击率上限")
    p_et.add_argument("--exec", dest="exec_mode",
                      choices=["close", "next_open"], default="next_open",
                      help="成交价（默认次日开盘）")
    p_et.add_argument("--align", choices=["union", "intersection"],
                      default="union", help="多标的数据对齐方式")
    p_et.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_et.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-tune 命令 (v0.20): IC 窗口 walk-forward 调参
    p_ft = subparsers.add_parser("factor-tune",
                                 help="IC 窗口的 walk-forward 样本外调参")
    p_ft.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_ft.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_ft.add_argument("--grid-periods", default="5,10,20,40",
                      help="待搜索的 ic_period 列表（默认 5,10,20,40）")
    p_ft.add_argument("--grid-windows", default="20,40,60,120",
                      help="待搜索的 ic_window 列表（默认 20,40,60,120）")
    p_ft.add_argument("--folds", type=int, default=3,
                      help="测试段个数（默认 3）")
    p_ft.add_argument("--initial-train", type=float, default=0.5,
                      help="第一个训练段占比（默认 0.5）")
    p_ft.add_argument("--mode", choices=["expanding", "rolling"],
                      default="expanding", help="训练窗口方式")
    p_ft.add_argument("--criterion", choices=["ic", "icir", "t"],
                      default="ic", help="训练段挑参数的标准（默认 IC）")
    p_ft.add_argument("--period", type=int, default=5,
                      help="评估 IC 用的前向收益期（默认 5 日）")
    p_ft.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_ft.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-sensitivity 命令 (v0.21): IC 期限敏感性
    p_fs = subparsers.add_parser(
        "factor-sensitivity",
        help="IC 期限敏感性：信号期限 × 评估期限 + Newey-West t",
    )
    p_fs.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_fs.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_fs.add_argument("--horizons", default="1,3,5,10,20",
                      help="评估期限（未来 N 日收益），默认 1,3,5,10,20")
    p_fs.add_argument("--lookbacks", default="5,10,20,40,60",
                      help="信号期限（因子回看 N 日），默认 5,10,20,40,60")
    p_fs.add_argument("--kind", choices=["momentum", "reversal"],
                      default="momentum", help="矩阵用动量还是反转方向")
    p_fs.add_argument("--segments", type=int, default=4,
                      help="分段稳定性切几段（默认 4）")
    p_fs.add_argument("--stability-horizon", type=int, default=5,
                      help="稳定性检查用的评估期限（默认 5 日）")
    p_fs.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fs.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-inference 命令 (v0.22): Newey-West vs block bootstrap
    p_fi = subparsers.add_parser(
        "factor-inference",
        help="IC 显著性：Newey-West t 与 block bootstrap 对照",
    )
    p_fi.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_fi.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_fi.add_argument("--horizons", default="1,3,5,10,20",
                      help="评估期限（未来 N 日收益），默认 1,3,5,10,20")
    p_fi.add_argument("--n-boot", type=int, default=2000,
                      help="bootstrap 重采样次数（默认 2000）")
    p_fi.add_argument("--block-size", type=int, default=0,
                      help="块长；0 表示按 --block-method 选")
    p_fi.add_argument("--block-method",
                      choices=["horizon", "pw-sb", "pw-cb"],
                      default="horizon",
                      help="块长来源：horizon=评估期限, "
                           "pw-sb/pw-cb=Politis-White 自适应")
    p_fi.add_argument("--method", choices=["circular", "stationary"],
                      default="circular", help="块 bootstrap 方式")
    p_fi.add_argument("--seed", type=int, default=0, help="随机种子")
    p_fi.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fi.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-blocklength 命令 (v0.23): Politis-White 自动块长
    p_bl = subparsers.add_parser(
        "factor-blocklength",
        help="Politis-White 自动块长：IC 序列自相关有多长",
    )
    p_bl.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_bl.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_bl.add_argument("--horizons", default="1,5,20",
                      help="评估期限（默认 1,5,20）")
    p_bl.add_argument("--curve", action="store_true",
                      help="打印块长-SE 曲线（第一个因子/期限）")
    p_bl.add_argument("--simulate", action="store_true",
                      help="跑 AR(1) 覆盖率模拟，检验块长是否选对")
    p_bl.add_argument("--rho", type=float, default=0.5,
                      help="模拟用的 AR(1) 系数（默认 0.5）")
    p_bl.add_argument("--sim-n", type=int, default=800,
                      help="模拟序列长度（默认 800）")
    p_bl.add_argument("--sim-reps", type=int, default=120,
                      help="模拟重复次数（默认 120）")
    p_bl.add_argument("--n-boot", type=int, default=1000,
                      help="重采样次数（默认 1000）")
    p_bl.add_argument("--seed", type=int, default=0, help="随机种子")
    p_bl.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_bl.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-decay 命令 (v0.25): 因子衰减 + 换手率 + 净收益
    p_fd = subparsers.add_parser(
        "factor-decay",
        help="因子衰减与持有期：IC 衰减 / 换手率 / 扣成本后的净收益",
    )
    p_fd.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_fd.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_fd.add_argument("--horizons", default="1,2,3,5,10,20",
                      help="持有期序列（默认 1,2,3,5,10,20）")
    p_fd.add_argument("--top-frac", type=float, default=0.2,
                      help="多空组合取最高/最低的比例（默认 0.2）")
    p_fd.add_argument("--cost-bps", type=float, default=15.0,
                      help="单边交易成本 bps（默认 15）")
    p_fd.add_argument("--quantiles", type=int, default=5,
                      help="分层数量（默认 5）")
    p_fd.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fd.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-band 命令 (v0.26): 调仓缓冲带
    p_fb = subparsers.add_parser(
        "factor-band",
        help="调仓缓冲带：少换一点，换手/成本/净收益怎么变",
    )
    p_fb.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_fb.add_argument("--factors", default="",
                      help="因子，逗号分隔（默认动量+反转+低波）")
    p_fb.add_argument("--holding", type=int, default=5,
                      help="持有期/调仓间隔，交易日（默认 5）")
    p_fb.add_argument("--top-frac", type=float, default=0.2,
                      help="多空组合取最高/最低的比例（默认 0.2）")
    p_fb.add_argument("--bands", default="1.0,1.2,1.5,2.0",
                      help="缓冲带倍数，逗号分隔（默认 1.0,1.2,1.5,2.0）")
    p_fb.add_argument("--cost-bps", type=float, default=15.0,
                      help="单边交易成本 bps（默认 15）")
    p_fb.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fb.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")

    # factor-optimize 命令 (Phase 27): 协方差收缩 + 组合权重优化
    p_fo = subparsers.add_parser(
        "factor-optimize",
        help="组合权重优化：等权/逆波动/最小方差/风险平价/最大分散化",
    )
    p_fo.add_argument("--symbols", required=True,
                      help="股票代码列表，逗号分隔")
    p_fo.add_argument("--method", choices=list(METHODS), default="minvar",
                      help="权重方法（默认 minvar）")
    p_fo.add_argument("--compare", action="store_true",
                      help="把五种方法都跑一遍并列表对比")
    p_fo.add_argument("--lookback", type=int, default=60,
                      help="估计协方差用的交易日数（默认 60）")
    p_fo.add_argument("--rebalance", type=int, default=5,
                      help="调仓周期，交易日（默认 5）")
    p_fo.add_argument("--max-weight", type=float, default=0.2,
                      help="单票权重上限（默认 0.2）")
    p_fo.add_argument("--turnover-penalty", type=float, default=0.0,
                      help="向上一期权重收缩的比例 [0,1)，默认 0")
    p_fo.add_argument("--cov-method", choices=["sample", "shrink"],
                      default="shrink", help="协方差估计（默认 shrink）")
    p_fo.add_argument("--top-weights", type=int, default=5,
                      help="期末打印前几只权重（默认 5）")
    p_fo.add_argument("--capital", type=float, default=100000,
                      help="初始资金（默认 100000）")
    p_fo.add_argument("--no-limit", action="store_true",
                      help="关闭涨跌停拦截")
    p_fo.add_argument("--max-participation", type=float, default=0.10,
                      help="单日成交额占比上限（默认 0.10）")
    p_fo.add_argument("--slip-model", choices=["fixed", "sqrt"],
                      default="fixed", help="滑点模型")
    p_fo.add_argument("--impact-coeff", type=float, default=0.01,
                      help="平方根冲击系数")
    p_fo.add_argument("--max-impact", type=float, default=0.05,
                      help="冲击率上限")
    p_fo.add_argument("--exec", dest="exec_mode",
                      choices=["close", "next_open"], default="next_open",
                      help="成交价（默认次日开盘）")
    p_fo.add_argument("--st-file", help="ST 股票代码文件")
    p_fo.add_argument("--align", choices=["union", "intersection"],
                      default="union", help="多标的数据对齐方式")
    p_fo.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_fo.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")
    p_fo.add_argument("--costs", action="store_true",
                      help="打印交易成本拆分")

    # universe 命令
    p_univ = subparsers.add_parser("universe", help="选股票池（按流通市值前 N）")
    p_univ.add_argument("--top", type=int, default=50,
                        help="取前多少只（默认 50）")
    p_univ.add_argument("--fetch", action="store_true",
                        help="顺便下载这些股票的历史行情")
    p_univ.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD")
    p_univ.add_argument("--end", default="20241231", help="结束日期 YYYYMMDD")
    p_univ.add_argument("--adjust", default="qfq", choices=["qfq", "hfq", ""])

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "fetch":
        cmd_fetch(args)
    elif args.command == "list":
        cmd_list(args)
    elif args.command == "info":
        cmd_info(args)
    elif args.command == "signal":
        cmd_signal(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    elif args.command == "optimize":
        cmd_optimize(args)
    elif args.command == "compare":
        cmd_compare(args)
    elif args.command == "fetch-all":
        cmd_fetch_all(args)
    elif args.command == "portfolio":
        cmd_portfolio(args)
    elif args.command == "factor":
        cmd_factor(args)
    elif args.command == "factor-tune":
        cmd_factor_tune(args)
    elif args.command == "factor-sensitivity":
        cmd_factor_sensitivity(args)
    elif args.command == "factor-inference":
        cmd_factor_inference(args)
    elif args.command == "factor-blocklength":
        cmd_factor_blocklength(args)
    elif args.command == "factor-decay":
        cmd_factor_decay(args)
    elif args.command == "factor-band":
        cmd_factor_band(args)
    elif args.command == "factor-portfolio":
        cmd_factor_portfolio(args)
    elif args.command == "assumptions":
        cmd_assumptions(args)
    elif args.command == "factor-timing":
        cmd_factor_timing(args)
    elif args.command == "equity-timing":
        cmd_equity_timing(args)
    elif args.command == "factor-optimize":
        cmd_factor_optimize(args)
    elif args.command == "universe":
        cmd_universe(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
