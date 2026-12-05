"""回测假设阶梯 —— 把一组执行假设逐层加到同一个策略上。

同一个信号、同一段行情，只改执行假设，看收益怎么一层层掉下来。
阶梯的顺序按"离真实有多远"排：

    理想回测   当日收盘成交，零成本，无 T+1，无涨跌停/停牌/流动性约束
    次日开盘   去掉当日收盘成交的前视
    显性费用   佣金（万 2.5，最低 5 元）+ 印花税（千 1，卖出）+ 过户费
    滑点       固定 0.1%
    T+1        今天买的不能今天卖
    成交约束   涨跌停/停牌不成交，单日最多吃掉成交额的 10%

T+1 这一层在这个框架里通常没有差异：日线调仓、循环里先卖后买，
同一天不会出现"买完再卖"。留着它是为了把这件事显式跑一遍，而不是
只在文档里写一句"我们考虑了 T+1"。

模块本身不下载数据、不算因子，输入是已经对齐好的 data / signals，
这样测试可以直接用合成数据。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from ..engine.multi_backtest import MultiAssetBacktester, PortfolioResult


# 理想假设：所有摩擦全部关掉
IDEAL_CONFIG = {
    "commission_rate": 0.0,
    "min_commission": 0.0,
    "stamp_duty_rate": 0.0,
    "transfer_fee_rate": 0.0,
    "slippage": 0.0,
    "slippage_model": "fixed",
    "impact_coeff": 0.0,
    "max_impact": 0.0,
    "limit_check": False,
    "max_participation": 0.0,
    "exec_mode": "close",
    "t_plus_one": False,
    "align": "union",
}


@dataclass
class AssumptionStep:
    """阶梯里的一层。config 直接喂给 MultiAssetBacktester。"""
    key: str
    label: str
    detail: str
    config: dict
    changed: str = ""          # 相对上一层加了什么，报告里用


@dataclass
class LadderResult:
    steps: List[AssumptionStep]
    results: List[PortfolioResult]
    rows: pd.DataFrame


def build_ladder(
    rebalance_days: int = 5,
    initial_capital: float = 100000.0,
    st_symbols=None,
) -> List[AssumptionStep]:
    """按固定顺序生成六层假设（理想 + 五次叠加）。"""
    base = dict(IDEAL_CONFIG)
    base.update({
        "rebalance_days": rebalance_days,
        "initial_capital": initial_capital,
        "st_symbols": st_symbols,
    })

    steps: List[AssumptionStep] = []

    def add(key, label, detail, changed, **overrides):
        cfg = dict(steps[-1].config if steps else base)
        cfg.update(overrides)
        steps.append(AssumptionStep(key, label, detail, cfg, changed))

    add("ideal", "理想回测",
        "当日收盘成交，零成本、零滑点、无交易约束", "")

    add("next_open", "次日开盘",
        "信号在收盘产生，第二天开盘成交", "去掉当日收盘成交",
        exec_mode="next_open")

    add("fees", "显性费用",
        "佣金万 2.5（最低 5 元）+ 印花税千 1（卖出）+ 过户费",
        "佣金 / 印花税 / 过户费",
        commission_rate=0.00025, min_commission=5.0,
        stamp_duty_rate=0.001, transfer_fee_rate=0.00001)

    add("slippage", "滑点",
        "买卖各让 0.1%", "固定 0.1% 滑点",
        slippage=0.001)

    add("t_plus_one", "T+1",
        "当天买入的仓位当天不能卖", "T+1 限制",
        t_plus_one=True)

    add("constraints", "成交约束",
        "涨跌停不成交，单日最多吃掉成交额的 10%"
        "（停牌日数据里没有行情，本来就不成交）",
        "涨跌停 / 流动性上限",
        limit_check=True, max_participation=0.10)

    return steps


def run_ladder(
    data: Dict[str, pd.DataFrame],
    signals: Dict[str, pd.Series],
    steps: Optional[List[AssumptionStep]] = None,
    rebalance_days: int = 5,
    initial_capital: float = 100000.0,
    st_symbols=None,
    progress=None,
) -> LadderResult:
    """逐层跑回测。每一层都从完整数据重新跑，互不影响。"""
    steps = steps or build_ladder(
        rebalance_days=rebalance_days,
        initial_capital=initial_capital,
        st_symbols=st_symbols,
    )

    results: List[PortfolioResult] = []
    rows = []
    for i, step in enumerate(steps, 1):
        if progress:
            progress(f"[{i}/{len(steps)}] {step.label} ...")
        engine = MultiAssetBacktester(**step.config)
        res = engine.run(data, signals, alloc="equal",
                         strategy_name=step.label)
        results.append(res)
        rows.append(_step_row(step, res))

    table = pd.DataFrame(rows)
    if not table.empty:
        table["delta_annual_pct"] = (
            table["annual_return_pct"].diff().round(2)
        )
        table.loc[table.index[0], "delta_annual_pct"] = 0.0
    return LadderResult(steps=steps, results=results, rows=table)


def _step_row(step: AssumptionStep, res: PortfolioResult) -> dict:
    s = res.summary
    trades = res.trades_df
    n_trades = len(trades)
    if n_trades:
        fee = float(trades["fee"].sum())
        slip = float(trades["slippage"].sum())
    else:
        fee = slip = 0.0

    return {
        "key": step.key,
        "label": step.label,
        "changed": step.changed,
        "total_return_pct": s["total_return_pct"],
        "annual_return_pct": s["annual_return_pct"],
        "max_drawdown_pct": s["max_drawdown_pct"],
        "sharpe_ratio": s["sharpe_ratio"],
        "n_trades": n_trades,
        "turnover_x": s["turnover_x"],
        "explicit_fee": round(fee, 2),
        "slippage_cost": round(slip, 2),
        "blocked_limit": s.get("blocked_limit", 0),
        "blocked_suspension": s.get("blocked_suspension", 0),
        "blocked_liquidity": s.get("blocked_liquidity", 0),
        "benchmark_return_pct": s["benchmark_return_pct"],
    }


def format_ladder_report(ladder: LadderResult, width: int = 96) -> str:
    """终端表格：每层一行，最后一列是相对上一层的年化变化。"""
    rows = ladder.rows
    if rows.empty:
        return "(没有结果)"

    lines = []
    lines.append("=" * width)
    lines.append("  回测假设阶梯 —— 同一个策略，逐层加上执行假设")
    lines.append("=" * width)
    head = (f"  {'场景':<10}{'新增加的假设':<26}"
            f"{'总收益':>10}{'年化':>9}{'最大回撤':>10}"
            f"{'夏普':>7}{'Δ年化':>9}")
    lines.append(head)
    lines.append("  " + "-" * (width - 4))

    for _, r in rows.iterrows():
        label = str(r["label"])
        changed = str(r["changed"]) if r["changed"] else "（基准）"
        lines.append(
            f"  {label:<10}{changed:<26}"
            f"{r['total_return_pct']:>+9.2f}%"
            f"{r['annual_return_pct']:>+8.2f}%"
            f"{r['max_drawdown_pct']:>+9.2f}%"
            f"{r['sharpe_ratio']:>+7.2f}"
            f"{r['delta_annual_pct']:>+8.2f}%"
        )

    lines.append("  " + "-" * (width - 4))
    first = rows.iloc[0]
    last = rows.iloc[-1]
    drop = first["annual_return_pct"] - last["annual_return_pct"]
    lines.append(f"  从理想回测到全约束，年化差 {drop:+.2f} 个百分点；"
                 f"等权买入持有基准 {first['benchmark_return_pct']:+.2f}%")
    lines.append("")
    lines.append("  成交明细：")
    for _, r in rows.iterrows():
        lines.append(
            f"    {str(r['label']):<10} 成交 {int(r['n_trades']):>5} 笔，"
            f"换手 {r['turnover_x']:>7.2f}x，"
            f"显性费用 {r['explicit_fee']:>12,.0f}，"
            f"滑点 {r['slippage_cost']:>12,.0f}，"
            f"拦截 涨跌停 {int(r['blocked_limit'])} / "
            f"停牌 {int(r['blocked_suspension'])} / "
            f"流动性 {int(r['blocked_liquidity'])}"
        )

    return "\n".join(lines)


def save_ladder_csv(ladder: LadderResult, path: str) -> str:
    ladder.rows.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def plot_ladder(ladder: LadderResult, path: str) -> str:
    """六条净值曲线画在一张图上。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=130)
    colors = ["#2b6cb0", "#38a169", "#d69e2e",
              "#dd6b20", "#c53030", "#6b46c1"]

    for step, res, color in zip(ladder.steps, ladder.results, colors):
        eq = res.equity_df.set_index("date")["equity"]
        ax.plot(eq.index, eq / eq.iloc[0], label=step.label,
                color=color, linewidth=1.4)

    first = ladder.results[0].equity_df.set_index("date")
    if "benchmark" in first.columns:
        bench = first["benchmark"]
        ax.plot(bench.index, bench / bench.iloc[0], label="等权买入持有",
                color="#718096", linewidth=1.2, linestyle="--")

    ax.set_title("同一个策略，逐层加上执行假设")
    ax.set_ylabel("净值（起点 = 1）")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
