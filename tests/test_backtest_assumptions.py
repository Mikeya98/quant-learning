"""
回测假设阶梯测试 (Phase 29)。

    python tests/test_backtest_assumptions.py

覆盖：
    1. 阶梯的层数、顺序和配置是否逐层累加
    2. 合成数据上跑完整阶梯，成本/滑点确实被扣掉
    3. T+1 在日线调仓框架里的实际效果（预期为 0）
    4. 报告格式和 CLI 参数表

用合成行情，不依赖下载的数据。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.analysis.backtest_assumptions import (
    build_ladder,
    format_ladder_report,
    run_ladder,
)
from src.engine.multi_backtest import MultiAssetBacktester

PASS = 0
FAIL = 0


def check(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK]   {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}")


def make_data(n=220, n_symbols=4, seed=11):
    """几只带噪声的随机游走股票，日期对齐。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    data = {}
    for k in range(n_symbols):
        rets = rng.normal(0.0006, 0.02, n)
        close = 10.0 * np.exp(np.cumsum(rets))
        open_ = close * (1.0 + rng.normal(0, 0.002, n))
        high = np.maximum(open_, close) * 1.005
        low = np.minimum(open_, close) * 0.995
        data[f"00000{k + 1}"] = pd.DataFrame({
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1e6,
            "amount": 1e8,
            "turnover": 0.01,
        })
    return data


def ma_signals(data, fast=5, slow=20):
    """均线交叉信号，保证有反复买卖。"""
    out = {}
    for symbol, df in data.items():
        close = df["close"]
        ma_f = close.rolling(fast).mean()
        ma_s = close.rolling(slow).mean()
        out[symbol] = (ma_f > ma_s).astype(int).fillna(0)
    return out


def main():
    print("\n=== 回测假设阶梯测试 ===")

    # ---------- 1. 配置累加 ----------
    print("\n── 阶梯配置 ──")
    steps = build_ladder(rebalance_days=5, initial_capital=200000)
    check(len(steps) == 6, "六层：理想 + 五次叠加")
    check([s.key for s in steps] == [
        "ideal", "next_open", "fees", "slippage",
        "t_plus_one", "constraints"], "顺序固定")
    check(steps[0].config["commission_rate"] == 0.0, "理想层零佣金")
    check(steps[0].config["exec_mode"] == "close", "理想层当日收盘成交")
    check(steps[1].config["exec_mode"] == "next_open", "第二层切到次日开盘")
    check(steps[2].config["commission_rate"] == 0.00025, "第三层加佣金")
    check(steps[2].config["stamp_duty_rate"] == 0.001, "第三层加印花税")
    check(steps[3].config["slippage"] == 0.001, "第四层加滑点")
    check(steps[2].config["slippage"] == 0.0, "滑点没有提前出现")
    check(steps[4].config["t_plus_one"] is True, "第五层打开 T+1")
    check(steps[5].config["limit_check"] is True, "最后一层打开涨跌停检查")
    check(steps[5].config["max_participation"] == 0.10, "最后一层加流动性上限")
    check(steps[5].config["rebalance_days"] == 5, "调仓周期贯穿各层")

    # ---------- 2. 合成数据跑阶梯 ----------
    print("\n── 合成数据回测 ──")
    data = make_data()
    signals = ma_signals(data)
    ladder = run_ladder(data, signals, rebalance_days=5)
    check(len(ladder.results) == 6, "每层都有结果")
    check(len(ladder.rows) == 6, "表格六行")
    check(ladder.results[0].summary["n_trades"] > 0, "理想层有成交")

    ideal = ladder.rows.iloc[0]
    final = ladder.rows.iloc[-1]
    check(abs(ideal["explicit_fee"]) < 1e-9, "理想层没有显性费用")
    check(abs(ideal["slippage_cost"]) < 1e-9, "理想层没有滑点")
    check(ladder.rows.iloc[2]["explicit_fee"] > 0, "加费用后显性费用 > 0")
    check(ladder.rows.iloc[3]["slippage_cost"] > 0, "加滑点后滑点成本 > 0")
    check(final["annual_return_pct"] <= ideal["annual_return_pct"] + 1e-6,
          "全约束的年化不高于理想回测")

    # ---------- 3. T+1 的实际效果 ----------
    print("\n── T+1 是否起作用 ──")
    # 日线调仓、先卖后买，同一天不会买完再卖，所以这一层理论上没有差异。
    before = ladder.rows.iloc[3]["annual_return_pct"]
    after = ladder.rows.iloc[4]["annual_return_pct"]
    check(abs(after - before) < 1e-6,
          f"T+1 开关不改变年化（{before:.2f}% -> {after:.2f}%）")
    check(ladder.results[4].config["t_plus_one"] is True, "但开关确实传进了引擎")

    # ---------- 4. 报告与 CLI ----------
    print("\n── 报告 ──")
    report = format_ladder_report(ladder)
    check("理想回测" in report and "成交约束" in report, "报告包含各层名称")
    check("T+1" in report, "报告包含 T+1 一行")
    check("等权买入持有基准" in report, "报告带基准")
    check("Δ年化" in report, "报告带逐层变化")

    import main as cli
    parsed = cli.build_parser().parse_args(
        ["assumptions", "--symbols", "000001,000002"])
    check(parsed.command == "assumptions", "CLI 能解析 assumptions 命令")
    check(parsed.top == 10 and parsed.rebalance == 10, "CLI 默认 top10/10日调仓")

    print(f"\n结果: {PASS} 通过, {FAIL} 失败")
    return FAIL


if __name__ == "__main__":
    sys.exit(main())
