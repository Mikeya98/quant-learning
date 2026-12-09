"""
净值择时测试 (Phase 32)。

    python tests/test_equity_timing.py

覆盖：
    1. 日收益计算
    2. 均线敞口：满仓/减半、预热期、只看 t-1
    3. 波动率目标：高低波动下的敞口与上下限
    4. 回撤控制：回撤期内减仓、修复后恢复
    5. 敞口统计与均值匹配对照
    6. 与 apply_timing 的接入
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.analysis.equity_timing import (
    daily_returns,
    drawdown_exposure,
    exposure_stats,
    format_exposure_report,
    ma_exposure,
    matched_exposure,
    vol_target_exposure,
)
from src.analysis.factor_timing import apply_timing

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


def main():
    idx = pd.date_range("2020-01-01", periods=120, freq="B")

    print("── daily returns ──")
    eq = pd.Series([100.0, 110.0, 99.0], index=idx[:3])
    r = daily_returns(eq)
    check(abs(r.iloc[1] - 0.10) < 1e-12, "simple return")
    check(abs(r.iloc[2] + 0.10) < 1e-12, "down move is negative")
    check(pd.isna(r.iloc[0]), "first day has no return")

    print("── moving-average exposure ──")
    up = pd.Series(np.linspace(100, 200, 120), index=idx)
    exp = ma_exposure(up, window=20)
    check(exp.iloc[:20].isna().all(), "warmup is NaN")
    check((exp.iloc[21:] == 1.0).all(), "uptrend stays fully invested")
    down = pd.Series(np.linspace(200, 100, 120), index=idx)
    check((ma_exposure(down, window=20).dropna() == 0.0).all(),
          "downtrend stays out")
    half = ma_exposure(down, window=20, below=0.5)
    check((half.dropna() == 0.5).all(), "below=0.5 halves the exposure")

    # 只看 t-1: 改最后一天不影响同一天及以前的敞口
    up2 = up.copy()
    up2.iloc[-1] = 1.0
    a = ma_exposure(up, window=20)
    b = ma_exposure(up2, window=20)
    check(a.iloc[:-1].equals(b.iloc[:-1]), "signal is lagged by one day")

    print("── volatility targeting ──")
    calm = pd.Series(0.001, index=idx)          # 日波动 0 → 噪声, 但常数序列 std=0
    v_calm = vol_target_exposure(calm, window=20, target_vol=0.15)
    check(v_calm.dropna().empty, "zero volatility gives no signal")
    noisy = pd.Series(np.where(np.arange(120) % 2 == 0, 0.02, -0.02), index=idx)
    v_noisy = vol_target_exposure(noisy, window=20, target_vol=0.15)
    check((v_noisy.dropna() <= 1.0).all() and (v_noisy.dropna() >= 0.0).all(),
          "exposure stays in [0, 1]")
    check(v_noisy.dropna().mean() < 0.5, "high volatility cuts exposure")
    low_vol = pd.Series(np.where(np.arange(120) % 2 == 0, 0.0002, -0.0002),
                        index=idx)
    v_low = vol_target_exposure(low_vol, window=20, target_vol=0.15)
    check((v_low.dropna() == 1.0).all(), "low volatility hits the cap at 1")
    capped = vol_target_exposure(noisy, window=20, target_vol=0.15,
                                 max_exposure=0.6)
    check((capped.dropna() <= 0.6).all(), "max_exposure is respected")

    print("── drawdown control ──")
    path = np.concatenate([np.linspace(100, 150, 40),
                           np.linspace(150, 105, 30),   # -30% drawdown
                           np.linspace(105, 160, 50)])
    eq3 = pd.Series(path, index=idx)
    dd = drawdown_exposure(eq3, threshold=0.10, cut=0.25)
    check((dd.iloc[40:70].dropna() == 0.25).sum() >= 15,
          "deep drawdown cuts to 25%")
    check((dd.iloc[105:].dropna() == 1.0).all(), "recovery returns to full")
    check(dd.iloc[:41].isna().iloc[0], "first day has no prior signal")

    print("── stats and matched exposure ──")
    e = pd.Series([np.nan, 1.0, 0.0, 0.5, 0.5, 0.5], index=idx[:6])
    st = exposure_stats(e, "demo")
    check(st.n_valid == 5, "warmup NaN is excluded")
    check(abs(st.avg_exposure - 0.5) < 1e-12, "average exposure")
    check(st.switches == 2, "two switches counted")
    check(abs(st.turnover - 1.5) < 1e-12, "turnover is |diff| sum")
    check(abs(st.in_market_pct - 0.2) < 1e-12, "fully invested ratio")
    const = matched_exposure(e)
    check(const.iloc[0] != const.iloc[0], "warmup stays NaN")
    check(abs(const.iloc[1:].mean() - 0.5) < 1e-12,
          "matched exposure has the same mean")
    check("平均敞口" in format_exposure_report(st), "report formats")

    print("── integration with apply_timing ──")
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]},
                           index=idx[:3])
    ex = pd.Series([np.nan, 1.0, 0.5], index=idx[:3])
    timed = apply_timing(weights, ex)
    check(timed.iloc[0].sum() == 0.0, "warmup is flat (NaN -> 0)")
    check(abs(timed.iloc[1].sum() - 1.0) < 1e-12, "full exposure keeps weights")
    check(abs(timed.iloc[2].sum() - 0.5) < 1e-12, "half exposure halves weights")

    print(f"\n  Equity Timing: {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
