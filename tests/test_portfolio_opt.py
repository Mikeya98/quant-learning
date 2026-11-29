"""
组合权重优化测试 (Phase 27)。

    python tests/test_portfolio_opt.py

覆盖：
    1. 样本协方差 / 对角收缩协方差
    2. 带上限单纯形投影
    3. 等权 / 逆波动率 / 最小方差 / 风险平价 / 最大分散化
    4. 换手惩罚与滚动权重（无未来信息）
    5. 权重统计
    6. MultiAssetBacktester 的 alloc="custom" 接入
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.analysis.portfolio_opt import (
    METHODS,
    blend_with_previous,
    diversification_ratio,
    equal_weights,
    inverse_vol_weights,
    max_diversification_weights,
    min_variance_weights,
    optimize_weights,
    project_capped_simplex,
    risk_contributions,
    risk_parity_weights,
    rolling_optimized_weights,
    sample_covariance,
    shrink_covariance,
    weight_summary,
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


def make_returns(n_days=200, n_stocks=8, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    cols = [f"{600000 + i:06d}" for i in range(n_stocks)]
    return pd.DataFrame(
        rng.normal(0.0003, 0.015, (n_days, n_stocks)),
        index=dates, columns=cols,
    )


def make_cov(n=6, seed=3):
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.02, (n, n))
    cov = A @ A.T + np.eye(n) * 1e-4
    return (cov + cov.T) / 2


def main():
    # ---------- 1. 协方差 ----------
    print("── 协方差估计 ──")
    rets = make_returns(120, 5)
    S = sample_covariance(rets)
    S_np = np.cov(rets.to_numpy(), rowvar=False, bias=True)
    check(np.allclose(S, S_np), "样本协方差与 numpy 一致")
    check(np.allclose(S, S.T), "协方差对称")

    R = shrink_covariance(rets)
    check(np.allclose(np.diag(R), np.diag(S)), "对角收缩保留方差")
    check(np.allclose(R, R.T), "收缩后仍对称")
    off_s = np.sum(np.abs(S - np.diag(np.diag(S))))
    off_r = np.sum(np.abs(R - np.diag(np.diag(R))))
    check(off_r <= off_s + 1e-12, "收缩后非对角元素绝对值不增加")
    check(np.min(np.linalg.eigvalsh(R)) > -1e-12, "收缩协方差半正定")

    # ---------- 2. 投影 ----------
    print("\n── 带上限单纯形投影 ──")
    v = np.array([0.9, 0.5, -0.2, 0.1, 0.4])
    w = project_capped_simplex(v, 0.4)
    check(abs(w.sum() - 1.0) < 1e-12, "投影后权重和为 1")
    check(w.min() >= -1e-15, "投影后无负权重")
    check(w.max() <= 0.4 + 1e-12, "投影后不超过单票上限")
    try:
        project_capped_simplex(v, 0.1)
        check(False, "上限过小时应报错")
    except ValueError:
        check(True, "上限过小时报 ValueError")

    # ---------- 3. 各方法 ----------
    print("\n── 权重方法 ──")
    cov = make_cov()
    n = cov.shape[0]
    check(np.allclose(equal_weights(cov), np.full(n, 1 / n)), "等权")

    iv = inverse_vol_weights(cov)
    vol = np.sqrt(np.diag(cov))
    check(np.allclose(iv, (1 / vol) / (1 / vol).sum()), "逆波动率权重")
    check(abs(iv.sum() - 1) < 1e-12, "逆波动率权重和为 1")
    check(np.argmax(iv) == np.argmin(vol), "波动最低的股票权重最大")

    # 对角协方差下最小方差的闭式解 w ∝ 1/var
    diag_cov = np.diag([0.01, 0.04, 0.09])
    mv = min_variance_weights(diag_cov)
    expected = (1 / np.diag(diag_cov)) / (1 / np.diag(diag_cov)).sum()
    check(np.allclose(mv, expected, atol=1e-8),
          "对角协方差下最小方差 = 逆方差权重")
    check(np.isclose(mv @ diag_cov @ mv, mv @ diag_cov @ expected),
          "最小方差组合的方差等于闭式解")

    mv2 = min_variance_weights(cov, max_weight=0.25)
    check(mv2.min() >= -1e-12 and abs(mv2.sum() - 1) < 1e-10,
          "带约束最小方差：长仓且和为 1")
    check(mv2.max() <= 0.25 + 1e-10, "带约束最小方差：单票不超上限")

    rp = risk_parity_weights(cov)
    rc = risk_contributions(cov, rp)
    check(np.max(np.abs(rc / rc.mean() - 1)) < 1e-6,
          "风险平价：各标的风险贡献相等")

    md = max_diversification_weights(cov)
    check(abs(md.sum() - 1) < 1e-10 and md.min() >= -1e-12,
          "最大分散化：合法权重")
    check(diversification_ratio(cov, md) >=
          diversification_ratio(cov, equal_weights(cov)) - 1e-9,
          "最大分散化的分散化比率不低于等权")

    for m in METHODS:
        wm = optimize_weights(cov, m, max_weight=0.5)
        check(abs(wm.sum() - 1) < 1e-9 and wm.max() <= 0.5 + 1e-9,
              f"optimize_weights({m}) 合法")
    try:
        optimize_weights(cov, "bad")
        check(False, "未知方法应报错")
    except ValueError:
        check(True, "未知方法报 ValueError")

    # ---------- 4. 换手与滚动 ----------
    print("\n── 换手惩罚 / 滚动权重 ──")
    prev = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = np.full(6, 1 / 6)
    check(np.allclose(blend_with_previous(target, prev, 0.0), target),
          "λ=0 完全采用新权重")
    check(np.allclose(blend_with_previous(target, prev, 1.0), prev),
          "λ=1 保持上一期权重")
    mid = blend_with_previous(target, prev, 0.5)
    check(target[0] - 1e-12 < mid[0] < prev[0] + 1e-12,
          "λ=0.5 向上一期收缩")

    rets = make_returns(180, 6, seed=7)
    wt = rolling_optimized_weights(rets, rebalance_days=5, lookback=40,
                                   method="minvar", max_weight=0.4)
    check(isinstance(wt, pd.DataFrame), "滚动权重返回 DataFrame")
    check(list(wt.columns) == list(rets.columns), "列与收益表一致")
    check((wt.index == rets.index).all(), "索引与收益表一致")
    check(wt.iloc[:40].to_numpy().sum() == 0.0, "lookback 之前空仓")
    rows = wt[wt.sum(axis=1) > 1e-9]
    check(np.allclose(rows.sum(axis=1), 1.0, atol=1e-9),
          "调仓后每行权重和为 1")
    check(rows.to_numpy().max() <= 0.4 + 1e-9, "滚动权重遵守单票上限")

    # 无未来信息：改掉后半段收益，前面的权重不能变
    rets2 = rets.copy()
    rets2.iloc[100:] = rets2.iloc[100:] * -3.0
    wt2 = rolling_optimized_weights(rets2, rebalance_days=5, lookback=40,
                                    method="minvar", max_weight=0.4)
    check(np.allclose(wt.iloc[:100].to_numpy(), wt2.iloc[:100].to_numpy()),
          "未来收益不影响过去的权重")

    # 等权目标的换手应当是 0（建仓那一步不算调仓）
    wt_eq = rolling_optimized_weights(rets, rebalance_days=5, lookback=40,
                                      method="equal", max_weight=0.4)
    check(weight_summary(wt_eq)["avg_turnover"] < 1e-9,
          "等权目标权重换手为 0")

    # 换手惩罚：平均换手下降
    wt_hi = rolling_optimized_weights(rets, rebalance_days=5, lookback=40,
                                      method="minvar", max_weight=0.4,
                                      turnover_penalty=0.7)
    s_lo = weight_summary(wt)["avg_turnover"]
    s_hi = weight_summary(wt_hi)["avg_turnover"]
    check(s_hi < s_lo, f"换手惩罚降低平均换手 ({s_hi:.3f} < {s_lo:.3f})")

    # ---------- 5. 统计 ----------
    print("\n── 权重统计 ──")
    stats = weight_summary(wt)
    check(1.0 <= stats["effective_n"] <= 6.0 + 1e-9,
          "有效持仓数在 [1, N] 内")
    check(0.0 < stats["max_weight"] <= 0.4 + 1e-9, "统计里的最大权重合法")
    empty = weight_summary(pd.DataFrame(0.0, index=rets.index,
                                        columns=rets.columns))
    check(empty["avg_names"] == 0.0 and empty["effective_n"] == 0.0,
          "全 0 权重统计不报错")

    # ---------- 6. 回测接入 ----------
    print("\n── 回测 alloc=\"custom\" ──")
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2021-01-04", periods=80)
    syms = ["A", "B", "C"]
    px = pd.DataFrame(
        10.0 * (1 + rng.normal(0, 0.01, (80, 3))).cumprod(axis=0),
        index=dates, columns=syms,
    )
    data = {}
    signals = {}
    for s in syms:
        data[s] = pd.DataFrame({
            "date": dates, "open": px[s].values, "high": px[s].values,
            "low": px[s].values, "close": px[s].values,
            "volume": 1e6, "amount": 1e7,
        })
        signals[s] = pd.Series(1, index=dates)

    cw = pd.DataFrame(0.0, index=dates, columns=syms)
    cw.loc[:, "A"] = 1.0
    bt = MultiAssetBacktester(initial_capital=100000, rebalance_days=5)
    res = bt.run(data, signals, alloc="custom", custom_weights=cw,
                 strategy_name="custom-A")
    last = res.weights_df.iloc[-1]
    check(last["A"] > 0.9, "custom 权重把仓位集中到 A")
    check(abs(last["B"]) < 1e-9 and abs(last["C"]) < 1e-9,
          "custom 权重里为 0 的标的不持仓")

    print(f"\n  组合优化测试: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
