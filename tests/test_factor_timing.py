"""
因子择时测试 (Phase 28)。

    python tests/test_factor_timing.py

覆盖：
    1. 择时分数：sign / icir / trend / raw 的基本行为
    2. 前视检查：未来 IC 不影响过去的敞口
    3. 预热期与缺失值
    4. 选股权重 / 敞口缩放
    5. 评估统计（持仓占比、切换、IC 分组、命中率）
    6. 回测接入：空仓期确实不持仓
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.analysis.factor_timing import (
    EXPOSURE_MODES,
    METHODS,
    apply_timing,
    format_timing_report,
    matched_constant,
    selection_weights,
    timing_score,
    timing_signal,
    timing_stats,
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


def main():
    print("\n=== 因子择时测试 ===")
    dates = pd.bdate_range("2020-01-01", periods=120)
    rng = np.random.default_rng(7)

    # ---------- 1. sign: 正 IC 均值 → 持仓 ----------
    print("\n── 择时分数 ──")
    ic = pd.Series(0.05, index=dates)
    exp = timing_signal(ic, method="sign", fast=10, lag=0)
    check(exp.iloc[:4].sum() == 0, "预热期不持仓")
    check(exp.iloc[10:].eq(1).all(), "持续正 IC → 一直持仓")

    ic_neg = pd.Series(-0.05, index=dates)
    exp_neg = timing_signal(ic_neg, method="sign", fast=10)
    check(exp_neg.eq(0).all(), "持续负 IC → 一直空仓")

    # ---------- 2. 阈值 ----------
    ic_mid = pd.Series(0.02, index=dates)
    check(timing_signal(ic_mid, method="sign", fast=10,
                        threshold=0.03).eq(0).all(),
          "均值低于阈值 → 空仓")
    check(timing_signal(ic_mid, method="sign", fast=10,
                        threshold=0.01).iloc[10:].eq(1).all(),
          "均值高于阈值 → 持仓")

    # ---------- 3. icir / trend / raw ----------
    # 均值相同、方差不同：icir 偏爱稳定的那一段
    unstable = pd.Series(0.0, index=dates)
    unstable.iloc[:60] = np.linspace(-0.1, 0.1, 60)
    unstable.iloc[60:] = 0.02 + rng.normal(0, 0.001, len(dates) - 60)
    s_icir = timing_score(unstable, method="icir", fast=10)
    check(s_icir.iloc[70:].mean() > 0, "icir: 稳定正 IC 段分数为正")

    # trend: 由负转正的台阶，短期均值最终会超过长期均值
    step = pd.Series(0.0, index=dates)
    step.iloc[:60] = -0.05
    step.iloc[60:] = 0.05
    s_trend = timing_score(step, method="trend", fast=5, slow=60)
    check(s_trend.iloc[100:].mean() > 0, "trend: 拐点之后分数转正")
    check(s_trend.iloc[40:55].abs().max() < 1e-12,
          "trend: 拐点之前是平的，分数为 0")

    # raw: 直接用最后一个已实现 IC
    s_raw = timing_score(pd.Series([0.01, -0.01] * 60, index=dates), method="raw")
    check(s_raw.iloc[2] == 0.01, "raw: 分数等于已实现 IC")

    # ---------- 4. 前视检查 ----------
    print("\n── 前视检查 ──")
    rnd_ic = pd.Series(rng.normal(0.0, 0.05, len(dates)), index=dates)
    exp0 = timing_signal(rnd_ic, method="sign", fast=20, lag=6)

    changed = rnd_ic.copy()
    changed.iloc[60:] = 999.0          # 篡改第 60 天以后的 IC
    exp1 = timing_signal(changed, method="sign", fast=20, lag=6)

    check(exp0.iloc[:60].equals(exp1.iloc[:60]),
          "改动未来 IC，60 天前的敞口不变")

    changed2 = rnd_ic.copy()
    changed2.iloc[50] = 999.0
    exp2 = timing_signal(changed2, method="sign", fast=20, lag=6)
    check(exp0.iloc[:50].equals(exp2.iloc[:50]),
          "IC 在 t 日才可得，t 之前的敞口不受影响")
    score0 = timing_score(rnd_ic, method="sign", fast=20, lag=6)
    score2 = timing_score(changed2, method="sign", fast=20, lag=6)
    check(score0.iloc[:56].equals(score2.iloc[:56]) and
          not score0.iloc[56:70].equals(score2.iloc[56:70]),
          "lag 之后滚动窗口才会吃到被改的值")

    # raw 方法 + lag: 第 t 天只能用 t-lag 的 IC
    exp_raw = timing_signal(rnd_ic, method="raw", fast=1, lag=5)
    check(exp_raw.iloc[10] == (1.0 if rnd_ic.iloc[5] > 0 else 0.0),
          "raw + lag 使用 t-lag 的 IC")

    # ---------- 5. 权重与敞口 ----------
    print("\n── 选股权重与敞口 ──")
    selected = pd.DataFrame(False, index=dates, columns=["A", "B", "C"])
    selected.iloc[:40, 0] = True
    selected.iloc[40:, 1] = True
    selected.iloc[40:, 2] = True

    w = selection_weights(selected)
    check(abs(w.iloc[10].sum() - 1.0) < 1e-12, "单只持仓权重为 1")
    check(abs(w.iloc[50]["B"] - 0.5) < 1e-12, "两只持仓各 0.5")
    check(w.iloc[50]["A"] == 0.0, "换仓后旧标的不再持有")

    exposure = pd.Series(1.0, index=dates)
    exposure.iloc[30:60] = 0.0
    timed = apply_timing(w, exposure)
    check(timed.iloc[10].sum() == 1.0, "敞口=1 时保持原权重")
    check(timed.iloc[45].sum() == 0.0, "敞口=0 时全部空仓")
    check(abs(timed.iloc[70].sum() - 1.0) < 1e-12, "恢复敞口后重新满仓")

    partial = apply_timing(w, pd.Series(0.5, index=dates))
    check(abs(partial.iloc[10].sum() - 0.5) < 1e-12, "连续敞口按比例缩放")

    missing = apply_timing(w, pd.Series(dtype=float))
    check(missing.to_numpy().sum() == 0.0, "没有敞口信息 → 视为空仓")

    # ---------- 6. 评估统计 ----------
    print("\n── 评估统计 ──")
    ic_eval = pd.Series(0.03, index=dates)
    ic_eval.iloc[30:60] = -0.03
    exp_eval = pd.Series(1.0, index=dates)
    exp_eval.iloc[30:60] = 0.0
    st = timing_stats(ic_eval, exp_eval, method="sign", fast=20)
    check(abs(st.in_market_pct - 0.75) < 1e-12, "持仓占比 75%")
    check(st.switches == 2, "两次切换")
    check(st.ic_in > 0 and st.ic_out < 0, "持仓日 IC 为正、空仓日 IC 为负")
    check(abs(st.hit_rate - 1.0) < 1e-12, "方向全部命中")
    check("择时方法" in format_timing_report(st), "报告包含方法名")

    # ---------- 7. 接入组合回测 ----------
    print("\n── 回测接入 ──")
    syms = ["A", "B", "C"]
    px = pd.DataFrame(
        10.0 * (1 + rng.normal(0, 0.01, (80, 3))).cumprod(axis=0),
        index=dates[:80], columns=syms,
    )
    data = {}
    signals = {}
    for s in syms:
        data[s] = pd.DataFrame({
            "date": px.index, "open": px[s].values, "high": px[s].values,
            "low": px[s].values, "close": px[s].values,
            "volume": 1e6, "amount": 1e7,
        })
        signals[s] = pd.Series(1, index=px.index)

    sel = pd.DataFrame(False, index=px.index, columns=syms)
    sel.loc[:, "A"] = True
    wsel = selection_weights(sel)
    exp_all = pd.Series(1.0, index=px.index)
    exp_half = exp_all.copy()
    exp_half.iloc[20:60] = 0.0

    bt = MultiAssetBacktester(initial_capital=100000, rebalance_days=5)
    res_on = bt.run(data, signals, alloc="custom",
                    custom_weights=wsel, strategy_name="timed-on")
    res_off = bt.run(data, signals, alloc="custom",
                     custom_weights=apply_timing(wsel, exp_half),
                     strategy_name="timed-off")

    check(res_on.weights_df.iloc[21]["A"] > 0.9,
          "敞口=1 时持有 A")
    check(abs(res_off.weights_df.iloc[21]["A"]) < 1e-9,
          "敞口=0 时 A 仓位为 0")
    check(res_off.weights_df.iloc[65]["A"] > 0.9,
          "恢复敞口后重新建仓")

    # ---------- 8. 连续敞口 (Phase 31) ----------
    print("\n── 连续敞口 ──")
    check(set(EXPOSURE_MODES) == {"binary", "linear", "tanh", "rank"},
          "四种敞口模式齐全")

    # tanh 关于 0 对称: 正负两段各 20 天, 滚动 10 日均值恰好在
    # 交界处跨过 0; 此时历史方差不为 0 → 敞口应当是 0.5
    cross = pd.Series(np.r_[np.full(20, 0.01), np.full(100, -0.01)],
                      index=dates)
    exp_tanh0 = timing_signal(cross, method="sign", fast=10,
                              exposure="tanh", window=20)
    check(abs(exp_tanh0.iloc[24] - 0.5) < 1e-6,
          "tanh: 分数为 0 时敞口 0.5")

    # 分数长期为正且方差极小时, 标准化退化, 退回二值 → 满仓
    const_pos = pd.Series(0.05, index=dates)
    exp_lin_c = timing_signal(const_pos, method="sign", fast=10,
                              exposure="linear", window=20)
    check(exp_lin_c.iloc[40] == 1.0, "linear: 零方差正 IC 退回满仓")
    exp_tanh_c = timing_signal(const_pos, method="sign", fast=10,
                               exposure="tanh", window=20)
    check(exp_tanh_c.iloc[40] == 1.0, "tanh: 零方差正 IC 退回满仓")

    # 连续敞口必须有界
    for mode in ("linear", "tanh", "rank"):
        e = timing_signal(rnd_ic, method="sign", fast=20,
                          exposure=mode, window=30)
        check(e.between(0.0, 1.0).all(), f"{mode}: 敞口在 [0, 1]")

    # 分数越高敞口越大: 用同一段历史, 把最后一个分数改大/改小
    ramp = pd.Series(np.r_[np.linspace(-0.04, 0.04, 60),
                           np.zeros(60)], index=dates)
    hi_ic = ramp.copy()
    hi_ic.iloc[60:70] = 0.09
    lo_ic = ramp.copy()
    lo_ic.iloc[60:70] = -0.09
    e_hi = timing_signal(hi_ic, method="raw", fast=1, exposure="linear",
                         scale=0.05)
    e_lo = timing_signal(lo_ic, method="raw", fast=1, exposure="linear",
                         scale=0.05)
    check(e_hi.iloc[69] > e_lo.iloc[69],
          "linear: 分数更高 → 敞口更大")

    # rank: 窗口内的历史分位。V 形分数: 前半段一路走低, 后半段走高
    vee = pd.Series(np.r_[np.linspace(0.05, -0.05, 60),
                          np.linspace(-0.05, 0.05, 60)], index=dates)
    exp_rank = timing_signal(vee, method="raw", fast=1,
                             exposure="rank", window=20)
    check(exp_rank.iloc[-1] > 0.9, "rank: 反弹到窗口最高 → 接近 1")
    check(exp_rank.iloc[40] < 0.2, "rank: 下跌段分数在窗口里排得低")

    # 前视检查: 改未来 IC 不影响连续敞口的历史
    e0 = timing_signal(rnd_ic, method="sign", fast=20, lag=6,
                       exposure="tanh", window=30)
    changed = rnd_ic.copy()
    changed.iloc[60:] = 999.0
    e1 = timing_signal(changed, method="sign", fast=20, lag=6,
                       exposure="tanh", window=30)
    check(e0.iloc[:60].equals(e1.iloc[:60]),
          "连续敞口: 改未来 IC, 过去敞口不变")

    # 均值匹配对照
    exp_mix = pd.Series(0.0, index=dates)
    exp_mix.iloc[10:] = np.linspace(0.1, 0.9, len(dates) - 10)
    sc_mix = pd.Series(np.nan, index=dates)
    sc_mix.iloc[10:] = 0.01
    const_mix = matched_constant(exp_mix, sc_mix)
    valid_mean = exp_mix.iloc[10:].mean()
    check(abs(const_mix.iloc[10:] - valid_mean).max() < 1e-12,
          "均值匹配: 有效期敞口等于原敞口均值")
    check(const_mix.iloc[:10].eq(0).all(),
          "均值匹配: 预热期仍为空仓")

    st_cont = timing_stats(ic_eval, exp_mix, method="sign", fast=20)
    check(abs(st_cont.avg_exposure -
              exp_mix[ic_eval.notna()].mean()) < 1e-12,
          "统计: 平均敞口按有效日期计算")
    check(st_cont.exposure_turnover > 0, "统计: 敞口变化量非负")

    print(f"\n  因子择时测试: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
