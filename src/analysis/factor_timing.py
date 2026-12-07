"""
因子择时 —— 用滚动 IC 决定"这一期要不要持仓"。

前面的因子选股默认每期都满仓：只要合成分数排在前 N，就等权买入。
但因子本身也有失效期 —— 动量在某些年份被反转压着打，低波动在
成长股行情里持续跑输。因子择时想回答的问题是：

    IC 的历史表现，能不能预测下一期因子还灵不灵？

实现分三步：

1. 逐日 IC
   `compute_ic(score, forward_returns)` 给出每个交易日的横截面
   RankIC。注意 t 日的 IC 用的是 t → t+h 的收益，要到 t+h 才
   真正知道；因此生成择时信号时必须 shift(h+1)，否则就是把
   未来才拿到的统计量拿去当天做决策。

2. 择时分数
   - sign:  过去 fast 个 IC 的均值 > threshold
   - icir:  均值 / 标准差 > threshold（稳定性加权）
   - trend: 短期均值 - 长期均值 > threshold（IC 动量）
   - raw:   最近一个已实现的 IC > threshold

3. 敞口
   二值版本（Phase 28）：分数 > 阈值 → 1（持有选股组合），否则 → 0
   （空仓）。敞口乘到选股权重上；0 就是全部落回现金。

   Phase 31 增加连续敞口：分数先按滚动尺度标准化，再映射到 [0, 1]。
   二值择时的毛病是"一刀切"——IC 只是略低于阈值就把仓位清空，
   而大池子复验显示切错的时点往往正好躲开上涨。连续敞口让仓位
   随信号强弱变化，同时保留均值匹配对照（同样平均仓位的恒定敞口），
   用来区分"信息量"和"仓位高低"。

   连续映射（z = (score - threshold) / scale）：
     - linear: 0.5 + 0.5 z，截断到 [0, 1]
     - tanh:   0.5 (1 + tanh(z))，平滑、两端饱和
     - rank:   score 在滚动 window 个历史分数中的分位

这里刻意不做"用全样本 IC 均值定阈值"这类事后调参：阈值默认 0，
所有方法都只使用信号日之前已经实现的 IC。scale 同理，默认用
滚动标准差，只看过去。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

__all__ = [
    "TimingStats",
    "timing_score",
    "timing_signal",
    "selection_weights",
    "apply_timing",
    "matched_constant",
    "timing_stats",
    "format_timing_report",
]

METHODS = ("sign", "icir", "trend", "raw")
EXPOSURE_MODES = ("binary", "linear", "tanh", "rank")


def _validate(method: str, fast: int, slow: int,
              exposure: str = "binary") -> None:
    if method not in METHODS:
        raise ValueError(f"未知择时方法: {method}（可用 {', '.join(METHODS)}）")
    if exposure not in EXPOSURE_MODES:
        raise ValueError(
            f"未知敞口模式: {exposure}（可用 {', '.join(EXPOSURE_MODES)}）")
    if fast <= 0:
        raise ValueError("fast 必须为正")
    if method == "trend" and slow <= fast:
        raise ValueError("trend 方法要求 slow > fast")


def timing_score(
    ic: pd.Series,
    *,
    method: str = "sign",
    fast: int = 20,
    slow: int = 60,
    lag: int = 0,
) -> pd.Series:
    """把已实现的 IC 序列变成择时分数（越大越看多）。

    Parameters
    ----------
    ic   : 逐日 IC，index=交易日
    lag  : IC 的可得性延迟。t 日算出的 IC 依赖 t→t+h 的收益，
           调用方应传 h+1；函数内部先 shift(lag) 再做滚动。
    """
    _validate(method, fast, slow)

    known = ic.shift(lag)
    min_fast = max(1, fast // 2)
    mean_fast = known.rolling(fast, min_periods=min_fast).mean()

    if method == "sign":
        score = mean_fast
    elif method == "icir":
        std_fast = known.rolling(fast, min_periods=min_fast).std(ddof=1)
        score = mean_fast / std_fast.replace(0.0, np.nan)
    elif method == "trend":
        min_slow = max(fast + 1, slow // 2)
        mean_slow = known.rolling(slow, min_periods=min_slow).mean()
        score = mean_fast - mean_slow
    else:  # raw
        score = known

    return score


def _std_scale(score: pd.Series, window: int) -> pd.Series:
    """滚动标准差，只用当前及过去的值。窗口零方差时视为缺失。"""
    std = score.rolling(window, min_periods=max(2, window // 2)).std(ddof=1)
    return std.replace(0.0, np.nan)


def timing_signal(
    ic: pd.Series,
    *,
    method: str = "sign",
    fast: int = 20,
    slow: int = 60,
    threshold: float = 0.0,
    lag: int = 0,
    exposure: str = "binary",
    scale: Optional[float] = None,
    window: int = 60,
) -> pd.Series:
    """择时敞口。

    exposure="binary"：1 = 持有，0 = 空仓（Phase 28 行为不变）。
    其余模式返回 [0, 1] 的连续敞口；预热期和缺失值一律 0。
    scale 为 None 时用 score 的滚动标准差（window 个已实现分数）。
    """
    _validate(method, fast, slow, exposure)
    score = timing_score(ic, method=method, fast=fast, slow=slow, lag=lag)

    if exposure == "binary":
        out = (score > threshold).astype(float)
        out[score.isna()] = 0.0
        out.name = "exposure"
        return out

    if exposure == "rank":
        out = score.rolling(
            window, min_periods=max(2, window // 2)
        ).rank(pct=True)
    else:
        denom = (_std_scale(score, window) if scale is None
                 else pd.Series(float(scale), index=score.index))
        z = (score - threshold) / denom
        if exposure == "linear":
            out = (0.5 + 0.5 * z).clip(0.0, 1.0)
        else:  # tanh
            out = 0.5 * (1.0 + np.tanh(z))
        # 分数零方差（例如 IC 长期恒定）时无从标准化，退回二值判断
        fallback = (score > threshold).astype(float)
        out = out.where(denom.notna(), fallback)

    out = out.astype(float)
    out[score.isna()] = 0.0
    out = out.fillna(0.0)
    out.name = "exposure"
    return out


def selection_weights(selected: pd.DataFrame) -> pd.DataFrame:
    """把布尔持仓表变成等权权重表；没有持仓的行全 0。"""
    selected = selected.astype(bool)
    count = selected.sum(axis=1)
    weights = selected.div(count.replace(0, np.nan), axis=0)
    return weights.fillna(0.0)


def apply_timing(
    weights: pd.DataFrame,
    exposure: pd.Series,
) -> pd.DataFrame:
    """把 0/1 敞口乘到权重上。

    敞口按日期对齐；权重表里有、敞口表里没有的日期按空仓处理
    （预热期不持仓），不做反向 ffill —— 那等于把未来敞口搬回过去。
    """
    aligned = exposure.reindex(weights.index).fillna(0.0)
    timed = weights.mul(aligned, axis=0)
    return timed.fillna(0.0)


def matched_constant(
    exposure: pd.Series,
    score: pd.Series,
) -> pd.Series:
    """与原敞口平均仓位相同的恒定敞口。

    只取信号有效的日期（score 非缺失）求均值；预热期仍为 0。
    这用来检验连续敞口是否比"同样平均仓位的固定仓位"多赚了钱。
    如果跑不过它, 说明信号只改变了平均仓位, 没有方向信息。
    """
    valid = score.reindex(exposure.index).notna()
    mean = float(exposure[valid].mean()) if valid.any() else 0.0
    const = pd.Series(0.0, index=exposure.index)
    const[valid] = mean
    const.name = "exposure"
    return const


@dataclass
class TimingStats:
    method: str
    fast: int
    slow: int
    threshold: float
    in_market_pct: float        # 有敞口的交易日占比
    switches: int               # 0↔1 切换次数
    n_days: int
    ic_in: float                # 持仓日的平均 IC（评估用，事后统计）
    ic_out: float               # 空仓日的平均 IC
    hit_rate: float             # 看多且 IC>0，或空仓且 IC<=0 的比例
    n_evaluated: int
    avg_exposure: float = float("nan")      # 有效信号期的平均敞口
    exposure_turnover: float = float("nan") # 敞口逐日变化量之和

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "in_market_pct": self.in_market_pct,
            "switches": self.switches,
            "ic_in": self.ic_in,
            "ic_out": self.ic_out,
            "hit_rate": self.hit_rate,
            "avg_exposure": self.avg_exposure,
            "exposure_turnover": self.exposure_turnover,
        }


def timing_stats(
    ic: pd.Series,
    exposure: pd.Series,
    *,
    method: str = "sign",
    fast: int = 20,
    slow: int = 60,
    threshold: float = 0.0,
) -> TimingStats:
    """评估择时信号：持仓期/空仓期的 IC 差异和方向命中率。

    这里用同一期的 IC 做评估 —— IC_t 本身是"事后"的，但评估本来
    就是看"信号日做的决定，那一天因子灵不灵"，所以不构成前视。
    """
    aligned = pd.concat([ic.rename("ic"), exposure.rename("exp")],
                        axis=1, join="inner")
    # 预热期敞口恒为 0，不能算进"空仓正确"里；只评估已经发出过
    # 信号的日期：出现过 1 之后，或者 IC 本身有值（滚动窗口够了）。
    evaluated = aligned.dropna(subset=["ic"])
    if evaluated.empty:
        return TimingStats(method, fast, slow, threshold,
                           0.0, 0, 0, 0.0, 0.0, 0.0, 0)

    exp = evaluated["exp"].astype(bool)
    ic_v = evaluated["ic"]

    in_market = float(exp.mean())
    switches = int((evaluated["exp"].diff().abs() > 0).sum())

    ic_in = float(ic_v[exp].mean()) if exp.any() else 0.0
    ic_out = float(ic_v[~exp].mean()) if (~exp).any() else 0.0

    correct = ((exp & (ic_v > 0)) | (~exp & (ic_v <= 0)))
    hit_rate = float(correct.mean())

    exp_value = evaluated["exp"].astype(float)
    avg_exposure = float(exp_value.mean())
    exposure_turnover = float(exp_value.diff().abs().sum())

    return TimingStats(
        method=method, fast=fast, slow=slow, threshold=threshold,
        in_market_pct=in_market, switches=switches,
        n_days=int(len(evaluated)),
        ic_in=ic_in, ic_out=ic_out, hit_rate=hit_rate,
        n_evaluated=int(len(evaluated)),
        avg_exposure=avg_exposure,
        exposure_turnover=exposure_turnover,
    )


def format_timing_report(stats: TimingStats) -> str:
    lines = [
        f"择时方法: {stats.method} (fast={stats.fast}"
        + (f", slow={stats.slow}" if stats.method == "trend" else "")
        + f", threshold={stats.threshold:+.4f})",
        f"  持仓占比: {stats.in_market_pct:.1%}  切换: {stats.switches} 次"
        f"  评估天数: {stats.n_days}",
        f"  持仓日平均 IC: {stats.ic_in:+.4f}  "
        f"空仓日平均 IC: {stats.ic_out:+.4f}  "
        f"方向命中率: {stats.hit_rate:.1%}",
    ]
    if not (np.isnan(stats.avg_exposure) or
            np.isnan(stats.exposure_turnover)):
        lines.insert(
            2,
            f"  平均敞口: {stats.avg_exposure:.1%}  "
            f"敞口变化: {stats.exposure_turnover:.2f}",
        )
    return "\n".join(lines)
