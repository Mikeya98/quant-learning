"""
净值择时 —— 用策略自己的净值曲线决定仓位。

前面的因子择时（Phase 28-31）用因子 IC 做信号，这一版换成散户和
卖方研报里更常见的做法：拿策略自身的净值/收益做择时。

三种流行说法：

1. 趋势（净值均线）
   净值在 N 日均线上方就满仓，跌破就空仓或减半。
   等价于"策略自己走坏了就先躲开"。

2. 波动率目标（vol targeting）
   敞口 = 目标波动 / 最近已实现波动，截断到 [0, 1]。
   波动大时自动减仓，波动小时加回来。桥水、AQR 常提这个。

3. 回撤控制
   从最高点回撤超过阈值就减仓，等净值修复再满仓。

共同点：信号只使用 t-1 及以前的净值。实现上每个敞口序列统一
shift(1)，预热期留 NaN，`apply_timing` 把 NaN 当空仓处理。

为什么要做这件事：策略自己的净值是"最便宜"的信号 —— 不需要
额外的因子数据，实盘里随时能看到。如果连它都没有方向信息，
说明这些择时说法只是在改变平均仓位，而不是在挑时点。

Phase 32 用 245 只股票、2019-2024 的因子选股组合验证这三种说法，
每种都附一行"同样平均仓位的恒定敞口"作为公平对照。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "daily_returns",
    "ma_exposure",
    "vol_target_exposure",
    "drawdown_exposure",
    "exposure_stats",
    "matched_exposure",
    "format_exposure_report",
]

TRADING_DAYS = 252


def daily_returns(equity: pd.Series) -> pd.Series:
    """净值序列 → 日收益率（第一日为 NaN）。"""
    s = pd.Series(equity, dtype=float).sort_index()
    return s.pct_change(fill_method=None)


def _lag(exposure: pd.Series) -> pd.Series:
    """统一延后一天：t 日调仓只能用 t-1 收盘后知道的信号。"""
    return exposure.astype(float).shift(1)


def ma_exposure(
    equity: pd.Series,
    window: int = 20,
    below: float = 0.0,
) -> pd.Series:
    """净值在均线上方 → 1，下方 → below。

    below=0.0 是满仓/空仓；below=0.5 是"跌破均线减半"。
    预热期（均线还算不出来）返回 NaN。
    """
    if window <= 0:
        raise ValueError("window 必须为正")

    eq = pd.Series(equity, dtype=float).sort_index()
    ma = eq.rolling(window, min_periods=window).mean()
    raw = pd.Series(np.where(eq > ma, 1.0, below), index=eq.index)
    raw[ma.isna()] = np.nan
    return _lag(raw)


def vol_target_exposure(
    returns: pd.Series,
    window: int = 20,
    target_vol: float = 0.15,
    min_exposure: float = 0.0,
    max_exposure: float = 1.0,
) -> pd.Series:
    """波动率目标：敞口 = target_vol / 已实现年化波动，截断到上下限。

    target_vol 是年化波动（0.15 = 15%）。已实现波动用日收益标准差
    乘 sqrt(252)。零波动/样本不足时返回 NaN。
    """
    if window <= 0:
        raise ValueError("window 必须为正")
    if target_vol <= 0:
        raise ValueError("target_vol 必须为正")
    if min_exposure > max_exposure:
        raise ValueError("min_exposure 不能大于 max_exposure")

    r = pd.Series(returns, dtype=float).sort_index()
    realized = r.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(TRADING_DAYS)
    raw = (target_vol / realized).clip(min_exposure, max_exposure)
    raw[realized.isna() | (realized <= 0)] = np.nan
    return _lag(raw)


def drawdown_exposure(
    equity: pd.Series,
    threshold: float = 0.10,
    cut: float = 0.5,
) -> pd.Series:
    """回撤超过 threshold 就减到 cut，修复后回到满仓。

    threshold 是正数（0.10 = 回撤 10%）。
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold 必须在 (0, 1) 之间")
    if not (0.0 <= cut <= 1.0):
        raise ValueError("cut 必须在 [0, 1] 之间")

    eq = pd.Series(equity, dtype=float).sort_index()
    peak = eq.cummax()
    drawdown = eq / peak - 1.0
    raw = pd.Series(np.where(drawdown > -threshold, 1.0, cut), index=eq.index)
    return _lag(raw)


@dataclass
class ExposureStats:
    name: str
    n_valid: int
    avg_exposure: float
    switches: int
    turnover: float
    in_market_pct: float

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "n_valid": self.n_valid,
            "avg_exposure": self.avg_exposure,
            "switches": self.switches,
            "turnover": self.turnover,
            "in_market_pct": self.in_market_pct,
        }


def exposure_stats(exposure: pd.Series, name: str = "") -> ExposureStats:
    """统计有效信号期的平均敞口、切换次数和敞口周转。

    预热期的 NaN 不算有效信号，不参与平均 —— 否则窗口 60 的信号
    会显得比窗口 20 的平均仓位更低，和信号本身没关系。
    """
    e = pd.Series(exposure, dtype=float).dropna()
    if e.empty:
        return ExposureStats(name, 0, float("nan"), 0, float("nan"), 0.0)

    delta = e.diff().abs()
    return ExposureStats(
        name=name,
        n_valid=int(len(e)),
        avg_exposure=float(e.mean()),
        switches=int((delta > 1e-12).sum()),
        turnover=float(delta.sum()),
        in_market_pct=float((e > 0.5).mean()),
    )


def matched_exposure(exposure: pd.Series) -> pd.Series:
    """同样平均仓位的恒定敞口；预热期保持 NaN。

    和 Phase 31 的 matched_constant 同样的用途：如果择时跑不过
    "平均仓位不变的死仓位"，那它只是换了个平均仓位，没有方向信息。
    """
    e = pd.Series(exposure, dtype=float)
    valid = e.notna()
    out = pd.Series(np.nan, index=e.index, dtype=float)
    if valid.any():
        out[valid] = float(e[valid].mean())
    return out


def format_exposure_report(stats: ExposureStats) -> str:
    if stats.n_valid == 0:
        return f"信号 {stats.name}: 没有有效样本"
    return (
        f"信号 {stats.name}: 有效 {stats.n_valid} 天, "
        f"平均敞口 {stats.avg_exposure:.0%}, "
        f"满仓占比 {stats.in_market_pct:.0%}, "
        f"切换 {stats.switches} 次, 敞口周转 {stats.turnover:.1f}"
    )
