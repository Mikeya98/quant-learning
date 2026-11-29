"""
组合权重优化 —— 从"每只股票等权"走到"按风险分配仓位"。

前面因子选股只回答买哪几只，默认等权。这一节处理另一个问题：
同样一组股票，仓位怎么分。

内置四种方法：

    equal       等权，1/N，最稳的基线
    invvol      逆波动率，波动越低仓位越大
    minvar      最小方差，w ∝ Σ⁻¹1（有约束时用投影梯度）
    riskparity  风险平价，让每只股票对组合风险的贡献相等
    maxdiv      最大分散化，最大化 (w·σ) / sqrt(wᵀΣw)

两个工程上的细节：

1. 协方差估计
   样本协方差在标的数接近样本长度时很不稳定，求逆会把噪声放大。
   `shrink_covariance` 把协方差矩阵向对角阵收缩，收缩强度按
   Ledoit-Wolf 的思路估计（π/(Tγ)），只压协方差、不动方差。

2. 约束
   A 股不能做空，所以权重限制在 [0, max_weight] 且和为 1。
   无约束解出现负权重时，用投影梯度在"带上限的单纯形"上求解。
   换手惩罚用向上一期权重收缩的简单做法：w ← (1-λ)w + λw_prev。

所有滚动权重都只用调仓日之前的数据（严格不含当天收益），
配合回测引擎的 `--exec next_open` 使用。
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

__all__ = [
    "METHODS",
    "sample_covariance",
    "shrink_covariance",
    "project_capped_simplex",
    "equal_weights",
    "inverse_vol_weights",
    "min_variance_weights",
    "risk_parity_weights",
    "max_diversification_weights",
    "optimize_weights",
    "blend_with_previous",
    "rolling_optimized_weights",
    "weight_summary",
    "risk_contributions",
    "diversification_ratio",
]

METHODS = ("equal", "invvol", "minvar", "riskparity", "maxdiv")


# ======================================================================
# 协方差估计
# ======================================================================

def _clean_matrix(returns: pd.DataFrame) -> np.ndarray:
    """去掉含 NaN 的行，返回 T×N 的 numpy 矩阵。"""
    return returns.dropna(how="any").to_numpy(dtype=float)


def sample_covariance(returns: pd.DataFrame) -> np.ndarray:
    """样本协方差（按列去均值，除以 T）。"""
    X = _clean_matrix(returns)
    n = returns.shape[1]

    if X.shape[0] < 2:
        # 样本不足：给一个很小的对角阵，避免求逆炸掉
        return np.eye(n) * 1e-8

    X = X - X.mean(axis=0)
    return X.T @ X / X.shape[0]


def shrink_covariance(returns: pd.DataFrame) -> np.ndarray:
    """向对角阵收缩的协方差估计（简化版 Ledoit-Wolf）。

    目标矩阵 F = diag(S)：保留每只股票自己的方差，只把协方差往 0 压。
    收缩强度

        δ = clip( π / (T · γ), 0, 1 )
        π = (1/T) Σ_t || x_t x_tᵀ - S ||²
        γ = || S - F ||²

    样本越短、协方差越大，δ 越大；T 很大时 δ → 0，退化成样本协方差。
    """
    X = _clean_matrix(returns)
    n = returns.shape[1]

    if X.shape[0] < 2:
        return np.eye(n) * 1e-8

    T = X.shape[0]
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / T
    F = np.diag(np.diag(S))

    # π：单期外积和样本协方差的平均距离
    pi = 0.0
    for t in range(T):
        xt = Xc[t][:, None]
        pi += np.sum((xt @ xt.T - S) ** 2)
    pi /= T

    gamma = np.sum((S - F) ** 2)
    if gamma <= 1e-18:
        return S

    delta = float(np.clip(pi / (T * gamma), 0.0, 1.0))
    cov = delta * F + (1.0 - delta) * S

    # 数值上保证对称；极小负特征值交给使用时的小抖动处理
    return (cov + cov.T) / 2.0


def _regularize(cov: np.ndarray) -> np.ndarray:
    """对称化并加一点对角抖动，保证正定（求逆用）。"""
    cov = (cov + cov.T) / 2.0
    n = cov.shape[0]
    jitter = max(1e-12, float(np.trace(cov)) / max(n, 1) * 1e-10)
    return cov + np.eye(n) * jitter


# ======================================================================
# 权重求解
# ======================================================================

def project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """把向量投影到 {w : w>=0, sum(w)=1, w<=cap}。

    先按标准单纯形投影（排序 + 找阈值），再迭代裁剪超过上限的分量，
    把多出来的部分均摊给还没到上限的分量。
    """
    v = np.asarray(v, dtype=float)
    n = v.size
    if n == 0:
        return v
    if cap <= 0:
        raise ValueError("max_weight 必须大于 0")
    if cap * n < 1.0 - 1e-12:
        raise ValueError(
            f"max_weight={cap} 太小：{n} 只股票每只最多 {cap:.2%}，凑不满 100%"
        )

    # 标准单纯形投影
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    idx = np.arange(1, n + 1)
    cond = u * idx > (cssv - 1.0)
    rho = int(np.nonzero(cond)[0][-1])
    theta = (cssv[rho] - 1.0) / (rho + 1)
    w = np.maximum(v - theta, 0.0)

    # 上限投影：反复裁剪超限分量，把富余均摊给其他分量
    for _ in range(4 * n + 4):
        over = w > cap + 1e-15
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = ~over
        if not free.any():
            break
        w[free] += excess / free.sum()

    w = np.clip(w, 0.0, cap)
    total = w.sum()
    if total <= 0:
        return np.full(n, 1.0 / n)
    return w / total


def equal_weights(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    return np.full(n, 1.0 / n)


def inverse_vol_weights(cov: np.ndarray) -> np.ndarray:
    """逆波动率权重：w_i ∝ 1/σ_i。"""
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    inv = 1.0 / vol
    return inv / inv.sum()


def _normalize_positive(w: np.ndarray, cap: float) -> np.ndarray:
    """无约束解 → 合法权重。

    如果解全是正数、也没超过上限，直接归一化；否则交给投影梯度。
    """
    w = np.asarray(w, dtype=float)
    n = w.size
    if n == 0:
        return w

    if np.all(np.isfinite(w)) and w.min() > 1e-12:
        wn = w / w.sum()
        if wn.max() <= cap + 1e-12:
            return wn

    # 长仓受限：投影梯度最小化 wᵀΣw（这里只处理"全负/超限"的常见情况，
    # 真正的最小方差在 min_variance_weights 里做）
    w = np.maximum(w, 0.0)
    if w.sum() <= 1e-15:
        return np.full(n, 1.0 / n)
    return project_capped_simplex(w, cap)


def min_variance_weights(cov: np.ndarray, max_weight: float = 1.0,
                         iterations: int = 2000) -> np.ndarray:
    """最小方差组合。

    无约束解 w ∝ Σ⁻¹1；出现负权重或超过 cap 时，用投影梯度在
    带上限的单纯形上重新求解。
    """
    cov = _regularize(cov)
    n = cov.shape[0]
    ones = np.ones(n)

    try:
        raw = np.linalg.solve(cov, ones)
    except np.linalg.LinAlgError:
        return inverse_vol_weights(cov)

    w = _normalize_positive(raw, max_weight)
    if np.all(raw > 1e-12) and raw.max() / raw.sum() <= max_weight + 1e-12:
        return w

    # 投影梯度：目标 f(w) = wᵀΣw，梯度 2Σw，步长 1/L
    L = 2.0 * float(np.linalg.eigvalsh(cov)[-1])
    if L <= 0:
        return equal_weights(cov)

    w = np.full(n, 1.0 / n)
    for _ in range(iterations):
        grad = 2.0 * (cov @ w)
        w_new = project_capped_simplex(w - grad / L, max_weight)
        if np.max(np.abs(w_new - w)) < 1e-12:
            w = w_new
            break
        w = w_new
    return w


def risk_contributions(cov: np.ndarray, w: np.ndarray) -> np.ndarray:
    """各标的风险贡献 RC_i = w_i (Σw)_i。"""
    return w * (cov @ w)


def risk_parity_weights(cov: np.ndarray, max_weight: float = 1.0,
                        iterations: int = 200) -> np.ndarray:
    """风险平价：让每只股票的风险贡献相等。

    求解凸问题

        min  0.5·wᵀΣw - (1/N)·Σ ln(w_i),   w > 0

    一阶条件是 w_i·(Σw)_i = 1/N，也就是每只股票的风险贡献相等。
    用牛顿法 + 回溯线搜索，比对 w 做乘性迭代稳健，负相关资产也
    不会把权重推到 0（乘性迭代在 (Σw)_i < 0 时会发散）。

    对角协方差时解就是逆波动率权重。
    """
    cov = _regularize(cov)
    n = cov.shape[0]
    w = inverse_vol_weights(cov)
    bar = 1.0 / n

    def objective(x):
        return 0.5 * x @ cov @ x - np.mean(np.log(x))

    for _ in range(iterations):
        Sw = cov @ w
        grad = Sw - bar / w
        if np.max(np.abs(grad)) < 1e-12:
            break

        H = cov + np.diag(bar / (w * w))
        try:
            step = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = -grad

        f0 = objective(w)
        alpha = 1.0
        accepted = False
        for _ls in range(60):
            trial = w + alpha * step
            if trial.min() > 0:
                if objective(trial) <= f0 - 1e-15:
                    w = trial
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break

    w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        return np.full(n, 1.0 / n)
    w = w / w.sum()

    # 上限处理：超过 cap 时投影，目标从"风险贡献相等"退化为近似
    if w.max() > max_weight + 1e-12:
        w = project_capped_simplex(w, max_weight)
    return w / w.sum()


def diversification_ratio(cov: np.ndarray, w: np.ndarray) -> float:
    """分散化比率 = (加权平均波动) / (组合波动)。越高越分散。"""
    vol = np.sqrt(np.maximum(np.diag(cov), 0.0))
    port = float(np.sqrt(max(w @ cov @ w, 1e-30)))
    return float((w @ vol) / port)


def _maximize_linear_minus_quadratic(c: np.ndarray, cov: np.ndarray,
                                      lam: float, cap: float,
                                      iterations: int = 800) -> np.ndarray:
    """在带 cap 的单纯形上最大化 c·w - λ·wᵀΣw（凹二次，投影梯度）。"""
    n = c.size
    if lam <= 0:
        # 退化成线性目标：把权重全给 c 最大的那只
        w = np.zeros(n)
        w[int(np.argmax(c))] = 1.0
        return project_capped_simplex(w, cap)

    L = 2.0 * lam * float(np.linalg.eigvalsh(cov)[-1])
    if L <= 0:
        return equal_weights(cov)

    w = np.full(n, 1.0 / n)
    for _ in range(iterations):
        grad = c - 2.0 * lam * (cov @ w)
        wn = project_capped_simplex(w + grad / L, cap)
        if np.max(np.abs(wn - w)) < 1e-13:
            return wn
        w = wn
    return w


def max_diversification_weights(cov: np.ndarray,
                                max_weight: float = 1.0,
                                iterations: int = 20) -> np.ndarray:
    """最大分散化组合：max (w·σ) / sqrt(wᵀΣw)。

    无约束解 w ∝ Σ⁻¹σ 可能出现负权重；带长仓/上限约束时用
    Dinkelbach 迭代：每轮把分式目标转成"线性项 - λ·二次项"，
    在单纯形上投影梯度求解，λ 取当前解的比率。
    """
    cov = _regularize(cov)
    vol = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    n = cov.shape[0]

    try:
        raw = np.linalg.solve(cov, vol)
    except np.linalg.LinAlgError:
        return inverse_vol_weights(cov)

    w = _normalize_positive(raw, max_weight)

    for _ in range(iterations):
        a = float(w @ vol)
        b = float(w @ cov @ w)
        if b <= 1e-30 or a <= 0:
            break
        lam = a / b
        w2 = _maximize_linear_minus_quadratic(vol, cov, lam, max_weight)
        if np.max(np.abs(w2 - w)) < 1e-10:
            w = w2
            break
        w = w2

    w = np.maximum(w, 0.0)
    s = w.sum()
    if s <= 0:
        return np.full(n, 1.0 / n)
    return w / s


def optimize_weights(cov: np.ndarray, method: str = "equal",
                     max_weight: float = 1.0) -> np.ndarray:
    """按方法名求解权重。"""
    if method not in METHODS:
        raise ValueError(f"未知方法: {method}（可用: {', '.join(METHODS)}）")
    if method == "equal":
        return equal_weights(cov)
    if method == "invvol":
        return _normalize_positive(inverse_vol_weights(cov), max_weight)
    if method == "minvar":
        return min_variance_weights(cov, max_weight)
    if method == "riskparity":
        return risk_parity_weights(cov, max_weight)
    return max_diversification_weights(cov, max_weight)


# ======================================================================
# 换手控制 / 滚动权重
# ======================================================================

def blend_with_previous(target: np.ndarray, prev: Optional[np.ndarray],
                        penalty: float, max_weight: float = 1.0) -> np.ndarray:
    """向上一期权重收缩，降低换手。

    w = (1-λ)·target + λ·prev，再投影回合法权重。
    λ=0 完全按新权重，λ=1 完全不换仓。
    """
    if prev is None or penalty <= 0:
        return project_capped_simplex(np.asarray(target, float), max_weight)

    lam = float(np.clip(penalty, 0.0, 1.0))
    w = (1.0 - lam) * np.asarray(target, float) + lam * np.asarray(prev, float)
    return project_capped_simplex(w, max_weight)


def rolling_optimized_weights(
    returns: pd.DataFrame,
    rebalance_days: int = 5,
    lookback: int = 60,
    method: str = "minvar",
    max_weight: float = 1.0,
    turnover_penalty: float = 0.0,
    cov_method: str = "sample",
) -> pd.DataFrame:
    """滚动计算调仓日的目标权重。

    Args:
        returns:         日收益宽表 (index=日期, columns=代码)
        rebalance_days:  每几个交易日重算一次
        lookback:        用过去多少个交易日的收益估协方差
        method:          equal / invvol / minvar / riskparity / maxdiv
        max_weight:      单票权重上限
        turnover_penalty: 向上一期权重收缩的比例 [0,1)
        cov_method:      sample / shrink

    返回和 returns 同索引、同列的权重表；调仓日之间的行用前值填充，
    第一个调仓日之前是全 0（不持仓）。所有协方差只用当日**之前**
    的收益，不含当天，避免未来信息。
    """
    if method not in METHODS:
        raise ValueError(f"未知方法: {method}")
    if cov_method not in ("sample", "shrink"):
        raise ValueError("cov_method 只能是 sample / shrink")
    if rebalance_days < 1:
        raise ValueError("rebalance_days 必须 >= 1")
    if lookback < 2:
        raise ValueError("lookback 至少 2 天")
    if not 0.0 <= turnover_penalty < 1.0:
        raise ValueError("turnover_penalty 必须在 [0, 1) 里")

    returns = returns.sort_index()
    dates = returns.index
    symbols = list(returns.columns)
    n = len(symbols)

    # 先用 NaN 占位，调仓日才填；最后 ffill。这样调仓日上真实的 0
    # 权重不会被下一行"继承"掉。
    weights = pd.DataFrame(np.nan, index=dates, columns=symbols)
    prev: Optional[np.ndarray] = None

    for i in range(len(dates)):
        if i % rebalance_days != 0 or i < lookback:
            continue

        window = returns.iloc[i - lookback:i]       # 严格不含当天
        if len(window.dropna(how="any")) < max(10, lookback // 3):
            continue

        cov = (shrink_covariance(window) if cov_method == "shrink"
               else sample_covariance(window))
        target = optimize_weights(cov, method=method, max_weight=max_weight)
        target = blend_with_previous(target, prev, turnover_penalty,
                                     max_weight)
        weights.iloc[i] = target
        prev = target

    # 调仓日之间沿用上一期权重
    weights = weights.ffill().fillna(0.0)
    return weights


# ======================================================================
# 统计
# ======================================================================

def weight_summary(weights: pd.DataFrame) -> Dict[str, float]:
    """权重表的整体统计：有效持仓数、集中度、单票平均/最大权重。"""
    w = weights.to_numpy(dtype=float)
    nz = w[w > 1e-9]

    if nz.size == 0:
        return {"avg_names": 0.0, "effective_n": 0.0, "hhi": 0.0,
                "max_weight": 0.0, "avg_turnover": 0.0}

    # 只看真正持仓的行（建仓之前全 0 的行会把 hhi 平均掉）
    active = w[w.sum(axis=1) > 1e-9]
    if active.size == 0:
        return {"avg_names": 0.0, "effective_n": 0.0, "hhi": 0.0,
                "max_weight": 0.0, "avg_turnover": 0.0}

    hhi = float(np.mean(np.sum(active ** 2, axis=1)))
    effective_n = 1.0 / hhi if hhi > 0 else 0.0

    # 换手：只看权重真正变化的行（ffill 出来的重复行不算）
    turnover = []
    prev = None
    prev_sum = 0.0
    for row in w:
        cur_sum = float(row.sum())
        # 跳过"从空仓建仓"那一步：那是建仓，不是调仓换手
        if (prev is not None and cur_sum > 1e-9 and prev_sum > 1e-9
                and not np.allclose(row, prev)):
            turnover.append(0.5 * np.abs(row - prev).sum())
        prev = row
        prev_sum = cur_sum

    return {
        "avg_names": float(np.mean(np.sum(active > 1e-9, axis=1))),
        "effective_n": float(effective_n),
        "hhi": hhi,
        "max_weight": float(w.max()),
        "avg_turnover": float(np.mean(turnover)) if turnover else 0.0,
    }
