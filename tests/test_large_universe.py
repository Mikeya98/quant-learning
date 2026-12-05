"""
大股票池复验相关的辅助函数测试（Phase 30）。

    resolve_symbols      --symbols 优先，否则读 --universe CSV 并补零
    filter_full_range    剔除区间不完整 / 数据太少的标的
    exposure_return_split 用 always 组合的日收益切持仓日/空仓日

python tests/test_large_universe.py
"""

import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import main as cli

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


def make_df(dates, closes=None):
    if closes is None:
        closes = np.ones(len(dates))
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "close": closes,
        "volume": np.ones(len(dates)),
    })


def test_resolve_symbols():
    print("── resolve_symbols ──")
    check(cli.resolve_symbols("000001, 600000 ", None) ==
          ["000001", "600000"], "comma list is stripped")

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "pool.csv")
        pd.DataFrame({"symbol": ["1", "600000"], "name": ["a", "b"]}) \
            .to_csv(path, index=False, encoding="utf-8-sig")
        got = cli.resolve_symbols(None, path)
    check(got == ["000001", "600000"], "universe CSV is zero-padded")
    check(cli.resolve_symbols("000002", "unused.csv") == ["000002"],
          "--symbols wins over --universe")


def test_filter_full_range():
    print("── filter_full_range ──")
    start = pd.Timestamp("2019-01-01")
    end = pd.Timestamp("2024-12-31")
    dates = pd.date_range(start, end, freq="B")

    good = make_df(dates)
    late = make_df(dates[400:])              # 晚上市
    short = make_df(dates[:1000])            # 数据太少
    suspended = make_df(list(dates[:600]) + list(dates[900:]))  # 长期停牌

    kept = cli.filter_full_range(
        {"good": good, "late": late, "short": short,
         "suspended": suspended}, start, end, min_rows=1400)
    check(list(kept.keys()) == ["good"], "only the full-coverage symbol survives")
    check(len(kept["good"]) == len(dates), "survivor keeps all rows")


def test_exposure_return_split():
    print("── exposure_return_split ──")
    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    # 日收益 (第 1-5 天): +1%, -1%, +1%, -1%, +1%
    equity = 100.0 * np.cumprod([1.0, 1.01, 0.99, 1.01, 0.99, 1.01])
    result = SimpleNamespace(equity_df=pd.DataFrame({
        "date": dates, "equity": equity,
    }))

    # 第 1/2/5 天持仓 (exposure 和当天收益按同一日期对齐)
    exposure = pd.Series([0, 1, 1, 0, 0, 1], index=dates, dtype=float)
    in_bp, out_bp = cli.exposure_return_split(result, exposure)

    # 收益序列: 第0天 NaN, 第1天 +1%, 第2天 -1%, 第3天 +1%,
    #           第4天 -1%, 第5天 +1%
    # 持仓日 (exp>0.5): 第1天(+1%)、第2天(-1%)、第5天(+1%) 的均值
    # 注意 pct_change 的结果对齐到"当天"的日期, exposure 也按当天对齐
    check(abs(in_bp - 33.3333) < 0.01,
          "in-market mean is the mean of the three held days")
    check(abs(out_bp - 0.0) < 0.01,
          "out-of-market mean uses the remaining days")

    # 敞口表缺日期时按空仓处理, 不把未来敞口搬回过去
    partial = pd.Series([1.0], index=[dates[5]])
    in_bp2, out_bp2 = cli.exposure_return_split(result, partial)
    check(abs(out_bp2 - 0.0) < 0.01 and not np.isnan(out_bp2),
          "missing exposure dates count as flat")


def main():
    test_resolve_symbols()
    test_filter_full_range()
    test_exposure_return_split()

    print("\n" + "=" * 50)
    print(f"  Large-universe helpers: {PASS} passed, {FAIL} failed")
    print("=" * 50)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
