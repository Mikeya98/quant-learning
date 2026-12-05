"""下载沪深300成分股 2019-2024 日线，生成实验用的股票池。

数据源用新浪（ak.stock_zh_a_daily）。东财接口在本机不可达，新浪可以，
而且单只 1 秒左右，300 只几分钟能跑完。

产物:
    data/meta/universe300.csv      股票池（代码/名称）
    data/raw/<symbol>.csv          原始日线
    data/processed/<symbol>.csv    清洗 + 收益率列

用法:
    python scripts/build_universe300.py
    python scripts/build_universe300.py --resume   # 跳过已下载的
"""

import argparse
import os
import sys
import time

import akshare as ak
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.cleaner import clean_data, add_returns          # noqa: E402
from src.data.fetcher import _market_prefix                   # noqa: E402
from src.data.storage import save_csv                         # noqa: E402

UNIVERSE_FILE = os.path.join(ROOT, "data", "meta", "universe300.csv")
START = "20190101"
END = "20241231"
KEEP = ["date", "open", "high", "low", "close",
        "volume", "amount", "turnover"]


def log(msg):
    print(msg, flush=True)


def load_constituents():
    """沪深300当前成分股。"""
    cons = ak.index_stock_cons_csindex(symbol="000300")
    codes = cons["成分券代码"].astype(str).str.zfill(6)
    names = cons["成分券名称"].astype(str)
    pool = pd.DataFrame({
        "symbol": codes,
        "name": names,
        "industry": "",
        "float_mktcap": "",
        "rank_by": "csindex",
    })
    pool = pool.drop_duplicates("symbol").reset_index(drop=True)
    return pool


def fetch_one(symbol, retries=3):
    """单只日线，失败重试。"""
    code = _market_prefix(symbol) + symbol
    last = None
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_daily(
                symbol=code, start_date=START, end_date=END, adjust="qfq")
            if df is None or len(df) == 0:
                raise ValueError("空数据")
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"])
            df = (df.sort_values("date")
                    .drop_duplicates("date")
                    .reset_index(drop=True))
            missing = [c for c in KEEP if c not in df.columns]
            if missing:
                raise ValueError(f"缺列 {missing}")
            return df[KEEP]
        except Exception as exc:          # noqa: BLE001
            last = exc
            if attempt + 1 < retries:
                time.sleep(1.5 ** attempt)
    raise RuntimeError(f"{symbol} 下载失败: {last}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="跳过 processed 目录里已有足够行数的标的")
    args = parser.parse_args()

    pool = load_constituents()
    os.makedirs(os.path.dirname(UNIVERSE_FILE), exist_ok=True)
    pool.to_csv(UNIVERSE_FILE, index=False, encoding="utf-8-sig")
    log(f"[universe] 沪深300 成分 {len(pool)} 只 -> {UNIVERSE_FILE}")

    ok, skipped, failed = [], [], []
    t0 = time.time()
    for i, sym in enumerate(pool["symbol"], 1):
        processed = os.path.join(ROOT, "data", "processed", f"{sym}.csv")
        if args.resume and os.path.exists(processed):
            try:
                n = sum(1 for _ in open(processed, "r", encoding="utf-8-sig")) - 1
            except OSError:
                n = 0
            if n >= 1000:
                skipped.append(sym)
                log(f"[{i}/{len(pool)}] {sym} 已存在 {n} 行，跳过")
                continue

        try:
            df = fetch_one(sym)
            save_csv(df, sym, processed=False)
            df = add_returns(clean_data(df))
            save_csv(df, sym, processed=True)
            ok.append(sym)
            log(f"[{i}/{len(pool)}] {sym} OK {len(df)} 行 "
                f"({time.time() - t0:.0f}s)")
        except Exception as exc:          # noqa: BLE001
            failed.append((sym, str(exc)))
            log(f"[{i}/{len(pool)}] {sym} FAIL {exc}")

    log("")
    log(f"完成: 成功 {len(ok)} / 跳过 {len(skipped)} / 失败 {len(failed)}")
    if failed:
        for sym, err in failed:
            log(f"  {sym}: {err}")


if __name__ == "__main__":
    main()
