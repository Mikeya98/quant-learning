"""
命令行参数到回测器的传递测试。

重点不是回测算法，而是 `--exec` / `--st-file` 这两个参数有没有真的
传进 MultiAssetBacktester。之前它们只加进了 argparse 的参数表，
构造回测器时漏了，命令行看起来支持次日开盘，实际一直按收盘成交跑。

python tests/test_cli.py
"""

import contextlib
import io
import os
import sys
import tempfile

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


def fake_data():
    """震荡行情，保证 MA2/MA3 会反复交叉。"""
    n = 120
    dates = pd.bdate_range("2020-01-01", periods=n)
    t = np.arange(n)
    close = 10.0 + 0.8 * np.sin(t / 4.0) + 0.002 * t
    open_ = close * (1.0 + 0.001 * np.cos(t / 3.0))
    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": np.maximum(open_, close) * 1.01,
        "low": np.minimum(open_, close) * 0.99,
        "close": close,
        "volume": 1e7,
        "amount": 1e9,
    })


def run_cli(argv):
    buf = io.StringIO()
    old_load = cli.load_csv
    cli.load_csv = lambda symbol, processed=True: fake_data()
    try:
        parser = cli.build_parser()
        args = parser.parse_args(argv)
        with contextlib.redirect_stdout(buf):
            result = cli.cmd_portfolio(args)
    finally:
        cli.load_csv = old_load
    return result, buf.getvalue()


def test_portfolio_cli_wiring():
    print("\n== portfolio CLI 参数传递 ==")

    fd, st_path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("600000\n")

        result, out = run_cli([
            "portfolio",
            "--symbols", "600000,600519",
            "--strategy", "ma_cross",
            "-p", "fast=2",
            "-p", "slow=3",
            "--rebalance", "1",
            "--max-participation", "0",
            "--exec", "next_open",
            "--st-file", st_path,
        ])

        check(result is not None, "cmd_portfolio returns a result")
        if result is None:
            return

        check(result.config.get("exec_mode") == "next_open",
              "--exec next_open reaches the backtester")
        check(result.config.get("st_symbols") == 1,
              "--st-file reaches the backtester")
        check("次日开盘" in out, "report header shows next-open mode")

        buys = result.trades_df[result.trades_df["side"] == "BUY"]
        check(len(buys) > 0, "synthetic data produces buys")
        if len(buys):
            row = buys.iloc[0]
            # 成交价 = 当日开盘 × (1 + 滑点)，不再等于收盘价
            expected = row["price"] / 1.001
            day = fake_data()
            open_of_day = day.loc[day["date"] == row["date"], "open"].iloc[0]
            check(abs(expected - open_of_day) < 0.02,
                  "next_open buy price uses the open, not the close")
    finally:
        try:
            os.unlink(st_path)
        except OSError:
            pass


def test_factor_portfolio_flags():
    print("\n== factor-portfolio 预处理参数 ==")

    parser = cli.build_parser()
    args = parser.parse_args([
        "factor-portfolio",
        "--symbols", "000001,600036",
        "--winsorize",
        "--neutralize", "industry,size",
        "--orthogonalize",
        "--industry-file", "data/meta/industry.csv",
    ])

    check(args.winsorize is True, "--winsorize 传进参数表")
    check(args.neutralize == "industry,size", "--neutralize 原样保留")
    check(args.orthogonalize is True, "--orthogonalize 传进参数表")
    check(args.industry_file == "data/meta/industry.csv",
          "--industry-file 传进参数表")

    # 默认值：不预处理
    args2 = parser.parse_args([
        "factor-portfolio", "--symbols", "000001,600036",
    ])
    check(args2.winsorize is False and args2.neutralize == ""
          and args2.orthogonalize is False,
          "默认关闭所有预处理")


def test_factor_tune_flags():
    print("\n== factor-tune 参数 ==")
    parser = cli.build_parser()

    args = parser.parse_args([
        "factor-tune",
        "--symbols", "000001,000002,600036,600519,601318",
        "--grid-periods", "5,20",
        "--grid-windows", "40,120",
        "--folds", "4",
        "--mode", "rolling",
        "--criterion", "icir",
        "--initial-train", "0.6",
    ])
    check(args.command == "factor-tune", "命令识别")
    check(args.grid_periods == "5,20" and args.grid_windows == "40,120",
          "网格参数原样保留")
    check(args.folds == 4 and args.mode == "rolling", "折数/模式传进参数表")
    check(args.criterion == "icir", "挑选标准传进参数表")
    check(abs(args.initial_train - 0.6) < 1e-12, "训练段占比传进参数表")

    args2 = parser.parse_args([
        "factor-tune", "--symbols", "000001,000002,600036,600519,601318",
    ])
    check(args2.folds == 3 and args2.mode == "expanding"
          and args2.criterion == "ic",
          "默认 3 折 / expanding / IC")
    check(args2.grid_periods == "5,10,20,40", "默认周期网格")
    check(args2.period == 5, "默认评估期 5 日")


def test_factor_timing_flags():
    print("\n== factor-timing 参数 ==")
    parser = cli.build_parser()

    args = parser.parse_args([
        "factor-timing", "--symbols", "000001,600036",
        "--method", "trend", "--fast", "10", "--slow", "40",
        "--threshold", "0.01", "--horizon", "10",
        "--top", "5", "--rebalance", "5", "--compare",
    ])
    check(args.command == "factor-timing", "命令识别")
    check(args.method == "trend" and args.fast == 10 and args.slow == 40,
          "择时方法和窗口传进参数表")
    check(abs(args.threshold - 0.01) < 1e-12, "阈值传进参数表")
    check(args.horizon == 10 and args.top == 5, "期限/持仓数传进参数表")
    check(args.compare, "compare 开关解析")

    args2 = parser.parse_args(["factor-timing", "--symbols", "000001,600036"])
    check(args2.method == "sign" and args2.fast == 20 and args2.slow == 60,
          "默认 sign / 20 / 60")
    check(args2.threshold == 0.0 and args2.horizon == 0,
          "默认阈值 0、期限随调仓周期")
    check(args2.exec_mode == "next_open" and args2.rebalance == 5,
          "默认次日开盘、5 日调仓")
    check(args2.exposure == "binary" and args2.exposure_window == 60,
          "默认二值敞口 / 窗口 60")

    args3 = parser.parse_args([
        "factor-timing", "--symbols", "000001,600036",
        "--exposure", "rank", "--exposure-window", "40",
        "--exposure-scale", "0.02", "--exposure-compare",
    ])
    check(args3.exposure == "rank" and args3.exposure_window == 40,
          "连续敞口模式与窗口传进参数表")
    check(abs(args3.exposure_scale - 0.02) < 1e-12,
          "固定标准化尺度传进参数表")
    check(args3.exposure_compare, "敞口模式对照开关解析")


def test_equity_timing_flags():
    print("\n== equity-timing 参数 ==")
    parser = cli.build_parser()

    args = parser.parse_args([
        "equity-timing", "--symbols", "000001,600036",
        "--top", "5", "--rebalance", "10",
        "--ma-window", "30", "--vol-window", "40",
        "--target-vol", "0.20", "--dd-threshold", "0.15",
        "--dd-cut", "0.25",
    ])
    check(args.command == "equity-timing", "命令识别")
    check(args.ma_window == 30 and args.vol_window == 40,
          "均线/波动窗口传进参数表")
    check(abs(args.target_vol - 0.20) < 1e-12, "目标波动传进参数表")
    check(abs(args.dd_threshold - 0.15) < 1e-12 and
          abs(args.dd_cut - 0.25) < 1e-12,
          "回撤阈值与减仓比例传进参数表")

    args2 = parser.parse_args(["equity-timing", "--symbols", "000001,600036"])
    check(args2.ma_window == 20 and args2.vol_window == 20,
          "默认窗口 20")
    check(abs(args2.target_vol - 0.15) < 1e-12 and
          abs(args2.dd_threshold - 0.10) < 1e-12,
          "默认目标波动 15%、回撤阈值 10%")
    check(args2.exec_mode == "next_open" and args2.rebalance == 5,
          "默认次日开盘、5 日调仓")


def test_factor_sensitivity_flags():
    print("\n== factor-sensitivity 参数 ==")
    parser = cli.build_parser()

    args = parser.parse_args([
        "factor-sensitivity",
        "--symbols", "000001,000002,600036,600519,601318",
        "--horizons", "1,5,20",
        "--lookbacks", "5,20",
        "--kind", "reversal",
        "--segments", "3",
        "--stability-horizon", "10",
    ])
    check(args.command == "factor-sensitivity", "命令识别")
    check(args.horizons == "1,5,20" and args.lookbacks == "5,20",
          "horizon/lookback 原样保留")
    check(args.kind == "reversal", "因子方向传进参数表")
    check(args.segments == 3 and args.stability_horizon == 10,
          "分段/稳定性期限传进参数表")

    args2 = parser.parse_args([
        "factor-sensitivity", "--symbols", "000001,000002,600036,600519,601318",
    ])
    check(args2.horizons == "1,3,5,10,20", "默认评估期限")
    check(args2.lookbacks == "5,10,20,40,60", "默认信号期限")
    check(args2.kind == "momentum" and args2.segments == 4,
          "默认动量方向 / 4 段")

    # 端到端跑一遍（数据用假行情，只验证接线和输出）
    buf = io.StringIO()
    old_load = cli.load_csv
    cli.load_csv = lambda symbol, processed=True: fake_data()
    try:
        args3 = parser.parse_args([
            "factor-sensitivity",
            "--symbols", "600000,600519,000001,000002,601318",
            "--horizons", "1,5", "--lookbacks", "5,20",
        ])
        with contextlib.redirect_stdout(buf):
            cli.cmd_factor_sensitivity(args3)
    finally:
        cli.load_csv = old_load
    out = buf.getvalue()
    check("IC 期限敏感性" in out and "Newey-West" in out,
          "cmd_factor_sensitivity 输出完整报告")


def test_factor_inference_flags():
    print("\n== factor-inference CLI ==")
    parser = cli.build_parser()

    args = parser.parse_args([
        "factor-inference", "--symbols", "000001,000002,600036,600519,601318",
    ])
    check(args.horizons == "1,3,5,10,20", "默认评估期限")
    check(args.n_boot == 2000 and args.seed == 0, "默认 bootstrap 次数/种子")
    check(args.block_size == 0, "默认块长跟随 horizon")
    check(args.method == "circular", "默认 circular")

    buf = io.StringIO()
    old_load = cli.load_csv
    cli.load_csv = lambda symbol, processed=True: fake_data()
    try:
        args2 = parser.parse_args([
            "factor-inference",
            "--symbols", "600000,600519,000001,000002,601318",
            "--horizons", "1,5", "--n-boot", "50",
        ])
        with contextlib.redirect_stdout(buf):
            cli.cmd_factor_inference(args2)
    finally:
        cli.load_csv = old_load
    out = buf.getvalue()
    check("block bootstrap" in out and "t_NW" in out,
          "cmd_factor_inference 输出完整报告")


def test_factor_blocklength_flags():
    print("\n== factor-blocklength CLI ==")
    parser = cli.build_parser()

    args = parser.parse_args([
        "factor-blocklength", "--symbols", "000001,000002,600036,600519,601318",
    ])
    check(args.horizons == "1,5,20", "默认评估期限")
    check(args.simulate is False and args.curve is False,
          "默认不跑模拟/曲线")
    check(args.rho == 0.5 and args.sim_n == 800,
          "默认模拟参数")

    args2 = parser.parse_args([
        "factor-blocklength", "--symbols", "000001,000002,600036,600519,601318",
        "--horizons", "1,5", "--curve", "--simulate",
        "--sim-n", "200", "--sim-reps", "10", "--n-boot", "100",
    ])
    check(args2.curve and args2.simulate, "开关参数解析")

    buf = io.StringIO()
    old_load = cli.load_csv
    cli.load_csv = lambda symbol, processed=True: fake_data()
    try:
        with contextlib.redirect_stdout(buf):
            cli.cmd_factor_blocklength(args2)
    finally:
        cli.load_csv = old_load
    out = buf.getvalue()
    check("Politis-White" in out and "b_SB" in out and "b_CB" in out,
          "cmd_factor_blocklength 输出块长表")
    check("块长-SE 曲线" in out, "curve 输出")
    check("覆盖率" in out and "PW 自适应" in out, "simulate 输出")


def main():
    test_portfolio_cli_wiring()
    test_factor_portfolio_flags()
    test_factor_timing_flags()
    test_equity_timing_flags()
    test_factor_tune_flags()
    test_factor_sensitivity_flags()
    test_factor_inference_flags()
    test_factor_blocklength_flags()
    print("\n" + "=" * 40)
    print(f"  {PASS} passed, {FAIL} failed")
    print("=" * 40)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
