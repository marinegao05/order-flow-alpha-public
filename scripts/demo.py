"""Generate independent synthetic books and run the production scripts offline."""

from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import polars as pl
import yaml

from check_results import check

ROOT = Path(__file__).resolve().parents[1]


def make_grid(seed, day, n, price, tick):
    rng = np.random.default_rng(seed)
    ts = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp() * 1000)
    bid = price + tick * np.cumsum(rng.choice([-1, 0, 1], n, p=[.13, .74, .13]))
    bq, aq = rng.uniform(.1, 3, (2, n))
    buy, sell = rng.exponential(.5, (2, n))
    size = np.maximum(buy, sell)
    fresh = np.ones(n, dtype=np.uint32)
    if seed % 5 == 0:
        fresh[n//2:n//2+70] = 0
    last = np.maximum.accumulate(np.where(fresh, np.arange(n), -1))
    bid, bq, aq = bid[last], bq[last], aq[last]
    book = dict(bid_px=bid, ask_px=bid+tick, bid_qty=bq, ask_qty=aq, n_upd=fresh)
    return pl.DataFrame(dict(
        ts=ts + 100 * (np.arange(n)+1), **book,
        **{"exec_" + k: v for k, v in book.items()},
        ofi=rng.normal(size=n)*fresh, qi_twa=(bq-aq)/(bq+aq),
        n_trd=np.full(n, 2), buy_notional=buy*(bid+tick), sell_notional=sell*bid,
        buy_qty=buy, sell_qty=sell, trd_max=size,
    ))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="both symbols and all diagnostics")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("workers must be positive")
    cfg = yaml.safe_load((ROOT/"config.yaml").read_text())
    out = ROOT/"demo-output"
    out.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="synthetic-", dir=out))
    n_days = 24 if args.full else 9
    n = 60000 if args.full else 36000
    days = [dt.date(2023, 6, 1) + dt.timedelta(days=i) for i in range(n_days)]
    cfg["data"].update(start=str(days[0]), end=str(days[-1]), grid_dir="grids",
                       symbols=["BTCUSDT", "ETHUSDT"], synthetic=True)
    cfg["evaluation"].update(block_ms=1200000, train_end=str(days[n_days//3-1]),
                             valid_end=str(days[2*n_days//3-1]))
    config_path = run/"config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ, HFALPHA_CONFIG=str(config_path))
    for var in ("POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(var, "2")
    print(f"模拟数据，结果只用于检查程序。输出目录 {run}", flush=True)
    for i, symbol in enumerate(cfg["data"]["symbols"]):
        folder = run/"grids"/symbol
        folder.mkdir(parents=True)
        for j, day in enumerate(days):
            g = make_grid(100+i*100+j, day, n, (30000, 1800)[i], (.1, .01)[i])
            g.write_parquet(folder/f"{symbol}-grid-{day}.parquet")

    def stage(name, symbol, *extra):
        cmd = [sys.executable, str(ROOT/"scripts"/(name+".py")), "--symbol", symbol, *extra]
        if name[:2] not in ("03", "06"):
            cmd += ["--workers", str(args.workers)]
        print(f"  {symbol}  {name}  {' '.join(extra)}", flush=True)
        with (run/"run.log").open("a") as log:
            subprocess.run(cmd, check=True, env=env, stdout=log)

    for symbol in (cfg["data"]["symbols"] if args.full else ["BTCUSDT"]):
        stage("02_factor_eval", symbol)
        if args.full:
            for lag in (3, 7, 11):
                stage("02_factor_eval", symbol, "--placebo-lag", str(lag))
            stage("03_multiple_testing", symbol, "--reps", "99")
        stage("04_backtest", symbol, "--reps", "99")
        stage("07_maker", symbol)
        check(run/"reports"/"full", symbol)
        if args.full:
            stage("05_factor_structure", symbol)
            stage("08_robustness", symbol)
    if args.full:
        stage("06_figures", "BTCUSDT")
    result = run/"reports"/"full"
    print("模拟数据，以下数字没有交易含义。")
    print(pl.read_csv(result/"fixed_BTCUSDT.csv").select(
        "rule", "split", "n_days", "turnover_per_day", "breakeven_fee_bps", "net_bps_per_day"
    ))
    print(f"已生成明细和汇总表 {result}")


if __name__ == "__main__":
    main()
