"""Reconcile fixed-rule and queue summaries from the exported CSVs, offline."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import mean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(root: Path, symbol: str):
    def read(name):
        with (root / f"{name}_{symbol}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def close(a, b, label):
        require(math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-8), label)

    daily, summary = read("daily"), read("fixed")
    scores = [r for r in read("breakeven_by_split")
              if r["split"] == "train" and math.isfinite(float(r["breakeven_fee_bps"]))]
    scores.sort(key=lambda r: -float(r["breakeven_fee_bps"]))
    require(len(scores) > 0, "no training scores")
    splits = ("train", "valid", "test")
    require(len(summary) == 6, "expected three periods for each selection")
    days = {}
    for rule, n in (("single", 1), ("portfolio", 10)):
        expected = [r["strategy"] for r in scores[:n]]
        rows = [r for r in daily if r["rule"] == rule]
        dates = [r["day"] for r in rows]
        require(dates == sorted(set(dates)), "missing order or repeated day")
        days[rule] = dates
        require([r["split"] for r in rows] ==
                [s for s in splits for r in rows if r["split"] == s], "non-chronological splits")
        for s in splits:
            items = [r for r in rows if r["split"] == s]
            agg = [r for r in summary if r["rule"] == rule and r["split"] == s]
            require(len(agg) == 1 and items, f"missing {rule} {s}")
            a = agg[0]
            require(a["strategies"].split("|") == expected, "changed the training selection")
            require(int(a["n_days"]) == len(items), "unexpected day count")
            for r in items:
                close(r["latency_ms"], a["latency_ms"], "latency mismatch")
                close(r["fee_bps"], a["fee_bps"], "fee mismatch")
                close(r["fees_bps"], float(r["turnover"])*float(r["fee_bps"]), "turnover cost")
                close(r["net_bps"], float(r["gross_bps"])-float(r["spread_bps"])
                      -float(r["fees_bps"]), "net PnL")
            close(a["net_bps_per_day"], mean(float(r["net_bps"]) for r in items), "daily mean")
            volume = sum(float(r["turnover"]) for r in items)
            close(a["turnover_per_day"], volume/len(items), "daily turnover")
            if volume:
                gross = sum(float(r["gross_bps"])-float(r["spread_bps"]) for r in items)
                close(a["breakeven_fee_bps"], gross/volume, "break-even")
    require(days["single"] == days["portfolio"], "coverage differs by rule")

    maker, by_day, stats = read("maker"), read("maker_daily"), read("maker_stats")
    require({r["latency_ms"] for r in summary} == {r["latency_ms"] for r in maker}
            and len({r["latency_ms"] for r in summary}) == 1, "maker/taker latency mismatch")
    keys = {(r["queue_pos"], r["regime"]) for r in maker}
    require(len(keys) == 12, "incomplete queue scenarios")
    for q, regime in keys:
        def group(table):
            return [r for r in table if r["queue_pos"] == q and r["regime"] == regime]
        rows, sides = group(by_day), group(maker)
        require([r["day"] for r in rows] == days["single"], "maker calendar mismatch")
        require({r["side"] for r in sides} == {"bid", "ask"}, "missing quote side")
        require(sum(int(r["n_marked"]) for r in rows) == sum(int(r["marked_5000ms"]) for r in sides),
                "markout count differs from daily totals")
        close(sum(int(r["n_marked"])*float(r["markout_bps"] or 0) for r in rows),
              sum(int(r["marked_5000ms"])*float(r["pnl_5000ms"] or 0) for r in sides),
              "pooled markout")
        summaries = group(stats)
        require({r["split"] for r in summaries} == {*splits, "all"}, "missing maker summary")
        for r in summaries:
            sample = [d for d in rows if r["split"] in ("all", d["split"])]
            active = [float(d["markout_bps"]) for d in sample if int(d["n_marked"])]
            require(len(active) == int(r["active_days"]), "maker active days")
            require(len(sample)-len(active) == int(r["missing_days"]), "empty days")
            if active:
                close(r["mean_daily_markout_bps"], mean(active), "maker daily mean")
    print(f"{symbol} 核对通过，覆盖 {len(days['single'])} 天、两种选取方式、12 组挂单情景。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="directory", type=Path, default=Path("reports/full"))
    parser.add_argument("--symbol", default="BTCUSDT")
    args = parser.parse_args()
    default = Path(__file__).resolve().parents[1] / "config.yaml"
    root = Path(os.environ.get("HFALPHA_CONFIG") or default).resolve().parent
    check(root / args.directory, args.symbol)
