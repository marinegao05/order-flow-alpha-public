#!/usr/bin/env python
"""Passive fills with delayed decisions and day-level inference."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from hfalpha.backtest.maker import simulate_passive_side  # noqa: E402
from hfalpha.config import load_config  # noqa: E402
from hfalpha.backtest.execution import delayed_valid, execution_book
from hfalpha.backtest.selection import daily_hac
from hfalpha.evaluation.panel import load_day, trading_masks  # noqa: E402
from hfalpha.features.factors import build_factors  # noqa: E402
from hfalpha.features.scaler import FactorScaler  # noqa: E402
from hfalpha.labels import micro_price  # noqa: E402

MARKOUT_MS = (100, 1_000, 5_000, 30_000)
REGIMES = ("always", "signal", "inverted")
QUEUE_FRACTIONS = (0.0, 0.25, 0.5, 1.0)


def day_maker(symbol: str, day: dt.date, scaler_path: str, signal_name: str,
              threshold: float, queue_fractions: tuple[float, ...], latency: int):
    cfg = load_config()
    grid = load_day(cfg.path("grid_dir"), symbol, day)
    if grid is None:
        return None
    # The scaler records the factor set it was fitted on; deriving names from
    # it rather than re-deriving them here removes a footgun -- a `--drop-xofi`
    # flag that disagrees between stages silently changes the column count and
    # the transform stops matching the data it is applied to.
    scaler = FactorScaler.load(Path(scaler_path))
    names = list(scaler.names)
    if signal_name not in names:
        return None
    bucket_ms = cfg.bucket_ms

    bid = grid["bid_px"].to_numpy().astype(np.float64)
    ask = grid["ask_px"].to_numpy().astype(np.float64)
    bid_q = grid["bid_qty"].to_numpy().astype(np.float64)
    ask_q = grid["ask_qty"].to_numpy().astype(np.float64)
    micro = micro_price(bid, ask, bid_q, ask_q)
    grid = grid.with_columns(pl.Series("micro_px", micro))

    cross = None
    if any(n.startswith("xofi") for n in names):
        other = [x for x in cfg.symbols if x != symbol]
        cross = load_day(cfg.path("grid_dir"), other[0], day) if other else None
        if cross is None or cross.height != grid.height:
            return None
    fac = build_factors(grid, bucket_ms, cross=cross)
    X = scaler.transform(fac.select(names).to_numpy().astype(np.float64))
    sig = X[:, names.index(signal_name)]

    observable, ready = trading_masks(grid, cross, bucket_ms)
    ok = delayed_valid(ready & observable & np.isfinite(sig), latency)
    if latency:
        sig = np.roll(sig, latency)
        sig[:latency] = 0
    bid, ask, bid_q, ask_q, micro = execution_book(grid)

    # Aggressive sells consume the bid; aggressive buys consume the ask.
    sells = grid["sell_qty"].to_numpy().astype(np.float64)
    buys = grid["buy_qty"].to_numpy().astype(np.float64)
    hb = [h // bucket_ms for h in MARKOUT_MS]

    masks = {
        "always": {"bid": ok, "ask": ok},
        "signal": {"bid": ok & (sig > threshold), "ask": ok & (sig < -threshold)},
        "inverted": {"bid": ok & (sig < -threshold), "ask": ok & (sig > threshold)},
    }

    out = {}
    for phi in queue_fractions:
        for regime, m in masks.items():
            for side, quote, queue, vol in (
                ("bid", bid, bid_q, sells),
                ("ask", ask, ask_q, buys),
            ):
                r = simulate_passive_side(
                    side, quote, queue, vol, micro, hb, bucket_ms,
                    quote_mask=m[side], queue_fraction=phi, observable=observable,
                )
                rec = dict(n_quotes=r.n_quotes, n_fills=r.n_fills,
                           edge=r.edge_at_quote_bps * r.n_fills if r.n_fills else 0.)
                for h in MARKOUT_MS:
                    count = r.n_marked.get(h, 0)
                    rec[f"count_{h}"] = count
                    rec[f"sum_{h}"] = r.pnl_bps[h] * count if count else 0.
                    rec[f"change_{h}"] = r.adverse_bps[h] * count if count else 0.
                out[phi, regime, side] = rec
    return day.isoformat(), out


def daily_markout(day, records, phi, regime, horizon=5000):
    """One observation per calendar day. Pool the numerator and count first."""
    both = [records[phi, regime, side] for side in ("bid", "ask")]
    count = sum(r[f"count_{horizon}"] for r in both)
    total = sum(r[f"sum_{horizon}"] for r in both)
    return dict(day=day, queue_pos=phi, regime=regime, n_marked=count,
                markout_bps=total / count if count else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--in", dest="indir", default="reports/full")
    ap.add_argument("--out")
    ap.add_argument("--signal", default="ofi_1000ms")
    ap.add_argument("--threshold", type=float, default=1.)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--latency-buckets", type=int)
    args = ap.parse_args()
    cfg = load_config()
    inp = cfg.root / args.indir
    out = cfg.root / (args.out or args.indir)
    out.mkdir(parents=True, exist_ok=True)
    latency = args.latency_buckets
    if latency is None:
        ms = cfg["backtest"]["default_latency_ms"]
        if ms % cfg.bucket_ms:
            ap.error("latency must be a multiple of the bucket length")
        latency = ms // cfg.bucket_ms
    if not 0 <= latency < 86_400_000 // cfg.bucket_ms or not 0 < args.threshold < np.inf:
        ap.error("invalid latency or signal threshold")
    scaler = inp / f"scaler_{args.symbol}.npz"
    if args.signal not in FactorScaler.load(scaler).names:
        ap.error("signal not found in training scaler")
    days = cfg.dates()
    agg = defaultdict(lambda: defaultdict(float))
    daily = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs = [ex.submit(day_maker, args.symbol, d, str(scaler), args.signal,
                          args.threshold, QUEUE_FRACTIONS, latency) for d in days]
        for d, job in zip(days, jobs):
            result = job.result()
            if result is None:
                raise ValueError(f"incomplete maker grids for {d}")
            day, records = result
            for key, rec in records.items():
                for k, v in rec.items():
                    agg[key][k] += v
            for phi in QUEUE_FRACTIONS:
                for regime in REGIMES:
                    daily.append({**daily_markout(day, records, phi, regime),
                                  "split": cfg.split_of(d)})
    info = dict(signal=args.signal, threshold=args.threshold, latency_ms=latency * cfg.bucket_ms)
    rows = []
    for (phi, regime, side), sums in agg.items():
        fills = int(sums["n_fills"])
        quotes = int(sums["n_quotes"])
        row = dict(**info, queue_pos=phi, regime=regime, side=side,
                   n_quotes=quotes, n_fills=fills, fills_per_day=fills / len(days),
                   fill_rate=fills / quotes if quotes else None,
                   edge_at_quote_bps=sums["edge"] / fills if fills else None)
        for h in MARKOUT_MS:
            count = int(sums[f"count_{h}"])
            row[f"marked_{h}ms"] = count
            row[f"pnl_{h}ms"] = sums[f"sum_{h}"] / count if count else None
            row[f"adverse_{h}ms"] = sums[f"change_{h}"] / count if count else None
        rows.append(row)

    stats = []
    for phi in QUEUE_FRACTIONS:
        for regime in REGIMES:
            for split in ("train", "valid", "test", "all"):
                values = [r["markout_bps"] for r in daily if r["queue_pos"] == phi
                          and r["regime"] == regime and (split == "all" or r["split"] == split)]
                x = [v for v in values if v is not None]
                stat, se = daily_hac(x)
                stats.append(dict(**info, queue_pos=phi, regime=regime, split=split,
                                  active_days=len(x), missing_days=len(values)-len(x),
                                  mean_daily_markout_bps=float(np.mean(x)) if x else None,
                                  hac_t=stat, hac_se=se))
    for prefix, data in (("maker", rows), ("maker_daily", daily), ("maker_stats", stats)):
        pl.DataFrame(data, infer_schema_length=None).write_csv(out / f"{prefix}_{args.symbol}.csv")
    print("Five-second markout per active day, before fees and liquidation")
    print(pl.DataFrame(stats).filter(pl.col("split") == "test"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
