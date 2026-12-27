#!/usr/bin/env python
"""Build and validate resumable daily dual-clock grids from public archives."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from hfalpha.config import load_config  # noqa: E402
from hfalpha.data import binance, ingest  # noqa: E402


def process_day(symbol: str, day: dt.date) -> dict | None:
    cfg = load_config()
    market = cfg["data"]["market"]
    raw_dir = cfg.path("raw_dir") / symbol
    out = ingest.grid_path(cfg.path("grid_dir"), symbol, day)
    if out.exists():
        try:
            cached = pl.read_parquet(out)
            ingest.check_grid(cached, day, cfg.bucket_ms)
            return ingest.qc_stats(cached, day, symbol, cfg.instrument(symbol).tick_size)
        except Exception as exc:
            return {"symbol": symbol, "day": day.isoformat(),
                    "error": f"invalid grid {out}. Move it aside before retrying. {exc}"}
    if not binance.is_available("bookTicker", day):
        return {"symbol": symbol, "day": day.isoformat(), "error": "unsupported date"}

    paths = {}
    for feed in ("bookTicker", "aggTrades"):
        try:
            p = binance.download_day(market, feed, symbol, day, raw_dir)
        except Exception as exc:
            return {"symbol": symbol, "day": day.isoformat(),
                    "error": f"download {feed}: {exc}"}
        if p is None:
            return {"symbol": symbol, "day": day.isoformat(), "error": f"missing {feed}"}
        paths[feed] = p

    try:
        df = ingest.build_grid(
            paths["bookTicker"], paths["aggTrades"], day, cfg.bucket_ms
        )
        ingest.check_grid(df, day, cfg.bucket_ms)
        qc = ingest.qc_stats(df, day, symbol, cfg.instrument(symbol).tick_size)
        # A partial parquet must never be mistaken for a completed day.
        partial = out.with_suffix(".parquet.part")
        ingest.write_grid(df, partial)
        partial.replace(out)
    except Exception:
        return {
            "symbol": symbol,
            "day": day.isoformat(),
            "error": traceback.format_exc(limit=3),
        }
    if not cfg["data"]["keep_raw"]:
        for p in paths.values():
            p.unlink(missing_ok=True)
    return qc


def save_progress(path: Path, rows: list[dict]) -> None:
    """Merge each checkpoint with earlier runs before replacing the manifest."""
    if not rows:
        return
    table = pl.DataFrame(rows)
    if path.exists():
        table = pl.concat([pl.read_csv(path), table], how="diagonal_relaxed")
    table = table.unique(subset=["symbol", "day"], keep="last")
    temp = path.with_suffix(".csv.part")
    table.sort(["symbol", "day"]).write_csv(temp)
    temp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config()
    symbols = args.symbols or cfg.symbols
    days = cfg.dates()
    if not days or not all(binance.is_available("bookTicker", d) for d in days):
        ap.error("date outside the configured daily archive range")
    if len(set(symbols)) != len(symbols) or not set(symbols) <= set(cfg.symbols):
        ap.error("select unique symbols from config.yaml")
    jobs = [(s, d) for s in symbols for d in days]
    print(f"{len(jobs)} symbol-days across {symbols}", flush=True)

    manifest_path = cfg.path("grid_dir") / "manifest.csv"
    rows, done, errors = [], 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_day, s, d): (s, d) for s, d in jobs}
        for fut in as_completed(futs):
            sym, day = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:   # a worker died outright; keep going
                res = {"symbol": sym, "day": day.isoformat(),
                       "error": f"worker crashed: {exc}"}
            done += 1
            if res is not None:
                if "error" in res:
                    errors += 1
                    print(f"  !! {sym} {day}: {res['error'].splitlines()[-1]}", flush=True)
                else:
                    rows.append(res)
            if done % 20 == 0:
                print(f"  {done}/{len(jobs)} done, {errors} errors", flush=True)
                save_progress(manifest_path, rows)
                rows.clear()

    save_progress(manifest_path, rows)
    print(f"finished: {done} processed, {errors} errors")
    if errors:
        print("Incomplete grid. Retry the missing days before running later stages.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
