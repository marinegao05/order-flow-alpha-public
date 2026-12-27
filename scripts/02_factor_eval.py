#!/usr/bin/env python
"""Stage 2: factors, labels and block-level predictive statistics.

Three passes over the sample:

1.  Fit the factor scaler on the **training split only**, from a thinned
    subsample, and freeze it.
2.  For every day, build the 40 factors and 6 labels, cut the day into purged
    blocks and reduce each block to sufficient statistics.
3.  Combine the blocks into tested ICs with batch-means standard errors, and
    write both the summary table and the raw block-IC matrix that the
    multiple-testing stage consumes.

    python scripts/02_factor_eval.py --symbol BTCUSDT --workers 6
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from hfalpha.config import load_config  # noqa: E402
from hfalpha.evaluation.ic import BlockStats, combine  # noqa: E402
from hfalpha.evaluation.panel import FACTOR_NAMES, day_blocks, load_day  # noqa: E402
from hfalpha.features.scaler import FactorScaler, fit_scaler  # noqa: E402

SUBSAMPLE_STRIDE = 50  # for scaler fitting; neighbouring buckets are near-identical


def _names(drop_xofi: bool) -> list[str]:
    return [n for n in FACTOR_NAMES if not (drop_xofi and n.startswith("xofi"))]


def _load_pair(cfg, symbol: str, day: dt.date, drop_xofi: bool):
    grid_dir = cfg.path("grid_dir")
    grid = load_day(grid_dir, symbol, day)
    if grid is None:
        return None, None
    cross = None
    if not drop_xofi:
        other = [s for s in cfg.symbols if s != symbol]
        cross = load_day(grid_dir, other[0], day) if other else None
        if cross is None or cross.height != grid.height:
            return None, None  # keep the family complete: skip incomplete days
    return grid, cross


def sample_day(symbol: str, day: dt.date, drop_xofi: bool) -> np.ndarray | None:
    """Thinned factor rows from one training day, for fitting the scaler."""
    cfg = load_config()
    grid, cross = _load_pair(cfg, symbol, day, drop_xofi)
    if grid is None:
        return None
    xs, _, _ = day_blocks(
        grid, cross, cfg.bucket_ms, cfg.horizons_ms,
        cfg["evaluation"].get("block_ms", 4 * 3_600_000), _names(drop_xofi),
    )
    if not xs:
        return None
    return np.vstack([x[::SUBSAMPLE_STRIDE] for x in xs])


def stats_day(
    symbol: str, day: dt.date, drop_xofi: bool, scaler_path: str, placebo_lag: int = 0
):
    """Per-block sufficient statistics for one day.

    Factor scaling is frozen using training days before measuring block IC.
    """
    cfg = load_config()
    grid, cross = _load_pair(cfg, symbol, day, drop_xofi)
    if grid is None:
        return None
    scaler = FactorScaler.load(Path(scaler_path))
    placebo = None
    if placebo_lag:
        if day + dt.timedelta(days=placebo_lag) > cfg.dates()[-1]:
            return None
        placebo = load_day(cfg.path("grid_dir"), symbol, day + dt.timedelta(days=placebo_lag))
        if placebo is None or placebo.height != grid.height:
            return None
    xs, ys, ids = day_blocks(
        grid, cross, cfg.bucket_ms, cfg.horizons_ms,
        cfg["evaluation"].get("block_ms", 4 * 3_600_000), _names(drop_xofi),
        placebo=placebo,
    )
    out = []
    for x, y, bid in zip(xs, ys, ids):
        out.append(
            (day.isoformat(), bid, cfg.split_of(day),
             BlockStats.from_arrays(scaler.transform(x), y))
        )
    return out


def _run(fn, jobs, workers, label):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        # Combine results in calendar order, independent of worker scheduling.
        for i, fut in enumerate(futs, 1):
            r = fut.result()
            if r is not None:
                results.append(r)
            if i % 25 == 0:
                print(f"  {label}: {i}/{len(jobs)}", flush=True)
    return results


def default_output(lag: int) -> str:
    if not lag:
        return "reports/full"
    return "reports/placebo" if lag == 7 else f"reports/placebo_lag{lag}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--drop-xofi", action="store_true",
                    help="run without the cross-asset family (pilot use only)")
    ap.add_argument("--placebo-lag", type=int, default=0,
                    help="pair each day's factors with the labels of the day this "
                         "many days later; a clean pipeline must give IC ~ 0")
    ap.add_argument("--out", help="override the result directory for this run")
    args = ap.parse_args()

    cfg = load_config()
    if not 0 <= args.placebo_lag < len(cfg.dates()):
        ap.error("lag must be nonnegative and shorter than the sample")
    out_dir = Path(cfg.root) / (args.out or default_output(args.placebo_lag))
    out_dir.mkdir(parents=True, exist_ok=True)
    names = _names(args.drop_xofi)

    grid_dir = cfg.path("grid_dir")
    days = [
        d for d in cfg.dates()
        if (grid_dir / args.symbol / f"{args.symbol}-grid-{d.isoformat()}.parquet").exists()
    ]
    train_days = [d for d in days if cfg.split_of(d) == "train"]
    print(f"{len(days)} days available ({len(train_days)} train), {len(names)} factors")
    if len(days) != len(cfg.dates()):
        raise ValueError("incomplete sample. Build all configured grids before evaluation")
    if not train_days:
        print("no training days present yet")
        return 1

    # -- pass 1: scaler on the training split only -------------------------
    print("fitting scaler on training split")
    samples = _run(sample_day, [(args.symbol, d, args.drop_xofi) for d in train_days],
                   args.workers, "scaler")
    if len(samples) != len(train_days):
        raise ValueError("missing training day, secondary grid, or usable training blocks")
    scaler = fit_scaler(np.vstack(samples), names)
    scaler_path = out_dir / f"scaler_{args.symbol}.npz"
    scaler.save(scaler_path)
    print(f"  scaler fitted on {sum(s.shape[0] for s in samples):,} thinned rows")

    # -- pass 2: block statistics -----------------------------------------
    print("computing block statistics")
    per_day = _run(stats_day,
                   [(args.symbol, d, args.drop_xofi, str(scaler_path), args.placebo_lag)
                    for d in days],
                   args.workers, "blocks")
    if len(per_day) != len(days) - args.placebo_lag or not all(per_day):
        raise ValueError("missing required cross-market or placebo day")
    flat = sorted((b for day in per_day for b in day), key=lambda r: (r[0], r[1]))
    if not flat:
        print("no usable blocks")
        return 1
    blocks = [r[3] for r in flat]
    meta = pl.DataFrame(
        {"day": [r[0] for r in flat], "block": [r[1] for r in flat],
         "split": [r[2] for r in flat]}
    )
    print(f"  {len(blocks)} purged blocks, {int(blocks[0].n[0,0]):,} obs in the first")

    # -- pass 3: combine ---------------------------------------------------
    results = combine(blocks, names, cfg.horizons_ms)
    res_df = pl.DataFrame([r.as_dict() for r in results])

    # Summaries for each split. The display below selects by pooled t.
    split_rows = []
    for split in ("train", "valid", "test"):
        idx = [i for i, r in enumerate(flat) if r[2] == split]
        if len(idx) < 20:
            continue
        for r in combine([blocks[i] for i in idx], names, cfg.horizons_ms):
            split_rows.append({"split": split, "n_blocks_split": len(idx),
                               **r.as_dict()})
    if split_rows:
        pl.DataFrame(split_rows).write_csv(out_dir / f"ic_by_split_{args.symbol}.csv")

    ics = np.stack([b.ic() for b in blocks])          # (B, n_fac, n_hor)
    np.savez_compressed(
        out_dir / f"block_ic_{args.symbol}.npz",
        ics=ics,
        # Fixed-width unicode, not object dtype, so the archive can be reloaded
        # with allow_pickle=False.
        factors=np.array(names, dtype="U24"),
        horizons=np.array(cfg.horizons_ms),
        day=meta["day"].to_numpy().astype("U10"),
        block=meta["block"].to_numpy(),
        split=meta["split"].to_numpy().astype("U8"),
    )
    res_df.sort("t_block", descending=True).write_csv(out_dir / f"ic_{args.symbol}.csv")

    if split_rows:
        sd = pl.DataFrame(split_rows)
        best = res_df.sort("t_block", descending=True).row(0, named=True)
        print()
        print(f"split summary for the highest pooled block t: {best['factor']} @ {best['horizon_ms']}ms")
        print(f"  {'split':>8} {'blocks':>8} {'IC':>9} {'beta_bps':>10} {'t_block':>9}")
        print(f"  {'pooled':>8} {len(blocks):>8} {best['ic_mean']:>9.4f} "
              f"{best['beta_bps']:>10.4f} {best['t_block']:>9.1f}")
        for split in ("train", "valid", "test"):
            r = sd.filter((pl.col("split") == split)
                          & (pl.col("factor") == best["factor"])
                          & (pl.col("horizon_ms") == best["horizon_ms"]))
            if r.height:
                r = r.row(0, named=True)
                print(f"  {split:>8} {r['n_blocks_split']:>8} {r['ic_mean']:>9.4f} "
                      f"{r['beta_bps']:>10.4f} {r['t_block']:>9.1f}")

    print()
    print(f"total observations: {res_df['n_obs'].max():,}")
    print(f"median |t_naive| / |t_block| inflation: {res_df['inflation'].median():.1f}x")
    print()
    print("top 12 by block t-statistic (uncorrected):")
    top = res_df.sort("t_block", descending=True).head(12)
    with pl.Config(tbl_rows=15, tbl_width_chars=140):
        print(top.select(["factor", "horizon_ms", "ic_mean", "beta_bps",
                          "t_block", "t_naive", "inflation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
