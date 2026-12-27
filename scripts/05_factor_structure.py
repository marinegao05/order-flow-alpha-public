#!/usr/bin/env python
"""Stage 5: how many distinct signals are in the family?

Stage 2 reports an IC for each of 40 factors.  Several of them are near-copies
by construction -- ``lam`` is order flow over instantaneous depth while ``ofi``
is order flow over average depth, and ``dpth`` is a log transform of the ratio
``qi`` measures on a bounded scale -- so a table of forty similar ICs is
forty presentations of a smaller number of ideas.  This stage says how many.

One pass accumulates a factor-by-factor cross-product matrix per split; the
correlation
structure, the eigenvalue spectrum and every nested regression then follow in
closed form.

    python scripts/05_factor_structure.py --symbol BTCUSDT --in reports/full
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
from hfalpha.evaluation.panel import FACTOR_NAMES, day_blocks, load_day  # noqa: E402
from hfalpha.evaluation.structure import (  # noqa: E402
    Moments,
    effective_rank,
    greedy_forward_selection,
)
from hfalpha.features.scaler import FactorScaler  # noqa: E402


def _names(drop_xofi: bool) -> list[str]:
    """Fallback only; the authoritative list is the one the scaler was fitted on."""
    return [n for n in FACTOR_NAMES if not (drop_xofi and n.startswith("xofi"))]


def _scaler_names(scaler_path: Path, drop_xofi: bool) -> list[str]:
    if scaler_path.exists():
        return list(FactorScaler.load(scaler_path).names)
    return _names(drop_xofi)


def day_moments(symbol: str, day: dt.date, drop_xofi: bool, scaler_path: str):
    cfg = load_config()
    grid = load_day(cfg.path("grid_dir"), symbol, day)
    if grid is None:
        return None
    scaler = FactorScaler.load(Path(scaler_path))
    names = list(scaler.names)
    cross = None
    if any(n.startswith("xofi") for n in names):
        other = [s for s in cfg.symbols if s != symbol]
        cross = load_day(cfg.path("grid_dir"), other[0], day) if other else None
        if cross is None or cross.height != grid.height:
            return None
    xs, ys, _ = day_blocks(
        grid, cross, cfg.bucket_ms, cfg.horizons_ms,
        cfg["evaluation"]["block_ms"], names,
    )
    if not xs:
        return None
    total = None
    for x, y in zip(xs, ys):
        m = Moments.from_arrays(scaler.transform(x), y)
        total = m if total is None else total + m
    return cfg.split_of(day), total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--in", dest="indir", default="reports/full")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--drop-xofi", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    indir = Path(cfg.root) / args.indir
    scaler_path = indir / f"scaler_{args.symbol}.npz"
    grid_dir = cfg.path("grid_dir")
    days = [d for d in cfg.dates()
            if (grid_dir / args.symbol /
                f"{args.symbol}-grid-{d.isoformat()}.parquet").exists()]
    names = _scaler_names(scaler_path, args.drop_xofi)
    horizons = cfg.horizons_ms
    print(f"{len(days)} days, {len(names)} factors, {len(horizons)} horizons")

    by_split: dict[str, Moments] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(day_moments, args.symbol, d, args.drop_xofi,
                          str(scaler_path)) for d in days]
        # Combine results in calendar order, independent of worker scheduling.
        for i, fut in enumerate(futs, 1):
            r = fut.result()
            if r is None:
                continue
            split, m = r
            by_split[split] = m if split not in by_split else by_split[split] + m
            if i % 50 == 0:
                print(f"  {i}/{len(days)}", flush=True)

    pooled = None
    for m in by_split.values():
        pooled = m if pooled is None else pooled + m
    print(f"  pooled over {int(pooled.n):,} observations "
          f"({', '.join(f'{k}={int(v.n):,}' for k, v in sorted(by_split.items()))})")

    # ---- how collinear is the family? ------------------------------------
    corr = pooled.corr_xx()
    rank = effective_rank(corr)
    print(f"\ndimensionality of the {len(names)}-factor family")
    print(f"  participation ratio          : {rank['participation_ratio']:.2f}")
    print(f"  components for 95% of variance: {int(rank['n_for_95pct'])}")
    print(f"  share in the first component : {rank['top_eigenvalue_share']:.1%}")

    off = corr[~np.eye(len(names), dtype=bool)]
    print(f"  median |off-diagonal corr|   : {np.median(np.abs(off)):.3f}")
    print(f"  pairs with |corr| > 0.9      : "
          f"{int((np.abs(off) > 0.9).sum() // 2)} of {len(names)*(len(names)-1)//2}")

    pl.DataFrame(corr, schema=names).insert_column(
        0, pl.Series("factor", names)
    ).write_csv(indir / f"factor_corr_{args.symbol}.csv")

    # ---- how many of them actually add anything? -------------------------
    rows = []
    for hi, h in enumerate(horizons):
        path = greedy_forward_selection(pooled, hi, max_k=8)
        if not path:
            continue
        print(f"\ngreedy forward selection at the {h} ms horizon "
              f"(incremental R^2 once the earlier picks are in)")
        for p in path:
            name = names[p["factor_index"]]
            print(f"  {p['step']}. {name:<16s} cum R^2={p['cumulative_r2']:.5f}  "
                  f"(+{p['incremental_r2']:.5f})  cum |IC|={p['cumulative_ic']:.4f}")
            rows.append({"horizon_ms": h, **p, "factor": name})
        top = path[0]["cumulative_r2"]
        share = [p["cumulative_r2"] / path[-1]["cumulative_r2"] for p in path]
        k95 = int(np.searchsorted(share, 0.95) + 1)
        print(f"  -> {k95} factor(s) reach 95% of what all 8 achieve; "
              f"the single best explains {top / path[-1]['cumulative_r2']:.0%}")

    if rows:
        pl.DataFrame(rows).write_csv(indir / f"greedy_selection_{args.symbol}.csv")

    # ---- does the ordering survive out of sample? ------------------------
    if "train" in by_split and "valid" in by_split:
        hi = len(horizons) // 2
        tr = [names[p["factor_index"]]
              for p in greedy_forward_selection(by_split["train"], hi, max_k=5)]
        va = [names[p["factor_index"]]
              for p in greedy_forward_selection(by_split["valid"], hi, max_k=5)]
        print(f"\nstability of the selection at the {horizons[hi]} ms horizon")
        print(f"  train: {tr}")
        print(f"  valid: {va}")
        print(f"  overlap in the first 5: {len(set(tr) & set(va))}/5")

    np.savez_compressed(
        indir / f"structure_{args.symbol}.npz",
        corr=corr, factors=np.array(names, dtype="U24"),
        eigenvalues=np.linalg.eigvalsh(corr)[::-1],
        horizons=np.array(horizons),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
