#!/usr/bin/env python
"""Stage 8: is the relationship a property of the sample, or of its tails?

Compare OLS, Huber and Theil-Sen slopes, then refit OLS on trimmed
subsamples. Selecting on both the factor and the return changes the target
population. This is a sensitivity check on tail observations. No conditional
median or trading profitability is inferred from any of these slopes.

``tail_share`` -- the share of the OLS cross-product contributed by the extreme
1% of the factor -- is reported against a **bivariate-normal benchmark**,
because the cross-product is quadratic in leverage and even Gaussian data
concentrates far more than 1% of it in that tail.  Without the benchmark the
raw number is uninterpretable.

Rows are thinned to one bucket in ``--stride`` (30 s by default). Some
horizons still overlap, and the estimates are descriptive.

    python scripts/08_robustness.py --symbol BTCUSDT --in reports/full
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
from scipy import stats as st  # noqa: E402

from hfalpha.config import load_config  # noqa: E402
from hfalpha.evaluation.panel import day_blocks, load_day  # noqa: E402
from hfalpha.evaluation.robust import (  # noqa: E402
    gaussian_tail_share,
    huber_slope,
    ols_slope,
    tail_dependence_share,
    theil_sen_slope,
    trimmed_slope_profile,
)
from hfalpha.features.scaler import FactorScaler  # noqa: E402


def day_sample(symbol: str, day: dt.date, scaler_path: str, stride: int):
    """Thinned, scaled factor and label rows for one day."""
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
    X = np.vstack([scaler.transform(x)[::stride] for x in xs])
    Y = np.vstack([y[::stride] for y in ys])
    return X.astype(np.float32), Y.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--in", dest="indir", default="reports/full")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--stride", type=int, default=300,
                    help="keep one bucket in this many (300 = every 30 s)")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    indir = Path(cfg.root) / args.indir
    scaler_path = indir / f"scaler_{args.symbol}.npz"
    if not scaler_path.exists():
        print(f"missing {scaler_path}; run 02_factor_eval.py first")
        return 1
    names = list(FactorScaler.load(scaler_path).names)
    horizons = cfg.horizons_ms

    grid_dir = cfg.path("grid_dir")
    days = [d for d in cfg.dates()
            if (grid_dir / args.symbol /
                f"{args.symbol}-grid-{d.isoformat()}.parquet").exists()]
    print(f"{len(days)} days, keeping one bucket in {args.stride}")

    parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(day_sample, args.symbol, d, str(scaler_path), args.stride)
                for d in days]
        # Combine results in calendar order, independent of worker scheduling.
        for i, fut in enumerate(futs, 1):
            r = fut.result()
            if r is not None:
                parts.append(r)
            if i % 60 == 0:
                print(f"  {i}/{len(days)}", flush=True)
    X = np.vstack([p[0] for p in parts]).astype(np.float64)
    Y = np.vstack([p[1] for p in parts]).astype(np.float64)
    print(f"  pooled subsample: {X.shape[0]:,} rows x {X.shape[1]} factors")

    print("\nForward return distribution")
    print(f"  {'horizon':>8} {'|y| < 0.01bp':>13} {'median':>10} {'mean':>10} "
          f"{'sd':>8} {'kurtosis':>9}")
    for i, h in enumerate(horizons):
        y = Y[:, i]
        y = y[np.isfinite(y)]
        print(f"  {h:>8} {np.mean(np.abs(y) < 0.01):>13.1%} "
              f"{np.median(y):>10.4f} {y.mean():>10.4f} {y.std():>8.4f} "
              f"{float(st.kurtosis(y, fisher=False)):>9.1f}")

    ic = pl.read_csv(indir / f"ic_{args.symbol}.csv")
    pairs = [(r["factor"], r["horizon_ms"]) for r in
             ic.sort("t_block", descending=True).head(args.top).iter_rows(named=True)]
    for base in sorted({n.split("_")[0] for n in names}):
        cand = (f"{base}_1000ms", 1000)
        if cand[0] in names and cand not in pairs:
            pairs.append(cand)
    beta2 = {(r["factor"], r["horizon_ms"]): r["beta_bps"]
             for r in ic.iter_rows(named=True)}

    rows = []
    for fac, h in pairs:
        j, hi = names.index(fac), horizons.index(h)
        x, y = X[:, j], Y[:, hi]
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        base = ols_slope(x, y)
        hub = huber_slope(x, y)
        prof = {p["trim_q"]: p for p in
                trimmed_slope_profile(x, y, (0.0, 0.001, 0.01, 0.05))}
        tail = tail_dependence_share(x, y, q=0.99)
        rho = float(np.corrcoef(x, y)[0, 1])
        rows.append({
            "factor": fac, "horizon_ms": h,
            "ols_bps": base,
            "huber_bps": hub["slope"],
            "theilsen_bps": theil_sen_slope(x, y, max_pairs=200_000, seed=0),
            "trim_0.1pct": prof[0.001]["retained_slope"],
            "trim_1pct": prof[0.01]["retained_slope"],
            "trim_5pct": prof[0.05]["retained_slope"],
            "yvar_kept_1pct": prof[0.01]["retained_y_var"],
            "tail_share_1pct": tail["tail_share"],
            "gauss_benchmark": gaussian_tail_share(rho, q=0.99, seed=0),
            "ic": rho,
            "beta_bps_stage2": beta2.get((fac, h), np.nan),
        })

    tbl = pl.DataFrame(rows)
    tbl.write_csv(indir / f"robustness_{args.symbol}.csv")

    print("\nTHE TEST THAT MATTERS: does the least-squares slope survive "
          "losing its tails?")
    print("  retained slope after dropping the most extreme q of both variables")
    print(f"  {'factor':<16} {'hz':>6} {'OLS bp/sd':>10} {'-0.1%':>7} "
          f"{'-1%':>7} {'-5%':>7} {'y var kept':>11}")
    for r in rows:
        print(f"  {r['factor']:<16} {r['horizon_ms']:>6} {r['ols_bps']:>10.4f} "
              f"{r['trim_0.1pct']:>7.2f} {r['trim_1pct']:>7.2f} "
              f"{r['trim_5pct']:>7.2f} {r['yvar_kept_1pct']:>11.1%}")

    t1 = np.array([r["trim_1pct"] for r in rows], dtype=float)
    t5 = np.array([r["trim_5pct"] for r in rows], dtype=float)
    print(f"\n  retained slope, median: {np.nanmedian(t1):.2f} at 1% trimmed, "
          f"{np.nanmedian(t5):.2f} at 5% trimmed")

    print("\ntail concentration, against a bivariate-normal benchmark")
    print(f"  {'factor':<16} {'hz':>6} {'tail 1%':>9} {'Gaussian':>9} {'ratio':>7}")
    for r in rows:
        ratio = r["tail_share_1pct"] / r["gauss_benchmark"] \
            if r["gauss_benchmark"] else np.nan
        print(f"  {r['factor']:<16} {r['horizon_ms']:>6} "
              f"{r['tail_share_1pct']:>9.1%} {r['gauss_benchmark']:>9.1%} "
              f"{ratio:>7.1f}x")

    print("\nSlope estimates on the same subsample")
    print(f"  {'factor':<16} {'hz':>6} {'OLS (mean)':>11} {'Huber':>10} "
          f"{'TheilSen':>10}")
    for r in rows[:args.top]:
        print(f"  {r['factor']:<16} {r['horizon_ms']:>6} {r['ols_bps']:>11.4f} "
              f"{r['huber_bps']:>10.4f} {r['theilsen_bps']:>10.4f}")

    d = np.array([r["ols_bps"] / r["beta_bps_stage2"]
                  for r in rows if r["beta_bps_stage2"]], dtype=float)
    print(f"\n  cross-check, OLS here / beta_bps from stage 2: "
          f"median {np.nanmedian(d):.3f}")

    print()
    print("Trimming both variables changes the estimation sample.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
