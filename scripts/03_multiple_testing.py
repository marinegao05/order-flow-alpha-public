#!/usr/bin/env python
"""Stage 3: correct for the search, then date the decay of what survives.

Consumes the block-IC matrix written by ``02_factor_eval.py`` and answers three
questions in order:

1.  How many of the 240 hypotheses survive once the family is accounted for?
    Reported under FDR (Benjamini-Hochberg, Benjamini-Yekutieli) and under
    familywise error control (Romano-Wolf bootstrap stepdown), plus Hansen's
    SPA test for the single question of whether the *best* factor beats nothing.

2.  Is the selection itself informative, or would a different sample have
    produced a different winner?  Answered by the CSCV probability of backtest
    overfitting.

3.  For the survivors, when did they work?  Binary segmentation on each block-IC
    series, classical and bounded-influence, with bootstrap intervals on the
    break date.

    python scripts/03_multiple_testing.py --symbol BTCUSDT --in reports/full
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy import stats  # noqa: E402

from hfalpha.config import load_config  # noqa: E402
from hfalpha.evaluation.changepoint import detect_changepoints  # noqa: E402
from hfalpha.evaluation.ic import newey_west_tstat  # noqa: E402
from hfalpha.evaluation.multiple_testing import (  # noqa: E402
    benjamini_hochberg,
    benjamini_yekutieli,
    hansen_spa,
    probability_of_backtest_overfitting,
    romano_wolf,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--in", dest="indir", default="reports/full")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config()
    indir = Path(cfg.root) / args.indir
    z = np.load(indir / f"block_ic_{args.symbol}.npz", allow_pickle=False)
    # A run with no breaks must not reuse a prior run's dates.
    (indir / f"changepoints_{args.symbol}.csv").unlink(missing_ok=True)
    ics = z["ics"]                                   # (B, n_fac, n_hor)
    factors = [str(s) for s in z["factors"]]
    horizons = [int(h) for h in z["horizons"]]
    days = np.array([str(d) for d in z["day"]])
    splits = np.array([str(s) for s in z["split"]])

    b, n_fac, n_hor = ics.shape
    flat = ics.reshape(b, n_fac * n_hor)
    labels = [(f, h) for f in factors for h in horizons]
    k = flat.shape[1]
    print(f"{b} blocks x {k} hypotheses ({n_fac} factors x {n_hor} horizons)")
    print(f"blocks by split: "
          f"{ {s: int((splits == s).sum()) for s in sorted(set(splits))} }")

    # ---- marginal tests, with HAC standard errors ------------------------
    t = np.array([newey_west_tstat(flat[:, j])[0] for j in range(k)])
    p_raw = 2.0 * stats.norm.sf(np.abs(t))
    p_bh = benjamini_hochberg(p_raw)
    p_by = benjamini_yekutieli(p_raw)
    p_bonf = np.clip(p_raw * k, 0, 1)

    print("\nfitting Romano-Wolf stepdown ...")
    boot_block = float(cfg["evaluation"].get("boot_mean_block", 6))
    _, p_rw = romano_wolf(flat, n_reps=args.reps, mean_block=boot_block, seed=0)

    a = args.alpha
    print(f"\nsurvivors at alpha={a:g} out of {k} hypotheses")
    print(f"  uncorrected          : {int((p_raw  <= a).sum()):4d}")
    print(f"  Benjamini-Hochberg   : {int((p_bh   <= a).sum()):4d}")
    print(f"  Benjamini-Yekutieli  : {int((p_by   <= a).sum()):4d}")
    print(f"  Romano-Wolf (FWER)   : {int((p_rw   <= a).sum()):4d}")
    print(f"  Bonferroni (FWER)    : {int((p_bonf <= a).sum()):4d}")

    # ---- is the family as a whole better than nothing? -------------------
    spa = hansen_spa(flat, n_reps=args.reps, mean_block=boot_block, seed=0)
    print(f"\nHansen SPA (best of {k}): stat={spa['spa_stat']:.2f}  "
          f"p_c={spa['p_spa_c']:.4f}  [p_l={spa['p_spa_l']:.4f}, "
          f"p_u={spa['p_spa_u']:.4f}]")

    pbo = probability_of_backtest_overfitting(flat, n_splits=16, seed=0)
    print(f"CSCV probability of backtest overfitting: {pbo['pbo']:.3f} "
          f"(median logit {pbo['median_logit']:.2f}, "
          f"{pbo['n_partitions']} partitions)")

    res = pl.DataFrame({
        "factor": [f for f, _ in labels],
        "horizon_ms": [h for _, h in labels],
        "ic_mean": np.nanmean(flat, axis=0),
        "t_hac": t,
        "p_raw": p_raw,
        "p_bh": p_bh,
        "p_by": p_by,
        "p_rw": p_rw,
        "p_bonf": p_bonf,
    }).with_columns(pl.col("t_hac").abs().alias("abs_t")).sort(
        ["p_rw", "abs_t"], descending=[False, True]
    ).drop("abs_t")
    res.write_csv(indir / f"multiple_testing_{args.symbol}.csv")

    print("\ntop 10 after Romano-Wolf correction:")
    with pl.Config(tbl_rows=12, tbl_width_chars=130):
        print(res.head(10).select(
            ["factor", "horizon_ms", "ic_mean", "t_hac", "p_raw", "p_rw", "p_bonf"]
        ))

    # ---- when did the survivors work? ------------------------------------
    survivors = res.filter(pl.col("p_rw") <= a).head(6)
    if survivors.height == 0:
        print("\nno survivors to date")
        return 0

    # Estimate breaks on daily averages, as an exploratory diagnostic.
    uniq_days, day_inv = np.unique(days, return_inverse=True)
    n_days = uniq_days.shape[0]
    daily = np.full((n_days, k), np.nan)
    for j in range(k):
        s = np.bincount(day_inv, weights=np.nan_to_num(flat[:, j]), minlength=n_days)
        c = np.bincount(day_inv, weights=np.isfinite(flat[:, j]).astype(float),
                        minlength=n_days)
        daily[:, j] = np.divide(s, c, out=np.full(n_days, np.nan), where=c > 0)

    print(f"\nstructural breaks in the DAILY IC series of the top "
          f"{survivors.height} survivors ({n_days} days)")
    print("  reported only when the IC changes by >20% in relative terms; "
          "smaller\n  shifts are detectable here but not actionable")
    rows = []
    for r in survivors.iter_rows(named=True):
        j = labels.index((r["factor"], r["horizon_ms"]))
        series = daily[:, j]
        for robust in (False, True):
            cps = detect_changepoints(series, alpha=0.05, min_size=10,
                                      robust=robust, n_sim=300, seed=0,
                                      max_breaks=3)
            tag = "robust " if robust else "classic"
            material = [
                cp for cp in cps
                if abs(cp.mean_after - cp.mean_before)
                > 0.20 * max(abs(cp.mean_before), 1e-12)
            ]
            if not material:
                print(f"  {r['factor']:>14s} @{r['horizon_ms']:>6d}ms  {tag}: "
                      f"no material break; IC stable at "
                      f"{np.nanmean(series):.4f} over the whole sample "
                      f"({len(cps)} minor shift(s) detected)")
            for cp in material:
                lo = uniq_days[min(cp.ci_lo, n_days - 1)]
                hi = uniq_days[min(cp.ci_hi, n_days - 1)]
                print(f"  {r['factor']:>14s} @{r['horizon_ms']:>6d}ms  {tag}: "
                      f"break {uniq_days[cp.index]} [90% CI {lo} .. {hi}]  "
                      f"IC {cp.mean_before:+.4f} -> {cp.mean_after:+.4f} "
                      f"({(cp.mean_after / cp.mean_before - 1):+.0%})")
                rows.append({
                    "factor": r["factor"], "horizon_ms": r["horizon_ms"],
                    "estimator": tag.strip(), "break_day": uniq_days[cp.index],
                    "ci_lo_day": lo, "ci_hi_day": hi, "stat": cp.stat,
                    "ic_before": cp.mean_before, "ic_after": cp.mean_after,
                })
    if rows:
        pl.DataFrame(rows).write_csv(indir / f"changepoints_{args.symbol}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
