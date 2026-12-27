#!/usr/bin/env python
"""Daily taker settlement, fixed training selection and family diagnostics."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy import stats as st  # noqa: E402

from hfalpha.config import load_config  # noqa: E402
from hfalpha.evaluation.multiple_testing import (  # noqa: E402
    deflated_sharpe_ratio,
    hansen_spa,
    probability_of_backtest_overfitting,
    romano_wolf,
)
from hfalpha.backtest.execution import execute_day, execution_book
from hfalpha.backtest.selection import breakeven as balanced_fees, evaluate_fixed
from hfalpha.evaluation.panel import FACTOR_NAMES, load_day, trading_masks  # noqa: E402
from hfalpha.features.factors import build_factors  # noqa: E402
from hfalpha.features.scaler import FactorScaler  # noqa: E402
from hfalpha.labels import micro_price  # noqa: E402

THRESHOLDS = (1.0, 2.0, 3.0)   # in factor standard deviations


def _names(drop_xofi: bool) -> list[str]:
    """Fallback only; the authoritative list is the one the scaler was fitted on."""
    return [n for n in FACTOR_NAMES if not (drop_xofi and n.startswith("xofi"))]


def _scaler_names(scaler_path: Path, drop_xofi: bool) -> list[str]:
    if scaler_path.exists():
        return list(FactorScaler.load(scaler_path).names)
    return _names(drop_xofi)


def strategy_names(factors: list[str]) -> list[str]:
    return [f"{f}@{t:g}sd" for t in THRESHOLDS for f in factors]


def day_strategy_blocks(
    symbol: str, day: dt.date, drop_xofi: bool, scaler_path: str, latency: int
):
    """Per-block gross PnL, turnover and spread cost for every strategy."""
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
    bucket_ms = cfg.bucket_ms
    block_len = cfg["evaluation"]["block_ms"] // bucket_ms

    bid = grid["bid_px"].to_numpy().astype(np.float64)
    ask = grid["ask_px"].to_numpy().astype(np.float64)
    micro = micro_price(bid, ask,
                        grid["bid_qty"].to_numpy(), grid["ask_qty"].to_numpy())
    grid = grid.with_columns(pl.Series("micro_px", micro))

    fac = build_factors(grid, bucket_ms, cross=cross)
    X = scaler.transform(fac.select(names).to_numpy().astype(np.float64))

    quoted, ready = trading_masks(grid, cross, bucket_ms)
    ready &= np.isfinite(X).all(axis=1)
    bid, ask, _, _, mark = execution_book(grid)
    edges = np.arange(0, len(X), block_len)
    out_gross, out_turn, out_spread = [], [], []
    # Bound peak memory on a full 864,000-row day.
    for threshold in THRESHOLDS:
        for start in range(0, X.shape[1], 8):
            target = np.clip(X[:, start:start+8] / threshold, -1.0, 1.0)
            ledger = execute_day(target, mark, bid, ask, latency=latency,
                                 observable=quoted, ready=ready)
            out_gross.append(np.add.reduceat(ledger.gross, edges, axis=0))
            out_turn.append(np.add.reduceat(ledger.turnover, edges, axis=0))
            out_spread.append(np.add.reduceat(ledger.spread, edges, axis=0))
            del ledger

    return (
        day.isoformat(),
        cfg.split_of(day),
        np.hstack(out_gross),
        np.hstack(out_turn),
        np.hstack(out_spread),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--in", dest="indir", default="reports/full")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--drop-xofi", action="store_true")
    ap.add_argument("--latency-buckets", type=int, default=None,
                    help="override the taker latency in grid buckets")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--out", help="separate results directory for a latency scenario")
    args = ap.parse_args()

    cfg = load_config()
    if args.latency_buckets is None:
        ms = cfg["backtest"]["default_latency_ms"]
        if ms % cfg.bucket_ms:
            ap.error("default_latency_ms must be a multiple of bucket_ms")
        args.latency_buckets = ms // cfg.bucket_ms
    if not 0 <= args.latency_buckets < 86_400_000 // cfg.bucket_ms:
        ap.error("latency must be nonnegative and shorter than a day")
    indir = Path(cfg.root) / args.indir
    scaler_path = indir / f"scaler_{args.symbol}.npz"
    if not scaler_path.exists():
        print(f"missing {scaler_path}; run 02_factor_eval.py first")
        return 1

    if args.out:
        indir = Path(cfg.root) / args.out
        indir.mkdir(parents=True, exist_ok=True)
    grid_dir = cfg.path("grid_dir")
    days = [d for d in cfg.dates()
            if (grid_dir / args.symbol /
                f"{args.symbol}-grid-{d.isoformat()}.parquet").exists()]
    factors = _scaler_names(scaler_path, args.drop_xofi)
    if args.drop_xofi and any(n.startswith("xofi") for n in factors):
        ap.error("fit a matching scaler with --drop-xofi in stage 02 first")
    snames = strategy_names(factors)
    print(f"{len(days)} days, {len(snames)} strategies "
          f"({len(factors)} factors x {len(THRESHOLDS)} thresholds), "
          f"latency {args.latency_buckets * cfg.bucket_ms} ms")

    jobs = [(args.symbol, d, args.drop_xofi, str(scaler_path), args.latency_buckets)
            for d in days]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(day_strategy_blocks, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r is not None:
                rows.append(r)
            if i % 40 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    rows.sort(key=lambda r: r[0])
    if [r[0] for r in rows] != [d.isoformat() for d in cfg.dates()]:
        raise ValueError("incomplete daily grid coverage for taker backtest")
    gross = np.vstack([r[2] for r in rows])
    turn = np.vstack([r[3] for r in rows])
    spread = np.vstack([r[4] for r in rows])
    day_of = np.concatenate([[r[0]] * r[2].shape[0] for r in rows])
    split_of = np.concatenate([[r[1]] * r[2].shape[0] for r in rows])
    b, n_strat = gross.shape
    print(f"  {b} blocks x {n_strat} strategies")

    inst = cfg.instrument(args.symbol)
    daily = [np.stack([row[j].sum(0) for row in rows]) for j in (2, 4, 3)]
    days = np.array([row[0] for row in rows])
    splits = np.array([row[1] for row in rows])
    entries, summary = evaluate_fixed(
        *daily, snames, days, splits, inst.fee_taker_bps,
        args.latency_buckets * cfg.bucket_ms,
    )
    pl.DataFrame(entries).write_csv(indir / f"daily_{args.symbol}.csv")
    selected = pl.DataFrame(summary)
    selected.write_csv(indir / f"fixed_{args.symbol}.csv")
    print(selected.select("rule", "split", "n_days", "breakeven_fee_bps", "net_bps_per_day"))

    def net(fee: float) -> np.ndarray:
        return gross - spread - fee * turn

    # ---- break-even fee per strategy -------------------------------------
    tot_turn = turn.sum(0)
    breakeven = np.divide(
        gross.sum(0) - spread.sum(0), tot_turn,
        out=np.full(n_strat, np.nan), where=tot_turn > 0,
    )
    tbl = pl.DataFrame({
        "strategy": snames,
        "gross_bps_per_day": gross.sum(0) / len(rows),
        "spread_bps_per_day": spread.sum(0) / len(rows),
        "turnover_per_day": turn.sum(0) / len(rows),
        "breakeven_fee_bps": breakeven,
    }).with_columns(pl.col("breakeven_fee_bps").fill_nan(None)).sort(
        "breakeven_fee_bps", descending=True, nulls_last=True
    )
    tbl.write_csv(indir / f"breakeven_{args.symbol}.csv")

    # Break-even on each split separately.  Cost is linear in the fee, so this
    # needs no extra pass over the data -- only a mask.
    split_rows = []
    for split in ("train", "valid", "test"):
        m = split_of == split
        if not m.any():
            continue
        g, s, t = daily
        selected_days = splits == split
        be_ = balanced_fees(g[selected_days], s[selected_days], t[selected_days])
        for name, v in zip(snames, be_):
            split_rows.append({"split": split, "n_blocks": int(m.sum()),
                               "strategy": name, "breakeven_fee_bps": float(v)})
    if split_rows:
        sd = pl.DataFrame(split_rows)
        sd.write_csv(indir / f"breakeven_by_split_{args.symbol}.csv")
    print("Full-sample break-even fees are descriptive. See fixed_* for held-out results.")

    # ---- corrections applied where they bind -----------------------------
    for fee, tag in ((0.0, "zero fee"),
                     (inst.fee_taker_bps, f"taker scenario {inst.fee_taker_bps:g} bp")):
        pnl = net(fee)
        keep = np.isfinite(pnl).all(0) & (pnl.std(0, ddof=1) > 0)
        pnl_k = pnl[:, keep]
        names_k = [s for s, k in zip(snames, keep) if k]
        if len(rows) < 20 or b < 32 or len(names_k) < 2:
            print("Insufficient blocks or varying strategies for family diagnostics")
            continue
        print(f"\n=== multiple testing on NET PnL, {tag} "
              f"({pnl_k.shape[1]} strategies) ===")
        # One-sided: a strategy that loses money significantly is not a
        # discovery.  With the two-sided default every strategy "survives" at a
        # 2 bp fee, because they are all significantly *negative*.
        _, p_rw = romano_wolf(pnl_k, n_reps=args.reps, mean_block=cfg["evaluation"]["boot_mean_block"],
                              two_sided=False, seed=0)
        spa = hansen_spa(pnl_k, n_reps=args.reps, mean_block=cfg["evaluation"]["boot_mean_block"], seed=0)
        pbo = probability_of_backtest_overfitting(pnl_k, n_splits=16, seed=0)
        t = pnl_k.mean(0) / (pnl_k.std(0, ddof=1) / np.sqrt(b))
        print(f"  positive mean net PnL              : "
              f"{int((pnl_k.mean(0) > 0).sum())} / {pnl_k.shape[1]}")
        print(f"  naive block t above 1.96           : {int((t > 1.96).sum())}")
        print(f"  surviving Romano-Wolf FWER at 5%   : {int((p_rw <= 0.05).sum())}")
        print(f"  Hansen SPA p (best of family)      : {spa['p_spa_c']:.4f}")
        print(f"  CSCV probability of overfitting    : {pbo['pbo']:.3f}")

        best = int(np.argmax(pnl_k.mean(0)))
        col = pnl_k[:, best]
        sr = float(col.mean() / col.std(ddof=1))
        sr_all = pnl_k.mean(0) / pnl_k.std(0, ddof=1)
        dsr = deflated_sharpe_ratio(
            sharpe=sr, n_obs=b, skew=float(st.skew(col)),
            kurtosis=float(st.kurtosis(col, fisher=False)),
            n_trials=pnl_k.shape[1], var_sharpe=float(np.var(sr_all, ddof=1)),
        )
        print(f"  best strategy: {names_k[best]}")
        print(f"    per-block Sharpe {sr:+.4f} vs expected max under the null "
              f"{dsr['expected_max_sharpe_null']:+.4f}")
        print(f"    deflated Sharpe ratio: {dsr['dsr']:.3f}")
        print("    (conservative: DSR's null variance is taken from the "
              "dispersion of\n     Sharpe across trials, which here reflects "
              "genuine differences in\n     turnover between strategies rather "
              "than sampling noise alone)")

    np.savez_compressed(
        indir / f"strategy_blocks_{args.symbol}.npz",
        gross=gross, turnover=turn, spread=spread,
        strategies=np.array(snames, dtype="U32"),
        day=day_of.astype("U10"), split=split_of.astype("U8"),
        latency_buckets=args.latency_buckets,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
