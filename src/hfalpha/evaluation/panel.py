"""Assembling one day of gridded data into purged evaluation blocks.

The two rules enforced here are what keep the downstream inference honest.

**Common sample.**  Every one of the 240 hypotheses is evaluated on exactly the
same rows.  The multiple-testing procedures compare the joint distribution of
the family's statistics, and that comparison is meaningless if one factor was
measured on more observations than another.

**Purging.**  A label at bucket ``t`` looks ``k`` buckets ahead.  If a block
ends at ``T``, the labels of the last ``k`` buckets reach into the next block,
so the two blocks share information.  Dropping those ``k`` rows makes blocks
genuinely non-overlapping, which is the condition the batch-means standard
error relies on.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from ..features.factors import WARMUP_BUCKETS, build_factors, factor_grid, factor_name
from ..labels import add_labels, label_name

__all__ = ["FACTOR_NAMES", "day_blocks", "load_day", "stale_mask"]

FACTOR_NAMES = [factor_name(s, w) for s, w in factor_grid()]

# A bucket with no book update is normal -- nothing happened for 100 ms.  A
# *run* of them is a feed outage, and the grid's forward fill turns it into a
# stretch of perfectly flat market that never occurred.  On 2023-09-22 the
# BTCUSDT feed stops for four hours; forward filling produced 144,000 buckets
# of constant price, zero label variance, and an undefined IC that silently
# propagated NaNs through every bootstrap downstream.
MAX_STALE_MS = 5_000


def stale_mask(n_upd: np.ndarray, bucket_ms: int, max_stale_ms: int = MAX_STALE_MS
               ) -> np.ndarray:
    """True where the book has been stale for longer than ``max_stale_ms``.

    Marks every bucket of an over-long quiet run, not just the ones past the
    threshold, because the forward-filled price is equally fictitious at the
    start of the run as at the end.
    """
    empty = np.asarray(n_upd) == 0
    if not empty.any():
        return np.zeros(empty.shape[0], dtype=bool)
    limit = max(1, max_stale_ms // bucket_ms)
    padded = np.concatenate(([0], empty.view(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    out = np.zeros(empty.shape[0], dtype=bool)
    for start, stop in zip(edges[0::2], edges[1::2]):
        if stop - start >= limit:
            out[start:stop] = True
    return out


def observable_mask(n_upd, bucket_ms: int, max_stale_ms: int = MAX_STALE_MS):
    """Causal quote availability at each bucket close, including startup."""
    updates = np.asarray(n_upd) > 0
    idx = np.arange(len(updates))
    last = np.maximum.accumulate(np.where(updates, idx, -1))
    return (last >= 0) & ((idx - last) * bucket_ms < max_stale_ms)


# tsz uses a trailing 600 s trade-size benchmark inside a second 600 s sum.
# Use the full combined history for the common panel and both backtests.
HISTORY_BUCKETS = 2 * WARMUP_BUCKETS


def feature_ready(observed, warmup: int = HISTORY_BUCKETS):
    """Reset the trailing feature history after every detected outage."""
    idx = np.arange(len(observed))
    last_gap = np.maximum.accumulate(np.where(observed, -1, idx))
    return idx - last_gap > warmup


def trading_masks(grid, cross, bucket_ms: int):
    """Local execution availability and common signal availability."""
    local = observable_mask(grid["n_upd"].to_numpy(), bucket_ms)
    inputs = local
    if cross is not None:
        if not grid["ts"].equals(cross["ts"]):
            raise ValueError("cross-market grid clocks do not match")
        inputs = local & observable_mask(cross["n_upd"].to_numpy(), bucket_ms)
    execution = observable_mask(grid["exec_n_upd"].to_numpy(), bucket_ms)
    return execution & local, feature_ready(inputs)


def complete_windows(valid, horizon):
    """Require both endpoints and all intervening buckets to be valid."""
    n = len(valid)
    mask = np.zeros(n, dtype=bool)
    if horizon < n:
        bad = np.cumsum(np.r_[0, ~np.asarray(valid, bool)], dtype=np.int64)
        mask[:n-horizon] = bad[horizon + 1:] == bad[:n-horizon]
    return mask


def load_day(grid_dir: Path, symbol: str, day: dt.date) -> pl.DataFrame | None:
    p = grid_dir / symbol / f"{symbol}-grid-{day.isoformat()}.parquet"
    if not p.exists():
        return None
    frame = pl.read_parquet(p)
    if "exec_n_upd" not in frame.columns:
        raise ValueError(f"{p} has no execution book. Rebuild the v2 grid.")
    return frame


def day_blocks(
    grid: pl.DataFrame,
    cross: pl.DataFrame | None,
    bucket_ms: int,
    horizons_ms: list[int],
    block_ms: int,
    factor_names: list[str] | None = None,
    placebo: pl.DataFrame | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Return ``(X_blocks, Y_blocks, block_ids)`` for one day.

    ``X`` holds raw (unscaled) factors and ``Y`` the forward returns in bps.

    ``placebo`` swaps in the labels of a *different* day, aligned on the same
    time-of-day clock.  Any genuine predictive relationship is destroyed while
    every other property of the pipeline -- the factor construction, the
    warm-up, the purging, the block structure, the missing-data handling -- is
    left untouched.  If the placebo ICs are not indistinguishable from zero,
    something in the pipeline is leaking, and no amount of careful inference
    downstream would fix it.
    """
    names = factor_names or FACTOR_NAMES
    grid = add_labels(grid, horizons_ms, bucket_ms)
    fac = build_factors(grid, bucket_ms, cross=cross)

    label_src = grid
    if placebo is not None:
        if placebo.height != grid.height:
            raise ValueError("placebo day has a different number of buckets")
        label_src = add_labels(placebo, horizons_ms, bucket_ms)

    X = fac.select(names).to_numpy().astype(np.float64)
    Y = label_src.select(
        [label_name(h) for h in horizons_ms]
    ).to_numpy().astype(np.float64)

    n = X.shape[0]
    max_k = max(horizons_ms) // bucket_ms
    block_len = block_ms // bucket_ms

    valid = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    pos = np.arange(n)
    valid &= (pos % block_len) < (block_len - max_k)   # purge each block's tail
    # Offline filtering can reject a whole outage. Order execution only
    # uses trading_masks(), whose value at t never depends on later rows.
    inputs = ~stale_mask(grid["n_upd"].to_numpy(), bucket_ms)
    inputs &= observable_mask(grid["n_upd"].to_numpy(), bucket_ms)
    if cross is not None:
        if not grid["ts"].equals(cross["ts"]):
            raise ValueError("cross-market grid clocks do not match")
        inputs &= ~stale_mask(cross["n_upd"].to_numpy(), bucket_ms)
        inputs &= observable_mask(cross["n_upd"].to_numpy(), bucket_ms)
    valid &= feature_ready(inputs)
    label_ok = ~stale_mask(label_src["n_upd"].to_numpy(), bucket_ms)
    label_ok &= observable_mask(label_src["n_upd"].to_numpy(), bucket_ms)
    valid &= complete_windows(label_ok, max_k)

    block_id = pos // block_len
    xs, ys, ids = [], [], []
    for b in np.unique(block_id[valid]):
        m = valid & (block_id == b)
        if m.sum() < 1000:  # a block gutted by a feed outage carries no information
            continue
        xb, yb = X[m], Y[m]
        # A degenerate block would give an undefined IC, and a single NaN
        # poisons every bootstrap that consumes the block matrix, so it is
        # dropped here rather than patched downstream.
        if xb.var(axis=0).min() <= 0 or yb.var(axis=0).min() <= 0:
            continue
        xs.append(xb)
        ys.append(yb)
        ids.append(int(b))
    return xs, ys, ids
