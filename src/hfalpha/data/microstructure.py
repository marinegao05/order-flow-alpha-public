"""Event-level microstructure primitives.

These operate on the raw ``bookTicker`` event stream *before* any time
bucketing.  Aggregating first and differencing afterwards is the usual mistake:
order-flow imbalance is a sum over individual book events, and computing it
from 100 ms snapshots discards every update that was added and cancelled
inside the bucket.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "order_flow_imbalance",
    "step_integral",
    "eval_step_integral",
    "time_weighted_bucket_mean",
    "bucket_last",
    "forward_fill",
]


def order_flow_imbalance(
    bid_px: np.ndarray,
    bid_qty: np.ndarray,
    ask_px: np.ndarray,
    ask_qty: np.ndarray,
) -> np.ndarray:
    r"""Best-level order-flow imbalance, one value per book event.

    Cont, Kukanov & Stoikov (2014), *The Price Impact of Order Book Events*:

    .. math::
        e_n = \mathbb{1}_{\{P^b_n \ge P^b_{n-1}\}} q^b_n
            - \mathbb{1}_{\{P^b_n \le P^b_{n-1}\}} q^b_{n-1}
            - \mathbb{1}_{\{P^a_n \le P^a_{n-1}\}} q^a_n
            + \mathbb{1}_{\{P^a_n \ge P^a_{n-1}\}} q^a_{n-1}

    The construction is deliberately sign-agnostic about *why* the book moved:
    a bid stepping up contributes its full new size (aggressive liquidity
    supply), a bid stepping down subtracts the size that vanished (cancel or
    consumption), and a bid holding its price contributes only the size delta.
    The ask side enters with the opposite sign.  ``e_n`` is therefore a signed
    quantity in base units whose sum over an interval is the net pressure that
    the book applied to the mid-price.

    ``e_0`` is defined as 0 since no predecessor state exists.
    """
    bid_px = np.asarray(bid_px, dtype=np.float64)
    ask_px = np.asarray(ask_px, dtype=np.float64)
    bid_qty = np.asarray(bid_qty, dtype=np.float64)
    ask_qty = np.asarray(ask_qty, dtype=np.float64)

    e = np.zeros(bid_px.shape[0], dtype=np.float64)
    if bid_px.shape[0] < 2:
        return e

    pb, pb_prev = bid_px[1:], bid_px[:-1]
    pa, pa_prev = ask_px[1:], ask_px[:-1]
    qb, qb_prev = bid_qty[1:], bid_qty[:-1]
    qa, qa_prev = ask_qty[1:], ask_qty[:-1]

    e[1:] = (
        np.where(pb >= pb_prev, qb, 0.0)
        - np.where(pb <= pb_prev, qb_prev, 0.0)
        - np.where(pa <= pa_prev, qa, 0.0)
        + np.where(pa >= pa_prev, qa_prev, 0.0)
    )
    return e


def step_integral(ts: np.ndarray, value: np.ndarray) -> np.ndarray:
    r"""Cumulative time-integral of a right-continuous step path.

    ``value[i]`` prevails on :math:`[ts_i, ts_{i+1})`, so

    .. math:: J_i = \int_{ts_0}^{ts_i} v(s)\,\mathrm{d}s
             = \sum_{k<i} v_k (ts_{k+1} - ts_k).

    Repeated timestamps contribute zero width, which correctly makes the last
    state written within a millisecond the one that prevails.
    """
    ts = np.asarray(ts, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    if ts.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.empty(ts.shape[0], dtype=np.float64)
    out[0] = 0.0
    if ts.shape[0] > 1:
        np.cumsum(value[:-1] * np.diff(ts), out=out[1:])
    return out


def eval_step_integral(
    ts: np.ndarray, value: np.ndarray, integral: np.ndarray, at: np.ndarray
) -> np.ndarray:
    """Evaluate the step integral at arbitrary times ``at`` (exact, not interpolated)."""
    ts = np.asarray(ts, dtype=np.float64)
    at = np.asarray(at, dtype=np.float64)
    i = np.searchsorted(ts, at, side="right") - 1
    np.clip(i, 0, ts.shape[0] - 1, out=i)
    return integral[i] + value[i] * (at - ts[i])


def time_weighted_bucket_mean(
    ts: np.ndarray, value: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Time-weighted mean of a step path over consecutive buckets.

    Preferred over "last value in bucket" for state variables such as queue
    imbalance: the book can sit at an extreme imbalance for 99 ms and revert in
    the final millisecond, and a closing snapshot would report the reversion
    while a time-weighted mean reports the pressure that actually prevailed.

    Only within-bucket information is used, so the result is known at the
    bucket close and introduces no look-ahead.
    """
    ts = np.asarray(ts, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    if ts.shape[0] == 0:
        return np.full(edges.shape[0] - 1, np.nan)
    J = step_integral(ts, value)
    F = eval_step_integral(ts, value, J, edges)
    return np.diff(F) / np.diff(edges)


def bucket_last(
    bucket_idx: np.ndarray, value: np.ndarray, n_buckets: int
) -> np.ndarray:
    """Last observation within each bucket; empty buckets become NaN.

    ``bucket_idx`` must be non-decreasing, which lets the run boundaries be
    read off with a single diff instead of relying on the (formally
    unspecified) last-write-wins behaviour of duplicate fancy-index assignment.
    """
    out = np.full(n_buckets, np.nan, dtype=np.float64)
    if bucket_idx.shape[0] == 0:
        return out
    last_pos = np.append(np.flatnonzero(np.diff(bucket_idx)), bucket_idx.shape[0] - 1)
    out[bucket_idx[last_pos]] = np.asarray(value, dtype=np.float64)[last_pos]
    return out


def forward_fill(a: np.ndarray) -> np.ndarray:
    """Carry the last observation forward; leading NaNs are back-filled."""
    a = np.asarray(a, dtype=np.float64).copy()
    valid = ~np.isnan(a)
    if not valid.any():
        return a
    idx = np.where(valid, np.arange(a.shape[0]), 0)
    np.maximum.accumulate(idx, out=idx)
    a = a[idx]
    first = int(np.argmax(valid))
    if first:
        a[:first] = a[first]
    return a
