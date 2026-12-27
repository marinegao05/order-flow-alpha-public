"""Independent hypothetical FIFO quotes on the best level.

Only aggressive volume advances the queue. A price change cancels an
outstanding quote unless it is swept in the same bucket. Intrabucket
ordering, cancellations and competition from other orders are unobserved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "next_price_change",
    "passive_fill_index",
    "MakerResult",
    "simulate_passive_side",
]

BPS = 1e4


def next_price_change(px: np.ndarray) -> np.ndarray:
    """For each index, the next index at which ``px`` differs from ``px[i]``.

    Indices with no later change map to ``len(px)``.
    """
    px = np.asarray(px, dtype=np.float64)
    n = px.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    # The price path is piecewise constant, so every index in a run shares the
    # same answer: one past the end of its run.  Locating run ends once and
    # searching into them keeps this O(n log n) instead of a Python loop over
    # 8.6e5 buckets per day per side.
    ends = np.append(np.flatnonzero(px[1:] != px[:-1]), n - 1)
    return ends[np.searchsorted(ends, np.arange(n))] + 1


def passive_fill_index(
    queue_ahead: np.ndarray,
    aggressive_volume: np.ndarray,
    price_change_at: np.ndarray,
) -> np.ndarray:
    """Bucket at which an order posted in each bucket is filled, else -1.

    ``queue_ahead[t]`` is the displayed size the order queues behind,
    ``aggressive_volume[t]`` the volume that consumes that side during bucket
    ``t``, and ``price_change_at[t]`` the first bucket at which the quoted
    price differs.

    The order posted at ``t`` is filled at the first ``u > t`` with

        sum(aggressive_volume[t+1 .. u])  >  queue_ahead[t]

    which is a single search against the cumulative volume, and only counts if
    ``u <= price_change_at[t]`` -- being swept in the same bucket the price
    moves is a genuine fill, being cancelled out from under is not.

    The inequality is **strict**: consuming exactly the queue ahead clears the
    orders in front and stops there.  With a non-strict test an order joining
    an empty queue would fill on zero volume, which is the difference between
    modelling a fill and inventing one.
    """
    q = np.asarray(queue_ahead, dtype=np.float64)
    v = np.asarray(aggressive_volume, dtype=np.float64)
    n = q.shape[0]
    cum = np.concatenate(([0.0], np.cumsum(v)))     # cum[i] = volume before i

    # need cum[u+1] - cum[t+1] > q[t]  ->  smallest u with cum[u+1] > target.
    # `side="right"` also guarantees u > t, since cum is non-decreasing and
    # cum[t+1] <= target for every non-negative queue.
    target = cum[np.minimum(np.arange(n) + 1, n)] + q
    pos = np.searchsorted(cum, target, side="right")  # index into cum
    fill = pos - 1                                    # back to a bucket index

    ok = (fill > np.arange(n)) & (fill < n) & (fill <= price_change_at) & (q >= 0)
    return np.where(ok, fill, -1)


@dataclass
class MakerResult:
    """All fills and horizon-specific complete markouts.

    Each horizon has its own denominator. Its adverse selection is measured
    against mean quote edge on exactly the same set of marked fills.
    """

    side: str
    queue_fraction: float
    n_quotes: int
    n_fills: int
    fill_rate: float
    median_time_to_fill_ms: float
    edge_at_quote_bps: float
    pnl_bps: dict                  # horizon_ms -> mean PnL per fill
    adverse_bps: dict              # horizon_ms -> mean give-back per fill

    n_marked: dict
    edge_by_horizon: dict

    def as_dict(self) -> dict:
        return asdict(self)


def simulate_passive_side(
    side: str,
    quote_px: np.ndarray,
    queue_ahead: np.ndarray,
    aggressive_volume: np.ndarray,
    micro_px: np.ndarray,
    horizons_buckets: list[int],
    bucket_ms: int,
    quote_mask: np.ndarray | None = None,
    queue_fraction: float = 1.0,
    observable: np.ndarray | None = None,
) -> MakerResult:
    """Simulate always-on passive quoting on one side and measure the markout.

    ``quote_mask`` restricts quoting to buckets where a signal permits it, which
    is the whole point of the exercise: an order-flow signal is worth something
    to a maker if it lets them *decline* the fills that hurt.

    ``queue_fraction`` is the position in the queue, from 0 (front — filled by
    the very next trade) to 1 (back — filled only once the whole displayed size
    is consumed).  It is a free parameter and must be swept rather than fixed:
    at the back of the queue the only fills that ever arrive are the ones large
    enough to clear the entire level, which are precisely the informed sweeps,
    so assuming the worst queue position does not give a conservative estimate
    of adverse selection — it gives an unrepresentative one.

    Sign convention: PnL is from the maker's point of view, so a passive buy
    filled below fair value has positive edge at quote, and fair value falling
    afterwards makes the realised PnL smaller than that edge.
    """
    if side not in ("bid", "ask") or not 0 <= queue_fraction <= 1:
        raise ValueError("invalid side or queue fraction")
    if not horizons_buckets or min(horizons_buckets) < 1:
        raise ValueError("markouts require positive horizons")
    sign = 1.0 if side == "bid" else -1.0
    n = micro_px.shape[0]
    mask = np.ones(n, dtype=bool) if quote_mask is None else np.asarray(quote_mask, bool)

    change_at = next_price_change(quote_px)
    fill = passive_fill_index(
        np.asarray(queue_ahead, dtype=np.float64) * queue_fraction,
        aggressive_volume,
        change_at,
    )
    live = np.ones(n, dtype=bool) if observable is None else np.asarray(observable, bool)
    # Invalidate quotes crossing an outage, including the fill bucket.
    gaps = np.cumsum(np.r_[0, ~live], dtype=np.int64)
    mask = mask & live
    got = (fill >= 0) & mask & (gaps[fill + 1] == gaps[:-1])
    idx = np.flatnonzero(got)
    if idx.size == 0:
        return MakerResult(side, queue_fraction, int(mask.sum()), 0, 0.0,
                           np.nan, np.nan, {}, {}, {}, {})

    f = fill[idx]
    ref = micro_px[idx]
    edge = sign * (micro_px[idx] - quote_px[idx]) / ref * BPS
    mean_edge = float(np.mean(edge))

    pnl, adverse, counts, edges = {}, {}, {}, {}
    for k in horizons_buckets:
        h = k * bucket_ms
        ok = (f + k < n)
        complete = np.flatnonzero(ok)
        ok[complete] = gaps[f[complete] + k + 1] == gaps[f[complete] + 1]
        counts[h] = int(ok.sum())
        if not counts[h]:
            pnl[h] = adverse[h] = edges[h] = np.nan
            continue
        realised = sign * (micro_px[f[ok] + k] - quote_px[idx[ok]]) / ref[ok] * BPS
        edges[h] = float(edge[ok].mean())
        pnl[h] = float(realised.mean())
        adverse[h] = pnl[h] - edges[h]

    return MakerResult(
        side=side,
        queue_fraction=float(queue_fraction),
        n_quotes=int(mask.sum()),
        n_fills=int(idx.size),
        fill_rate=float(idx.size / max(mask.sum(), 1)),
        median_time_to_fill_ms=float(np.median(f - idx) * bucket_ms),
        edge_at_quote_bps=mean_edge,
        pnl_bps=pnl,
        adverse_bps=adverse,
        n_marked=counts,
        edge_by_horizon=edges,
    )
