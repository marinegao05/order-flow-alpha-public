"""One-day taker accounting shared by the CLI and the array API.

An order generated at the close of t can execute only at the close of t+d.
PnL is marked in log basis points. At trades we pay the signed distance
from the mark to the executable side of the book, plus fees on turnover.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def execution_book(grid):
    """Matching-time book. Never pass these columns to factor construction."""
    from ..labels import micro_price

    bid, ask, bq, aq = (grid[f"exec_{field}"].to_numpy().astype(float)
                        for field in ("bid_px", "ask_px", "bid_qty", "ask_qty"))
    return bid, ask, bq, aq, micro_price(bid, ask, bq, aq)


@dataclass
class Ledger:
    position: np.ndarray
    gross: np.ndarray
    turnover: np.ndarray
    spread: np.ndarray

    def net(self, fee_bps: float) -> np.ndarray:
        return self.gross - self.spread - self.turnover * fee_bps


def execute_day(
    target, mark, bid, ask, *, latency: int, observable=None, ready=None
) -> Ledger:
    """Evaluate a vector or matrix of target positions for one trading day.

    observable[t] permits execution at the local quote. ready[t] permits
    use of the signal (including its cross-market inputs). During an outage
    we hold the existing position. On recovery, clear it before re-entry.
    A scheduled close at the final bucket overrides any incoming signal.
    """
    target = np.asarray(target, dtype=float)
    mark, bid, ask = (np.asarray(x, dtype=float) for x in (mark, bid, ask))
    n = len(mark)
    if not isinstance(latency, (int, np.integer)) or latency < 0:
        raise ValueError("latency must be a nonnegative integer")
    if not n or target.ndim not in (1, 2) or target.shape[0] != n:
        raise ValueError("expected one or more targets per bucket")
    if any(x.shape != (n,) for x in (mark, bid, ask)):
        raise ValueError("quote dimensions differ")
    if not (np.isfinite(mark).all() and np.isfinite(bid).all() and np.isfinite(ask).all()
            and (bid > 0).all() and (bid <= mark).all() and (mark <= ask).all()):
        raise ValueError("expected finite positive quotes with bid <= mark <= ask")

    def mask(x):
        if x is None:
            return np.ones(n, dtype=bool)
        x = np.asarray(x, dtype=bool)
        if x.shape != (n,):
            raise ValueError("invalid availability mask")
        return x

    quoted = mask(observable)
    usable = mask(ready) & quoted
    # A delayed order may not bridge an invalid interval, even when the
    # first and last buckets of that interval both have usable prices.
    live = delayed_valid(usable, latency)
    pos = np.zeros_like(target)
    if latency < n:
        pos[latency:] = target[:n - latency]
    pos[~live] = 0
    pos[~np.isfinite(pos)] = 0
    pos[-1] = 0
    if not quoted.all():
        # Never trade at a missing quote or retroactively at the last good
        # quote. The first observable bucket after the outage liquidates.
        recovered = quoted[1:] & ~quoted[:-1]
        pos[np.flatnonzero(recovered) + 1] = 0
        last = np.maximum.accumulate(np.where(quoted, np.arange(n), -1))
        hold = (~quoted) & (last >= 0)
        pos[hold] = pos[last[hold]]
        if np.any(pos[-1] != 0):
            raise ValueError("open position without an executable day-end quote")

    delta = np.diff(pos, axis=0, prepend=np.zeros_like(pos[:1]))
    ret = np.diff(np.log(mark), append=np.log(mark[-1])) * 1e4
    buy = np.log(ask / mark) * 1e4
    sell = np.log(mark / bid) * 1e4
    if pos.ndim == 2:
        ret, buy, sell = ret[:, None], buy[:, None], sell[:, None]
    spread = np.maximum(delta, 0) * buy + np.maximum(-delta, 0) * sell
    return Ledger(pos, pos * ret, np.abs(delta), spread)


def delayed_valid(valid, latency: int) -> np.ndarray:
    """Require every bucket from signal observation through execution."""
    valid = np.asarray(valid, dtype=bool)
    if latency < 0:
        raise ValueError("latency must be nonnegative")
    out = np.zeros(len(valid), dtype=bool)
    if latency < len(valid):
        count = np.cumsum(np.r_[0, ~valid], dtype=np.int64)
        out[latency:] = count[latency + 1:] == count[:len(valid) - latency]
    return out
