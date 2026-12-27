"""Taker backtest with separate daily settlement and one-way fees.

Each day starts flat. A signal observed at the close of bucket t trades
at t + latency. The last scheduled bucket is reserved for liquidation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .execution import execute_day

__all__ = ["BacktestResult", "position_from_signal", "run_backtest", "fee_sweep"]


def position_from_signal(
    signal: np.ndarray, threshold: float, mode: str = "proportional"
) -> np.ndarray:
    """Map a standardised signal to a target position in [-1, 1].

    ``proportional`` saturates linearly at ``threshold`` and is the default: a
    bang-bang rule churns the position every time the signal jitters across the
    threshold, which at 100 ms resolution manufactures enormous turnover and
    makes the cost analysis a study of the rule rather than of the signal.

    ``sign`` is the bang-bang variant, kept so that the turnover penalty of the
    naive rule can be quantified instead of asserted.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive")
    s = np.asarray(signal, dtype=np.float64)
    if mode == "sign":
        return np.where(np.abs(s) > threshold, np.sign(s), 0.0)
    if mode == "proportional":
        return np.clip(s / max(threshold, 1e-12), -1.0, 1.0)
    raise ValueError(f"unknown mode {mode!r}")


@dataclass
class BacktestResult:
    fee_bps: float
    latency_ms: int
    gross_bps_per_day: float
    cost_bps_per_day: float
    net_bps_per_day: float
    sharpe_ann: float
    turnover_per_day: float          # sum |dPosition|, in units of full notional
    breakeven_fee_bps: float         # one-way fee at which net PnL is zero
    avg_abs_position: float
    max_drawdown_bps: float
    n_days: int

    def as_dict(self) -> dict:
        return asdict(self)


def run_backtest(
    signal: np.ndarray,
    micro_px: np.ndarray,
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    day_index: np.ndarray,
    *,
    latency_buckets: int,
    fee_bps: float,
    threshold: float,
    bucket_ms: int,
    mode: str = "proportional",
) -> BacktestResult:
    """Run the strategy and account for costs in basis points of notional.

    ``day_index`` labels each bucket with its calendar day; positions are
    forced flat across a day boundary so that no trade is assumed to survive a
    gap in the data, and daily PnL is the unit the Sharpe ratio is built from.
    """
    sig, mark, bid, ask, days = map(
        np.asarray, (signal, micro_px, bid_px, ask_px, day_index)
    )
    n = sig.size
    if not n or any(x.shape != (n,) for x in (sig, mark, bid, ask, days)):
        raise ValueError("expected equal nonempty vectors")
    if np.any(days[1:] < days[:-1]):
        raise ValueError("day_index must be chronological")
    if bucket_ms <= 0 or not np.isfinite(fee_bps):
        raise ValueError("invalid bucket or fee")
    target = position_from_signal(sig, threshold, mode)
    cuts = np.r_[0, 1 + np.flatnonzero(days[1:] != days[:-1]), n]
    records = []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        sl = slice(start, stop)
        ledger = execute_day(target[sl], mark[sl], bid[sl], ask[sl], latency=latency_buckets)
        records.append((ledger.gross.sum(), ledger.turnover.sum(),
                        ledger.spread.sum(), np.abs(ledger.position).sum()))
    daily_gross, daily_turn, daily_spread, daily_exposure = np.asarray(records).T
    daily_cost = daily_spread + fee_bps * daily_turn
    daily_net = daily_gross - daily_cost
    n_days = len(daily_net)

    sd = daily_net.std(ddof=1) if n_days > 1 else np.nan
    sharpe = (daily_net.mean() / sd * np.sqrt(365.0)) if sd and sd > 0 else np.nan

    equity = np.r_[0., np.cumsum(daily_net)]
    drawdown = float(np.max(np.maximum.accumulate(equity) - equity)) if n_days else 0.0

    # Closed form: net PnL is zero when the fee absorbs exactly the gross edge
    # net of the spread already paid.
    total_turn = float(daily_turn.sum())
    spread_paid = float(daily_spread.sum())
    breakeven = (
        (float(daily_gross.sum()) - spread_paid) / total_turn if total_turn > 0 else np.nan
    )

    return BacktestResult(
        fee_bps=float(fee_bps),
        latency_ms=int(latency_buckets * bucket_ms),
        gross_bps_per_day=float(daily_gross.mean()),
        cost_bps_per_day=float(daily_cost.mean()),
        net_bps_per_day=float(daily_net.mean()),
        sharpe_ann=float(sharpe),
        turnover_per_day=float(daily_turn.mean()),
        breakeven_fee_bps=float(breakeven),
        avg_abs_position=float(daily_exposure.sum() / n),
        max_drawdown_bps=drawdown,
        n_days=int(n_days),
    )


def fee_sweep(
    signal: np.ndarray,
    micro_px: np.ndarray,
    bid_px: np.ndarray,
    ask_px: np.ndarray,
    day_index: np.ndarray,
    fees_bps: list[float],
    **kwargs,
) -> list[BacktestResult]:
    """The headline exhibit: net performance as an explicit function of the fee."""
    return [
        run_backtest(
            signal, micro_px, bid_px, ask_px, day_index, fee_bps=f, **kwargs
        )
        for f in fees_bps
    ]
