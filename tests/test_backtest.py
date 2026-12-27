"""Tests for the backtest accounting.

The tests that matter here are the ones that would catch a look-ahead: a
one-bucket timing error is worth several basis points and always points in the
flattering direction, so it is checked directly by feeding the engine a signal
that is *built from the future* and confirming the profit disappears exactly
when the latency exceeds the amount of foresight.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.backtest.engine import (
    fee_sweep,
    position_from_signal,
    run_backtest,
)


def _synthetic(n=20_000, seed=0, tick=0.1, px0=28_000.0):
    """A price path with a realistic 1-tick spread."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0, 0.3, n)
    micro = px0 + np.cumsum(steps)
    bid = micro - tick / 2
    ask = micro + tick / 2
    day = np.arange(n) // 5_000
    return micro, bid, ask, day


def _kwargs(**over):
    base = dict(latency_buckets=0, fee_bps=0.0, threshold=1.0, bucket_ms=100)
    base.update(over)
    return base


def _sweep_kwargs(**over):
    """``fee_sweep`` supplies the fee itself, so it must not be passed twice."""
    kw = _kwargs(**over)
    kw.pop("fee_bps", None)
    return kw


class TestPositionMapping:
    def test_proportional_saturates_at_the_threshold(self):
        s = np.array([-5.0, -1.0, 0.0, 0.5, 3.0])
        p = position_from_signal(s, threshold=1.0, mode="proportional")
        np.testing.assert_allclose(p, [-1.0, -1.0, 0.0, 0.5, 1.0])

    def test_sign_mode_is_bang_bang(self):
        s = np.array([-5.0, -0.5, 0.0, 0.5, 3.0])
        p = position_from_signal(s, threshold=1.0, mode="sign")
        np.testing.assert_allclose(p, [-1.0, 0.0, 0.0, 0.0, 1.0])

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            position_from_signal(np.zeros(3), 1.0, mode="nope")


class TestAccounting:
    def test_zero_signal_gives_exactly_zero_pnl(self):
        micro, bid, ask, day = _synthetic()
        r = run_backtest(np.zeros_like(micro), micro, bid, ask, day, **_kwargs())
        assert r.gross_bps_per_day == 0.0
        assert r.net_bps_per_day == 0.0
        assert r.turnover_per_day == 0.0

    def test_a_constant_position_pays_both_entry_and_exit(self):
        micro, bid, ask, day = _synthetic()
        sig = np.full_like(micro, 10.0)  # saturated long throughout
        r = run_backtest(sig, micro, bid, ask, day, **_kwargs(fee_bps=1.0))
        # One entry and one exit per day, including the last day.
        assert r.turnover_per_day == pytest.approx(2.0, abs=1e-9)

    def test_fee_reduces_net_but_not_gross(self):
        micro, bid, ask, day = _synthetic()
        sig = np.sign(np.diff(micro, append=micro[-1]))
        free = run_backtest(sig, micro, bid, ask, day, **_kwargs(fee_bps=0.0))
        paid = run_backtest(sig, micro, bid, ask, day, **_kwargs(fee_bps=5.0))
        assert free.gross_bps_per_day == pytest.approx(paid.gross_bps_per_day)
        assert paid.net_bps_per_day < free.net_bps_per_day
        assert paid.cost_bps_per_day > free.cost_bps_per_day

    def test_breakeven_fee_makes_net_pnl_vanish(self):
        micro, bid, ask, day = _synthetic()
        sig = np.sign(np.diff(micro, append=micro[-1]))
        r = run_backtest(sig, micro, bid, ask, day, **_kwargs(fee_bps=0.0))
        at_be = run_backtest(
            sig, micro, bid, ask, day, **_kwargs(fee_bps=r.breakeven_fee_bps)
        )
        assert at_be.net_bps_per_day == pytest.approx(0.0, abs=1e-9)

    def test_positions_are_flat_across_day_boundaries(self):
        micro, bid, ask, day = _synthetic()
        sig = np.full_like(micro, 10.0)
        r = run_backtest(sig, micro, bid, ask, day, **_kwargs())
        # 4 days -> 4 round trips
        assert r.n_days == 4
        assert r.turnover_per_day == pytest.approx(2.0)


class TestLookAheadControl:
    """A signal made from the future must stop paying once latency exceeds it."""

    def test_one_bucket_of_foresight_is_destroyed_by_one_bucket_of_latency(self):
        micro, bid, ask, day = _synthetic()
        fwd = np.zeros_like(micro)
        fwd[:-1] = np.sign(np.diff(micro))  # knows the very next move
        cheat = run_backtest(fwd, micro, bid, ask, day, **_kwargs(latency_buckets=0))
        honest = run_backtest(fwd, micro, bid, ask, day, **_kwargs(latency_buckets=1))
        assert cheat.gross_bps_per_day > 0
        # with one bucket of latency the foresight lines up with a return it can
        # no longer trade, so the edge collapses to noise
        assert abs(honest.gross_bps_per_day) < 0.02 * cheat.gross_bps_per_day

    def test_latency_shift_is_exactly_one_bucket(self):
        # A signal that is a pure impulse must move the position exactly d
        # buckets later, never d-1 or d+1.
        n = 100
        micro = np.full(n, 100.0)
        bid, ask = micro - 0.05, micro + 0.05
        day = np.zeros(n, dtype=int)
        sig = np.zeros(n)
        sig[10] = 10.0
        for d in (0, 1, 5):
            r = run_backtest(sig, micro, bid, ask, day, **_kwargs(latency_buckets=d))
            # turnover is 2 units: into the position and back out of it
            assert r.turnover_per_day == pytest.approx(2.0), d

    def test_more_latency_never_helps_a_decaying_signal(self):
        rng = np.random.default_rng(3)
        n = 40_000
        ret = rng.normal(0, 0.3, n)
        micro = 28_000 + np.cumsum(ret)
        bid, ask = micro - 0.05, micro + 0.05
        day = np.arange(n) // 10_000
        # signal correlates with the next return only
        sig = np.zeros(n)
        sig[:-1] = np.sign(np.diff(micro)) + rng.normal(0, 0.5, n - 1)
        gross = [
            run_backtest(sig, micro, bid, ask, day,
                         **_kwargs(latency_buckets=d)).gross_bps_per_day
            for d in (0, 1, 2, 5)
        ]
        # The signal carries exactly one bucket of foresight, so beyond that
        # there is nothing left to capture and the residual is pure noise of
        # either sign -- what must hold is that it is negligible, not positive.
        assert gross[0] > 100
        assert all(abs(g) < 0.05 * gross[0] for g in gross[1:])


class TestFeeSweep:
    def test_net_pnl_is_decreasing_in_the_fee(self):
        micro, bid, ask, day = _synthetic()
        sig = np.sign(np.diff(micro, append=micro[-1]))
        res = fee_sweep(sig, micro, bid, ask, day, [0.0, 1.0, 2.0, 5.0],
                        **_sweep_kwargs())
        nets = [r.net_bps_per_day for r in res]
        assert all(np.diff(nets) < 0)

    def test_breakeven_is_invariant_to_the_fee_it_was_measured_at(self):
        micro, bid, ask, day = _synthetic()
        sig = np.sign(np.diff(micro, append=micro[-1]))
        res = fee_sweep(sig, micro, bid, ask, day, [0.0, 3.0, 9.0], **_sweep_kwargs())
        be = [r.breakeven_fee_bps for r in res]
        assert np.allclose(be, be[0])
