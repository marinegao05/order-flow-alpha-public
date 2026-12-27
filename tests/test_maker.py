"""Tests for the passive-fill and adverse-selection model.

The fill rule is the load-bearing part: if it fills too easily the markout is
measured on trades that would never have happened, and if the sign convention
is wrong adverse selection reads as profit.  Both are checked against
hand-computed cases.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.backtest.maker import (
    next_price_change,
    passive_fill_index,
    simulate_passive_side,
)


class TestNextPriceChange:
    def test_matches_the_definition_on_a_small_case(self):
        px = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
        np.testing.assert_array_equal(next_price_change(px), [2, 2, 4, 4, 5])

    def test_constant_price_never_changes(self):
        np.testing.assert_array_equal(next_price_change(np.ones(4)), [4, 4, 4, 4])

    def test_agrees_with_a_brute_force_scan(self):
        rng = np.random.default_rng(0)
        px = np.cumsum(rng.integers(0, 2, 300)).astype(float)
        got = next_price_change(px)
        for i in range(len(px)):
            later = np.flatnonzero(px[i + 1:] != px[i])
            want = i + 1 + later[0] if later.size else len(px)
            assert got[i] == want, i

    def test_empty_input(self):
        assert next_price_change(np.array([])).shape == (0,)


class TestPassiveFillIndex:
    def test_fills_once_cumulative_volume_clears_the_queue(self):
        # queue ahead of 5 at t=0; volume 2,2,2 arrives in buckets 1..3
        q = np.array([5.0, 0.0, 0.0, 0.0, 0.0])
        v = np.array([0.0, 2.0, 2.0, 2.0, 0.0])
        no_change = np.full(5, 5)
        fill = passive_fill_index(q, v, no_change)
        assert fill[0] == 3  # 2+2+2 = 6 >= 5 first at bucket 3

    def test_does_not_fill_when_volume_is_insufficient(self):
        q = np.array([100.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 1.0])
        assert passive_fill_index(q, v, np.full(3, 3))[0] == -1

    def test_price_moving_first_cancels_the_order(self):
        q = np.array([5.0, 0.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 1.0, 10.0])
        # queue would clear at bucket 3, but the price changes at bucket 2
        assert passive_fill_index(q, v, np.array([2, 4, 4, 4]))[0] == -1

    def test_being_swept_in_the_same_bucket_still_counts_as_a_fill(self):
        q = np.array([5.0, 0.0, 0.0])
        v = np.array([0.0, 0.0, 50.0])
        # a large aggressive order clears the queue and moves the price at once
        assert passive_fill_index(q, v, np.array([2, 3, 3]))[0] == 2

    def test_zero_queue_fills_on_the_next_trade(self):
        q = np.array([0.0, 0.0, 0.0])
        v = np.array([0.0, 1.0, 1.0])
        assert passive_fill_index(q, v, np.full(3, 3))[0] == 1

    def test_a_deeper_queue_never_fills_sooner(self):
        rng = np.random.default_rng(1)
        n = 500
        v = rng.exponential(1.0, n)
        nc = np.full(n, n)
        shallow = passive_fill_index(np.full(n, 2.0), v, nc)
        deep = passive_fill_index(np.full(n, 20.0), v, nc)
        both = (shallow >= 0) & (deep >= 0)
        assert both.any()
        assert np.all(deep[both] >= shallow[both])


class TestMakerDecomposition:
    def _run(self, micro, side="bid", quote_offset=-0.5):
        n = len(micro)
        micro = np.asarray(micro, float)
        quote = micro + quote_offset
        return simulate_passive_side(
            side=side,
            quote_px=np.full(n, quote[0]),      # constant quote so it is not cancelled
            queue_ahead=np.zeros(n),
            aggressive_volume=np.ones(n),
            micro_px=micro,
            horizons_buckets=[2],
            bucket_ms=100,
        )

    def test_quoting_below_fair_value_is_positive_edge_at_quote(self):
        r = self._run(np.full(20, 100.0), side="bid", quote_offset=-0.5)
        assert r.edge_at_quote_bps > 0

    def test_flat_fair_value_realises_exactly_the_quoted_edge(self):
        r = self._run(np.full(20, 100.0), side="bid", quote_offset=-0.5)
        assert r.pnl_bps[200] == pytest.approx(r.edge_at_quote_bps, rel=1e-9)
        assert r.adverse_bps[200] == pytest.approx(0.0, abs=1e-9)

    def test_price_falling_after_a_passive_buy_gives_back_the_edge(self):
        micro = np.linspace(100.0, 99.0, 20)   # fair value drifting down
        r = self._run(micro, side="bid", quote_offset=-0.5)
        assert r.adverse_bps[200] < 0
        assert r.pnl_bps[200] < r.edge_at_quote_bps

    def test_price_rising_after_a_passive_sell_gives_back_the_edge(self):
        micro = np.linspace(100.0, 101.0, 20)
        r = self._run(micro, side="ask", quote_offset=+0.5)
        assert r.adverse_bps[200] < 0

    def test_pnl_is_edge_plus_adverse_selection_by_construction(self):
        micro = np.linspace(100.0, 99.5, 20)
        r = self._run(micro, side="bid", quote_offset=-0.5)
        for h in r.pnl_bps:
            assert r.pnl_bps[h] == pytest.approx(
                r.edge_by_horizon[h] + r.adverse_bps[h])


class TestQueueFraction:
    """Queue position is a free parameter and has to behave monotonically."""

    def _setup(self, n=4_000, seed=0):
        rng = np.random.default_rng(seed)
        micro = 100 + np.cumsum(rng.normal(0, 0.002, n))
        quote = np.full(n, 99.0)                    # never re-priced
        queue = rng.exponential(3.0, n)
        vol = rng.exponential(1.0, n)
        return quote, queue, vol, micro

    def test_front_of_queue_fills_more_often_than_back(self):
        quote, queue, vol, micro = self._setup()
        front = simulate_passive_side("bid", quote, queue, vol, micro, [10], 100,
                                      queue_fraction=0.0)
        back = simulate_passive_side("bid", quote, queue, vol, micro, [10], 100,
                                     queue_fraction=1.0)
        assert front.n_fills > back.n_fills

    def test_front_of_queue_fills_faster(self):
        quote, queue, vol, micro = self._setup()
        front = simulate_passive_side("bid", quote, queue, vol, micro, [10], 100,
                                      queue_fraction=0.0)
        back = simulate_passive_side("bid", quote, queue, vol, micro, [10], 100,
                                     queue_fraction=1.0)
        assert front.median_time_to_fill_ms <= back.median_time_to_fill_ms

    def test_fill_count_is_monotone_in_queue_position(self):
        quote, queue, vol, micro = self._setup()
        counts = [
            simulate_passive_side("bid", quote, queue, vol, micro, [10], 100,
                                  queue_fraction=phi).n_fills
            for phi in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        assert all(np.diff(counts) <= 0)


class TestQuoteMask:
    def test_masking_reduces_the_number_of_fills(self):
        rng = np.random.default_rng(2)
        n = 2_000
        micro = 100 + np.cumsum(rng.normal(0, 0.01, n))
        quote = np.full(n, 99.9)
        every = simulate_passive_side(
            "bid", quote, np.zeros(n), np.ones(n), micro, [10], 100)
        mask = np.zeros(n, dtype=bool)
        mask[::4] = True
        some = simulate_passive_side(
            "bid", quote, np.zeros(n), np.ones(n), micro, [10], 100,
            quote_mask=mask)
        assert some.n_fills < every.n_fills
        assert some.n_quotes == mask.sum()

    def test_no_fills_returns_a_well_formed_empty_result(self):
        n = 50
        r = simulate_passive_side(
            "bid", np.full(n, 100.0), np.full(n, 1e9), np.zeros(n),
            np.full(n, 100.0), [10], 100)
        assert r.n_fills == 0
        assert r.pnl_bps == {} and r.adverse_bps == {}
