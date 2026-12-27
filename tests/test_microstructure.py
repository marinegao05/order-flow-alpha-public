"""Unit tests for the event-level microstructure primitives.

These are the load-bearing pieces of the pipeline: an error in the OFI sign
convention or in the time-weighting would silently produce a plausible-looking
but meaningless signal, so each case below is checked against a hand-computed
value rather than a regression snapshot.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.data.microstructure import (
    bucket_last,
    eval_step_integral,
    forward_fill,
    order_flow_imbalance,
    step_integral,
    time_weighted_bucket_mean,
)


class TestOrderFlowImbalance:
    def test_first_event_is_zero(self):
        e = order_flow_imbalance([100.0], [1.0], [101.0], [1.0])
        assert e.shape == (1,)
        assert e[0] == 0.0

    def test_bid_price_up_contributes_full_new_size(self):
        # bid steps 100 -> 100.5 with 3 units; ask untouched.
        e = order_flow_imbalance([100.0, 100.5], [1.0, 3.0], [101.0, 101.0], [2.0, 2.0])
        # bid: +3 (price up).  ask unchanged: -2 + 2 = 0.
        assert e[1] == pytest.approx(3.0)

    def test_bid_price_down_removes_old_size(self):
        e = order_flow_imbalance([100.0, 99.5], [4.0, 1.0], [101.0, 101.0], [2.0, 2.0])
        assert e[1] == pytest.approx(-4.0)

    def test_flat_prices_reduce_to_size_deltas(self):
        e = order_flow_imbalance([100.0, 100.0], [1.0, 4.0], [101.0, 101.0], [5.0, 2.0])
        # bid grew by 3 (bullish), ask shrank by 3 (also bullish) -> +6
        assert e[1] == pytest.approx(6.0)

    def test_ask_side_enters_with_opposite_sign(self):
        up = order_flow_imbalance([100.0, 100.0], [1.0, 1.0], [101.0, 101.5], [2.0, 7.0])
        down = order_flow_imbalance([100.0, 100.0], [1.0, 1.0], [101.0, 100.5], [2.0, 7.0])
        assert up[1] == pytest.approx(2.0)  # ask lifted away -> bullish
        assert down[1] == pytest.approx(-7.0)  # ask stepped in front -> bearish

    def test_antisymmetry_under_book_reflection(self):
        rng = np.random.default_rng(0)
        n = 500
        bp = 100 + np.cumsum(rng.normal(0, 0.05, n))
        ap = bp + rng.uniform(0.01, 0.2, n)
        bq = rng.uniform(0.1, 10, n)
        aq = rng.uniform(0.1, 10, n)
        e = order_flow_imbalance(bp, bq, ap, aq)
        # Reflecting the book about zero maps bid<->ask and must flip the sign.
        e_ref = order_flow_imbalance(-ap, aq, -bp, bq)
        np.testing.assert_allclose(e, -e_ref, atol=1e-9)


class TestStepIntegral:
    def test_matches_manual_sum(self):
        ts = np.array([0.0, 10.0, 30.0])
        v = np.array([2.0, 5.0, 1.0])
        J = step_integral(ts, v)
        np.testing.assert_allclose(J, [0.0, 20.0, 20.0 + 100.0])

    def test_zero_width_segments_are_ignored(self):
        ts = np.array([0.0, 5.0, 5.0, 10.0])
        v = np.array([1.0, 99.0, 2.0, 3.0])
        # the 99 prevails for zero time; only v=2 counts on [5, 10)
        J = step_integral(ts, v)
        assert J[-1] == pytest.approx(5.0 * 1.0 + 0.0 + 5.0 * 2.0)

    def test_eval_extrapolates_with_last_state(self):
        ts = np.array([0.0, 10.0])
        v = np.array([2.0, 4.0])
        J = step_integral(ts, v)
        got = eval_step_integral(ts, v, J, np.array([20.0]))
        assert got[0] == pytest.approx(20.0 + 4.0 * 10.0)


class TestTimeWeightedBucketMean:
    def test_constant_path_returns_the_constant(self):
        ts = np.array([0.0, 3.0, 7.0])
        v = np.array([1.5, 1.5, 1.5])
        out = time_weighted_bucket_mean(ts, v, np.array([0.0, 10.0, 20.0]))
        np.testing.assert_allclose(out, [1.5, 1.5])

    def test_weights_by_dwell_not_by_count(self):
        # value 0 holds for 90 ms, value 10 for the last 10 ms of the bucket.
        ts = np.array([0.0, 90.0])
        v = np.array([0.0, 10.0])
        out = time_weighted_bucket_mean(ts, v, np.array([0.0, 100.0]))
        assert out[0] == pytest.approx(1.0)  # not 5.0, which a plain mean would give

    def test_closing_snapshot_can_disagree_with_time_weighted_mean(self):
        ts = np.array([0.0, 99.0])
        v = np.array([1.0, -1.0])
        twa = time_weighted_bucket_mean(ts, v, np.array([0.0, 100.0]))[0]
        assert twa == pytest.approx(0.98)  # closing snapshot would report -1

    def test_splits_correctly_across_bucket_boundaries(self):
        ts = np.array([0.0, 150.0])
        v = np.array([2.0, 6.0])
        out = time_weighted_bucket_mean(ts, v, np.array([0.0, 100.0, 200.0]))
        np.testing.assert_allclose(out, [2.0, (50 * 2.0 + 50 * 6.0) / 100])


class TestBucketing:
    def test_bucket_last_picks_final_event_per_bucket(self):
        bidx = np.array([0, 0, 0, 2, 2])
        val = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = bucket_last(bidx, val, 4)
        assert out[0] == 3.0
        assert np.isnan(out[1])
        assert out[2] == 5.0
        assert np.isnan(out[3])

    def test_forward_fill_carries_state_into_empty_buckets(self):
        a = np.array([np.nan, 1.0, np.nan, np.nan, 2.0, np.nan])
        np.testing.assert_allclose(forward_fill(a), [1.0, 1.0, 1.0, 1.0, 2.0, 2.0])

    def test_forward_fill_all_nan_is_a_noop(self):
        a = np.full(3, np.nan)
        assert np.isnan(forward_fill(a)).all()


class TestStaleMask:
    """Feed outages must be excluded, not forward-filled into a flat market."""

    def test_short_quiet_runs_are_kept(self):
        from hfalpha.evaluation.panel import stale_mask

        n_upd = np.array([3, 0, 0, 5, 0, 2])  # at most 2 quiet buckets
        assert not stale_mask(n_upd, bucket_ms=100, max_stale_ms=5_000).any()

    def test_long_outage_is_masked_in_full(self):
        from hfalpha.evaluation.panel import stale_mask

        n_upd = np.concatenate([np.ones(10), np.zeros(120), np.ones(10)])
        m = stale_mask(n_upd, bucket_ms=100, max_stale_ms=5_000)
        # the whole run is masked, including its first buckets
        assert m[10:130].all()
        assert not m[:10].any() and not m[130:].any()

    def test_boundary_run_is_handled(self):
        from hfalpha.evaluation.panel import stale_mask

        n_upd = np.concatenate([np.zeros(80), np.ones(20)])
        m = stale_mask(n_upd, bucket_ms=100, max_stale_ms=5_000)
        assert m[:80].all() and not m[80:].any()

    def test_no_empty_buckets_gives_no_mask(self):
        from hfalpha.evaluation.panel import stale_mask

        assert not stale_mask(np.ones(500), bucket_ms=100).any()
