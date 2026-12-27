"""Tests for the label construction.

The label *is* the research question, so an error here is not a bug in a
statistic — it silently changes what the whole study measured.  Two things are
checked against algebra rather than against a snapshot: that the micro-price
satisfies the identity it is supposed to, and that the forward return never
borrows a value from beyond the end of the day.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from hfalpha.labels import add_labels, forward_return_bps, label_name, micro_price


class TestMicroPrice:
    def test_equal_sizes_give_the_plain_mid(self):
        mp = micro_price(
            np.array([100.0]), np.array([101.0]),
            np.array([5.0]), np.array([5.0]),
        )
        assert mp[0] == pytest.approx(100.5)

    def test_a_heavier_bid_pulls_fair_value_towards_the_ask(self):
        # More resting size on the bid means the ask gets consumed first.
        mp = micro_price(
            np.array([100.0]), np.array([101.0]),
            np.array([90.0]), np.array([10.0]),
        )
        assert mp[0] > 100.5

    def test_a_heavier_ask_pulls_fair_value_towards_the_bid(self):
        mp = micro_price(
            np.array([100.0]), np.array([101.0]),
            np.array([10.0]), np.array([90.0]),
        )
        assert mp[0] < 100.5

    def test_satisfies_the_mid_plus_half_spread_times_qi_identity(self):
        # micro = mid + (spread/2) * QI, with QI = (qb - qa)/(qb + qa).
        rng = np.random.default_rng(0)
        n = 2_000
        bid = 100 + rng.normal(scale=2, size=n)
        ask = bid + rng.uniform(0.01, 0.5, size=n)
        qb = rng.uniform(0.1, 50, size=n)
        qa = rng.uniform(0.1, 50, size=n)
        mp = micro_price(bid, ask, qb, qa)
        qi = (qb - qa) / (qb + qa)
        expected = 0.5 * (bid + ask) + 0.5 * (ask - bid) * qi
        np.testing.assert_allclose(mp, expected, rtol=1e-12)

    def test_lies_inside_the_spread(self):
        rng = np.random.default_rng(1)
        n = 5_000
        bid = 100 + rng.normal(size=n)
        ask = bid + rng.uniform(0.01, 1.0, size=n)
        qb, qa = rng.uniform(0.01, 100, n), rng.uniform(0.01, 100, n)
        mp = micro_price(bid, ask, qb, qa)
        assert np.all(mp >= bid - 1e-9) and np.all(mp <= ask + 1e-9)

    def test_zero_depth_falls_back_to_the_mid(self):
        mp = micro_price(
            np.array([100.0]), np.array([102.0]),
            np.array([0.0]), np.array([0.0]),
        )
        assert mp[0] == pytest.approx(101.0)


class TestForwardReturn:
    def test_matches_a_manual_log_return_in_bps(self):
        px = np.array([100.0, 101.0, 102.0, 103.0])
        got = forward_return_bps(px, 1)
        np.testing.assert_allclose(
            got[:3], np.log(px[1:] / px[:3]) * 1e4, rtol=1e-12
        )

    def test_the_last_k_entries_are_nan_and_not_filled(self):
        # Carrying the last value forward would manufacture zero-return
        # observations at the end of every day and flatter every factor.
        got = forward_return_bps(np.linspace(100, 110, 20), 4)
        assert np.isnan(got[-4:]).all()
        assert np.isfinite(got[:-4]).all()

    def test_a_flat_price_gives_exactly_zero(self):
        got = forward_return_bps(np.full(10, 50.0), 3)
        np.testing.assert_allclose(got[:-3], 0.0)

    def test_horizon_longer_than_the_series_gives_all_nan(self):
        assert np.isnan(forward_return_bps(np.arange(1.0, 5.0), 10)).all()

    def test_is_forward_looking_not_backward(self):
        # A single step up must be attributed to the bucket *before* it.
        px = np.array([100.0, 100.0, 110.0, 110.0])
        got = forward_return_bps(px, 1)
        assert got[1] > 0          # bucket 1 predicts the jump into bucket 2
        assert got[0] == pytest.approx(0.0)


class TestAddLabels:
    def _grid(self, n=50):
        rng = np.random.default_rng(2)
        bid = 100 + np.cumsum(rng.normal(scale=0.01, size=n))
        return pl.DataFrame({
            "ts": np.arange(n, dtype=np.int64) * 100,
            "bid_px": bid,
            "ask_px": bid + 0.1,
            "bid_qty": rng.uniform(1, 10, n),
            "ask_qty": rng.uniform(1, 10, n),
        })

    def test_adds_micro_price_and_one_column_per_horizon(self):
        out = add_labels(self._grid(), [100, 500, 1000], bucket_ms=100)
        assert "micro_px" in out.columns
        for h in (100, 500, 1000):
            assert label_name(h) in out.columns

    def test_label_matches_the_micro_price_series_it_was_built_from(self):
        out = add_labels(self._grid(), [200], bucket_ms=100)
        mp = out["micro_px"].to_numpy()
        expected = forward_return_bps(mp, 2)
        got = out[label_name(200)].to_numpy()
        np.testing.assert_allclose(got[:-2], expected[:-2], rtol=1e-4)

    def test_a_horizon_finer_than_the_grid_is_rejected(self):
        with pytest.raises(ValueError, match="finer than"):
            add_labels(self._grid(), [50], bucket_ms=100)

    def test_original_columns_are_preserved(self):
        g = self._grid()
        out = add_labels(g, [100], bucket_ms=100)
        for c in g.columns:
            assert c in out.columns
