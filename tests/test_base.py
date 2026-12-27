"""Tests for the causal rolling primitives.

The load-bearing property of this module is not numerical accuracy, it is
**causality**: the value at index ``i`` must depend on ``a[..i]`` and nothing
else.  Every claim in the study rests on it, and it is the one kind of bug that
makes a backtest look better rather than worse, so it is tested directly by
perturbing the future and asserting the past does not move.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.features.base import (
    ewm_std,
    ewma,
    rolling_mean,
    rolling_sum,
    safe_divide,
    winsorise,
)


class TestCausality:
    """Perturb the future; the past must not move."""

    @pytest.mark.parametrize(
        "fn",
        [
            lambda a: rolling_sum(a, 10),
            lambda a: rolling_mean(a, 10),
            lambda a: ewma(a, 20.0),
            lambda a: ewm_std(a, 20.0),
            lambda a: winsorise(a, z=4.0, halflife=50.0),
        ],
    )
    def test_perturbing_the_future_cannot_change_the_past(self, fn):
        rng = np.random.default_rng(0)
        n, cut = 400, 250
        a = rng.normal(size=n)
        b = a.copy()
        b[cut:] = rng.normal(loc=50.0, scale=20.0, size=n - cut)  # violent future

        out_a, out_b = fn(a), fn(b)
        np.testing.assert_allclose(
            out_a[:cut], out_b[:cut], rtol=1e-12, atol=1e-12,
            err_msg="output before the cut changed when only the future changed",
        )

    def test_appending_data_does_not_revise_earlier_output(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=300)
        short = rolling_sum(a[:200], 20)
        long = rolling_sum(a, 20)
        np.testing.assert_allclose(short, long[:200], rtol=1e-12)


class TestRollingSum:
    def test_matches_a_manual_trailing_window(self):
        a = np.arange(1.0, 8.0)
        got = rolling_sum(a, 3)
        assert np.isnan(got[0]) and np.isnan(got[1])
        np.testing.assert_allclose(got[2:], [6, 9, 12, 15, 18])

    def test_window_of_one_is_the_identity(self):
        a = np.array([3.0, -1.0, 7.0])
        np.testing.assert_allclose(rolling_sum(a, 1), a)

    def test_warmup_is_nan_not_a_partial_sum(self):
        # A partial sum would be a subtly different, smaller-window statistic
        # silently mixed into the first rows.
        got = rolling_sum(np.ones(10), 4)
        assert np.isnan(got[:3]).all()
        assert got[3] == 4.0

    def test_rolling_mean_is_the_sum_over_the_window(self):
        rng = np.random.default_rng(2)
        a = rng.normal(size=50)
        np.testing.assert_allclose(rolling_mean(a, 7), rolling_sum(a, 7) / 7)

    def test_does_not_mutate_its_input(self):
        a = np.arange(10.0)
        before = a.copy()
        rolling_sum(a, 3)
        np.testing.assert_array_equal(a, before)


class TestEwma:
    def test_halflife_halves_the_weight(self):
        # An impulse decays to half its contribution after one half-life.
        a = np.zeros(200)
        a[0] = 1.0
        out = ewma(a, halflife=10.0)
        assert out[10] == pytest.approx(out[0] * 0.5, rel=0.02)

    def test_constant_series_converges_to_the_constant(self):
        out = ewma(np.full(500, 3.0), halflife=10.0)
        assert out[-1] == pytest.approx(3.0, rel=1e-6)

    def test_ewm_std_recovers_a_known_standard_deviation(self):
        rng = np.random.default_rng(3)
        a = rng.normal(scale=2.5, size=20_000)
        assert ewm_std(a, halflife=2_000.0)[-1] == pytest.approx(2.5, rel=0.1)

    def test_ewm_std_is_never_negative_or_nan(self):
        rng = np.random.default_rng(4)
        s = ewm_std(rng.normal(size=500) * 1e-9, halflife=30.0)
        assert np.all(np.isfinite(s)) and np.all(s >= 0)


class TestSafeDivide:
    def test_zero_denominator_takes_the_fill(self):
        out = safe_divide(np.array([1.0, 2.0]), np.array([0.0, 4.0]), fill=-1.0)
        np.testing.assert_allclose(out, [-1.0, 0.5])

    def test_infinite_denominator_takes_the_fill(self):
        out = safe_divide(np.array([1.0]), np.array([np.inf]), fill=-9.0)
        assert out[0] == -9.0

    def test_missingness_propagates_rather_than_being_filled(self):
        # A rolling window's warm-up NaN must stay NaN.  If it became a finite
        # fill it would pass an isfinite filter and enter the sample as a
        # genuine zero-valued observation.
        out = safe_divide(np.array([np.nan, 1.0, 2.0]),
                          np.array([1.0, np.nan, 4.0]))
        assert np.isnan(out[0]) and np.isnan(out[1])
        assert out[2] == pytest.approx(0.5)

    def test_zero_denominator_and_missing_input_are_distinguished(self):
        out = safe_divide(np.array([1.0, np.nan]), np.array([0.0, 0.0]), fill=7.0)
        assert out[0] == 7.0          # degenerate denominator -> fill
        assert np.isnan(out[1])       # missing input -> missing output

    def test_finite_inputs_always_give_finite_output(self):
        rng = np.random.default_rng(5)
        num = rng.normal(size=1000)
        den = rng.normal(size=1000)
        den[::7] = 0.0
        assert np.all(np.isfinite(safe_divide(num, den)))


class TestWinsorise:
    def test_clips_an_extreme_value_towards_the_bulk(self):
        rng = np.random.default_rng(6)
        a = rng.normal(size=2_000)
        a[1_500] = 500.0
        out = winsorise(a, z=6.0, halflife=200.0)
        assert abs(out[1_500]) < 500.0
        assert abs(out[1_500]) > 0

    def test_leaves_a_well_behaved_series_essentially_alone(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=5_000)
        out = winsorise(a, z=8.0, halflife=500.0)
        assert np.mean(np.abs(out - a) > 1e-9) < 0.01
