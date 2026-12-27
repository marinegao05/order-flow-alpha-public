"""Tests for the bounded-influence estimators and the break-dating procedure.

The properties checked are the ones the study actually leans on: that the
robust estimators agree with least squares on clean data (so a disagreement
later is informative rather than an artefact), that they resist the kind of
contamination high-frequency order flow really contains, and that the
change-point procedure holds its stated size under stationarity -- otherwise
every factor would appear to "decay" somewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.evaluation.changepoint import (
    changepoint_ci,
    cusum_path,
    detect_changepoints,
)
from hfalpha.evaluation.robust import (
    gaussian_tail_share,
    huber_slope,
    tail_dependence_share,
    theil_sen_slope,
    trimmed_slope_profile,
)


class TestHuberSlope:
    def test_agrees_with_ols_on_clean_gaussian_data(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=5_000)
        y = 2.5 * x + rng.normal(scale=0.5, size=5_000)
        assert huber_slope(x, y)["slope"] == pytest.approx(2.5, rel=0.03)

    def test_resists_contamination_that_breaks_ols(self):
        rng = np.random.default_rng(1)
        n = 5_000
        x = rng.normal(size=n)
        y = 2.0 * x + rng.normal(scale=0.3, size=n)
        # 1% of observations are a violent cascade with the opposite sign
        idx = rng.choice(n, n // 100, replace=False)
        x[idx] = rng.normal(loc=25, scale=3, size=idx.size)
        y[idx] = rng.normal(loc=-60, scale=5, size=idx.size)

        ols = np.polyfit(x, y, 1)[0]
        rob = huber_slope(x, y)["slope"]
        assert abs(ols - 2.0) > 1.0          # least squares is captured
        assert rob == pytest.approx(2.0, abs=0.25)

    def test_reports_the_share_it_downweighted(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=2_000)
        y = x + rng.standard_t(df=2, size=2_000)
        res = huber_slope(x, y)
        assert 0.0 < res["downweighted_share"] < 0.5

    def test_theil_sen_is_a_third_independent_opinion(self):
        rng = np.random.default_rng(3)
        n = 4_000
        x = rng.normal(size=n)
        y = 1.5 * x + rng.normal(scale=0.4, size=n)
        idx = rng.choice(n, n // 50, replace=False)
        y[idx] += rng.normal(loc=40, scale=5, size=idx.size)
        assert theil_sen_slope(x, y) == pytest.approx(1.5, abs=0.15)

    def test_degenerate_input_returns_nan_without_raising(self):
        assert np.isnan(huber_slope(np.zeros(3), np.zeros(3))["slope"])
        assert np.isnan(theil_sen_slope(np.ones(5), np.ones(5)))


class TestTailDependence:
    def test_flags_a_relationship_that_lives_entirely_in_the_tail(self):
        rng = np.random.default_rng(4)
        n = 20_000
        x = rng.normal(size=n)
        y = rng.normal(size=n)
        tail = np.abs(x) > np.quantile(np.abs(x), 0.995)
        y[tail] += 30 * x[tail]  # all the covariance is in 0.5% of the data
        res = tail_dependence_share(x, y, q=0.99)
        assert res["tail_share"] > 0.8

    def test_broad_relationship_has_low_tail_share(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=20_000)
        y = 1.0 * x + rng.normal(scale=0.5, size=20_000)
        res = tail_dependence_share(x, y, q=0.99)
        assert res["tail_share"] < 0.15


class TestCusumPath:
    def test_peaks_at_the_true_break(self):
        x = np.concatenate([np.zeros(200), np.ones(200)])
        path = cusum_path(x)
        assert abs(int(np.nanargmax(path)) - 200) <= 2

    def test_endpoints_are_undefined(self):
        path = cusum_path(np.random.default_rng(0).normal(size=50))
        assert np.isnan(path[0])

    def test_robust_variant_also_locates_the_break(self):
        rng = np.random.default_rng(6)
        x = np.concatenate([rng.normal(0, 1, 150), rng.normal(1.5, 1, 150)])
        assert abs(int(np.nanargmax(cusum_path(x, robust=True))) - 150) <= 15


class TestDetectChangepoints:
    def test_holds_its_size_under_stationarity(self):
        # The critical property: a stationary IC series must not produce a
        # decay date. Nominal alpha 5%, checked over 60 replicates.
        hits = 0
        for s in range(60):
            x = np.random.default_rng(s).normal(size=300)
            hits += len(detect_changepoints(x, alpha=0.05, n_sim=200, seed=0)) > 0
        assert hits / 60 <= 0.15

    def test_finds_a_single_clear_break_at_the_right_place(self):
        rng = np.random.default_rng(7)
        x = np.concatenate([rng.normal(0.10, 0.03, 150), rng.normal(0.01, 0.03, 150)])
        cps = detect_changepoints(x, alpha=0.05, n_sim=200, seed=0)
        assert len(cps) == 1
        assert abs(cps[0].index - 150) <= 10
        assert cps[0].mean_before > cps[0].mean_after

    def test_finds_two_breaks_when_there_are_two(self):
        rng = np.random.default_rng(8)
        x = np.concatenate(
            [rng.normal(0.0, 0.03, 120),
             rng.normal(0.15, 0.03, 120),
             rng.normal(0.0, 0.03, 120)]
        )
        cps = detect_changepoints(x, alpha=0.05, n_sim=200, seed=0)
        assert len(cps) == 2
        assert abs(cps[0].index - 120) <= 12 and abs(cps[1].index - 240) <= 12

    def test_robust_dating_is_less_moved_by_a_single_outlier_block(self):
        rng = np.random.default_rng(9)
        base = np.concatenate([rng.normal(0.10, 0.02, 150), rng.normal(0.02, 0.02, 150)])
        spiked = base.copy()
        spiked[40] = 3.0  # one cascade-driven four-hour block

        cls = detect_changepoints(spiked, alpha=0.05, n_sim=200, seed=0)
        rob = detect_changepoints(spiked, alpha=0.05, n_sim=200, robust=True, seed=0)
        assert cls and rob
        err_cls = abs(cls[0].index - 150)
        err_rob = abs(rob[0].index - 150)
        assert err_rob <= err_cls


class TestChangepointCI:
    def test_interval_brackets_a_sharp_break(self):
        rng = np.random.default_rng(10)
        x = np.concatenate([rng.normal(0.10, 0.02, 150), rng.normal(0.01, 0.02, 150)])
        lo, hi = changepoint_ci(x, 150, n_boot=200, seed=0)
        assert lo <= 150 <= hi

    def test_a_gradual_break_gives_a_wider_interval_than_a_sharp_one(self):
        rng = np.random.default_rng(11)
        sharp = np.concatenate([rng.normal(0.10, 0.02, 150), rng.normal(0.01, 0.02, 150)])
        noisy = np.concatenate([rng.normal(0.10, 0.09, 150), rng.normal(0.06, 0.09, 150)])
        s_lo, s_hi = changepoint_ci(sharp, 150, n_boot=300, seed=0)
        n_lo, n_hi = changepoint_ci(noisy, 150, n_boot=300, seed=0)
        assert (n_hi - n_lo) > (s_hi - s_lo)


class TestTrimmedSlopeProfile:
    """The right test of tail dependence keeps the conditional mean as target."""

    def test_untrimmed_entry_reproduces_ols(self):
        rng = np.random.default_rng(20)
        x = rng.normal(size=5_000)
        y = 2.0 * x + rng.normal(size=5_000)
        prof = trimmed_slope_profile(x, y, (0.0, 0.01))
        assert prof[0]["retained_slope"] == pytest.approx(1.0)
        assert prof[0]["retained_rows"] == pytest.approx(1.0)

    def test_a_broad_relationship_survives_trimming(self):
        rng = np.random.default_rng(21)
        n = 40_000
        x = rng.normal(size=n)
        y = 1.5 * x + rng.normal(scale=0.5, size=n)
        prof = trimmed_slope_profile(x, y, (0.0, 0.01, 0.05))
        assert all(p["retained_slope"] > 0.75 for p in prof)

    def test_a_tail_only_relationship_collapses_under_trimming(self):
        rng = np.random.default_rng(22)
        n = 40_000
        x = rng.normal(size=n)
        y = rng.normal(size=n)
        tail = np.abs(x) > np.quantile(np.abs(x), 0.995)
        y[tail] += 40 * x[tail]          # all signal in 0.5% of rows
        prof = trimmed_slope_profile(x, y, (0.0, 0.01))
        assert prof[1]["retained_slope"] < 0.2

    def test_rows_and_variance_retention_are_reported(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=10_000)
        y = x + rng.standard_t(df=2, size=10_000)
        prof = trimmed_slope_profile(x, y, (0.01,))
        assert 0.95 < prof[0]["retained_rows"] < 1.0
        assert prof[0]["retained_y_var"] < 1.0   # trimming removes variance


class TestGaussianTailShare:
    def test_even_gaussian_data_concentrates_the_cross_product(self):
        # The benchmark that makes an observed tail share interpretable: the
        # cross-product is quadratic in leverage, so 1% of rows carry far more
        # than 1% of it even with no heavy tails at all.
        b = gaussian_tail_share(0.15, q=0.99, n=200_000, seed=0)
        assert 0.03 < b < 0.30

    def test_benchmark_is_stable_across_correlations(self):
        lo = gaussian_tail_share(0.05, seed=1)
        hi = gaussian_tail_share(0.40, seed=1)
        assert abs(lo - hi) < 0.15
