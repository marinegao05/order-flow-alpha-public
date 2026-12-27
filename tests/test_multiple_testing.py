"""Validation of the multiple-testing machinery by simulation.

These are not smoke tests.  Each one checks that a procedure has the
*statistical property it is supposed to have* -- FWER control at the nominal
level, FDR control, a uniform p-value under the null, PBO at one half for pure
noise.  A correction that is silently miscalibrated is worse than no
correction, because it produces a confident-looking claim of significance.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.evaluation.multiple_testing import (
    benjamini_hochberg,
    benjamini_yekutieli,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    hansen_spa,
    probability_of_backtest_overfitting,
    romano_wolf,
    stationary_bootstrap_indices,
)


class TestFDR:
    def test_bh_matches_known_example(self):
        # Benjamini-Hochberg worked example: monotone step-up adjustment.
        p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
        got = benjamini_hochberg(p)
        expected = np.array([0.05, 0.05, 0.05, 0.05, 0.05])
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_adjusted_pvalues_are_monotone_in_raw_pvalues(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(size=200)
        q = benjamini_hochberg(p)
        order = np.argsort(p)
        assert np.all(np.diff(q[order]) >= -1e-12)

    def test_by_is_more_conservative_than_bh(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(size=100)
        assert np.all(benjamini_yekutieli(p) >= benjamini_hochberg(p) - 1e-12)

    def test_bh_controls_fdr_under_global_null(self):
        rng = np.random.default_rng(2)
        k, trials, alpha = 50, 400, 0.1
        false_discoveries = 0
        for _ in range(trials):
            p = rng.uniform(size=k)
            false_discoveries += (benjamini_hochberg(p) <= alpha).any()
        # under the global null FDR reduces to FWER, bounded by alpha
        assert false_discoveries / trials <= alpha * 1.5


class TestStationaryBootstrap:
    def test_indices_are_in_range_and_right_shape(self):
        rng = np.random.default_rng(0)
        idx = stationary_bootstrap_indices(50, 20, 5.0, rng)
        assert idx.shape == (20, 50)
        assert idx.min() >= 0 and idx.max() < 50

    def test_preserves_serial_dependence(self):
        # An AR(1) series resampled with long blocks keeps most of its
        # autocorrelation; an iid resample (block length 1) destroys it.
        rng = np.random.default_rng(3)
        n = 4000
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.8 * x[t - 1] + rng.normal()

        def ac1(v):
            v = v - v.mean()
            return float(v[1:] @ v[:-1] / (v @ v))

        blocked = np.mean([ac1(x[stationary_bootstrap_indices(n, 1, 50.0, rng)[0]])
                           for _ in range(20)])
        iid = np.mean([ac1(x[stationary_bootstrap_indices(n, 1, 1.0, rng)[0]])
                       for _ in range(20)])
        assert blocked > 0.5
        assert abs(iid) < 0.15


class TestRomanoWolf:
    def test_controls_fwer_under_global_null(self):
        rng = np.random.default_rng(4)
        b, k, trials, alpha = 120, 20, 200, 0.10
        rejections = 0
        for _ in range(trials):
            series = rng.normal(size=(b, k))
            _, p_adj = romano_wolf(series, n_reps=200, mean_block=2.0, seed=int(rng.integers(1e6)))
            rejections += (p_adj <= alpha).any()
        # nominal 10% FWER; allow simulation noise on 200 trials
        assert rejections / trials <= alpha + 0.06

    def test_detects_a_genuinely_strong_signal(self):
        rng = np.random.default_rng(5)
        b, k = 200, 20
        series = rng.normal(size=(b, k))
        series[:, 7] += 0.45  # a real effect, ~6 sigma on the mean
        _, p_adj = romano_wolf(series, n_reps=400, mean_block=2.0, seed=0)
        assert p_adj[7] < 0.05
        assert (p_adj <= 0.05).sum() == 1

    def test_is_less_conservative_than_bonferroni_when_correlated(self):
        # 20 hypotheses that are near-copies of each other should not each pay
        # the full Bonferroni price.
        rng = np.random.default_rng(6)
        b, k = 200, 20
        common = rng.normal(size=(b, 1))
        # Use a moderate effect. The original stronger fixture pushed the
        # analytic Bonferroni p below the smallest possible 1/401 resolution.
        series = common + 0.05 * rng.normal(size=(b, k)) + 0.12
        _, p_rw = romano_wolf(series, n_reps=400, mean_block=2.0, seed=0)
        from scipy import stats as st

        t = series.mean(0) / (series.std(0, ddof=1) / np.sqrt(b))
        p_raw = 2 * (1 - st.norm.cdf(np.abs(t)))
        p_bonf = np.clip(p_raw * k, 0, 1)
        assert np.median(p_rw) < np.median(p_bonf)

    def test_adjusted_pvalues_are_monotone(self):
        rng = np.random.default_rng(7)
        series = rng.normal(size=(150, 15))
        t_obs, p_adj = romano_wolf(series, n_reps=200, seed=0)
        order = np.argsort(-np.abs(t_obs))
        assert np.all(np.diff(p_adj[order]) >= -1e-12)


class TestHansenSPA:
    def test_pvalue_is_large_under_global_null(self):
        rng = np.random.default_rng(8)
        series = rng.normal(size=(150, 30))
        res = hansen_spa(series, n_reps=300, mean_block=2.0, seed=0)
        assert res["p_spa_c"] > 0.05

    def test_pvalue_is_small_with_one_real_performer(self):
        rng = np.random.default_rng(9)
        series = rng.normal(size=(200, 30))
        series[:, 3] += 0.5
        res = hansen_spa(series, n_reps=300, mean_block=2.0, seed=0)
        assert res["p_spa_c"] < 0.01

    def test_bounds_are_ordered(self):
        rng = np.random.default_rng(10)
        series = rng.normal(size=(150, 25)) + 0.05
        res = hansen_spa(series, n_reps=300, seed=0)
        assert res["p_spa_l"] <= res["p_spa_c"] + 1e-9
        assert res["p_spa_c"] <= res["p_spa_u"] + 1e-9

    def test_padding_with_bad_models_does_not_mask_the_good_one(self):
        # This is exactly what Hansen's recentring is for: White's Reality
        # Check would lose power as hopeless candidates are appended.
        rng = np.random.default_rng(11)
        good = rng.normal(size=(200, 1)) + 0.45
        few = hansen_spa(np.hstack([good, rng.normal(size=(200, 4))]),
                         n_reps=300, seed=0)
        many = hansen_spa(np.hstack([good, rng.normal(size=(200, 4)),
                                     rng.normal(size=(200, 60)) - 1.0]),
                          n_reps=300, seed=0)
        assert many["p_spa_c"] < 0.05
        assert many["p_spa_c"] - few["p_spa_c"] < 0.05


class TestDeflatedSharpe:
    def test_matches_the_true_expected_maximum_of_n_normals(self):
        # The closed form is an approximation to E[max of N standard normals];
        # sqrt(2 log N) is only a loose asymptotic upper bound and is the wrong
        # thing to test against (it is 39% too high at N=10).
        rng = np.random.default_rng(0)
        for n in (10, 100, 1000):
            truth = rng.normal(size=(40_000, n)).max(1).mean()
            assert expected_max_sharpe(n, 1.0) == pytest.approx(truth, rel=0.05)

    def test_more_trials_raises_the_hurdle(self):
        assert expected_max_sharpe(1000, 0.25) > expected_max_sharpe(10, 0.25)

    def test_deflation_kills_a_sharpe_that_is_merely_the_best_of_many(self):
        # SR = 1.0 found after 1000 trials whose SRs have sd 0.5 is not evidence.
        res = deflated_sharpe_ratio(
            sharpe=1.0, n_obs=250, skew=0.0, kurtosis=3.0,
            n_trials=1000, var_sharpe=0.25,
        )
        assert res["dsr"] < 0.5
        res_single = deflated_sharpe_ratio(
            sharpe=1.0, n_obs=250, skew=0.0, kurtosis=3.0,
            n_trials=1, var_sharpe=0.25,
        )
        assert res_single["dsr"] > 0.95

    def test_negative_skew_and_fat_tails_reduce_the_deflated_ratio(self):
        base = deflated_sharpe_ratio(0.5, 500, 0.0, 3.0, 10, 0.1)["dsr"]
        fat = deflated_sharpe_ratio(0.5, 500, -1.5, 12.0, 10, 0.1)["dsr"]
        assert fat < base


class TestPBO:
    def test_pure_noise_gives_pbo_near_one_half(self):
        # PBO on a single realisation is very dispersed, so the calibration
        # claim only holds on average over samples.
        vals = [
            probability_of_backtest_overfitting(
                np.random.default_rng(s).normal(size=(800, 20)), n_splits=10, seed=0
            )["pbo"]
            for s in range(8)
        ]
        assert 0.35 < float(np.mean(vals)) < 0.65

    def test_zero_edge_configurations_give_pbo_of_one(self):
        # Sharpest calibration case available: if every configuration is forced
        # to have exactly zero full-sample edge, then whatever made a
        # configuration win in-sample must have cost it out-of-sample, so the
        # in-sample winner is mechanically the out-of-sample loser.
        rng = np.random.default_rng(14)
        perf = rng.normal(size=(800, 20))
        perf -= perf.mean(0)
        res = probability_of_backtest_overfitting(perf, n_splits=10, seed=0)
        assert res["pbo"] == pytest.approx(1.0)

    def test_pbo_separates_luck_from_persistence(self):
        rng = np.random.default_rng(15)
        noise = rng.normal(size=(800, 20))
        persistent = noise.copy()
        persistent[:, 5] += 0.4
        p_noise = probability_of_backtest_overfitting(noise, n_splits=10, seed=0)["pbo"]
        p_real = probability_of_backtest_overfitting(persistent, n_splits=10, seed=0)["pbo"]
        assert p_real < p_noise - 0.3

    def test_a_genuinely_persistent_winner_gives_low_pbo(self):
        rng = np.random.default_rng(13)
        perf = rng.normal(size=(800, 20))
        perf[:, 5] += 0.4  # persistently better in every sub-period
        res = probability_of_backtest_overfitting(perf, n_splits=10, seed=0)
        assert res["pbo"] < 0.1


class TestInputValidation:
    """A NaN must abort, not quietly become overwhelming significance.

    This is the invariant that caught a real defect: one four-hour feed outage
    on 2023-09-22 produced an all-NaN evaluation block, which made every
    ``max`` comparison False and drove all 210 adjusted p-values to exactly
    zero -- so Romano-Wolf reported *more* rejections than the uncorrected
    test, which is impossible for an FWER-controlling procedure.
    """

    def test_romano_wolf_rejects_non_finite_input(self):
        rng = np.random.default_rng(0)
        series = rng.normal(size=(100, 8))
        series[17, 3] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            romano_wolf(series, n_reps=50)

    def test_hansen_spa_rejects_non_finite_input(self):
        series = np.ones((50, 4))
        series[0, 0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            hansen_spa(series, n_reps=50)

    def test_pbo_rejects_non_finite_input(self):
        perf = np.ones((100, 4))
        perf[5, 2] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            probability_of_backtest_overfitting(perf)

    def test_adjusted_pvalues_never_undercut_the_raw_ones(self):
        # The defining property of a multiplicity correction: it can only ever
        # make a hypothesis harder to reject.
        #
        # The comparison is against a normal-approximation p-value while p_rw
        # comes from a bootstrap, so it is only meaningful down to the Monte
        # Carlo resolution of 1/n_reps -- a bootstrap p of exactly 0 means
        # "below 1/400", not "below 1e-9".  The defect this guards against was
        # three orders of magnitude larger than that tolerance: it drove every
        # adjusted p-value to zero at once.
        from scipy import stats as st

        n_reps = 400
        rng = np.random.default_rng(1)
        for seed in range(5):
            series = rng.normal(size=(150, 25)) + rng.normal(scale=0.2, size=25)
            t_obs, p_rw = romano_wolf(series, n_reps=n_reps, seed=seed)
            p_raw = 2 * (1 - st.norm.cdf(np.abs(t_obs)))
            assert np.all(p_rw >= p_raw - 1.0 / n_reps)
            assert (p_rw <= 0.05).sum() <= (p_raw <= 0.05).sum()


def test_extreme_statistics_respect_monte_carlo_resolution():
    series = np.random.default_rng(42).normal(size=(200, 4)) + 5.
    _, p = romano_wolf(series, n_reps=99, seed=7)
    np.testing.assert_allclose(p, 1/100)
    assert hansen_spa(series, n_reps=99, seed=7)["p_spa_c"] == pytest.approx(1/100)
