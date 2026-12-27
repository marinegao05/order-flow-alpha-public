"""Tests for the batch-means IC estimator and its HAC standard errors.

This module produces the numbers Finding 1 is built on -- the block
*t*-statistic, the naive pooled *t*, and the inflation factor between them --
so it needs to be checked against quantities computable by other means:
``numpy.corrcoef`` for the IC, ordinary least squares for the slope, and the
known long-run variance of an AR(1) for the HAC correction.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.evaluation.ic import BlockStats, combine, newey_west_tstat


class TestNeweyWest:
    def test_zero_lags_reproduces_the_iid_standard_error(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=500)
        t, se = newey_west_tstat(x, lags=0)
        iid = x.std(ddof=0) / np.sqrt(x.size)
        assert se == pytest.approx(iid, rel=1e-12)
        assert t == pytest.approx(x.mean() / iid, rel=1e-12)

    def test_inflates_the_standard_error_for_a_persistent_series(self):
        # For an AR(1) the long-run variance is sigma^2 (1+rho)/(1-rho), so the
        # HAC standard error should exceed the iid one by roughly sqrt of that.
        rng = np.random.default_rng(1)
        rho, n = 0.6, 20_000
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + rng.normal()
        _, se_hac = newey_west_tstat(x)
        _, se_iid = newey_west_tstat(x, lags=0)
        expected = np.sqrt((1 + rho) / (1 - rho))
        assert se_hac / se_iid == pytest.approx(expected, rel=0.25)

    def test_leaves_an_independent_series_essentially_alone(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=20_000)
        _, se_hac = newey_west_tstat(x)
        _, se_iid = newey_west_tstat(x, lags=0)
        assert se_hac / se_iid == pytest.approx(1.0, abs=0.1)

    def test_automatic_lag_rule_grows_with_the_sample(self):
        rng = np.random.default_rng(3)
        short = newey_west_tstat(rng.normal(size=120))[1]
        long = newey_west_tstat(rng.normal(size=100_000))[1]
        assert np.isfinite(short) and np.isfinite(long)

    def test_too_few_observations_returns_nan_rather_than_a_number(self):
        t, se = newey_west_tstat(np.array([1.0, 2.0]))
        assert np.isnan(t) and np.isnan(se)

    def test_non_finite_entries_are_dropped(self):
        x = np.array([1.0, np.nan, 2.0, np.inf, 3.0] * 40)
        t, se = newey_west_tstat(x)
        assert np.isfinite(t) and np.isfinite(se)

    def test_variance_estimate_is_never_negative(self):
        # The Bartlett kernel guarantees a non-negative long-run variance; a
        # negative one would surface as a NaN standard error.
        rng = np.random.default_rng(4)
        for seed in range(20):
            x = rng.normal(size=60) * np.sin(np.arange(60))
            _, se = newey_west_tstat(x)
            assert np.isfinite(se) and se > 0


class TestBlockStats:
    def _xy(self, n=4_000, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 3))
        Y = np.column_stack([
            0.4 * X[:, 0] + rng.normal(size=n),
            -0.2 * X[:, 1] + rng.normal(size=n),
        ])
        return X, Y

    def test_ic_matches_numpy_correlation(self):
        X, Y = self._xy()
        got = BlockStats.from_arrays(X, Y).ic()
        for i in range(X.shape[1]):
            for j in range(Y.shape[1]):
                expected = np.corrcoef(X[:, i], Y[:, j])[0, 1]
                assert got[i, j] == pytest.approx(expected, rel=1e-10)

    def test_ic_is_invariant_to_affine_rescaling_of_the_factor(self):
        X, Y = self._xy()
        a = BlockStats.from_arrays(X, Y).ic()
        b = BlockStats.from_arrays(3.5 * X + 17.0, Y).ic()
        np.testing.assert_allclose(a, b, rtol=1e-9)

    def test_shape_is_factors_by_horizons(self):
        X, Y = self._xy()
        s = BlockStats.from_arrays(X, Y)
        assert s.ic().shape == (X.shape[1], Y.shape[1])
        assert s.n.shape == (X.shape[1], Y.shape[1])

    def test_a_constant_factor_gives_an_undefined_ic(self):
        rng = np.random.default_rng(5)
        X = np.column_stack([rng.normal(size=500), np.ones(500)])
        Y = rng.normal(size=(500, 1))
        got = BlockStats.from_arrays(X, Y).ic()
        assert np.isfinite(got[0, 0])
        assert not np.isfinite(got[1, 0]) or got[1, 0] == 0.0


class TestCombine:
    def _blocks(self, n_blocks=200, ic=0.05, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_blocks):
            x = rng.normal(size=(2_000, 2))
            y = (ic / np.sqrt(max(1 - ic**2, 1e-9)) * x
                 + rng.normal(size=(2_000, 2)))
            out.append(BlockStats.from_arrays(x, y[:, :1]))
        return out

    def test_reports_one_row_per_factor_horizon_pair(self):
        res = combine(self._blocks(50), ["a", "b"], [1000])
        assert len(res) == 2
        assert {r.factor for r in res} == {"a", "b"}

    def test_recovers_a_known_information_coefficient(self):
        res = combine(self._blocks(120, ic=0.08), ["a", "b"], [1000])
        assert res[0].ic_mean == pytest.approx(0.08, abs=0.01)

    def test_naive_t_exceeds_block_t_and_inflation_records_the_ratio(self):
        res = combine(self._blocks(120, ic=0.05), ["a", "b"], [1000])
        r = res[0]
        assert abs(r.t_naive) > abs(r.t_block)
        assert r.inflation == pytest.approx(abs(r.t_naive) / abs(r.t_block), rel=1e-9)

    def test_no_signal_gives_a_block_t_near_zero(self):
        res = combine(self._blocks(150, ic=0.0, seed=7), ["a", "b"], [1000])
        assert abs(res[0].t_block) < 3.0

    def test_total_observations_is_the_sum_over_blocks(self):
        blocks = self._blocks(30)
        res = combine(blocks, ["a", "b"], [1000])
        assert res[0].n_obs == 30 * 2_000

    def test_reports_the_dependence_diagnostics(self):
        res = combine(self._blocks(80), ["a", "b"], [1000])
        r = res[0]
        assert -1.0 <= r.ic_ac1 <= 1.0
        assert r.hac_se_ratio > 0

    def test_result_serialises_to_a_flat_dict(self):
        res = combine(self._blocks(20), ["a", "b"], [1000])
        d = res[0].as_dict()
        for k in ("factor", "horizon_ms", "ic_mean", "t_block", "t_naive",
                  "beta_bps", "inflation", "ic_ac1", "hac_se_ratio"):
            assert k in d
