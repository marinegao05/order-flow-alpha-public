"""Tests for the factor-structure analysis.

The claim this code is used to make -- "the 40-factor family contains only a
handful of distinct signals" -- is only worth anything if the dimensionality
measures behave correctly on cases where the answer is known, and if the
greedy selection really does charge a duplicate factor nothing for being a
duplicate.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.evaluation.structure import (
    Moments,
    effective_rank,
    greedy_forward_selection,
)


def _moments(X, Y):
    return Moments.from_arrays(np.asarray(X, float), np.asarray(Y, float))


class TestMoments:
    def test_covariance_matches_numpy(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(2_000, 5))
        Y = rng.normal(size=(2_000, 2))
        m = _moments(X, Y)
        np.testing.assert_allclose(m.cov_xx(), np.cov(X.T, bias=True), atol=1e-9)
        np.testing.assert_allclose(m.var_y(), Y.var(0), atol=1e-9)

    def test_cross_covariance_matches_numpy(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(1_500, 4))
        Y = 2 * X[:, :1] + rng.normal(size=(1_500, 1))
        m = _moments(X, Y)
        expected = ((X - X.mean(0)).T @ (Y - Y.mean(0))) / X.shape[0]
        np.testing.assert_allclose(m.cov_xy(), expected, atol=1e-9)

    def test_addition_equals_pooling_the_raw_data(self):
        rng = np.random.default_rng(2)
        X, Y = rng.normal(size=(900, 3)), rng.normal(size=(900, 2))
        pooled = _moments(X, Y)
        split = _moments(X[:400], Y[:400]) + _moments(X[400:], Y[400:])
        assert split.n == pooled.n
        np.testing.assert_allclose(split.cov_xx(), pooled.cov_xx(), atol=1e-9)
        np.testing.assert_allclose(split.cov_xy(), pooled.cov_xy(), atol=1e-9)

    def test_correlation_has_unit_diagonal(self):
        rng = np.random.default_rng(3)
        m = _moments(rng.normal(size=(500, 6)) * [1, 10, 100, 0.1, 5, 2],
                     rng.normal(size=(500, 1)))
        np.testing.assert_allclose(np.diag(m.corr_xx()), 1.0, atol=1e-9)


class TestEffectiveRank:
    def test_identical_factors_have_rank_one(self):
        corr = np.ones((8, 8))
        assert effective_rank(corr)["participation_ratio"] == pytest.approx(1.0, abs=1e-6)

    def test_orthogonal_factors_have_full_rank(self):
        corr = np.eye(8)
        r = effective_rank(corr)
        assert r["participation_ratio"] == pytest.approx(8.0, rel=1e-6)
        assert r["n_for_95pct"] == 8

    def test_two_tight_clusters_give_rank_near_two(self):
        rng = np.random.default_rng(4)
        n = 5_000
        a, b = rng.normal(size=n), rng.normal(size=n)
        cols = [a + 0.02 * rng.normal(size=n) for _ in range(5)]
        cols += [b + 0.02 * rng.normal(size=n) for _ in range(5)]
        X = np.column_stack(cols)
        pr = effective_rank(_moments(X, X[:, :1]).corr_xx())["participation_ratio"]
        assert 1.8 < pr < 2.4

    def test_rank_is_between_one_and_the_factor_count(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(2_000, 12))
        X[:, 3] = X[:, 0] + 0.01 * rng.normal(size=2_000)
        r = effective_rank(_moments(X, X[:, :1]).corr_xx())
        assert 1.0 <= r["participation_ratio"] <= 12.0


class TestGreedyForwardSelection:
    def test_picks_the_informative_factor_first(self):
        rng = np.random.default_rng(6)
        n = 20_000
        X = rng.normal(size=(n, 6))
        Y = (1.5 * X[:, 4] + rng.normal(scale=2.0, size=n)).reshape(-1, 1)
        path = greedy_forward_selection(_moments(X, Y), 0, max_k=3)
        assert path[0]["factor_index"] == 4

    def test_a_duplicate_adds_essentially_nothing(self):
        rng = np.random.default_rng(7)
        n = 30_000
        base = rng.normal(size=n)
        X = np.column_stack([base, base + 1e-3 * rng.normal(size=n),
                             rng.normal(size=n)])
        Y = (base + rng.normal(scale=1.5, size=n)).reshape(-1, 1)
        path = greedy_forward_selection(_moments(X, Y), 0, max_k=3)
        # first pick is one of the duplicated pair; the second pick of that pair
        # must buy almost no additional explanatory power
        assert path[0]["factor_index"] in (0, 1)
        assert path[1]["incremental_r2"] < 0.02 * path[0]["incremental_r2"]

    def test_cumulative_r2_is_nondecreasing_and_bounded(self):
        rng = np.random.default_rng(8)
        n = 10_000
        X = rng.normal(size=(n, 8))
        Y = (X[:, :3] @ [1.0, -0.5, 0.3] + rng.normal(size=n)).reshape(-1, 1)
        path = greedy_forward_selection(_moments(X, Y), 0, max_k=8)
        r2 = [p["cumulative_r2"] for p in path]
        assert all(np.diff(r2) >= -1e-12)
        assert 0.0 <= r2[-1] <= 1.0

    def test_recovers_the_true_number_of_signals(self):
        # three independent drivers, each duplicated four times
        rng = np.random.default_rng(9)
        n = 40_000
        drivers = rng.normal(size=(n, 3))
        X = np.column_stack([drivers[:, i] + 0.05 * rng.normal(size=n)
                             for i in range(3) for _ in range(4)])
        Y = (drivers @ [1.0, 0.8, 0.6] + rng.normal(scale=2.0, size=n)).reshape(-1, 1)
        path = greedy_forward_selection(_moments(X, Y), 0, max_k=6)
        inc = [p["incremental_r2"] for p in path]
        # the fourth addition should be an order of magnitude smaller than the third
        assert inc[3] < 0.1 * inc[2]

    def test_degenerate_label_returns_empty(self):
        X = np.random.default_rng(10).normal(size=(100, 3))
        Y = np.ones((100, 1))
        assert greedy_forward_selection(_moments(X, Y), 0) == []
