"""Tests for the frozen factor scaler.

Two properties carry weight here.  The first is that a unit of the transformed
factor really is one standard deviation of the variable that enters the
regression — ``beta_bps`` is the number weighed against the exchange fee, and an
earlier version of this class divided by the MAD alone, which on data with a
standard deviation eight times its MAD-implied sigma made that number an order
of magnitude too small.  The second is that the scaler is genuinely *frozen*:
applying it to later data must use the parameters fitted on the training split
and nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest

from hfalpha.features.scaler import FactorScaler, fit_scaler

NAMES = ["a", "b", "c"]


def _sample(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([
        rng.normal(loc=5.0, scale=3.0, size=n),      # shifted and scaled
        rng.standard_t(df=3, size=n) * 10.0,         # heavy tailed
        rng.normal(size=n),                          # standard
    ])


class TestUnitVariance:
    def test_transformed_training_data_has_unit_variance(self):
        s = _sample()
        sc = fit_scaler(s, NAMES)
        z = sc.transform(s)
        np.testing.assert_allclose(z.std(axis=0), 1.0, rtol=0.02)

    def test_holds_for_a_heavy_tailed_column_too(self):
        # The regression test for the MAD-only bug: a t(3) column has a
        # standard deviation far above its MAD-implied sigma.
        s = _sample()
        sc = fit_scaler(s, NAMES)
        assert sc.transform(s)[:, 1].std() == pytest.approx(1.0, rel=0.05)

    def test_transformed_data_is_approximately_centred(self):
        s = _sample()
        z = fit_scaler(s, NAMES).transform(s)
        assert np.all(np.abs(z.mean(axis=0)) < 0.1)

    def test_a_mad_only_scaler_would_misstate_one_sigma(self):
        # Direct demonstration of the defect this class was rewritten to fix:
        # dividing by the MAD alone leaves a heavy-tailed factor with a
        # standard deviation well above 1, so "bp per standard deviation" --
        # the number weighed against the fee -- comes out too small.
        s = _sample()
        col = s[:, 1]
        assert fit_scaler(s, NAMES).transform(s)[:, 1].std() == \
            pytest.approx(1.0, rel=0.05)

        centre = np.median(col)
        mad = np.median(np.abs(col - centre)) * 1.4826
        mad_only = np.clip(col - centre, -8 * mad, 8 * mad) / mad
        assert mad_only.std() > 1.25


class TestClipping:
    def test_output_is_bounded(self):
        s = _sample()
        sc = fit_scaler(s, NAMES, clip=8.0)
        z = sc.transform(s)
        assert np.all(np.isfinite(z))
        assert np.abs(z).max() < 50.0

    def test_an_extreme_new_observation_is_clipped_not_passed_through(self):
        s = _sample()
        sc = fit_scaler(s, NAMES)
        huge = np.full((1, 3), 1e12)
        z = sc.transform(huge)
        assert np.all(np.isfinite(z))
        assert np.abs(z).max() < 50.0

    def test_a_tighter_clip_bounds_the_output_more(self):
        s = _sample()
        loose = fit_scaler(s, NAMES, clip=8.0).transform(s)
        tight = fit_scaler(s, NAMES, clip=2.0).transform(s)
        assert np.abs(tight).max() < np.abs(loose).max()


class TestFrozen:
    def test_later_data_is_transformed_with_the_fitted_parameters(self):
        train = _sample(seed=0)
        sc = fit_scaler(train, NAMES)
        # A later period with a different location and scale must NOT be
        # re-standardised to unit variance; that would be look-ahead.
        later = _sample(seed=1) * 4.0 + 100.0
        z = sc.transform(later)
        assert z.std(axis=0).max() > 1.5

    def test_transform_is_deterministic(self):
        s = _sample()
        sc = fit_scaler(s, NAMES)
        np.testing.assert_array_equal(sc.transform(s[:1000]), sc.transform(s[:1000]))

    def test_transforming_a_subset_matches_the_full_transform(self):
        s = _sample()
        sc = fit_scaler(s, NAMES)
        full = sc.transform(s)
        np.testing.assert_allclose(sc.transform(s[500:600]), full[500:600])


class TestDegenerateColumns:
    def test_a_constant_column_does_not_produce_nan_or_inf(self):
        s = _sample(n=5_000)
        s[:, 2] = 7.0
        sc = fit_scaler(s, NAMES)
        z = sc.transform(s)
        assert np.all(np.isfinite(z))
        assert sc.scale[2] == 1.0

    @pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
    @pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0")
    def test_an_all_nan_column_is_survivable(self):
        s = _sample(n=5_000)
        s[:, 0] = np.nan
        sc = fit_scaler(s, NAMES)
        assert np.isfinite(sc.center[0]) and sc.scale[0] > 0


class TestPersistence:
    def test_round_trips_through_disk(self, tmp_path):
        s = _sample(n=20_000)
        sc = fit_scaler(s, NAMES)
        p = tmp_path / "scaler.npz"
        sc.save(p)
        back = FactorScaler.load(p)
        assert back.names == NAMES
        np.testing.assert_allclose(back.center, sc.center)
        np.testing.assert_allclose(back.scale, sc.scale)
        np.testing.assert_allclose(back.transform(s), sc.transform(s))

    def test_the_saved_file_records_which_factors_it_was_fitted_on(self, tmp_path):
        # Downstream stages derive their factor list from this, which is what
        # stops a flag mismatch between stages from silently changing the
        # column count.
        p = tmp_path / "s.npz"
        fit_scaler(_sample(n=1_000), NAMES).save(p)
        assert FactorScaler.load(p).names == NAMES

    def test_loads_without_pickle(self, tmp_path):
        p = tmp_path / "s.npz"
        fit_scaler(_sample(n=1_000), NAMES).save(p)
        np.load(p, allow_pickle=False)   # must not raise
