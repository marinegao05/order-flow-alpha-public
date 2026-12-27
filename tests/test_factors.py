"""Sign and structure tests for the factor family.

A sign error in a factor definition does not crash and does not look wrong: it
produces a plausible IC with the wrong sign, and every downstream stage happily
reports it.  Nothing else in the suite would catch it, so each base signal is
driven with a synthetic book in which the correct sign is unambiguous.

The convention under test throughout: **positive means the factor is bullish
for the forward return.**
"""

from __future__ import annotations

import numpy as np
import polars as pl

from hfalpha.features.factors import (
    BASE_SIGNALS,
    WARMUP_BUCKETS,
    WINDOWS_MS,
    build_factors,
    factor_grid,
    factor_name,
)

N = WARMUP_BUCKETS + 500       # enough rows to clear the warm-up
BUCKET_MS = 100


def _grid(**over) -> pl.DataFrame:
    """A neutral synthetic grid: balanced book, no flow, flat price."""
    base = {
        "ts": np.arange(N, dtype=np.int64) * BUCKET_MS,
        "ofi": np.zeros(N),
        "qi_twa": np.zeros(N),
        "bid_qty": np.full(N, 10.0),
        "ask_qty": np.full(N, 10.0),
        "buy_notional": np.full(N, 1_000.0),
        "sell_notional": np.full(N, 1_000.0),
        "n_trd": np.full(N, 5.0),
        "trd_max": np.full(N, 1.0),
        "micro_px": np.full(N, 100.0),
    }
    base.update(over)
    return pl.DataFrame(base)


def _tail(df: pl.DataFrame, name: str) -> np.ndarray:
    """Factor values after the warm-up region."""
    return df[name].to_numpy()[WARMUP_BUCKETS + 50 :]


class TestFamilyStructure:
    def test_grid_is_the_advertised_size_and_order(self):
        g = factor_grid()
        assert len(g) == len(BASE_SIGNALS) * len(WINDOWS_MS) == 40
        assert g[0] == (BASE_SIGNALS[0], WINDOWS_MS[0])
        # signal-major ordering, so a family is contiguous
        assert [s for s, _ in g[: len(WINDOWS_MS)]] == [BASE_SIGNALS[0]] * len(WINDOWS_MS)

    def test_every_factor_is_emitted(self):
        out = build_factors(_grid(), BUCKET_MS)
        for s, w in factor_grid():
            assert factor_name(s, w) in out.columns

    def test_conditioning_variables_travel_with_the_factors(self):
        out = build_factors(_grid(), BUCKET_MS)
        for c in ("cond_rv", "cond_depth", "cond_intensity", "cond_vpin"):
            assert c in out.columns

    def test_warmup_region_is_nan_for_the_longest_window(self):
        out = build_factors(_grid(ofi=np.ones(N)), BUCKET_MS)
        col = out[factor_name("ofi", max(WINDOWS_MS))].to_numpy()
        assert np.isnan(col[: WARMUP_BUCKETS - 1]).all()
        assert np.isfinite(col[WARMUP_BUCKETS:]).any()

    def test_row_count_and_timestamps_are_preserved(self):
        g = _grid()
        out = build_factors(g, BUCKET_MS)
        assert out.height == g.height
        np.testing.assert_array_equal(out["ts"].to_numpy(), g["ts"].to_numpy())


class TestSigns:
    """Each base signal, driven so that only one sign can be correct."""

    def test_ofi_is_positive_when_net_book_pressure_is_positive(self):
        out = build_factors(_grid(ofi=np.full(N, 2.0)), BUCKET_MS)
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("ofi", w)).mean() > 0, w

    def test_ofi_is_negative_when_net_book_pressure_is_negative(self):
        out = build_factors(_grid(ofi=np.full(N, -2.0)), BUCKET_MS)
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("ofi", w)).mean() < 0, w

    def test_qi_is_positive_when_the_bid_queue_dominates(self):
        out = build_factors(_grid(qi_twa=np.full(N, 0.6)), BUCKET_MS)
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("qi", w)).mean() > 0, w

    def test_dpth_is_positive_when_bid_depth_exceeds_ask_depth(self):
        out = build_factors(
            _grid(bid_qty=np.full(N, 40.0), ask_qty=np.full(N, 10.0)), BUCKET_MS
        )
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("dpth", w)).mean() > 0, w

    def test_dpth_is_negative_when_ask_depth_dominates(self):
        out = build_factors(
            _grid(bid_qty=np.full(N, 10.0), ask_qty=np.full(N, 40.0)), BUCKET_MS
        )
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("dpth", w)).mean() < 0, w

    def test_tfi_is_positive_when_takers_are_buying(self):
        out = build_factors(
            _grid(buy_notional=np.full(N, 3_000.0),
                  sell_notional=np.full(N, 1_000.0)), BUCKET_MS
        )
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("tfi", w)).mean() > 0, w

    def test_tfi_is_bounded_by_one_in_absolute_value(self):
        out = build_factors(
            _grid(buy_notional=np.full(N, 5_000.0),
                  sell_notional=np.zeros(N)), BUCKET_MS
        )
        v = _tail(out, factor_name("tfi", WINDOWS_MS[0]))
        assert np.all(np.abs(v) <= 1.0 + 1e-9)

    def test_mom_is_positive_when_the_price_has_been_rising(self):
        px = 100.0 * np.exp(np.linspace(0, 0.02, N))
        out = build_factors(_grid(micro_px=px), BUCKET_MS)
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("mom", w)).mean() > 0, w

    def test_mom_is_negative_when_the_price_has_been_falling(self):
        px = 100.0 * np.exp(np.linspace(0, -0.02, N))
        out = build_factors(_grid(micro_px=px), BUCKET_MS)
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("mom", w)).mean() < 0, w

    def test_lam_shares_the_sign_of_the_order_flow(self):
        pos = build_factors(_grid(ofi=np.full(N, 3.0)), BUCKET_MS)
        neg = build_factors(_grid(ofi=np.full(N, -3.0)), BUCKET_MS)
        for w in WINDOWS_MS:
            assert _tail(pos, factor_name("lam", w)).mean() > 0, w
            assert _tail(neg, factor_name("lam", w)).mean() < 0, w

    def test_lam_scales_inversely_with_depth(self):
        # The same flow through a thinner book must register as a larger signal.
        thin = build_factors(
            _grid(ofi=np.full(N, 3.0), bid_qty=np.full(N, 1.0),
                  ask_qty=np.full(N, 1.0)), BUCKET_MS)
        thick = build_factors(
            _grid(ofi=np.full(N, 3.0), bid_qty=np.full(N, 100.0),
                  ask_qty=np.full(N, 100.0)), BUCKET_MS)
        w = WINDOWS_MS[0]
        assert _tail(thin, factor_name("lam", w)).mean() > \
            _tail(thick, factor_name("lam", w)).mean()

    def test_tsz_is_positive_when_large_trades_are_buys(self):
        trd_max = np.full(N, 1.0)
        buy = np.full(N, 1_000.0)
        sell = np.full(N, 1_000.0)
        big = np.arange(WARMUP_BUCKETS + 100, N, 10)   # occasional large prints
        trd_max[big] = 20.0
        buy[big] = 9_000.0
        out = build_factors(
            _grid(trd_max=trd_max, buy_notional=buy, sell_notional=sell), BUCKET_MS
        )
        assert _tail(out, factor_name("tsz", WINDOWS_MS[1])).mean() > 0

    def test_tsz_ignores_ordinary_sized_trades(self):
        # An imbalance carried entirely by normal-sized prints is not a
        # large-trade signal and must not register as one.
        out = build_factors(
            _grid(buy_notional=np.full(N, 3_000.0),
                  sell_notional=np.full(N, 1_000.0),
                  trd_max=np.full(N, 1.0)), BUCKET_MS
        )
        v = _tail(out, factor_name("tsz", WINDOWS_MS[1]))
        assert abs(v.mean()) < 1e-9


class TestCrossAsset:
    def test_xofi_is_nan_without_the_other_instrument(self):
        out = build_factors(_grid(), BUCKET_MS, cross=None)
        for w in WINDOWS_MS:
            assert np.isnan(out[factor_name("xofi", w)].to_numpy()).all()

    def test_xofi_takes_the_sign_of_the_other_book(self):
        cross = _grid(ofi=np.full(N, 4.0))
        out = build_factors(_grid(), BUCKET_MS, cross=cross)
        for w in WINDOWS_MS:
            assert _tail(out, factor_name("xofi", w)).mean() > 0, w

    def test_xofi_ignores_the_own_book(self):
        # Own-book flow must not leak into the cross-asset factor.
        cross = _grid(ofi=np.zeros(N))
        out = build_factors(_grid(ofi=np.full(N, 9.0)), BUCKET_MS, cross=cross)
        v = _tail(out, factor_name("xofi", WINDOWS_MS[0]))
        assert abs(v.mean()) < 1e-9

    def test_a_mismatched_cross_frame_is_ignored_rather_than_misaligned(self):
        short = _grid().head(N // 2)
        out = build_factors(_grid(), BUCKET_MS, cross=short)
        assert np.isnan(out[factor_name("xofi", WINDOWS_MS[0])].to_numpy()).all()


class TestNoLookAhead:
    def test_a_future_shock_does_not_move_earlier_factor_values(self):
        rng = np.random.default_rng(0)
        ofi = rng.normal(size=N)
        cut = WARMUP_BUCKETS + 200
        shocked = ofi.copy()
        shocked[cut:] = 500.0

        a = build_factors(_grid(ofi=ofi), BUCKET_MS)
        b = build_factors(_grid(ofi=shocked), BUCKET_MS)
        for s in ("ofi", "lam"):
            for w in WINDOWS_MS:
                col = factor_name(s, w)
                np.testing.assert_allclose(
                    a[col].to_numpy()[WARMUP_BUCKETS:cut],
                    b[col].to_numpy()[WARMUP_BUCKETS:cut],
                    rtol=1e-5, atol=1e-8,
                    err_msg=f"{col} changed before the shock",
                )
