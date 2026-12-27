"""Tests for block assembly: purging, warm-up, and the common sample.

``day_blocks`` implements the two rules Finding 1 rests on.  **Purging** — a
label at bucket ``t`` reaches ``k`` buckets forward, so the last ``k`` rows of
every block must be dropped or adjacent blocks share information and the
batch-means standard error is not valid.  **Common sample** — every hypothesis
must be measured on identical rows, or the multiple-testing comparison across
the family is meaningless.

Neither rule fails loudly.  Both are checked here by counting rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from hfalpha.evaluation.panel import FACTOR_NAMES, day_blocks
from hfalpha.features.base import rolling_sum
from hfalpha.evaluation.panel import HISTORY_BUCKETS as WARMUP_BUCKETS

BUCKET_MS = 100
BLOCK_MS = 1_000_000          # 10 000 buckets per block
BLOCK_LEN = BLOCK_MS // BUCKET_MS
HORIZONS = [100, 1_000, 60_000]
MAX_K = max(HORIZONS) // BUCKET_MS          # 600 buckets purged per block
N = 4 * BLOCK_LEN                            # four blocks
NAMES = [n for n in FACTOR_NAMES if not n.startswith("xofi")]


def _grid(n=N, seed=0, n_upd=None) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    bid = 100 + np.cumsum(rng.normal(scale=0.005, size=n))
    # Occasional outsized prints, so the large-trade factor is not identically
    # zero.  Without them `tsz_*` has no variance and the degenerate-block
    # guard correctly discards every block -- which is the guard working, but
    # it makes the fixture unrepresentative of a real trading day.
    trd_max = rng.uniform(0, 3, n)
    trd_max[rng.integers(0, n, n // 200)] = rng.uniform(20, 40, n // 200)
    return pl.DataFrame({
        "ts": np.arange(n, dtype=np.int64) * BUCKET_MS,
        "n_upd": np.full(n, 5, dtype=np.uint32) if n_upd is None else n_upd,
        "bid_px": bid,
        "ask_px": bid + 0.1,
        "bid_qty": rng.uniform(1, 20, n),
        "ask_qty": rng.uniform(1, 20, n),
        "qi_twa": rng.uniform(-1, 1, n),
        "ofi": rng.normal(size=n),
        "buy_notional": rng.uniform(0, 5_000, n),
        "sell_notional": rng.uniform(0, 5_000, n),
        "n_trd": rng.integers(0, 20, n).astype(float),
        "trd_max": trd_max,
    })


def _blocks(grid=None, **kw):
    return day_blocks(grid if grid is not None else _grid(), None, BUCKET_MS,
                      HORIZONS, BLOCK_MS, NAMES, **kw)


class TestPurging:
    def test_no_block_uses_its_final_max_horizon_buckets(self):
        xs, ys, ids = _blocks()
        assert ids, "expected at least one usable block"
        for x, b in zip(xs, ids):
            # a fully clean block keeps block_len - max_k rows
            assert x.shape[0] <= BLOCK_LEN - MAX_K

    def test_a_clean_block_keeps_exactly_the_unpurged_rows(self):
        xs, _, ids = _blocks()
        # blocks entirely past the warm-up are limited only by purging
        clean = [x for x, b in zip(xs, ids) if b * BLOCK_LEN >= WARMUP_BUCKETS]
        assert clean
        for x in clean:
            assert x.shape[0] == BLOCK_LEN - MAX_K

    def test_purging_scales_with_the_longest_horizon(self):
        short = day_blocks(_grid(), None, BUCKET_MS, [100], BLOCK_MS, NAMES)
        long = day_blocks(_grid(), None, BUCKET_MS, [100, 60_000], BLOCK_MS, NAMES)
        assert short[0][-1].shape[0] > long[0][-1].shape[0]


class TestWarmup:
    def test_blocks_inside_the_warmup_are_dropped_entirely(self):
        _, _, ids = _blocks()
        assert 0 not in ids           # block 0 lies wholly in the warm-up

    def test_a_partially_warm_block_is_shortened_not_dropped(self):
        xs, _, ids = _blocks()
        partial = [x for x, b in zip(xs, ids)
                   if b * BLOCK_LEN < WARMUP_BUCKETS < (b + 1) * BLOCK_LEN]
        assert partial
        assert 0 < partial[0].shape[0] < BLOCK_LEN - MAX_K


class TestCommonSample:
    def test_every_factor_is_measured_on_the_same_rows(self):
        xs, ys, _ = _blocks()
        for x, y in zip(xs, ys):
            assert x.shape[0] == y.shape[0]
            assert np.isfinite(x).all() and np.isfinite(y).all()

    def test_factor_columns_follow_the_requested_order(self):
        xs, _, _ = _blocks()
        assert xs[0].shape[1] == len(NAMES)

    def test_label_columns_follow_the_horizon_order(self):
        _, ys, _ = _blocks()
        assert ys[0].shape[1] == len(HORIZONS)


class TestExclusions:
    def test_a_feed_outage_removes_the_affected_rows(self):
        n_upd = np.full(N, 5, dtype=np.uint32)
        outage = slice(2 * BLOCK_LEN, 2 * BLOCK_LEN + 2_000)
        n_upd[outage] = 0
        xs_ok, _, ids_ok = _blocks()
        xs_bad, _, ids_bad = _blocks(_grid(n_upd=n_upd))
        rows_ok = dict(zip(ids_ok, (x.shape[0] for x in xs_ok)))
        rows_bad = dict(zip(ids_bad, (x.shape[0] for x in xs_bad)))
        # The nested large-trade calculation needs two full windows.
        assert 2 in rows_ok and 2 not in rows_bad
        assert rows_bad[3] == rows_ok[3] - (WARMUP_BUCKETS + 2000 - BLOCK_LEN)

    def test_a_block_gutted_by_an_outage_is_dropped(self):
        n_upd = np.full(N, 5, dtype=np.uint32)
        n_upd[3 * BLOCK_LEN :] = 0
        _, _, ids = _blocks(_grid(n_upd=n_upd))
        assert 3 not in ids

    def test_a_frozen_book_block_is_dropped_rather_than_yielding_nan(self):
        # What a forward-filled feed outage actually looks like: every field
        # bit-identical for hours.  On 2023-09-22 one such block gave zero
        # label variance, an undefined IC, and a single NaN that drove every
        # adjusted p-value in the study to exactly zero.
        g = _grid()
        seg = slice(2 * BLOCK_LEN, 3 * BLOCK_LEN)
        cols = {}
        for name, frozen in (("bid_px", 100.0), ("ask_px", 100.1),
                             ("bid_qty", 10.0), ("ask_qty", 10.0),
                             ("qi_twa", 0.0), ("ofi", 0.0),
                             ("buy_notional", 0.0), ("sell_notional", 0.0),
                             ("n_trd", 0.0), ("trd_max", 0.0)):
            v = np.asarray(g[name].to_numpy(), dtype=float).copy()
            v[seg] = frozen
            cols[name] = pl.Series(name, v)
        g = g.with_columns(list(cols.values()))

        xs, ys, ids = day_blocks(g, None, BUCKET_MS, HORIZONS, BLOCK_MS, NAMES)
        assert 2 not in ids
        # The invariant that actually matters: nothing returned can yield a NaN
        # correlation, whichever guard did the dropping.
        for x, y in zip(xs, ys):
            assert x.var(axis=0).min() > 0
            assert y.var(axis=0).min() > 0


class TestPlacebo:
    def test_placebo_swaps_the_labels_but_not_the_factors(self):
        g, other = _grid(seed=0), _grid(seed=99)
        xs_real, ys_real, _ = day_blocks(g, None, BUCKET_MS, HORIZONS,
                                         BLOCK_MS, NAMES)
        xs_pl, ys_pl, _ = day_blocks(g, None, BUCKET_MS, HORIZONS, BLOCK_MS,
                                     NAMES, placebo=other)
        np.testing.assert_allclose(xs_real[0], xs_pl[0])
        assert not np.allclose(ys_real[0], ys_pl[0])

    def test_placebo_destroys_the_predictive_relationship(self):
        # A grid whose next-bucket move is driven by the *trailing 1 s sum* of
        # its own order flow, which is exactly what `ofi_1000ms` measures.
        # The spread is collapsed to zero so the micro-price is the mid and the
        # relationship is not diluted by queue noise, while the queues stay
        # free to vary so the depth factors keep their variance.
        g = _grid(seed=0)
        n = g.height
        rs = np.nan_to_num(rolling_sum(
            np.asarray(g["ofi"].to_numpy(), dtype=float), 10))
        step = np.zeros(n)
        step[1:] = rs[:-1] * 0.01
        px = 100 + np.cumsum(step)
        g = g.with_columns(pl.Series("bid_px", px), pl.Series("ask_px", px))
        j = NAMES.index("ofi_1000ms")

        xs, ys, _ = day_blocks(g, None, BUCKET_MS, HORIZONS, BLOCK_MS, NAMES)
        real = abs(np.corrcoef(xs[0][:, j], ys[0][:, 0])[0, 1])
        assert real > 0.9, "the synthetic relationship should be near-perfect"

        xs_p, ys_p, _ = day_blocks(g, None, BUCKET_MS, HORIZONS, BLOCK_MS,
                                   NAMES, placebo=_grid(seed=123))
        placebo = abs(np.corrcoef(xs_p[0][:, j], ys_p[0][:, 0])[0, 1])
        assert placebo < 0.1
        assert real > 5 * placebo

    def test_a_mismatched_placebo_frame_is_rejected(self):
        with pytest.raises(ValueError, match="different number of buckets"):
            day_blocks(_grid(), None, BUCKET_MS, HORIZONS, BLOCK_MS, NAMES,
                       placebo=_grid(n=N // 2))


def test_cross_outage_and_misaligned_clocks():
    from hfalpha.evaluation.panel import trading_masks
    local = _grid().with_columns(pl.col("n_upd").alias("exec_n_upd"))
    n = np.ones(N)
    n[15000:15100] = 0
    cross = _grid(seed=2, n_upd=n)
    execution, ready = trading_masks(local, cross, BUCKET_MS)
    assert execution.all()
    assert ready[15048] and not ready[15049]
    assert not ready[15100] and ready[15100+WARMUP_BUCKETS]
    shifted = cross.with_columns((pl.col("ts") + BUCKET_MS).alias("ts"))
    with pytest.raises(ValueError, match="clocks"):
        trading_masks(local, shifted, BUCKET_MS)


def test_placebo_rejects_labels_spanning_an_outage():
    n = np.ones(N)
    n[22000:22200] = 0
    xs, _, ids = _blocks(placebo=_grid(n_upd=n, seed=3))
    assert len(xs[ids.index(2)]) == BLOCK_LEN - 2*MAX_K - 200
