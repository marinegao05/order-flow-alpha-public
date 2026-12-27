"""Tests for configuration loading and the train/validation/test split.

``split_of`` decides which days are allowed to influence the scaler and the
model selection.  An off-by-one at a split boundary does not fail, it quietly
lets validation data into training, so the boundaries are pinned explicitly.
"""

from __future__ import annotations

import datetime as dt

import pytest

from hfalpha.config import Config, load_config


@pytest.fixture
def cfg(tmp_path):
    raw = {
        "data": {"market": "futures/um", "symbols": ["AAAUSDT", "BBBUSDT"],
                 "start": "2023-06-01", "end": "2023-06-10",
                 "raw_dir": "raw", "grid_dir": "grid", "keep_raw": False},
        "grid": {"bucket_ms": 100},
        "instrument": {"AAAUSDT": {"tick_size": 0.1, "fee_taker_bps": 5.0,
                                   "fee_maker_bps": 2.0}},
        "labels": {"horizons_ms": [100, 1000, 60000]},
        "evaluation": {"block_ms": 14_400_000, "train_end": "2023-06-04",
                       "valid_end": "2023-06-07"},
    }
    return Config(raw, tmp_path)


class TestSplit:
    def test_boundaries_are_inclusive_on_the_left_block(self, cfg):
        assert cfg.split_of(dt.date(2023, 6, 4)) == "train"
        assert cfg.split_of(dt.date(2023, 6, 5)) == "valid"
        assert cfg.split_of(dt.date(2023, 6, 7)) == "valid"
        assert cfg.split_of(dt.date(2023, 6, 8)) == "test"

    def test_every_day_in_the_sample_gets_exactly_one_split(self, cfg):
        seen = {cfg.split_of(d) for d in cfg.dates()}
        assert seen == {"train", "valid", "test"}

    def test_a_day_before_the_sample_still_classifies_as_train(self, cfg):
        assert cfg.split_of(dt.date(2020, 1, 1)) == "train"


class TestDates:
    def test_the_range_is_inclusive_at_both_ends(self, cfg):
        days = cfg.dates()
        assert days[0] == dt.date(2023, 6, 1)
        assert days[-1] == dt.date(2023, 6, 10)
        assert len(days) == 10

    def test_days_are_contiguous_and_sorted(self, cfg):
        days = cfg.dates()
        assert all((b - a).days == 1 for a, b in zip(days, days[1:]))


class TestAccessors:
    def test_exposes_symbols_bucket_and_horizons(self, cfg):
        assert cfg.symbols == ["AAAUSDT", "BBBUSDT"]
        assert cfg.bucket_ms == 100
        assert cfg.horizons_ms == [100, 1000, 60000]

    def test_instrument_specs_are_typed(self, cfg):
        inst = cfg.instrument("AAAUSDT")
        assert inst.symbol == "AAAUSDT"
        assert inst.tick_size == 0.1
        assert inst.fee_taker_bps == 5.0

    def test_an_unknown_instrument_raises(self, cfg):
        with pytest.raises(KeyError):
            cfg.instrument("ZZZUSDT")

    def test_path_creates_the_directory_under_the_root(self, cfg, tmp_path):
        p = cfg.path("grid_dir")
        assert p == tmp_path / "grid"
        assert p.is_dir()

    def test_raw_sections_remain_reachable(self, cfg):
        assert cfg["evaluation"]["block_ms"] == 14_400_000


class TestRealConfig:
    """The checked-in config must stay internally consistent."""

    def test_loads_and_is_cached(self):
        a, b = load_config(), load_config()
        assert a is b

    def test_every_symbol_has_an_instrument_spec(self):
        c = load_config()
        for s in c.symbols:
            assert c.instrument(s).tick_size > 0

    def test_horizons_are_multiples_of_the_bucket(self):
        c = load_config()
        for h in c.horizons_ms:
            assert h % c.bucket_ms == 0

    def test_the_split_boundaries_lie_inside_the_sample(self):
        c = load_config()
        days = c.dates()
        assert {c.split_of(d) for d in days} == {"train", "valid", "test"}

    def test_blocks_are_long_relative_to_the_longest_label(self):
        c = load_config()
        assert c["evaluation"]["block_ms"] > 10 * max(c.horizons_ms)
