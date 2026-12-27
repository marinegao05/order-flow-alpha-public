"""Checks for the public reproduction commands. No exchange access required."""

from importlib import import_module
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module


def test_manifest_resume_preserves_prior_days(tmp_path, scripts):
    save = scripts("01_build_grid").save_progress
    path = tmp_path / "manifest.csv"
    first = {"symbol": "BTCUSDT", "day": "2023-06-01", "n_trades": 4}
    second = {**first, "day": "2023-06-02", "n_trades": 5}
    save(path, [first])
    save(path, [second])
    save(path, [{**second, "n_trades": 6}])
    assert pl.read_csv(path).to_dicts() == [first, {**second, "n_trades": 6}]


def test_portfolio_zero_uses_turnover_not_best_member(scripts):
    line = scripts("06_figures").portfolio_line
    table = pl.DataFrame({"turnover_per_day": [3., 1., 10.],
                          "breakeven_fee_bps": [0.2, 0.4, 0.1]})
    intercept, slope = line(table, n=2)
    assert intercept == pytest.approx(0.5)
    assert slope == pytest.approx(2.)
    assert intercept / slope == pytest.approx(0.25)


def test_unavailable_strategy_cannot_win_portfolio_sort(scripts):
    line = scripts("06_figures").portfolio_line
    table = pl.DataFrame({"turnover_per_day": [0., 10.],
                          "breakeven_fee_bps": [float("nan"), 0.2]})
    assert line(table, n=1) == pytest.approx((2., 10.))
    with pytest.raises(ValueError):
        line(table, n=2)


def test_partial_grid_never_marked_ready(tmp_path, monkeypatch, scripts):
    import datetime as dt
    from hfalpha.config import Config

    build = scripts("01_build_grid")
    cfg = Config({"data": {"market": "test", "raw_dir": "a", "grid_dir": "b",
                           "keep_raw": True}, "grid": {"bucket_ms": 100},
                  "instrument": {"BTCUSDT": {"tick_size": 0.1, "fee_taker_bps": 5,
                                             "fee_maker_bps": 2}}}, tmp_path)
    monkeypatch.setattr(build, "load_config", lambda: cfg)
    monkeypatch.setattr(build.binance, "download_day", lambda *args: tmp_path / "stub.zip")
    monkeypatch.setattr(build.ingest, "build_grid", lambda *args: None)
    monkeypatch.setattr(build.ingest, "check_grid", lambda *args: None)
    monkeypatch.setattr(build.ingest, "qc_stats", lambda *args: {})

    def interrupted(df, path):
        path.write_bytes(b"partial")
        raise OSError("out of space")

    monkeypatch.setattr(build.ingest, "write_grid", interrupted)
    day = dt.date(2023, 6, 1)
    assert "error" in build.process_day("BTCUSDT", day)
    assert not build.ingest.grid_path(cfg.path("grid_dir"), "BTCUSDT", day).exists()


def test_default_paths_keep_placebos_separate(scripts):
    output = scripts("02_factor_eval").default_output
    assert [output(lag) for lag in (0, 3, 7, 11)] == [
        "reports/full", "reports/placebo_lag3", "reports/placebo", "reports/placebo_lag11"
    ]
