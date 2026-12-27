"""Boundary, ledger, causal masking and holdout regression tests."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from hfalpha.backtest.engine import run_backtest
from hfalpha.backtest.execution import delayed_valid, execute_day
from hfalpha.backtest.maker import simulate_passive_side
from hfalpha.backtest.selection import daily_hac, evaluate_fixed
from hfalpha.evaluation.panel import complete_windows, feature_ready, observable_mask


def run(target, price, day, latency=0, fee=0.):
    return run_backtest(np.array(target), price, price, price, day, latency_buckets=latency,
                        fee_bps=fee, threshold=1., bucket_ms=100)


def test_no_return_across_last_bucket_gap():
    r = run([0, 1, 0, 0], [100, 100, 101, 101], [0, 0, 1, 1])
    assert r.gross_bps_per_day == 0
    assert r.turnover_per_day == 0


def test_delayed_order_does_not_survive_midnight():
    r = run([0, 1, 0, 0, 0, 0], [100, 100, 80, 90, 120, 121], [0, 0, 1, 1, 1, 1], 2)
    assert r.gross_bps_per_day == r.turnover_per_day == 0


def test_daily_closing_cost_and_drawdown_include_first_day():
    r = run([1] * 6, [100]*3 + [1000]*3, [0]*3 + [1]*3, fee=2.)
    assert r.turnover_per_day == 2
    assert r.cost_bps_per_day == 4
    assert r.max_drawdown_bps == 8
    assert r.gross_bps_per_day == 0


def test_bid_ask_side_cost_is_independent_of_mark_choice():
    # A round trip buys at 102 and sells at 104, irrespective of microprice.
    target = np.array([[1., -1.], [1., -1.], [1., -1.]])
    for mark in ([101.9, 103., 104.2], [100., 102., 106.]):
        x = execute_day(target, mark, [100., 102., 104.], [102., 104., 106.], latency=0)
        np.testing.assert_allclose(x.net(.5).sum(0), np.log([104/102, 100/106])*1e4-1)
        np.testing.assert_array_equal(x.turnover.sum(0), [2, 2])


def test_prefix_unchanged_when_a_quiet_run_continues():
    before = np.r_[1, np.zeros(49)]
    long = observable_mask(np.r_[before, np.zeros(30), 1], 100)
    assert long[:50].all() and not long[50] and long[-1]
    np.testing.assert_array_equal(observable_mask(before, 100), long[:len(before)])
    assert not observable_mask([0, 0, 1], 100)[0]


def test_trade_freeze_recovery_and_terminal_outage():
    price = np.array([100., 100., 100., 105., 105.])
    x = execute_day(np.ones(5), price, price, price, latency=0,
                    observable=[True, False, False, True, True])
    np.testing.assert_array_equal(x.position, [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(x.turnover, [1, 0, 0, 1, 0])
    assert x.gross.sum() == pytest.approx(1e4*np.log(1.05))
    with pytest.raises(ValueError, match="day-end"):
        execute_day(np.ones(5), price, price, price, latency=0, observable=[1, 1, 1, 0, 0])


def test_decisions_cannot_cross_gaps():
    ok = [True, False, True, True, True]
    np.testing.assert_array_equal(feature_ready(ok, 2), [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(delayed_valid(ok, 2), [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(complete_windows(ok, 2), [0, 0, 1, 0, 0])
    assert not delayed_valid(ok, 20).any()
    assert not complete_windows(ok, 20).any()


@pytest.mark.parametrize("bad", [-1, 1.5])
def test_invalid_latency_rejected(bad):
    with pytest.raises(ValueError):
        execute_day([0], [10], [10], [10], latency=bad)


def test_book_and_array_validation():
    with pytest.raises(ValueError):
        execute_day([0], [10], [11], [12], latency=0)
    with pytest.raises(ValueError):
        run([1, 2], [3, 4], [1, 0])
    with pytest.raises(ValueError):
        run([], [], [])


def maker(live, vol):
    n = len(live)
    p = np.full(n, 100.)
    return simulate_passive_side("bid", p, np.zeros(n), np.array(vol), p, [1, 3], 100,
                                 quote_mask=np.arange(n) == 0, observable=live)


def test_maker_does_not_clip_markout_to_last_tick():
    result = maker([1]*4, [0, 0, 1, 1])
    assert result.n_fills == 1
    assert result.n_marked == {100: 1, 300: 0}
    assert np.isnan(result.pnl_bps[300])


def test_maker_cannot_wait_or_measure_across_an_outage():
    assert maker([1, 0, 1, 1, 1], [0, 0, 1, 1, 1]).n_fills == 0
    r = maker([1, 1, 1, 0, 1], [0, 1, 1, 1, 1])
    assert r.n_marked == {100: 1, 300: 0}


def test_maker_combines_both_sides_by_volume_and_preserves_empty_days(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    pool = import_module("07_maker").daily_markout
    records = {(0, "signal", "bid"): {"count_5000": 3, "sum_5000": 6.},
               (0, "signal", "ask"): {"count_5000": 1, "sum_5000": -2.}}
    day = pool("2023-06-01", records, 0, "signal")
    assert day["n_marked"] == 4 and day["markout_bps"] == 1.
    for r in records.values():
        r.update(count_5000=0, sum_5000=0.)
    assert pool("2023-06-02", records, 0, "signal")["markout_bps"] is None


def test_train_selection_is_independent_of_future_performance():
    gross = np.array([[3., 2., 100.], [1., 3., 0.], [-4., 99., 2.]])
    turn = np.ones_like(gross)
    turn[0, 2] = 0
    def evaluate():
        return evaluate_fixed(gross, np.zeros_like(gross), turn, ["a", "b", "inactive"],
                              np.array(["d1", "d2", "d3"]), np.array(["train", "valid", "test"]), 1, 100)
    daily, summary = evaluate()
    assert summary[2]["strategies"] == "a" and summary[2]["net_bps_per_day"] == -5
    assert summary[5]["strategies"] == "a|b"
    assert daily[2]["net_bps"] == -5
    gross[1:, 1] = 1e7
    assert evaluate()[1][2] == summary[2]
    turn[:] = 0
    with pytest.raises(ValueError):
        evaluate()


def test_hac_short_or_constant_sample_is_not_significant():
    for x in ([], [1, 2], [1]*5):
        assert np.isnan(daily_hac(x)).all()
    assert np.isnan(daily_hac([1, 3, 2, 4, 1])).all()
    assert np.isfinite(daily_hac(np.arange(20))).all()
