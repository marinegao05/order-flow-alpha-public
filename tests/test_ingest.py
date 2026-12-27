"""Tests for the raw-archive reduction.

``ingest`` is the largest module in the pipeline and the one every result
depends on.  The checks that matter are the ones whose failure would be
invisible downstream:

* the **aggressor sign**.  ``is_buyer_maker = true`` means the resting order was
  a bid and the *taker sold*.  Getting it backwards inverts every trade-flow
  factor in the study and nothing else would notice.
* **bucket alignment** -- a row's aggregates must describe the interval that
  ends at its timestamp, not the one that starts there.
* **within-bucket accumulation** of order flow, which is the whole reason the
  grid is built from events rather than from snapshots.
"""

from __future__ import annotations

import datetime as dt
import zipfile

import pytest

from hfalpha.data.ingest import build_grid, qc_stats

DAY = dt.date(2023, 10, 2)
T0 = int(dt.datetime.combine(DAY, dt.time.min, tzinfo=dt.timezone.utc).timestamp() * 1000)
HOUR = 3_600_000

BOOK_HEADER = ("update_id,best_bid_price,best_bid_qty,best_ask_price,"
               "best_ask_qty,transaction_time,event_time")
TRADE_HEADER = ("agg_trade_id,price,quantity,first_trade_id,last_trade_id,"
                "transact_time,is_buyer_maker")


def _zip(tmp_path, name, header, rows):
    path = tmp_path / f"{name}.zip"
    body = ("\n".join([header] + rows) + "\n") if header else ("\n".join(rows) + "\n")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{name}.csv", body)
    return path


def _book_rows(events, header=True):
    """events: list of (offset_ms, bid_px, bid_qty, ask_px, ask_qty, lat_ms)."""
    return [
        f"{i},{bp:.8f},{bq:.8f},{ap:.8f},{aq:.8f},{T0 + off},{T0 + off + lat}"
        for i, (off, bp, bq, ap, aq, lat) in enumerate(events, start=1)
    ]


def _trade_rows(trades):
    """trades: list of (offset_ms, price, qty, is_buyer_maker)."""
    return [
        f"{i},{px},{q},{i},{i},{T0 + off},{'true' if m else 'false'}"
        for i, (off, px, q, m) in enumerate(trades, start=1)
    ]


def _grid(tmp_path, events, trades, bucket_ms=HOUR, header=True):
    b = _zip(tmp_path, "book", BOOK_HEADER if header else None, _book_rows(events))
    t = _zip(tmp_path, "trades", TRADE_HEADER if header else None, _trade_rows(trades))
    return build_grid(b, t, DAY, bucket_ms)


class TestAggressorSign:
    """The single most consequential convention in the ingest."""

    def test_is_buyer_maker_true_is_an_aggressive_sell(self):
        # A resting bid was hit: the taker sold.
        g = _grid(tmp_path=_TMP, events=_EV, trades=[(60_000, 100.0, 3.0, True)])
        assert g["sell_qty"][0] == pytest.approx(3.0)
        assert g["buy_qty"][0] == pytest.approx(0.0)

    def test_is_buyer_maker_false_is_an_aggressive_buy(self):
        g = _grid(tmp_path=_TMP, events=_EV, trades=[(60_000, 100.0, 3.0, False)])
        assert g["buy_qty"][0] == pytest.approx(3.0)
        assert g["sell_qty"][0] == pytest.approx(0.0)

    def test_notional_is_price_times_quantity_on_the_right_side(self):
        g = _grid(tmp_path=_TMP, events=_EV,
                  trades=[(60_000, 50.0, 2.0, False), (61_000, 50.0, 1.0, True)])
        assert g["buy_notional"][0] == pytest.approx(100.0)
        assert g["sell_notional"][0] == pytest.approx(50.0)


class TestBucketing:
    def test_row_timestamp_is_the_bucket_close(self):
        g = _grid(tmp_path=_TMP, events=_EV, trades=[])
        assert g["ts"][0] == T0 + HOUR
        assert g["ts"][23] == T0 + 24 * HOUR

    def test_an_event_lands_in_the_bucket_that_closes_after_it(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 5),
              (HOUR + 5_000, 100.0, 1.0, 101.0, 1.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert g["n_upd"][0] == 1      # bucket closing at T0+1h
        assert g["n_upd"][1] == 1      # bucket closing at T0+2h

    def test_trades_and_book_events_share_the_same_clock(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev,
                  trades=[(HOUR + 1_000, 100.0, 7.0, False)])
        assert g["n_trd"][0] == 0
        assert g["n_trd"][1] == 1
        assert g["buy_qty"][1] == pytest.approx(7.0)

    def test_a_full_day_of_buckets_is_always_emitted(self):
        g = _grid(tmp_path=_TMP, events=_EV, trades=[], bucket_ms=HOUR)
        assert g.height == 24

    def test_events_outside_the_day_are_discarded(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 5),
              (86_400_000 + 1_000, 999.0, 9.0, 1000.0, 9.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert int(g["n_upd"].sum()) == 1
        assert g["bid_px"][23] == pytest.approx(100.0)   # not 999


class TestOrderFlowAccumulation:
    def test_order_flow_is_summed_over_events_inside_the_bucket(self):
        # Three successive size increases at a fixed price: OFI must be the
        # sum of the increments, which a closing snapshot could not recover.
        ev = [
            (0, 100.0, 1.0, 101.0, 5.0, 5),
            (1_000, 100.0, 3.0, 101.0, 5.0, 5),
            (2_000, 100.0, 6.0, 101.0, 5.0, 5),
        ]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert g["ofi"][0] == pytest.approx(5.0)     # (3-1) + (6-3)
        assert g["n_upd"][0] == 3

    def test_flow_added_and_removed_within_a_bucket_is_not_invisible(self):
        ev = [
            (0, 100.0, 1.0, 101.0, 5.0, 5),
            (1_000, 100.0, 50.0, 101.0, 5.0, 5),   # big bid appears
            (2_000, 100.0, 1.0, 101.0, 5.0, 5),    # and is pulled
        ]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert g["ofi"][0] == pytest.approx(0.0)     # nets out, correctly
        assert g["ofi_abs"][0] == pytest.approx(98.0)  # but the churn is recorded

    def test_closing_book_state_is_the_last_event_of_the_bucket(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 5),
              (1_000, 102.0, 4.0, 103.0, 2.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert g["bid_px"][0] == pytest.approx(102.0)
        assert g["ask_qty"][0] == pytest.approx(2.0)

    def test_book_state_is_carried_into_buckets_with_no_updates(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert g["n_upd"][5] == 0
        assert g["bid_px"][5] == pytest.approx(100.0)
        assert g["ofi"][5] == pytest.approx(0.0)


class TestParsing:
    def test_a_headerless_archive_is_read_correctly(self):
        g = _grid(tmp_path=_TMP, events=_EV, trades=[(60_000, 100.0, 2.0, False)],
                  header=False)
        assert int(g["n_upd"].sum()) == len(_EV)
        assert g["buy_qty"][0] == pytest.approx(2.0)

    def test_microsecond_timestamps_are_normalised(self):
        # Binance moved some feeds to microseconds; the loader must notice.
        rows = [f"1,100.00000000,1.00000000,101.00000000,1.00000000,"
                f"{(T0 + 60_000) * 1000},{(T0 + 60_005) * 1000}"]
        b = _zip(_TMP, "book_us", BOOK_HEADER, rows)
        t = _zip(_TMP, "trades_us", TRADE_HEADER,
                 [f"1,100.0,1.0,1,1,{(T0 + 60_000) * 1000},false"])
        g = build_grid(b, t, DAY, HOUR)
        assert int(g["n_upd"].sum()) == 1
        assert g["n_upd"][0] == 1

    def test_exchange_latency_is_recovered_from_the_two_timestamps(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 7), (1_000, 100.0, 1.0, 101.0, 1.0, 9)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        assert g["lat_ms"][0] == pytest.approx(8.0)

    def test_an_empty_trade_archive_is_handled(self):
        g = _grid(tmp_path=_TMP, events=_EV, trades=[])
        assert int(g["n_trd"].sum()) == 0
        assert float(g["buy_notional"].sum()) == 0.0


class TestQcStats:
    def test_reports_counts_and_the_longest_stale_run(self):
        ev = [(0, 100.0, 1.0, 101.0, 1.0, 5),
              (23 * HOUR, 100.0, 2.0, 101.0, 1.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[(60_000, 100.0, 1.0, False)])
        q = qc_stats(g, DAY, "TESTUSDT", tick_size=1.0)
        assert q["n_book_events"] == 2
        assert q["n_trades"] == 1
        assert q["day"] == DAY.isoformat()
        assert q["pct_buckets_empty"] == pytest.approx(22 / 24)
        assert q["max_stale_ms"] == 22 * HOUR

    def test_spread_is_measured_in_ticks(self):
        ev = [(0, 100.0, 1.0, 100.5, 1.0, 5)]
        g = _grid(tmp_path=_TMP, events=ev, trades=[])
        q = qc_stats(g, DAY, "TESTUSDT", tick_size=0.1)
        assert q["median_spread_ticks"] == pytest.approx(5.0)


# A default set of book events, one per hour, so the book is always defined.
_EV = [(h * HOUR + 1_000, 100.0, 1.0, 101.0, 1.0, 5) for h in range(24)]
_TMP = None  # populated by the autouse fixture below


@pytest.fixture(autouse=True)
def _tmp(tmp_path):
    global _TMP
    _TMP = tmp_path
    yield


def test_late_quote_only_enters_signal_after_publication():
    # The late second update crosses the first hour. A subsequent update
    # with an earlier event time must still wait for the missing sequence.
    ev = [(0, 100., 1., 101., 1., 1),
          (HOUR - 5, 101., 2., 102., 2., 10),
          (HOUR - 3, 103., 1., 104., 1., 1)]
    g = _grid(_TMP, ev, [], bucket_ms=HOUR)
    assert g["bid_px"][0] == 100.
    assert g["exec_bid_px"][0] == 103.
    assert g["bid_px"][1] == 103.
    assert g["n_upd"][:2].to_list() == [1, 2]


def test_bad_cache_rejected():
    from hfalpha.data.ingest import check_grid

    g = _grid(_TMP, _EV, [], bucket_ms=HOUR)
    check_grid(g, DAY, HOUR)
    with pytest.raises(ValueError, match="dimensions"):
        check_grid(g.head(20), DAY, HOUR)
    with pytest.raises(ValueError, match="misaligned"):
        check_grid(g, DAY + dt.timedelta(days=1), HOUR)
    with pytest.raises(ValueError, match="book"):
        check_grid(g.with_columns((-g["bid_px"]).alias("bid_px")), DAY, HOUR)
