"""Tests for the download layer's failure handling.

These exist because of a real incident: a single corrupted transfer out of 670
symbol-days raised out of a worker process and killed a run that was 80%
complete.  The archive itself was fine — a fresh download matched the published
hash exactly — so the fault was entirely in treating a transient transfer error
as fatal.

Everything here stubs the network.  The properties under test are about control
flow, not about Binance.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import urllib.error

import pytest

from hfalpha.data import binance


GOOD = b"a genuine archive"
BAD = b"a truncated transfe"
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """Replace the network with a scripted sequence of payloads."""
    state = {"payloads": [], "calls": 0, "sha": GOOD_SHA}

    def fake_fetch(url, dest, timeout=300):
        state["calls"] += 1
        if not state["payloads"]:
            raise AssertionError("fetch called more times than scripted")
        item = state["payloads"].pop(0)
        if isinstance(item, Exception):
            raise item
        dest.write_bytes(item)

    monkeypatch.setattr(binance, "_fetch", fake_fetch)
    monkeypatch.setattr(binance, "_published_sha256", lambda url, timeout=60: state["sha"])
    monkeypatch.setattr(binance.time, "sleep", lambda s: None)
    return state


def _call(tmp_path, **kw):
    return binance.download_day(
        "futures/um", "bookTicker", "BTCUSDT", dt.date(2023, 6, 11), tmp_path, **kw
    )


class TestChecksumRetry:
    def test_clean_download_succeeds(self, stub, tmp_path):
        stub["payloads"] = [GOOD]
        p = _call(tmp_path)
        assert p is not None and p.read_bytes() == GOOD
        assert stub["calls"] == 1

    def test_a_transient_corruption_is_retried_not_fatal(self, stub, tmp_path):
        # This is the incident: first transfer corrupts, second is fine.
        stub["payloads"] = [BAD, GOOD]
        p = _call(tmp_path)
        assert p is not None and p.read_bytes() == GOOD
        assert stub["calls"] == 2

    def test_persistent_corruption_raises_after_every_attempt(self, stub, tmp_path):
        stub["payloads"] = [BAD] * 4
        with pytest.raises(binance.DownloadError, match="giving up"):
            _call(tmp_path, retries=4)
        assert stub["calls"] == 4

    def test_a_corrupt_file_is_not_left_on_disk(self, stub, tmp_path):
        stub["payloads"] = [BAD] * 4
        with pytest.raises(binance.DownloadError):
            _call(tmp_path, retries=4)
        assert list(tmp_path.glob("*.zip")) == []

    def test_network_errors_are_retried_too(self, stub, tmp_path):
        stub["payloads"] = [urllib.error.URLError("reset"), TimeoutError(), GOOD]
        assert _call(tmp_path).read_bytes() == GOOD
        assert stub["calls"] == 3


class TestExistingFiles:
    def test_a_valid_existing_file_is_reused_without_downloading(self, stub, tmp_path):
        dest = tmp_path / "BTCUSDT-bookTicker-2023-06-11.zip"
        dest.write_bytes(GOOD)
        stub["payloads"] = []
        assert _call(tmp_path) == dest
        assert stub["calls"] == 0

    def test_a_corrupt_leftover_is_discarded_and_refetched(self, stub, tmp_path):
        # An interrupted run can leave a complete-looking but corrupt archive.
        # Trusting it would push bad data all the way through to the results.
        dest = tmp_path / "BTCUSDT-bookTicker-2023-06-11.zip"
        dest.write_bytes(BAD)
        stub["payloads"] = [GOOD]
        assert _call(tmp_path).read_bytes() == GOOD
        assert stub["calls"] == 1

    def test_verification_can_be_skipped(self, stub, tmp_path):
        dest = tmp_path / "BTCUSDT-bookTicker-2023-06-11.zip"
        dest.write_bytes(BAD)
        stub["payloads"] = []
        assert _call(tmp_path, verify=False) == dest
        assert stub["calls"] == 0

    def test_missing_checksum_prevents_unverified_ingest(self, stub, tmp_path):
        stub["sha"] = None
        stub["payloads"] = [BAD]
        with pytest.raises(binance.DownloadError, match="checksum"):
            _call(tmp_path)
        assert stub["calls"] == 0


class TestMissingArchives:
    def test_404_returns_none_rather_than_raising(self, stub, tmp_path):
        stub["payloads"] = [
            urllib.error.HTTPError("u", 404, "Not Found", None, None)
        ]
        assert _call(tmp_path) is None

    def test_dates_outside_the_bookticker_window_are_not_requested(self, stub, tmp_path):
        stub["payloads"] = []
        out = binance.download_day(
            "futures/um", "bookTicker", "BTCUSDT", dt.date(2025, 1, 1), tmp_path
        )
        assert out is None
        assert stub["calls"] == 0

    def test_aggtrades_has_no_availability_window(self):
        assert binance.is_available("aggTrades", dt.date(2026, 1, 1))
        assert not binance.is_available("bookTicker", dt.date(2026, 1, 1))


class TestAvailabilityWindow:
    """The daily and monthly archives do not end on the same date."""

    def test_daily_bookticker_ends_on_the_last_published_day(self):
        assert binance.is_available("bookTicker", dt.date(2024, 3, 30))
        assert not binance.is_available("bookTicker", dt.date(2024, 3, 31))

    def test_the_monthly_bound_is_kept_separate(self):
        # Conflating the two is what produced 62 requests for days that never
        # existed; the monthly archive runs a month past the daily one.
        assert binance.BOOKTICKER_LAST < binance.BOOKTICKER_LAST_MONTHLY

    def test_the_window_starts_where_the_feed_starts(self):
        assert not binance.is_available("bookTicker", dt.date(2023, 5, 15))
        assert binance.is_available("bookTicker", dt.date(2023, 5, 16))
