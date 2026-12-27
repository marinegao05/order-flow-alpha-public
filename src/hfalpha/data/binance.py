"""Verified Binance daily bookTicker and aggTrades archive downloads."""

from __future__ import annotations

import datetime as dt
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://data.binance.vision/data"

# Feeds whose daily archives this module knows how to address.
FEEDS = ("bookTicker", "aggTrades")

# bookTicker availability window for futures/um, verified against the S3 bucket
# listing.  Outside this range the object simply 404s.
#
# The *daily* archives stop on 2024-03-30.  The *monthly* ones run one month
# further, to 2024-04, which is where an earlier version of this constant came
# from -- and it cost 62 spurious "missing bookTicker" errors on days that
# never existed.  This pipeline reads daily archives only, so the daily bound
# is the one that applies.
BOOKTICKER_FIRST = dt.date(2023, 5, 16)
BOOKTICKER_LAST = dt.date(2024, 3, 30)
BOOKTICKER_LAST_MONTHLY = dt.date(2024, 4, 30)


def daily_url(market: str, feed: str, symbol: str, day: dt.date, checksum: bool = False) -> str:
    name = f"{symbol}-{feed}-{day.isoformat()}.zip"
    if checksum:
        name += ".CHECKSUM"
    return f"{BASE_URL}/{market}/daily/{feed}/{symbol}/{name}"


def is_available(feed: str, day: dt.date) -> bool:
    """Cheap client-side availability check, avoiding pointless 404 round-trips."""
    if feed == "bookTicker":
        return BOOKTICKER_FIRST <= day <= BOOKTICKER_LAST
    return True


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


class DownloadError(RuntimeError):
    """A daily archive could not be fetched intact after every retry."""


def _fetch(url: str, dest: Path, timeout: int = 300) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while block := resp.read(1 << 20):
            fh.write(block)
    tmp.rename(dest)


def _published_sha256(url: str, timeout: int = 60) -> str | None:
    """The SHA-256 Binance publishes alongside an archive, if it has one."""
    try:
        with urllib.request.urlopen(url + ".CHECKSUM", timeout=timeout) as resp:
            return resp.read().decode().split()[0]
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, IndexError):
        return None


def download_day(
    market: str,
    feed: str,
    symbol: str,
    day: dt.date,
    out_dir: Path,
    verify: bool = True,
    retries: int = 4,
) -> Path | None:
    """Download one daily archive, verifying the published SHA-256.

    Returns the local path, or ``None`` if the archive does not exist for that
    day.  Raises :class:`DownloadError` only after every retry has failed.

    A checksum mismatch is treated as a **transient transfer fault and retried**,
    not as a fatal error.  Over 670 symbol-days at ~100 MB each, the occasional
    corrupted transfer is a certainty rather than a possibility: one such
    mismatch on 2023-06-11 previously aborted an entire run that was 80%
    complete.  The published hash for that file was, on a fresh download,
    exactly correct.

    Pre-existing files are re-verified rather than trusted.  A run that dies
    mid-flight can leave a complete-looking but corrupt archive on disk, and
    silently ingesting it would push bad data all the way into the results.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{symbol}-{feed}-{day.isoformat()}.zip"
    if not is_available(feed, day):
        return None
    url = daily_url(market, feed, symbol, day)

    expected = None
    if verify:
        for attempt in range(retries):
            expected = _published_sha256(url)
            if (expected and len(expected) == 64
                    and all(c in "0123456789abcdefABCDEF" for c in expected)):
                expected = expected.lower()
                break
            if attempt + 1 < retries:
                time.sleep(2**attempt)
        else:
            raise DownloadError(f"missing or malformed checksum for {dest.name}")

    if dest.exists():
        if expected is None or _sha256(dest) == expected:
            return dest
        dest.unlink()   # leftover from an interrupted run, and it is corrupt

    last: Exception | None = None
    for attempt in range(retries):
        try:
            _fetch(url, dest)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            last = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
        else:
            if expected is None or _sha256(dest) == expected:
                return dest
            dest.unlink(missing_ok=True)
            last = DownloadError(f"checksum mismatch for {dest.name}")
        if attempt < retries - 1:
            time.sleep(2**attempt)

    raise DownloadError(f"{dest.name}: giving up after {retries} attempts ({last})")
