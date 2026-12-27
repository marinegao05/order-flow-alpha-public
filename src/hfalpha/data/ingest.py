"""Build separate observation and execution books on the same grid.

Features see updates no earlier than the exchange event timestamp, preserving
book sequence. The exec_* snapshot is for fills and outcome measurement only.
Aggregated trades have a matching timestamp but no local receipt timestamp.
"""

from __future__ import annotations

import datetime as dt
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from .microstructure import (
    bucket_last,
    forward_fill,
    order_flow_imbalance,
    time_weighted_bucket_mean,
)

MS_PER_DAY = 86_400_000

BOOK_COLS = [
    "update_id",
    "best_bid_price",
    "best_bid_qty",
    "best_ask_price",
    "best_ask_qty",
    "transaction_time",
    "event_time",
]
TRADE_COLS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
]

GRID_SCHEMA = {
    "ts": pl.Int64,
    "exec_bid_px": pl.Float64,
    "exec_ask_px": pl.Float64,
    "exec_bid_qty": pl.Float32,
    "exec_ask_qty": pl.Float32,
    "exec_n_upd": pl.UInt32,
    "n_upd": pl.UInt32,
    "bid_px": pl.Float64,
    "ask_px": pl.Float64,
    "bid_qty": pl.Float32,
    "ask_qty": pl.Float32,
    "qi_twa": pl.Float32,
    "wmid_twa": pl.Float64,
    "ofi": pl.Float32,
    "ofi_abs": pl.Float32,
    "lat_ms": pl.Float32,
    "n_trd": pl.UInt32,
    "buy_qty": pl.Float32,
    "sell_qty": pl.Float32,
    "buy_notional": pl.Float32,
    "sell_notional": pl.Float32,
    "trd_max": pl.Float32,
    "trd_vwap": pl.Float64,
}


def _read_zip_csv(path: Path, columns: list[str]) -> pl.DataFrame:
    """Read the single CSV member of a Binance daily zip.

    Archives are inconsistent about whether they carry a header row, so it is
    sniffed rather than assumed.
    """
    with zipfile.ZipFile(path) as zf:
        member = zf.namelist()[0]
        with zf.open(member) as fh:
            head = fh.readline().decode("utf-8", "ignore")
        has_header = not head.split(",")[0].strip().lstrip("-").isdigit()
        with zf.open(member) as fh:
            df = pl.read_csv(
                fh,
                has_header=has_header,
                new_columns=None if has_header else columns,
                infer_schema_length=10_000,
            )
    return df


def _to_millis(ts: pl.Series) -> pl.Series:
    """Normalise Binance timestamps to milliseconds.

    Binance migrated several feeds to microsecond stamps in 2025.  The sample
    used here predates that, but the guard keeps the loader honest if the
    window is ever extended.
    """
    if ts.len() and int(ts.max()) > 1e14:
        return ts // 1000
    return ts


def _bucket_edges(day: dt.date, bucket_ms: int) -> tuple[int, int, np.ndarray]:
    t0 = int(
        dt.datetime.combine(day, dt.time.min, tzinfo=dt.timezone.utc).timestamp() * 1000
    )
    n = MS_PER_DAY // bucket_ms
    edges = t0 + np.arange(n + 1, dtype=np.int64) * bucket_ms
    return t0, n, edges


def build_book_grid(book_zip: Path, day: dt.date, bucket_ms: int) -> dict[str, np.ndarray]:
    df = _read_zip_csv(book_zip, BOOK_COLS)
    df = df.with_columns(
        _to_millis(df["transaction_time"]).alias("transaction_time"),
        _to_millis(df["event_time"]).alias("event_time"),
    )
    # Order by matching-engine time, breaking ties by book sequence number so
    # that the OFI recursion sees the true update order within a millisecond.
    df = df.sort(["transaction_time", "update_id"])

    t0, n_buckets, edges = _bucket_edges(day, bucket_ms)
    ts = df["transaction_time"].to_numpy()
    keep = (ts >= t0) & (ts < t0 + MS_PER_DAY)
    if not keep.all():
        df = df.filter(pl.Series(keep))
        ts = df["transaction_time"].to_numpy()

    bid_px = df["best_bid_price"].to_numpy().astype(np.float64)
    ask_px = df["best_ask_price"].to_numpy().astype(np.float64)
    bid_qty = df["best_bid_qty"].to_numpy().astype(np.float64)
    ask_qty = df["best_ask_qty"].to_numpy().astype(np.float64)
    if not len(ts):
        raise ValueError("no matching book events for this date")
    exchange_bucket = (ts - t0) // bucket_ms
    execution = {
        "exec_n_upd": np.bincount(exchange_bucket, minlength=n_buckets).astype(np.uint32)
    }
    for name, arr in (("bid_px", bid_px), ("ask_px", ask_px),
                      ("bid_qty", bid_qty), ("ask_qty", ask_qty)):
        execution[f"exec_{name}"] = forward_fill(bucket_last(exchange_bucket, arr, n_buckets))

    event = df["event_time"].to_numpy()
    lat = (event - ts).astype(np.float64)
    # Waiting for earlier sequence IDs avoids resurrecting an older quote.
    available = np.maximum.accumulate(np.maximum(ts, event))
    stop = int(np.searchsorted(available, t0 + MS_PER_DAY))
    if not stop:
        raise ValueError("no published book quotes for this date")
    ts, lat = available[:stop], lat[:stop]
    bid_px, ask_px = bid_px[:stop], ask_px[:stop]
    bid_qty, ask_qty = bid_qty[:stop], ask_qty[:stop]

    # --- event level -------------------------------------------------------
    e = order_flow_imbalance(bid_px, bid_qty, ask_px, ask_qty)
    depth = bid_qty + ask_qty
    qi = np.divide(bid_qty - ask_qty, depth, out=np.zeros_like(depth), where=depth > 0)
    wmid = np.divide(
        bid_px * ask_qty + ask_px * bid_qty,
        depth,
        out=(bid_px + ask_px) / 2.0,
        where=depth > 0,
    )

    bidx = ((ts - t0) // bucket_ms).astype(np.int64)

    # --- bucket level ------------------------------------------------------
    out = {
        **execution,
        "ts": edges[1:],  # bucket close
        "n_upd": np.bincount(bidx, minlength=n_buckets)[:n_buckets].astype(np.uint32),
        "ofi": np.bincount(bidx, weights=e, minlength=n_buckets)[:n_buckets],
        "ofi_abs": np.bincount(bidx, weights=np.abs(e), minlength=n_buckets)[:n_buckets],
        "qi_twa": time_weighted_bucket_mean(ts, qi, edges),
        "wmid_twa": time_weighted_bucket_mean(ts, wmid, edges),
    }
    for name, arr in (
        ("bid_px", bid_px),
        ("ask_px", ask_px),
        ("bid_qty", bid_qty),
        ("ask_qty", ask_qty),
    ):
        out[name] = forward_fill(bucket_last(bidx, arr, n_buckets))

    n_upd = out["n_upd"].astype(np.float64)
    lat_sum = np.bincount(bidx, weights=lat, minlength=n_buckets)[:n_buckets]
    out["lat_ms"] = np.divide(
        lat_sum, n_upd, out=np.full(n_buckets, np.nan), where=n_upd > 0
    )
    return out


def build_trade_grid(trade_zip: Path, day: dt.date, bucket_ms: int) -> dict[str, np.ndarray]:
    df = _read_zip_csv(trade_zip, TRADE_COLS)
    df = df.with_columns(_to_millis(df["transact_time"]).alias("transact_time"))
    df = df.sort("transact_time")

    t0, n_buckets, _ = _bucket_edges(day, bucket_ms)
    ts = df["transact_time"].to_numpy()
    keep = (ts >= t0) & (ts < t0 + MS_PER_DAY)
    if not keep.all():
        df = df.filter(pl.Series(keep))
        ts = df["transact_time"].to_numpy()

    px = df["price"].to_numpy().astype(np.float64)
    qty = df["quantity"].to_numpy().astype(np.float64)
    # is_buyer_maker == True  =>  the resting order was a bid  =>  the taker sold.
    maker = df["is_buyer_maker"]
    is_sell = (maker.cast(pl.Utf8).str.to_lowercase() == "true").to_numpy() if maker.dtype == pl.Utf8 else maker.to_numpy().astype(bool)
    is_buy = ~is_sell

    bidx = ((ts - t0) // bucket_ms).astype(np.int64)
    notional = px * qty

    def _sum(w: np.ndarray) -> np.ndarray:
        return np.bincount(bidx, weights=w, minlength=n_buckets)[:n_buckets]

    n_trd = np.bincount(bidx, minlength=n_buckets)[:n_buckets]
    tot_notional = _sum(notional)
    tot_qty = _sum(qty)

    trd_max = np.zeros(n_buckets, dtype=np.float64)
    if bidx.shape[0]:
        np.maximum.at(trd_max, bidx, qty)

    return {
        "n_trd": n_trd.astype(np.uint32),
        "buy_qty": _sum(np.where(is_buy, qty, 0.0)),
        "sell_qty": _sum(np.where(is_sell, qty, 0.0)),
        "buy_notional": _sum(np.where(is_buy, notional, 0.0)),
        "sell_notional": _sum(np.where(is_sell, notional, 0.0)),
        "trd_max": trd_max,
        "trd_vwap": np.divide(
            tot_notional, tot_qty, out=np.full(n_buckets, np.nan), where=tot_qty > 0
        ),
    }


def build_grid(
    book_zip: Path, trade_zip: Path, day: dt.date, bucket_ms: int
) -> pl.DataFrame:
    """Reduce one day of raw feeds to the research grid."""
    cols = build_book_grid(book_zip, day, bucket_ms)
    cols.update(build_trade_grid(trade_zip, day, bucket_ms))
    return pl.DataFrame(
        {name: cols[name] for name in GRID_SCHEMA}, schema=GRID_SCHEMA
    )


def check_grid(df, day: dt.date, bucket_ms: int):
    """Check the current schema, UTC clock and both top-of-book snapshots."""
    _, n, edges = _bucket_edges(day, bucket_ms)
    if df.height != n or not set(GRID_SCHEMA).issubset(df.columns):
        raise ValueError("wrong daily grid dimensions or missing columns")
    if not np.array_equal(df["ts"].to_numpy(), edges[1:]):
        raise ValueError("misaligned UTC grid")
    for prefix in ("", "exec_"):
        bid, ask, bq, aq = (df[prefix+k].to_numpy()
                            for k in ("bid_px", "ask_px", "bid_qty", "ask_qty"))
        if (not df[prefix+"n_upd"].sum() or not np.isfinite(bid+ask+bq+aq).all()
                or (bid <= 0).any() or (ask < bid).any() or (bq < 0).any()
                or (aq < 0).any()):
            raise ValueError("invalid or empty book snapshots")


def qc_stats(df: pl.DataFrame, day: dt.date, symbol: str, tick_size: float) -> dict:
    """Per-day data-quality summary, everything derivable from the grid itself.

    max_stale_ms records the longest run of buckets with no book update.
    """
    n_upd = df["n_upd"].to_numpy()
    empty = n_upd == 0
    # longest run of True in `empty`
    max_stale = 0
    if empty.any():
        idx = np.flatnonzero(np.diff(np.concatenate(([0], empty.view(np.int8), [0]))))
        max_stale = int((idx[1::2] - idx[0::2]).max())
    spread_tk = (df["ask_px"] - df["bid_px"]).to_numpy() / tick_size
    lat = df["lat_ms"].to_numpy()
    return {
        "symbol": symbol,
        "day": day.isoformat(),
        "n_book_events": int(n_upd.sum()),
        "n_trades": int(df["n_trd"].sum()),
        "pct_buckets_empty": float(empty.mean()),
        "max_stale_ms": max_stale * (MS_PER_DAY // len(df)),
        "median_spread_ticks": float(np.median(spread_tk)),
        "p99_spread_ticks": float(np.quantile(spread_tk, 0.99)),
        "median_lat_ms": float(np.nanmedian(lat)),
        "notional_usd": float(df["buy_notional"].sum() + df["sell_notional"].sum()),
    }


def grid_path(grid_dir: Path, symbol: str, day: dt.date) -> Path:
    p = grid_dir / symbol
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{symbol}-grid-{day.isoformat()}.parquet"


def write_grid(df: pl.DataFrame, path: Path) -> None:
    df.write_parquet(path, compression="zstd", compression_level=7, statistics=True)
