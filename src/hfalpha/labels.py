"""Forward-return labels.

Two choices here matter more than they look.

**Micro-price, not mid-price.**  At sub-second horizons the mid-price is
contaminated by bid-ask bounce: the best quote flickers between states, which
injects strong negative autocorrelation into mid returns.  A factor that is
correlated with the current queue imbalance will then appear to "predict" the
mechanical reversion of the mid, producing an impressive IC that no execution
can capture.  The size-weighted micro-price

.. math:: P^{micro} = \\frac{P^b q^a + P^a q^b}{q^a + q^b}
                     = P^{mid} + \\tfrac{1}{2}(P^a - P^b)\\,\\mathrm{QI}

already absorbs the first-order queue effect and is the standard fair-value
proxy in the market-making literature (Stoikov 2018).  Using it as the label
basis means a factor has to predict genuine fair-value drift, not the bounce.

**Log returns in basis points.**  BTCUSDT runs from ~27k to ~70k over the
sample, so tick-denominated returns are not comparable across the period.
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["micro_price", "forward_return_bps", "add_labels", "label_name"]

BPS = 1e4


def micro_price(
    bid_px: np.ndarray, ask_px: np.ndarray, bid_qty: np.ndarray, ask_qty: np.ndarray
) -> np.ndarray:
    """Size-weighted mid.  Note the *opposite* side's size weights each price."""
    bid_px = np.asarray(bid_px, dtype=np.float64)
    ask_px = np.asarray(ask_px, dtype=np.float64)
    bid_qty = np.asarray(bid_qty, dtype=np.float64)
    ask_qty = np.asarray(ask_qty, dtype=np.float64)
    depth = bid_qty + ask_qty
    mid = 0.5 * (bid_px + ask_px)
    out = np.divide(
        bid_px * ask_qty + ask_px * bid_qty, depth, out=mid.copy(), where=depth > 0
    )
    return out


def forward_return_bps(px: np.ndarray, k: int) -> np.ndarray:
    """Log return from ``t`` to ``t + k`` buckets, in basis points.

    The final ``k`` entries are NaN.  They are *not* filled: the last minute of
    every day genuinely has no label, and carrying the last value forward would
    manufacture a zero-return observation that flatters any factor.
    """
    px = np.asarray(px, dtype=np.float64)
    out = np.full(px.shape[0], np.nan)
    if k < px.shape[0]:
        out[:-k] = np.log(px[k:] / px[:-k]) * BPS
    return out


def label_name(horizon_ms: int) -> str:
    return f"y_{horizon_ms}ms"


def add_labels(df: pl.DataFrame, horizons_ms: list[int], bucket_ms: int) -> pl.DataFrame:
    """Attach the micro-price and one forward-return column per horizon."""
    mp = micro_price(
        df["bid_px"].to_numpy(),
        df["ask_px"].to_numpy(),
        df["bid_qty"].to_numpy(),
        df["ask_qty"].to_numpy(),
    )
    cols = [pl.Series("micro_px", mp)]
    for h in horizons_ms:
        k = h // bucket_ms
        if k < 1 or h % bucket_ms:
            raise ValueError(f"horizon {h}ms is finer than or incompatible with the {bucket_ms}ms grid")
        cols.append(pl.Series(label_name(h), forward_return_bps(mp, k), dtype=pl.Float32))
    return df.with_columns(cols)
