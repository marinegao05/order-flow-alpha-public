"""Causal rolling primitives.

Every function here looks strictly backwards: the value at index ``i`` uses
``a[..i]`` only.  This is enforced by construction (cumulative sums and
one-sided IIR filters) rather than checked afterwards, because a normaliser
that peeks at the full sample is the single most common way a high-frequency
backtest ends up reporting a Sharpe ratio that does not exist.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

__all__ = ["rolling_sum", "rolling_mean", "ewma", "ewm_std", "safe_divide", "winsorise"]


def rolling_sum(a: np.ndarray, window: int) -> np.ndarray:
    """Trailing sum over ``window`` observations, inclusive of the current one.

    The first ``window - 1`` entries are NaN: they are the warm-up region and
    must be dropped rather than back-filled.
    """
    a = np.asarray(a, dtype=np.float64)
    if window <= 1:
        return a.copy()
    c = np.concatenate(([0.0], np.cumsum(a)))
    out = np.full(a.shape[0], np.nan)
    out[window - 1 :] = c[window:] - c[:-window]
    return out


def rolling_mean(a: np.ndarray, window: int) -> np.ndarray:
    return rolling_sum(a, window) / window


def ewma(a: np.ndarray, halflife: float) -> np.ndarray:
    """Exponentially weighted mean with the given half-life in observations.

    Implemented as a one-sided IIR filter, which is O(n) and, unlike a rolling
    window, keeps a long memory for the normalisers without a long warm-up.
    """
    a = np.asarray(a, dtype=np.float64)
    alpha = 1.0 - 0.5 ** (1.0 / halflife)
    return lfilter([alpha], [1.0, -(1.0 - alpha)], a)


def ewm_std(a: np.ndarray, halflife: float, floor: float = 1e-12) -> np.ndarray:
    """Trailing EW standard deviation, used to put factors on a common scale.

    Note this is *not* a full-sample z-score.  Over the sample BTCUSDT moves
    from 27k to 70k and typical top-of-book depth changes by an order of
    magnitude, so factors have to be scaled by information available at the
    time, otherwise the scaling itself leaks the future.
    """
    m = ewma(a, halflife)
    v = ewma(a * a, halflife) - m * m
    return np.sqrt(np.maximum(v, floor))


def safe_divide(num: np.ndarray, den: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Divide, substituting ``fill`` for a degenerate denominator.

    Missingness is **propagated, not filled**.  A NaN in either operand yields
    NaN, and only a finite zero (or infinite) denominator yields ``fill``.

    The distinction matters more than it looks.  Every rolling window in this
    module emits NaN during its warm-up; if that NaN were replaced by a finite
    ``fill``, the warm-up rows would pass an ``isfinite`` filter and enter the
    sample as genuine zero-valued factor observations.  Warm-up exclusion would
    then rest entirely on callers remembering to mask the first
    ``WARMUP_BUCKETS`` rows by hand -- which they currently all do, but which is
    one edit away from silently admitting several thousand fabricated rows per
    day.
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    shape = np.broadcast(num, den).shape
    out = np.full(shape, fill, dtype=np.float64)
    ok = np.isfinite(den) & (np.abs(den) > 0)
    np.divide(num, den, out=out, where=ok)
    out[~np.isfinite(out)] = fill
    missing = np.broadcast_to(np.isnan(num), shape) | np.broadcast_to(
        np.isnan(den), shape
    )
    out[missing] = np.nan
    return out


def winsorise(a: np.ndarray, z: float = 8.0, halflife: float = 36_000.0) -> np.ndarray:
    """Clip at a trailing EW z-score of ``z``.

    Top-of-book order flow has extremely heavy tails -- a single liquidation
    cascade can produce an OFI 60 standard deviations from the mean -- and an
    unclipped factor makes least-squares IC an estimate of what happened during
    three or four minutes of the whole sample.  Clipping is deliberately loose
    (8 sigma) because the robustness study in ``evaluation.robust`` is where
    tail sensitivity is examined properly.
    """
    s = ewm_std(a, halflife)
    return np.clip(a, -z * s, z * s)
