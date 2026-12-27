"""Exploratory CUSUM diagnostics with a Gaussian reference threshold.

A circular moving-block bootstrap within each segment gives a sensitivity
interval around an estimated date. The threshold assumes iid noise and does
not control false positives under arbitrary serial dependence or selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robust import HUBER_K, huber_weights

__all__ = ["ChangePoint", "cusum_path", "detect_changepoints", "changepoint_ci"]


def _huber_location(x: np.ndarray, k: float = HUBER_K, iters: int = 25) -> float:
    """Huber M-estimate of location, MAD-scaled."""
    mu = float(np.median(x))
    for _ in range(iters):
        r = x - mu
        scale = float(np.median(np.abs(r)) * 1.4826)
        if not np.isfinite(scale) or scale <= 0:
            break
        w = huber_weights(r, scale, k)
        new = float((w * x).sum() / w.sum())
        if abs(new - mu) < 1e-12 * (1.0 + abs(mu)):
            mu = new
            break
        mu = new
    return mu


def cusum_path(x: np.ndarray, robust: bool = False) -> np.ndarray:
    """Standardised mean-shift statistic at every candidate split point.

    ``T(tau) = sqrt(tau (n-tau) / n) * |mu_left - mu_right| / sigma``

    Entry ``tau`` refers to a break *after* index ``tau``.  Endpoints are NaN
    since a split there defines no second segment.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.shape[0]
    out = np.full(n, np.nan)
    if n < 4:
        return out

    if robust:
        scale = float(np.median(np.abs(x - np.median(x))) * 1.4826)
        for tau in range(1, n):
            mu_l = _huber_location(x[:tau]) if tau >= 3 else float(np.mean(x[:tau]))
            mu_r = _huber_location(x[tau:]) if n - tau >= 3 else float(np.mean(x[tau:]))
            out[tau] = np.sqrt(tau * (n - tau) / n) * abs(mu_l - mu_r)
    else:
        c = np.concatenate(([0.0], np.cumsum(x)))
        tau = np.arange(1, n)
        mu_l = c[1:n] / tau
        mu_r = (c[n] - c[1:n]) / (n - tau)
        scale = float(np.std(x, ddof=1))
        out[1:n] = np.sqrt(tau * (n - tau) / n) * np.abs(mu_l - mu_r)

    if np.isfinite(scale) and scale > 0:
        out /= scale
    return out


def _null_threshold(
    n: int, alpha: float, n_sim: int, robust: bool, seed: int
) -> float:
    """Monte-Carlo critical value for max-CUSUM under an iid Gaussian null."""
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_sim)
    for s in range(n_sim):
        z = rng.standard_normal(n)
        path = cusum_path(z, robust=robust)
        maxima[s] = np.nanmax(path) if np.isfinite(path).any() else 0.0
    return float(np.quantile(maxima, 1.0 - alpha))


@dataclass
class ChangePoint:
    index: int
    stat: float
    mean_before: float
    mean_after: float
    ci_lo: int
    ci_hi: int


def detect_changepoints(
    x: np.ndarray,
    alpha: float = 0.05,
    min_size: int = 10,
    robust: bool = False,
    n_sim: int = 500,
    seed: int = 0,
    max_breaks: int = 6,
) -> list[ChangePoint]:
    """Binary segmentation with a simulation-calibrated threshold.

    Returns dates in ascending order. Alpha refers to the simulated iid
    Gaussian reference distribution.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.shape[0]
    if n < 2 * min_size + 2:
        return []
    thr = _null_threshold(n, alpha, n_sim, robust, seed)

    found: list[tuple[int, float]] = []
    segments = [(0, n)]
    while segments and len(found) < max_breaks:
        lo, hi = segments.pop()
        if hi - lo < 2 * min_size:
            continue
        seg = x[lo:hi]
        path = cusum_path(seg, robust=robust)
        path[:min_size] = np.nan
        path[len(seg) - min_size :] = np.nan
        if not np.isfinite(path).any():
            continue
        # Rescale the segment statistic onto the full-series null, which is the
        # conservative choice: a short segment gets no easier a threshold.
        tau = int(np.nanargmax(path))
        stat = float(path[tau]) * np.sqrt(len(seg) / n)
        if stat < thr:
            continue
        found.append((lo + tau, stat))
        segments.extend([(lo, lo + tau), (lo + tau, hi)])

    out = []
    for idx, stat in sorted(found):
        lo_ci, hi_ci = changepoint_ci(x, idx, seed=seed, robust=robust)
        out.append(
            ChangePoint(
                index=idx,
                stat=stat,
                mean_before=float(np.mean(x[:idx])),
                mean_after=float(np.mean(x[idx:])),
                ci_lo=lo_ci,
                ci_hi=hi_ci,
            )
        )
    return out


def changepoint_ci(
    x: np.ndarray,
    index: int,
    alpha: float = 0.10,
    n_boot: int = 400,
    seed: int = 0,
    robust: bool = False,
) -> tuple[int, int]:
    """Bootstrap interval for the break date.

    Residuals are resampled *within* each estimated segment and the break is
    re-estimated on every replicate, so the interval reflects how sharply the
    data actually pin down the date.  A break that is real but gradual gives a
    wide interval, which is the honest answer -- reporting a single day for a
    regime that faded over three weeks would be false precision.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.shape[0]
    if index <= 1 or index >= n - 1:
        return index, index
    rng = np.random.default_rng(seed)
    left, right = x[:index], x[index:]
    mu_l, mu_r = left.mean(), right.mean()
    res_l, res_r = left - mu_l, right - mu_r

    def draw(residual):
        size = len(residual)
        length = max(1, int(round(size ** (1 / 3))))
        starts = rng.integers(0, size, size=(size + length - 1) // length)
        idx = (starts[:, None] + np.arange(length)) % size
        return residual[idx.ravel()[:size]]

    est = np.empty(n_boot, dtype=np.int64)
    for b in range(n_boot):
        sim = np.concatenate([mu_l + draw(res_l), mu_r + draw(res_r)])
        path = cusum_path(sim, robust=robust)
        est[b] = int(np.nanargmax(path)) if np.isfinite(path).any() else index
    return int(np.quantile(est, alpha / 2)), int(np.quantile(est, 1 - alpha / 2))
