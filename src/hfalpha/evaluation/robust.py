"""Bounded-influence estimation of predictive power.

Top-of-book order flow is violently leptokurtic: a single liquidation cascade
produces an OFI reading tens of standard deviations from the mean, and the
matching return is equally extreme.  Least squares weights those observations
by the square of their leverage, so an OLS slope estimated over a month of data
can be, in effect, an estimate of what happened during four minutes of it.

That is not an argument for deleting the tails -- the tails are where a
high-frequency strategy makes or loses its money -- nor, it turns out, is a
Huber fit the right way to check it.

**Read the estimators here as two different questions, not two answers to one.**
``huber_slope`` and ``theil_sen_slope`` target the conditional *median*, and on
this data the median forward return is zero at every short horizon: over half of
one-second intervals see no micro-price change at all.  They therefore return a
slope of ~0 for every factor, which is a true statement about the median and
says nothing about the mean that a strategy actually earns.  The gap between
them and OLS is the finding, not a warning.

The question "is the mean relationship carried by a handful of cascades" needs
an estimator that keeps the mean as its target, which is what
``trimmed_slope_profile`` does.  And ``tail_dependence_share`` is only
interpretable against ``gaussian_tail_share``, because the cross-product is
quadratic in leverage and even jointly normal data puts ~8% of it in the extreme
1%.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "huber_weights",
    "huber_slope",
    "theil_sen_slope",
    "tail_dependence_share",
    "ols_slope",
    "trimmed_slope_profile",
    "gaussian_tail_share",
]

HUBER_K = 1.345  # 95% asymptotic efficiency at the Gaussian


def huber_weights(r: np.ndarray, scale: float, k: float = HUBER_K) -> np.ndarray:
    """Huber weights ``min(1, k*scale/|r|)`` for residuals ``r``."""
    a = np.abs(r) / max(scale, 1e-18)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-18))


def huber_slope(
    x: np.ndarray,
    y: np.ndarray,
    k: float = HUBER_K,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> dict[str, float]:
    """Huber M-estimate of the slope in ``y = a + b x``, by IRLS.

    Scale is re-estimated each iteration from the MAD of the current residuals,
    so the procedure does not need a preliminary scale and does not inherit the
    breakdown point of the residual standard deviation.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.shape[0]
    if n < 10:
        return {"slope": np.nan, "intercept": np.nan, "n": n, "iters": 0}

    # OLS start
    sx, sy = x.mean(), y.mean()
    vx = float(((x - sx) ** 2).sum())
    b = float(((x - sx) * (y - sy)).sum() / vx) if vx > 0 else 0.0
    a = sy - b * sx

    w = np.ones(n)
    for it in range(1, max_iter + 1):
        r = y - (a + b * x)
        scale = np.median(np.abs(r - np.median(r))) * 1.4826
        if not np.isfinite(scale) or scale <= 0:
            break
        w = huber_weights(r, scale, k)
        sw = w.sum()
        xw = float((w * x).sum() / sw)
        yw = float((w * y).sum() / sw)
        denom = float((w * (x - xw) ** 2).sum())
        if denom <= 0:
            break
        b_new = float((w * (x - xw) * (y - yw)).sum() / denom)
        a_new = yw - b_new * xw
        if abs(b_new - b) <= tol * (1.0 + abs(b)):
            a, b = a_new, b_new
            break
        a, b = a_new, b_new

    return {
        "slope": float(b),
        "intercept": float(a),
        "n": int(n),
        "iters": int(it),
        "downweighted_share": float((w < 1.0).mean()),
    }


def theil_sen_slope(
    x: np.ndarray, y: np.ndarray, max_pairs: int = 200_000, seed: int = 0
) -> float:
    """Median-of-pairwise-slopes estimator: 29% breakdown, no distributional assumption.

    A third opinion that shares no machinery with either OLS or the IRLS Huber
    fit, so agreement between all three is meaningful rather than circular.
    Pairs are subsampled because the exact estimator is O(n^2).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.shape[0]
    if n < 10:
        return np.nan
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = x[i] != x[j]
    if not keep.any():
        return np.nan
    return float(np.median((y[i][keep] - y[j][keep]) / (x[i][keep] - x[j][keep])))


def tail_dependence_share(
    x: np.ndarray, y: np.ndarray, q: float = 0.99
) -> dict[str, float]:
    """How much of the OLS covariance comes from the most extreme observations.

    Reports the fraction of the total cross-product ``sum (x-xbar)(y-ybar)``
    contributed by the ``1-q`` tail of ``|x|``.  A factor whose covariance is
    90% attributable to 1% of its observations is an event study wearing the
    costume of a continuous signal.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.shape[0] < 100:
        return {"tail_share": np.nan, "n_tail": 0}
    cp = (x - x.mean()) * (y - y.mean())
    total = cp.sum()
    thr = np.quantile(np.abs(x), q)
    tail = np.abs(x) >= thr
    return {
        "tail_share": float(cp[tail].sum() / total) if total != 0 else np.nan,
        "n_tail": int(tail.sum()),
        "tail_obs_share": float(tail.mean()),
    }


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Plain least-squares slope, with non-finite rows dropped."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.shape[0] < 3:
        return np.nan
    vx = float(((x - x.mean()) ** 2).sum())
    if vx <= 0:
        return np.nan
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx)


def trimmed_slope_profile(
    x: np.ndarray, y: np.ndarray, quantiles=(0.0, 0.001, 0.01, 0.05)
) -> list[dict]:
    """OLS slope after *removing* the most extreme observations.

    This is the right test of "is the mean relationship carried by a handful of
    cascades", and it is not the same test as a Huber fit.  Huber changes the
    *functional being estimated* from the conditional mean to something close to
    the conditional median, and at these horizons the conditional median of the
    forward return is zero for every factor value -- over half of one-second
    intervals see no micro-price change at all.  A Huber slope of zero is
    therefore a statement about the median, not evidence against the mean.

    Trimming keeps the mean as the target and asks only whether it survives
    without its tails.  Both variables are trimmed at the same quantile: the
    largest ``q`` of ``|x|`` and of ``|y|`` are dropped.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    base = ols_slope(x, y)
    out = []
    for q in quantiles:
        if q <= 0:
            keep = np.ones(x.shape[0], dtype=bool)
        else:
            keep = (np.abs(x) <= np.quantile(np.abs(x), 1 - q)) & (
                np.abs(y) <= np.quantile(np.abs(y), 1 - q)
            )
        s = ols_slope(x[keep], y[keep])
        out.append({
            "trim_q": q,
            "slope": s,
            "retained_slope": s / base if base else np.nan,
            "retained_rows": float(keep.mean()),
            "retained_y_var": float(y[keep].var() / y.var()) if y.var() > 0 else np.nan,
        })
    return out


def gaussian_tail_share(rho: float, q: float = 0.99, n: int = 200_000,
                        seed: int = 0) -> float:
    """Benchmark ``tail_dependence_share`` under bivariate normality.

    A tail share of 70% sounds damning until it is compared with something.
    Even for jointly Gaussian variables the extreme 1% of ``|x|`` carries far
    more than 1% of the cross-product, simply because the cross-product is
    quadratic in leverage.  This gives the number to beat.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(max(1.0 - rho**2, 0.0)) * rng.standard_normal(n)
    return tail_dependence_share(x, y, q=q)["tail_share"]
