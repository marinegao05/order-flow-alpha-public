"""Predictive-power estimation with honest standard errors.

The problem
-----------
The research grid holds ~2.6e8 observations.  Labels are forward returns over
up to 600 buckets and factors are trailing sums over up to 6000 buckets, so
neighbouring observations are close to identical.  Treating them as
independent is not a small approximation:

    IC = 0.001,  N = 2.6e8   ->   naive t = IC * sqrt(N) = 16.1

which would declare essentially every factor in the family significant.  The
effective sample size is set by the number of *independent stretches of market
activity*, not by the sampling rate, and no amount of extra sampling within a
stretch adds information.

The estimator used here
-----------------------
1.  Split each day into blocks that are long relative to the dependence length
    (default 4 h, versus a maximum factor-plus-label memory of ~11 min).
2.  **Purge** the last ``max_horizon`` buckets of every block, so that no label
    inside a block extends into the next one.  Blocks are then non-overlapping
    by construction.
3.  Estimate the IC within each block, giving a series of B block ICs.
4.  Test the mean of that series with a Newey-West HAC t-statistic, which mops
    up any residual block-to-block dependence (volatility clustering does not
    stop at a block boundary).

This is a batch-means estimator.  It is deliberately conservative and it is
the number every downstream multiple-testing correction consumes.  The naive
pooled t-statistic is computed alongside it purely so the inflation factor can
be reported rather than hidden.

The pooled slope is a descriptive change in basis points per factor unit.
Transaction costs require a separate turnover and execution model.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

__all__ = ["BlockStats", "ICResult", "combine", "newey_west_tstat"]


def newey_west_tstat(x: np.ndarray, lags: int | None = None) -> tuple[float, float]:
    """HAC t-statistic for the mean of ``x`` (Newey-West, Bartlett kernel).

    ``lags`` defaults to the Newey-West (1994) automatic rule
    ``floor(4 (B/100)^(2/9))``.  Returns ``(t, se)``.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    b = x.shape[0]
    if b < 3:
        return np.nan, np.nan
    if lags is None:
        lags = int(np.floor(4.0 * (b / 100.0) ** (2.0 / 9.0)))
    lags = max(0, min(lags, b - 2))

    d = x - x.mean()
    gamma0 = float(d @ d) / b
    s = gamma0
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)  # Bartlett
        gj = float(d[j:] @ d[:-j]) / b
        s += 2.0 * w * gj
    s = max(s, 1e-24)
    se = np.sqrt(s / b)
    return float(x.mean() / se), float(se)


@dataclass
class BlockStats:
    """Sufficient statistics for one block, one factor, one horizon.

    Accumulating moments rather than raw data is what makes a full pass over
    2.6e8 rows x 240 hypotheses tractable: each block contributes six numbers
    per hypothesis regardless of how many observations it holds.
    """

    n: np.ndarray  # (n_fac, n_hor)
    sx: np.ndarray
    sy: np.ndarray
    sxx: np.ndarray
    syy: np.ndarray
    sxy: np.ndarray

    @staticmethod
    def from_arrays(X: np.ndarray, Y: np.ndarray) -> "BlockStats":
        """X: (n, n_fac) factors.  Y: (n, n_hor) labels.  Rows must be complete."""
        n_obs = X.shape[0]
        n = np.full((X.shape[1], Y.shape[1]), float(n_obs))
        return BlockStats(
            n=n,
            sx=np.repeat(X.sum(0)[:, None], Y.shape[1], axis=1),
            sy=np.repeat(Y.sum(0)[None, :], X.shape[1], axis=0),
            sxx=np.repeat((X * X).sum(0)[:, None], Y.shape[1], axis=1),
            syy=np.repeat((Y * Y).sum(0)[None, :], X.shape[1], axis=0),
            sxy=X.T @ Y,
        )

    def ic(self) -> np.ndarray:
        """Pearson IC per (factor, horizon)."""
        n = self.n
        cov = self.sxy / n - (self.sx / n) * (self.sy / n)
        vx = np.maximum(self.sxx / n - (self.sx / n) ** 2, 0.0)
        vy = np.maximum(self.syy / n - (self.sy / n) ** 2, 0.0)
        den = np.sqrt(vx * vy)
        return np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 0)

    def beta_bps(self) -> np.ndarray:
        """OLS slope of the label (bps) on the unit-variance factor."""
        n = self.n
        cov = self.sxy / n - (self.sx / n) * (self.sy / n)
        vx = np.maximum(self.sxx / n - (self.sx / n) ** 2, 0.0)
        return np.divide(cov, vx, out=np.full_like(cov, np.nan), where=vx > 0)


@dataclass
class ICResult:
    factor: str
    horizon_ms: int
    n_blocks: int
    n_obs: int
    ic_mean: float
    ic_std: float
    ic_ir: float          # mean / std, per block
    t_block: float        # HAC t-statistic on the block IC series
    beta_bps: float       # bps per 1 sd of factor
    t_naive: float        # the iid t-statistic, reported only for contrast
    inflation: float      # t_naive / t_block
    ic_ac1: float         # lag-1 autocorrelation of the block IC series
    hac_se_ratio: float   # HAC se / iid se; >1 means blocks are still dependent

    def as_dict(self) -> dict:
        return asdict(self)


def combine(
    blocks: list[BlockStats],
    factor_names: list[str],
    horizons_ms: list[int],
    nw_lags: int | None = None,
) -> list[ICResult]:
    """Turn per-block sufficient statistics into tested results.

    The pooled naive t-statistic is computed from the *aggregated* moments, so
    it is exactly the number a practitioner would report if they ran one
    regression over the whole stacked sample -- which is the point of the
    comparison.
    """
    if not blocks:
        return []
    ics = np.stack([b.ic() for b in blocks])  # (B, n_fac, n_hor)

    total = BlockStats(
        n=sum(b.n for b in blocks),
        sx=sum(b.sx for b in blocks),
        sy=sum(b.sy for b in blocks),
        sxx=sum(b.sxx for b in blocks),
        syy=sum(b.syy for b in blocks),
        sxy=sum(b.sxy for b in blocks),
    )
    pooled_ic = total.ic()
    pooled_beta = total.beta_bps()
    n_total = total.n

    out: list[ICResult] = []
    for i, fname in enumerate(factor_names):
        for j, h in enumerate(horizons_ms):
            series = ics[:, i, j]
            finite = series[np.isfinite(series)]
            if finite.size < 3:
                continue
            t_block, se_hac = newey_west_tstat(series, lags=nw_lags)
            # Blocks are purged, but volatility clustering does not respect
            # block boundaries.  These two diagnostics say how far the
            # remaining dependence pushes the standard error, i.e. how much
            # work the HAC correction is actually doing.
            d = finite - finite.mean()
            ac1 = float(d[1:] @ d[:-1] / (d @ d)) if d.size > 2 and d @ d > 0 else np.nan
            se_iid = float(finite.std(ddof=1) / np.sqrt(finite.size))
            n_obs = float(n_total[i, j])
            r = float(pooled_ic[i, j])
            # iid t for a correlation coefficient
            t_naive = (
                r * np.sqrt(max(n_obs - 2.0, 1.0)) / np.sqrt(max(1.0 - r * r, 1e-18))
            )
            out.append(
                ICResult(
                    factor=fname,
                    horizon_ms=h,
                    n_blocks=int(finite.size),
                    n_obs=int(n_obs),
                    ic_mean=float(finite.mean()),
                    ic_std=float(finite.std(ddof=1)),
                    ic_ir=float(finite.mean() / finite.std(ddof=1))
                    if finite.std(ddof=1) > 0
                    else np.nan,
                    t_block=float(t_block),
                    beta_bps=float(pooled_beta[i, j]),
                    t_naive=float(t_naive),
                    inflation=float(abs(t_naive) / abs(t_block))
                    if np.isfinite(t_block) and abs(t_block) > 1e-9
                    else np.nan,
                    ic_ac1=ac1,
                    hac_se_ratio=float(se_hac / se_iid) if se_iid > 0 else np.nan,
                )
            )
    return out
