"""Factor scaling, fitted once on the training split and then frozen.

Why not scale inside the factor construction: a trailing scale estimate needs
its own warm-up and makes the first hours of every day unusable, while a
full-sample scale would leak the future into the training period.  Fitting on
the training block and freezing is what a deployed signal does -- the scaler
that normalises tomorrow's factor value cannot depend on tomorrow.

Median and MAD rather than mean and standard deviation, because top-of-book
order flow is sharply leptokurtic: a handful of liquidation cascades dominate
the second moment, and a mean/sd scaler ends up defining "one standard
deviation" as an event that happens twice a year.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["FactorScaler", "fit_scaler"]

MAD_TO_SIGMA = 1.4826  # consistency factor for the normal distribution


@dataclass
class FactorScaler:
    """Clip in raw units, then scale so the *clipped* factor has unit variance.

    The two steps are separated on purpose.  Clipping bounds are set from the
    median and MAD, which are unaffected by the tail being clipped.  The scale
    is then the ordinary standard deviation *of the clipped series*, so a unit
    of the transformed factor is one honest standard deviation of the variable
    that actually enters the regression.

    Doing it in one step -- dividing by the MAD alone -- silently redefines
    "one sigma" for every heavy-tailed factor.  Top-of-book order flow has a
    standard deviation roughly eight times its MAD-implied sigma, so
    ``beta_bps`` would have come out an order of magnitude too small, and that
    number is precisely the one being weighed against the fee.
    """

    names: list[str]
    center: np.ndarray
    scale: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(x, dtype=np.float64), self.lo, self.hi)
        return (clipped - self.center) / self.scale

    def save(self, path: Path) -> None:
        np.savez(
            path, names=np.array(self.names), center=self.center,
            scale=self.scale, lo=self.lo, hi=self.hi,
        )

    @staticmethod
    def load(path: Path) -> "FactorScaler":
        z = np.load(path, allow_pickle=False)
        return FactorScaler(
            names=[str(s) for s in z["names"]],
            center=z["center"], scale=z["scale"], lo=z["lo"], hi=z["hi"],
        )


def fit_scaler(
    samples: np.ndarray, names: list[str], clip: float = 8.0, floor: float = 1e-12
) -> FactorScaler:
    """Fit from a stacked subsample of *training-split* factor rows.

    ``samples`` is (n_rows, n_factors).  Callers pass a thinned subsample --
    every 50th bucket is ample, since neighbouring buckets are near-identical
    and the quantiles converge long before the full 2.6e8 rows are used.

    ``clip`` is in MAD-sigmas and is deliberately loose: it exists to stop a
    single liquidation cascade from dominating a least-squares fit, not to
    sanitise the data.  How much the results depend on it is measured directly
    in ``evaluation.robust`` rather than assumed away.
    """
    samples = np.asarray(samples, dtype=np.float64)
    center = np.nanmedian(samples, axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    mad = np.nanmedian(np.abs(samples - center), axis=0) * MAD_TO_SIGMA
    mad = np.where(np.isfinite(mad) & (mad > floor), mad, 1.0)

    lo, hi = center - clip * mad, center + clip * mad
    clipped = np.clip(samples, lo, hi)
    scale = np.nanstd(clipped, axis=0)
    # A factor that is constant over the training block (e.g. an all-zero
    # large-trade share on a quiet symbol) would otherwise divide by zero.
    scale = np.where(np.isfinite(scale) & (scale > floor), scale, 1.0)
    return FactorScaler(names=list(names), center=center, scale=scale, lo=lo, hi=hi)
