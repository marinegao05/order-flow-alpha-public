"""How many *distinct* signals does a 40-factor family actually contain?

Reporting that ``ofi``, ``lam``, ``qi`` and ``dpth`` each have an IC near 0.15
says almost nothing if they are the same quantity wearing four hats -- and by
construction they nearly are.  ``lam`` is order flow divided by depth while
``ofi`` is order flow divided by *average* depth; ``dpth`` is a log transform of
the same queue ratio ``qi`` measures on a bounded scale.  Any honest account of
the family has to say how much of it is one signal counted repeatedly.

Everything here is computed from **second-moment sufficient statistics**, in
keeping with the rest of the pipeline: one pass over 1.5e8 rows accumulates a
factor-by-factor cross-product matrix per block, and the correlation
structure, the eigenvalue spectrum and every nested regression follow in
closed form without touching the data again.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Moments", "effective_rank", "greedy_forward_selection"]


@dataclass
class Moments:
    """Pooled second moments of factors and labels."""

    n: float
    sx: np.ndarray    # (F,)
    sy: np.ndarray    # (H,)
    sxx: np.ndarray   # (F, F)
    sxy: np.ndarray   # (F, H)
    syy: np.ndarray   # (H,)

    @staticmethod
    def from_arrays(X: np.ndarray, Y: np.ndarray) -> "Moments":
        return Moments(
            n=float(X.shape[0]),
            sx=X.sum(0), sy=Y.sum(0),
            sxx=X.T @ X, sxy=X.T @ Y, syy=(Y * Y).sum(0),
        )

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(
            n=self.n + other.n,
            sx=self.sx + other.sx, sy=self.sy + other.sy,
            sxx=self.sxx + other.sxx, sxy=self.sxy + other.sxy,
            syy=self.syy + other.syy,
        )

    # -- centred quantities -------------------------------------------------
    def cov_xx(self) -> np.ndarray:
        mx = self.sx / self.n
        return self.sxx / self.n - np.outer(mx, mx)

    def cov_xy(self) -> np.ndarray:
        return self.sxy / self.n - np.outer(self.sx / self.n, self.sy / self.n)

    def var_y(self) -> np.ndarray:
        return np.maximum(self.syy / self.n - (self.sy / self.n) ** 2, 0.0)

    def corr_xx(self) -> np.ndarray:
        c = self.cov_xx()
        d = np.sqrt(np.maximum(np.diag(c), 1e-300))
        return c / np.outer(d, d)


def effective_rank(corr: np.ndarray) -> dict[str, float]:
    """Dimensionality of the factor family, three ways.

    ``participation_ratio`` is ``(sum lambda)^2 / sum lambda^2``, the standard
    spectral measure of how many directions carry comparable variance; for F
    identical factors it equals 1 and for F orthogonal ones it equals F.
    ``n_for_95pct`` is the blunter question a research desk actually asks: how
    many principal components before you have explained the family.
    """
    w = np.linalg.eigvalsh(corr)[::-1]
    w = np.maximum(w, 0.0)
    total = w.sum()
    if total <= 0:
        return {"participation_ratio": np.nan, "n_for_95pct": np.nan,
                "top_eigenvalue_share": np.nan}
    return {
        "participation_ratio": float(total**2 / np.square(w).sum()),
        "n_for_95pct": float(np.searchsorted(np.cumsum(w) / total, 0.95) + 1),
        "top_eigenvalue_share": float(w[0] / total),
        "n_factors": float(corr.shape[0]),
    }


def greedy_forward_selection(
    m: Moments, horizon_idx: int, max_k: int = 8, ridge: float = 1e-8
) -> list[dict]:
    """Add factors one at a time, each time taking the largest gain in R-squared.

    The k-th entry reports the *incremental* explanatory power of the k-th
    factor once the previous k-1 are already in the regression, which is the
    only number that answers "is this factor telling me something new".  A
    family whose cumulative R-squared flattens after three additions contains
    three signals, however many columns it has.

    The ridge term is numerical only: the cross-product matrix of a family this
    collinear is near-singular by construction, and the ordering must not
    depend on the conditioning of a matrix inverse.
    """
    cxx = m.cov_xx()
    cxy = m.cov_xy()[:, horizon_idx]
    vy = float(m.var_y()[horizon_idx])
    f = cxx.shape[0]
    if vy <= 0:
        return []

    scale = float(np.mean(np.diag(cxx))) or 1.0
    chosen: list[int] = []
    out: list[dict] = []
    prev_r2 = 0.0

    for _ in range(min(max_k, f)):
        best_j, best_r2 = -1, prev_r2
        for j in range(f):
            if j in chosen:
                continue
            s = chosen + [j]
            a = cxx[np.ix_(s, s)] + ridge * scale * np.eye(len(s))
            try:
                beta = np.linalg.solve(a, cxy[s])
            except np.linalg.LinAlgError:
                continue
            r2 = float(beta @ cxy[s] / vy)
            if r2 > best_r2 + 1e-12:
                best_j, best_r2 = j, r2
        if best_j < 0:
            break
        chosen.append(best_j)
        out.append({
            "step": len(chosen),
            "factor_index": best_j,
            "cumulative_r2": best_r2,
            "incremental_r2": best_r2 - prev_r2,
            "cumulative_ic": float(np.sqrt(max(best_r2, 0.0))),
        })
        prev_r2 = best_r2
    return out
