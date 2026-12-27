"""Corrections for having searched a factor family.

Forty factors times six horizons is 240 hypotheses tested on one sample.  If
each is judged at the 5% level, roughly twelve will look significant even if
none of them predicts anything.  Worse, the factors are strongly correlated --
``qi`` and ``dpth`` are near-monotone transforms of each other, and the five
windows of any base signal overlap heavily -- so the naive Bonferroni bound is
far too conservative while the naive per-test p-value is far too liberal.

The corrections implemented here span both failure modes:

``benjamini_hochberg`` / ``benjamini_yekutieli``
    False-discovery-rate control.  BH assumes positive dependence, BY is valid
    under arbitrary dependence at the cost of a ``log K`` penalty.  Useful when
    the goal is a *portfolio* of signals and a few false ones are tolerable.

``romano_wolf``
    Familywise error control by bootstrap stepdown.  Unlike Bonferroni it
    learns the dependence structure from the data, so highly correlated
    hypotheses do not each pay full price.  This is the primary correction of
    the study.

``hansen_spa``
    Tests the single question "is the *best* factor in the family better than
    nothing, given that it is the best of 240?".  White's Reality Check with
    Hansen's studentisation and recentering, which removes the sensitivity to
    including many poor candidates.

``deflated_sharpe_ratio``
    Bailey & Lopez de Prado's adjustment of a Sharpe ratio for the number of
    trials, the dispersion of trial results, and the non-normality of the
    return series.  Applied to the backtested strategies rather than to the ICs.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "stationary_bootstrap_indices",
    "romano_wolf",
    "hansen_spa",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "probability_of_backtest_overfitting",
]


# --------------------------------------------------------------------------
# False discovery rate
# --------------------------------------------------------------------------
def _step_up(pvals: np.ndarray, factor: float) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    k = p.shape[0]
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * factor * k / np.arange(1, k + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]  # enforce monotonicity
    out = np.empty_like(adj)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH adjusted p-values (q-values).  Valid under positive regression dependence."""
    return _step_up(pvals, 1.0)


def benjamini_yekutieli(pvals: np.ndarray) -> np.ndarray:
    """BY adjusted p-values.  Valid under *arbitrary* dependence."""
    k = np.asarray(pvals).shape[0]
    c_k = np.sum(1.0 / np.arange(1, k + 1))
    return _step_up(pvals, c_k)


# --------------------------------------------------------------------------
# Bootstrap machinery
# --------------------------------------------------------------------------
def stationary_bootstrap_indices(
    n: int, n_reps: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index matrix, shape (n_reps, n).

    Blocks have geometric length with mean ``mean_block`` and wrap around the
    end of the sample, which keeps the resampled series stationary.  Even
    though the evaluation blocks are purged and therefore close to
    independent, volatility clustering survives at the block-to-block level,
    so resampling single blocks would understate the sampling variability.
    """
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((n_reps, n), dtype=np.int64)
    starts = rng.integers(0, n, size=(n_reps, n))
    new_block = rng.random((n_reps, n)) < p
    new_block[:, 0] = True
    cur = np.zeros(n_reps, dtype=np.int64)
    for t in range(n):
        cur = np.where(new_block[:, t], starts[:, t], (cur + 1) % n)
        idx[:, t] = cur
    return idx


def _require_finite(series: np.ndarray, who: str) -> np.ndarray:
    """Reject non-finite input loudly.

    Every procedure below compares a *maximum* across hypotheses.  A single NaN
    makes ``max`` return NaN, every ``>=`` comparison against it False, and the
    resulting p-value silently zero -- so a corrupted input does not fail, it
    reports overwhelming significance.  One four-hour feed outage in this study
    was enough to do exactly that, so the check is an assertion rather than a
    filter: the caller must decide what to drop.
    """
    a = np.asarray(series, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{who}: expected a (n_blocks, n_hypotheses) matrix")
    bad = ~np.isfinite(a)
    if bad.any():
        rows = np.flatnonzero(bad.any(axis=1))
        raise ValueError(
            f"{who}: {int(bad.sum())} non-finite entries in "
            f"{rows.size} block(s) (first at row {int(rows[0])}). "
            "Drop degenerate blocks before testing -- silently ignoring them "
            "would make the corrections return p = 0."
        )
    return a


def _studentised_means(
    series: np.ndarray, boot_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sample and bootstrap studentised means of each column of ``series``.

    ``series`` is (B, K): B evaluation blocks, K hypotheses.
    Returns ``(t_obs, t_boot)`` with shapes (K,) and (n_reps, K); the bootstrap
    statistics are recentred at the sample mean, which imposes the null.
    """
    b, k = series.shape
    mu = series.mean(0)
    se = series.std(0, ddof=1) / np.sqrt(b)
    se = np.maximum(se, 1e-18)
    t_obs = mu / se

    n_reps = boot_idx.shape[0]
    t_boot = np.empty((n_reps, k), dtype=np.float64)
    for r in range(n_reps):
        sample = series[boot_idx[r]]
        mu_b = sample.mean(0)
        se_b = np.maximum(sample.std(0, ddof=1) / np.sqrt(b), 1e-18)
        t_boot[r] = (mu_b - mu) / se_b
    return t_obs, t_boot


def romano_wolf(
    series: np.ndarray,
    n_reps: int = 1000,
    mean_block: float = 5.0,
    two_sided: bool = True,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Romano-Wolf stepdown adjusted p-values, controlling the FWER.

    ``series`` is the (B, K) matrix of per-block statistics -- here, block ICs.

    The stepdown works from the most extreme hypothesis down.  At each step the
    critical value is the bootstrap distribution of the *maximum* statistic over
    the hypotheses still under test, so once a genuinely strong factor has been
    rejected it stops inflating the threshold for the rest.  That is the source
    of the power gain over Bonferroni, and it holds regardless of how correlated
    the factors are.

    Returns ``(t_obs, p_adjusted)``.
    """
    series = _require_finite(series, "romano_wolf")
    b, k = series.shape
    rng = np.random.default_rng(seed)
    boot_idx = stationary_bootstrap_indices(b, n_reps, mean_block, rng)
    t_obs, t_boot = _studentised_means(series, boot_idx)

    stat = np.abs(t_obs) if two_sided else t_obs
    boot = np.abs(t_boot) if two_sided else t_boot

    order = np.argsort(-stat)
    p_adj = np.empty(k, dtype=np.float64)
    running = 0.0
    for step, j in enumerate(order):
        remaining = order[step:]
        max_boot = boot[:, remaining].max(axis=1)
        # Finite Monte Carlo correction. Never present 0 exceedances as p=0.
        p = (1 + np.count_nonzero(max_boot >= stat[j])) / (n_reps + 1)
        running = max(running, p)
        p_adj[j] = min(running, 1.0)
    return t_obs, p_adj


def hansen_spa(
    series: np.ndarray,
    n_reps: int = 1000,
    mean_block: float = 5.0,
    seed: int = 0,
) -> dict[str, float]:
    """Hansen (2005) Superior Predictive Ability test.

    ``series`` is (B, K) of per-block performance differentials against the
    benchmark of "no predictive power" (for ICs the benchmark is zero, so the
    block ICs themselves are the differentials).

    H0: no factor in the family has positive expected performance.

    Hansen's contribution over White's Reality Check is the recentring
    threshold: candidates whose sample mean is worse than
    ``-A_B * sigma_k`` with ``A_B = sqrt(2 log log B)`` are treated as certainly
    bad and recentred to zero, so padding the family with hopeless factors no
    longer drags the critical value down and masks a genuine discovery.
    Returns the consistent p-value together with the lower and upper bounds.
    """
    series = _require_finite(series, "hansen_spa")
    b, k = series.shape
    rng = np.random.default_rng(seed)

    mu = series.mean(0)
    sigma = np.maximum(series.std(0, ddof=1), 1e-18)
    t = np.sqrt(b) * mu / sigma
    t_max = float(max(t.max(), 0.0))

    a_b = np.sqrt(2.0 * np.log(max(np.log(b), 1.0001)))
    keep_c = mu >= -(sigma / np.sqrt(b)) * a_b  # consistent recentring
    keep_u = np.ones(k, dtype=bool)             # upper: recentre nothing extra
    keep_l = mu >= 0.0                          # lower: only non-negative means

    boot_idx = stationary_bootstrap_indices(b, n_reps, mean_block, rng)
    out: dict[str, float] = {"spa_stat": t_max, "n_hypotheses": float(k)}
    for label, keep in (("spa_c", keep_c), ("spa_l", keep_l), ("spa_u", keep_u)):
        centre = np.where(keep, mu, 0.0)
        exceed = 0
        for r in range(n_reps):
            sample = series[boot_idx[r]]
            z = np.sqrt(b) * (sample.mean(0) - centre) / sigma
            if max(z.max(), 0.0) >= t_max:
                exceed += 1
        out[f"p_{label}"] = (exceed + 1) / (n_reps + 1)
    return out


# --------------------------------------------------------------------------
# Sharpe-ratio deflation
# --------------------------------------------------------------------------
def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    r"""Expected maximum Sharpe ratio under the null of zero true skill.

    Bailey & Lopez de Prado (2014).  With ``N`` independent trials whose Sharpe
    estimates have variance ``var_sharpe``, the expected maximum is

    .. math::
        \mathbb{E}[\max SR] \approx \sqrt{V}\left[(1-\gamma)
            \Phi^{-1}\!\left(1-\tfrac1N\right)
            + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{Ne}\right)\right]

    with :math:`\gamma` the Euler-Mascheroni constant.  It grows like
    :math:`\sqrt{2\log N}`: searching 240 hypotheses buys about 2.8 standard
    deviations of spurious Sharpe for free.
    """
    if n_trials < 2 or var_sharpe <= 0:
        return 0.0
    gamma = 0.5772156649015329
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sharpe) * ((1.0 - gamma) * a + gamma * b))


def deflated_sharpe_ratio(
    sharpe: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
    n_trials: int,
    var_sharpe: float,
) -> dict[str, float]:
    """Probability that the observed Sharpe exceeds the best of ``n_trials`` nulls.

    ``sharpe`` and ``n_obs`` must be in the same frequency (per-block here);
    ``kurtosis`` is the non-excess fourth standardised moment.  The variance
    term is the Mertens (2002) standard error of a Sharpe ratio under
    non-normality -- relevant because high-frequency PnL is sharply
    leptokurtic, which inflates a naively computed Sharpe t-statistic.
    """
    sr0 = expected_max_sharpe(n_trials, var_sharpe)
    denom = 1.0 - skew * sharpe + 0.25 * (kurtosis - 1.0) * sharpe**2
    denom = max(denom, 1e-12)
    z = (sharpe - sr0) * np.sqrt(max(n_obs - 1, 1)) / np.sqrt(denom)
    return {
        "sharpe": float(sharpe),
        "expected_max_sharpe_null": float(sr0),
        "dsr": float(stats.norm.cdf(z)),
        "z": float(z),
    }


# --------------------------------------------------------------------------
# Backtest overfitting
# --------------------------------------------------------------------------
def probability_of_backtest_overfitting(
    perf: np.ndarray, n_splits: int = 16, seed: int = 0
) -> dict[str, float]:
    """CSCV probability of backtest overfitting (Bailey et al. 2017).

    ``perf`` is (T, K): a per-period performance series for each of K
    configurations.  The sample is cut into ``n_splits`` contiguous chunks and
    every balanced train/test partition is evaluated.  For each partition the
    configuration that wins in-sample is located, and its *rank* out-of-sample
    is recorded.  PBO is the frequency with which the in-sample winner lands in
    the bottom half out-of-sample.

    A PBO near 0.5 means selection carries no information at all: the winner of
    a backtest is a coin flip out of sample.
    """
    from itertools import combinations

    perf = _require_finite(perf, "probability_of_backtest_overfitting")
    t, k = perf.shape
    if k < 2:
        return {"pbo": np.nan, "n_partitions": 0}
    n_splits = n_splits - (n_splits % 2)
    chunks = np.array_split(np.arange(t), n_splits)

    logits = []
    half = n_splits // 2
    combos = list(combinations(range(n_splits), half))
    rng = np.random.default_rng(seed)
    if len(combos) > 2000:  # C(16,8)=12870; subsample for tractability
        combos = [combos[i] for i in rng.choice(len(combos), 2000, replace=False)]

    for train_ids in combos:
        train_mask = np.concatenate([chunks[i] for i in train_ids])
        test_mask = np.concatenate(
            [chunks[i] for i in range(n_splits) if i not in train_ids]
        )
        is_perf = _sharpe(perf[train_mask])
        oos_perf = _sharpe(perf[test_mask])
        if not np.isfinite(is_perf).any() or not np.isfinite(oos_perf).any():
            continue
        best = int(np.nanargmax(is_perf))
        # relative rank of the in-sample winner among out-of-sample results
        rank = float(stats.rankdata(oos_perf)[best]) / (k + 1)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(np.log(rank / (1.0 - rank)))

    logits_arr = np.asarray(logits)
    return {
        "pbo": float(np.mean(logits_arr <= 0.0)) if logits_arr.size else np.nan,
        "median_logit": float(np.median(logits_arr)) if logits_arr.size else np.nan,
        "n_partitions": int(logits_arr.size),
    }


def _sharpe(x: np.ndarray) -> np.ndarray:
    mu = x.mean(0)
    sd = x.std(0, ddof=1)
    return np.divide(mu, sd, out=np.full_like(mu, np.nan), where=sd > 0)
