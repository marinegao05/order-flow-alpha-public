"""Fixed set of eight signals with five trailing windows per signal.

======  =====================================================================
name    mechanism
======  =====================================================================
ofi     Net best-level order flow moves the mid one-for-one against available
        depth (Cont-Kukanov-Stoikov 2014).  The canonical microstructure
        predictor.
qi      A heavier bid queue means the ask is more likely to be consumed first,
        so the fair value sits above the mid.
tfi     Aggressor imbalance: informed traders cross the spread, so signed
        taker volume carries private information (Hasbrouck 1991).
dpth    Log depth ratio.  Same intuition as ``qi`` but unbounded, so it is not
        compressed near the +/-1 boundary where ``qi`` spends much of its time.
mom     Trailing micro-price return.  Tests short-horizon reversion -- the
        inventory-risk prediction that liquidity provision pushes price away
        from fair value and it comes back.
lam     Order flow divided by contemporaneous depth: a Kyle-lambda scaling in
        which the same flow moves a thin book further than a thick one.
tsz     Signed *large*-trade notional share.  Trade size is the classic proxy
        for information content; splitting large from small separates the
        informed from the noise flow.
xofi    Order flow imbalance of the *other* instrument.  BTC perp leads ETH
        perp at sub-second horizons; this measures whether that lead-lag is
        exploitable after costs.
======  =====================================================================
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .base import rolling_mean, rolling_sum, safe_divide

__all__ = [
    "BASE_SIGNALS",
    "WINDOWS_MS",
    "WARMUP_BUCKETS",
    "factor_name",
    "factor_grid",
    "build_factors",
]

# Trailing windows.  They span three orders of magnitude so that the decay
# structure of each signal is visible rather than assumed.
WINDOWS_MS = (1_000, 5_000, 30_000, 120_000, 600_000)

BASE_SIGNALS = ("ofi", "qi", "tfi", "dpth", "mom", "lam", "tsz", "xofi")

# One window at 100 ms resolution. The common panel also warms up the
# nested large-trade benchmark before applying the second lookback.
WARMUP_BUCKETS = max(WINDOWS_MS) // 100

# Factors are emitted in their **natural units**, deliberately unstandardised.
#
# Standardising here would need a trailing scale estimate, whose own warm-up
# would corrupt the first hours of every day, and choosing that scale from the
# full sample would leak.  It is also unnecessary: the IC is a correlation and
# therefore invariant to any affine rescaling, so factor *selection* is
# completely unaffected by the choice.  Only ``beta_bps`` and position sizing
# care about units, and for those a scaler is fitted on the training split and
# frozen -- see ``hfalpha.features.scaler`` -- which is what deployment would
# actually do.


def factor_name(signal: str, window_ms: int) -> str:
    return f"{signal}_{window_ms}ms"


def factor_grid() -> list[tuple[str, int]]:
    """The full factor family, in a fixed order."""
    return [(s, w) for s in BASE_SIGNALS for w in WINDOWS_MS]


def build_factors(
    df: pl.DataFrame, bucket_ms: int, cross: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Compute all 40 factors for one day of gridded data.

    ``cross`` is the *other* symbol's grid for the same day, aligned on the
    same 100 ms clock; when absent the ``xofi`` family is emitted as NaN and
    the corresponding hypotheses are dropped from the family for that day.
    """
    n = df.height
    ofi = df["ofi"].to_numpy().astype(np.float64)
    qi_twa = df["qi_twa"].to_numpy().astype(np.float64)
    bid_qty = df["bid_qty"].to_numpy().astype(np.float64)
    ask_qty = df["ask_qty"].to_numpy().astype(np.float64)
    buy_n = df["buy_notional"].to_numpy().astype(np.float64)
    sell_n = df["sell_notional"].to_numpy().astype(np.float64)
    n_trd = df["n_trd"].to_numpy().astype(np.float64)
    trd_max = df["trd_max"].to_numpy().astype(np.float64)
    micro = df["micro_px"].to_numpy().astype(np.float64)

    depth = bid_qty + ask_qty
    log_ret = np.zeros(n)
    log_ret[1:] = np.diff(np.log(micro)) * 1e4  # bps per bucket

    # Large-trade notional, signed.  `trd_max` is the biggest single aggTrade in
    # the bucket; comparing it to a trailing average over the longest factor
    # window gives a causal notion of "unusually large" that adapts to the
    # liquidity regime. The panel excludes both overlapping warmup windows.
    big_scale = rolling_mean(trd_max, WARMUP_BUCKETS)
    is_big = trd_max > 3.0 * big_scale
    signed_notional = buy_n - sell_n
    big_signed = np.where(is_big, signed_notional, 0.0)

    cross_ofi = None
    if cross is not None and cross.height == n:
        cross_ofi = cross["ofi"].to_numpy().astype(np.float64)

    out: dict[str, np.ndarray] = {}
    for window_ms in WINDOWS_MS:
        w = max(1, window_ms // bucket_ms)
        depth_w = rolling_sum(depth, w)
        notional_w = rolling_sum(buy_n + sell_n, w)

        # ofi: net book pressure per unit of available depth.
        out[factor_name("ofi", window_ms)] = safe_divide(
            rolling_sum(ofi, w), depth_w / w
        )
        # qi: time-weighted queue imbalance, already in [-1, 1].
        out[factor_name("qi", window_ms)] = rolling_sum(qi_twa, w) / w
        # tfi: aggressor imbalance as a share of traded notional.
        out[factor_name("tfi", window_ms)] = safe_divide(
            rolling_sum(signed_notional, w), notional_w
        )
        # dpth: log depth ratio, unbounded counterpart of qi.
        out[factor_name("dpth", window_ms)] = np.log(
            safe_divide(rolling_sum(bid_qty, w), rolling_sum(ask_qty, w), fill=1.0)
            + 1e-12
        )
        # mom: trailing micro-price return (a reversion test at short windows).
        out[factor_name("mom", window_ms)] = rolling_sum(log_ret, w)
        # lam: Kyle-style impact scaling -- flow relative to *instantaneous* depth.
        out[factor_name("lam", window_ms)] = rolling_sum(safe_divide(ofi, depth), w)
        # tsz: signed large-trade notional share.
        out[factor_name("tsz", window_ms)] = safe_divide(
            rolling_sum(big_signed, w), notional_w
        )
        # xofi: the other instrument's depth-normalised order flow.
        if cross_ofi is not None:
            cross_depth = (
                cross["bid_qty"].to_numpy().astype(np.float64)
                + cross["ask_qty"].to_numpy().astype(np.float64)
            )
            out[factor_name("xofi", window_ms)] = safe_divide(
                rolling_sum(cross_ofi, w), rolling_sum(cross_depth, w) / w
            )
        else:
            out[factor_name("xofi", window_ms)] = np.full(n, np.nan)

    cols = [pl.Series(name, v.astype(np.float32)) for name, v in out.items()]

    # Conditioning variables -- not directional factors, but needed for the
    # regime and robustness analysis, so they travel with the factor frame.
    cols += [
        pl.Series("cond_rv", np.sqrt(rolling_sum(log_ret**2, 300)).astype(np.float32)),
        pl.Series("cond_depth", (depth).astype(np.float32)),
        pl.Series("cond_intensity", rolling_sum(n_trd, 300).astype(np.float32)),
        pl.Series(
            "cond_vpin",
            safe_divide(
                np.abs(rolling_sum(signed_notional, 300)),
                rolling_sum(buy_n + sell_n, 300),
            ).astype(np.float32),
        ),
    ]
    return df.select(["ts"]).with_columns(cols)
