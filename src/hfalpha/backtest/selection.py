"""Fixed-rule evaluation. Ranking only sees training rows."""
import numpy as np

from ..evaluation.ic import newey_west_tstat


def breakeven(gross, spread, turnover):
    volume = turnover.sum(axis=0)
    return np.divide((gross - spread).sum(axis=0), volume,
                     out=np.full_like(volume, np.nan, dtype=float), where=volume > 0)


def evaluate_fixed(gross, spread, turn, names, days, splits, fee, latency_ms):
    """Inputs are daily sums. Each portfolio member pays for its own orders."""
    train = splits == "train"
    if not train.any():
        raise ValueError("no training data")
    scores = breakeven(gross[train], spread[train], turn[train])
    eligible = np.flatnonzero(np.isfinite(scores))
    if not eligible.size:
        raise ValueError("no training strategy has positive turnover")
    order = eligible[np.argsort(-scores[eligible], kind="stable")]
    picks = [("single", order[:1]), ("portfolio", order[:10])]
    daily, summary = [], []
    for kind, selected in picks:
        g, s, t = (x[:, selected].mean(1) for x in (gross, spread, turn))
        net = g - s - t * fee
        info = dict(rule=kind, fee_bps=fee, latency_ms=latency_ms)
        for i, day in enumerate(days):
            daily.append(dict(**info, day=str(day), split=str(splits[i]),
                              gross_bps=g[i], spread_bps=s[i], turnover=t[i],
                              fees_bps=t[i] * fee, net_bps=net[i]))
        for split in ("train", "valid", "test"):
            ix = splits == split
            if not ix.any():
                raise ValueError(f"no {split} days in fixed-rule evaluation")
            pnl = net[ix]
            total = t[ix].sum()
            eq = np.r_[0., np.cumsum(pnl)]
            stat, se = daily_hac(pnl)
            summary.append(dict(
                **info, split=split, strategies="|".join(names[j] for j in selected),
                n_days=len(pnl), turnover_per_day=float(t[ix].mean()),
                breakeven_fee_bps=float((g[ix] - s[ix]).sum() / total) if total else np.nan,
                net_bps_per_day=float(pnl.mean()), hac_se=se, hac_t=stat,
                max_drawdown_bps=float(np.max(np.maximum.accumulate(eq) - eq)),
            ))
    return daily, summary


def daily_hac(values):
    """Display policy: omit HAC diagnostics below 20 active days or at zero variance."""
    x = np.asarray(values, dtype=float)
    if len(x) < 20 or not np.isfinite(x).all() or np.ptp(x) < 1e-12:
        return np.nan, np.nan
    return newey_west_tstat(x)
