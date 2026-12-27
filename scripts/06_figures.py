#!/usr/bin/env python
"""Stage 6: the figures.

Reads the artefacts written by stages 2-5 and renders the exhibits.  Colours
come from a CVD-validated categorical palette; correlation uses a diverging
blue-red ramp with a neutral grey midpoint, everything else a single hue.
Surfaces are explicitly light so the PNGs stay legible in a dark-themed
README.

    python scripts/06_figures.py --symbol BTCUSDT --in reports/full
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from hfalpha.config import load_config  # noqa: E402

# Validated categorical slots, in their fixed CVD-safe order.
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#dcdbd6"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f2222"]
)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.alpha": 0.9, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "lines.markersize": 6,
    "legend.frameon": False,
})


def _finish(ax, title, sub=None, xlabel=None, ylabel=None):
    # The subtitle is anchored to the top of the axes and grows upward, so the
    # title's padding has to clear it -- roughly one line height per line plus
    # a gap, otherwise the two overprint.
    n_lines = sub.count("\n") + 1 if sub else 0
    ax.set_title(title, loc="left", pad=10 + 12 * n_lines)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=9,
                color=INK_2, va="bottom", linespacing=1.35)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig_placebo(real: dict, placebos: list, out: Path):
    """The headline: the naive statistic stays enormous on provably null data.

    ``real`` maps symbol -> DataFrame; ``placebos`` is a list of
    (symbol, lag, DataFrame).  Showing every placebo run rather than one makes
    the point unarguable: the elevation is systematic, not a lucky draw.
    """
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    rows = [
        ("naive pooled\niid standard errors", "t_naive", SERIES[5]),
        ("purged-block\nHAC standard errors", "t_block", SERIES[0]),
    ]
    for i, (label, col, colour) in enumerate(rows):
        pl_vals = [df[col].abs().max() for _, _, df in placebos]
        rl_vals = [df[col].abs().max() for df in real.values()]
        ax.scatter(pl_vals, [i + 0.16] * len(pl_vals), s=64, color=colour,
                   alpha=0.55, zorder=3, edgecolors=SURFACE, linewidths=1.2)
        ax.scatter(rl_vals, [i - 0.16] * len(rl_vals), s=132, marker="D",
                   color=colour, zorder=4, edgecolors=SURFACE, linewidths=1.4)
        # Group labels go to the *right* of the values: on the left they
        # collide with the two-line axis tick labels.
        ax.text(max(pl_vals) * 1.3, i + 0.16,
                f"{min(pl_vals):.1f}–{max(pl_vals):.1f}   placebo",
                va="center", fontsize=9, color=INK_2)
        ax.text(max(rl_vals) * 1.3, i - 0.16,
                f"{min(rl_vals):.0f}–{max(rl_vals):.0f}   real",
                va="center", fontsize=9.5, color=INK, fontweight="bold")

    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5)
    ax.set_ylim(-0.65, len(rows) - 0.35)
    ax.set_xscale("log")
    ax.set_xlim(1.3, 6_000)
    ax.axvline(1.96, color=INK_2, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(1.96, -0.58, " t = 1.96", color=INK_2, fontsize=9, va="center")
    ax.grid(axis="y", visible=False)
    n_pl = len(placebos)
    _finish(ax, "Test statistics for aligned and date-shifted returns",
            f"Maximum absolute statistic per run. {n_pl} shifted and {len(real)} aligned runs.\n"
            "Pooling observations and averaging block correlations use different weights.",
            xlabel="max |t| across the family (log scale)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_replication(metrics: list, out: Path):
    """Cross-asset replication, shown as ETH/BTC ratios on a single axis."""
    from matplotlib.transforms import blended_transform_factory

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    labels = [m[0] for m in metrics]
    y = np.arange(len(metrics))[::-1]
    ratios = [(m[2] / m[1] if m[1] else np.nan) for m in metrics]
    for (lab, b, e, fmt), yy, ratio in zip(metrics, y, ratios):
        colour = SERIES[0] if 0.85 <= ratio <= 1.18 else SERIES[2]
        ax.plot([1.0, ratio], [yy, yy], color=colour, linewidth=2.4, zorder=3)
        ax.scatter([ratio], [yy], s=120, color=colour, zorder=4,
                   edgecolors=SURFACE, linewidths=1.4)

    ax.axvline(1.0, color=INK_2, linewidth=1.4, zorder=2)
    ax.set_yticks(y, labels, fontsize=9.5)
    # Zoom to the range the ratios actually occupy; a 0-to-3 axis would put
    # every point on top of the reference line and show nothing.
    lo, hi = min(ratios), max(ratios)
    pad = max(0.08, (hi - lo) * 0.9)
    ax.set_xlim(lo - pad, hi + pad)
    ax.grid(axis="y", visible=False)

    # Value column, placed outside the axes so it cannot collide with the plot
    # or with the subtitle.
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for (lab, b, e, fmt), yy in zip(metrics, y):
        ax.text(1.04, yy, f"{fmt.format(b)}      {fmt.format(e)}", fontsize=9.5,
                va="center", color=INK_2, transform=tr, clip_on=False)
    ax.text(1.04, len(metrics) - 0.55, "BTCUSDT   ETHUSDT", fontsize=9,
            color=INK, fontweight="bold", va="center", transform=tr,
            clip_on=False)
    _finish(ax, "Comparison of BTCUSDT and ETHUSDT",
            "ETHUSDT divided by BTCUSDT. A ratio of 1 means equal values in this sample.",
            xlabel="ETHUSDT / BTCUSDT")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_decay(real: pl.DataFrame, out: Path):
    """Signal decay: IC and economic edge against forecast horizon."""
    bases = ["ofi", "dpth", "tfi", "mom"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (col, lab) in zip(axes, [("ic_mean", "Information coefficient"),
                                     ("beta_bps", "Edge (bp per 1 sd of factor)")]):
        for i, b in enumerate(bases):
            d = (real.filter(pl.col("factor") == f"{b}_1000ms")
                     .sort("horizon_ms"))
            if d.height == 0:
                continue
            x = d["horizon_ms"].to_numpy() / 1000.0
            y = d[col].to_numpy()
            ax.plot(x, y, color=SERIES[i], marker="o", zorder=3)
            ax.annotate(b, (x[-1], y[-1]), xytext=(6, 0),
                        textcoords="offset points", color=INK,
                        fontsize=9, va="center", fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 10, 60], ["0.1 s", "1 s", "10 s", "60 s"])
        ax.set_xlim(0.08, 130)
        ax.set_ylabel(lab)
        ax.set_xlabel("forecast horizon")
    _finish(axes[0], "Block IC by forecast horizon", "Signals use a 1 s trailing window.")
    _finish(axes[1], "Return slope by forecast horizon", "Units are bp per factor standard deviation.")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def portfolio_line(rows: pl.DataFrame, n: int = 10) -> tuple[float, float]:
    """Intercept and turnover for the same equal-weight, no-netting portfolio."""
    valid = rows.filter(
        pl.col("breakeven_fee_bps").is_finite()
        & pl.col("turnover_per_day").is_finite()
        & (pl.col("turnover_per_day") > 0)
    )
    if valid.height < n:
        raise ValueError(f"need {n} strategies with finite fees and positive turnover")
    top = valid.sort("breakeven_fee_bps", descending=True).head(n)
    turn = top["turnover_per_day"].to_numpy()
    return float(np.mean(turn * top["breakeven_fee_bps"].to_numpy())), float(turn.mean())


def fig_fee_sweep(rows: pl.DataFrame, symbol: str, out: Path):
    """The zero crossing belongs to the plotted portfolio, not its best member."""
    intercept, turnover = portfolio_line(rows)
    be = intercept / turnover
    lo, hi = min(0, be - 0.1), max(0.5, be + 0.1)
    fees = np.linspace(lo, hi, 200)
    net = intercept - fees * turnover
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(fees, net, color=SERIES[0], zorder=3)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.axvline(be, color=INK_2, linestyle=":", linewidth=1)
    ax.scatter([be], [0], color=SERIES[0], s=64, zorder=4)
    left = be > lo + 0.70 * (hi - lo)
    ax.annotate(f"Break-even {be:.3f} bp", (be, 0),
                xytext=(-18 if left else 18, -28 if left else 25),
                ha="right" if left else "left", textcoords="offset points",
                fontsize=10, color=INK)
    ax.set_xlim(lo, hi)
    _finish(ax, f"{symbol} | Net PnL of ten equally weighted taker rules",
            "Rules ranked by full-sample break-even fee. Includes spread costs, excludes market impact.",
            xlabel="One-way fee (bp)", ylabel="Net PnL (bp per day)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_structure(struct, greedy: pl.DataFrame, out: Path):
    """Correlation structure and how quickly incremental explanatory power dies."""
    corr = struct["corr"]
    names = [str(s) for s in struct["factors"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                             gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    bases, pos = [], []
    for i, n in enumerate(names):
        b = n.split("_")[0]
        if b not in bases:
            bases.append(b)
            pos.append(i)
    ax.set_xticks(pos, bases, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(pos, bases, fontsize=9)
    for p in pos[1:]:
        ax.axhline(p - 0.5, color=SURFACE, linewidth=1.2)
        ax.axvline(p - 0.5, color=SURFACE, linewidth=1.2)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).outline.set_visible(False)
    _finish(ax, f"Correlation of the {len(names)} factors",
            "blocks are the 5 windows of one base signal")

    ax = axes[1]
    h = 5000
    d = greedy.filter(pl.col("horizon_ms") == h).sort("step")
    if d.height == 0:
        d = greedy.sort("step").head(8)
    steps = d["step"].to_numpy()
    inc = d["incremental_r2"].to_numpy()
    colors = [SERIES[0] if i < 3 else GRID for i in range(len(steps))]
    ax.bar(steps, inc, color=colors, width=0.62, zorder=3)
    for s, v, name in zip(steps, inc, d["factor"].to_list()):
        ax.text(s, v, f" {name}", rotation=90, fontsize=8, color=INK_2,
                va="bottom", ha="center")
    ax.set_ylim(0, inc.max() * 1.55)
    ax.set_xticks(steps)
    ax.grid(axis="x", visible=False)
    _finish(ax, "Incremental explanatory power",
            f"Greedy forward selection at the {h//1000} s horizon; each bar is "
            "the gain once the earlier picks are in.",
            xlabel="factors in the regression",
            ylabel="incremental $R^2$")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_ic_stability(npz, breaks: pl.DataFrame | None, out: Path):
    """Daily IC of the leading factors, with the dated decay marked on it."""
    ics, factors = npz["ics"], [str(s) for s in npz["factors"]]
    horizons = [int(h) for h in npz["horizons"]]
    days = np.array([str(d) for d in npz["day"]])
    uniq, inv = np.unique(days, return_inverse=True)
    hi = horizons.index(5000) if 5000 in horizons else len(horizons) // 2

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    series = {}
    for i, base in enumerate(["ofi_1000ms", "dpth_1000ms", "tfi_1000ms"]):
        if base not in factors:
            continue
        s_ = ics[:, factors.index(base), hi]
        num = np.bincount(inv, weights=np.nan_to_num(s_), minlength=uniq.size)
        den = np.bincount(inv, weights=np.isfinite(s_).astype(float),
                          minlength=uniq.size)
        daily = np.divide(num, den, out=np.full(uniq.size, np.nan), where=den > 0)
        series[base] = daily
        x = np.arange(uniq.size)
        ax.plot(x, daily, color=SERIES[i], linewidth=1.3, alpha=0.8, zorder=3)
        ax.annotate(base.split("_")[0], (x[-1], daily[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=9,
                    fontweight="bold", va="center")

    # Overlay the dated break for ofi at this horizon, if one was found.
    sub = ""
    if breaks is not None and "ofi_1000ms" in series:
        b = breaks.filter(
            (pl.col("factor") == "ofi_1000ms")
            & (pl.col("horizon_ms") == horizons[hi])
            & (pl.col("estimator") == "classic")
        )
        if b.height:
            r = b.row(0, named=True)
            pos = int(np.searchsorted(uniq, r["break_day"]))
            lo = int(np.searchsorted(uniq, r["ci_lo_day"]))
            up = int(np.searchsorted(uniq, r["ci_hi_day"]))
            ax.axvspan(lo, up, color=SERIES[5], alpha=0.13, zorder=1)
            ax.axvline(pos, color=SERIES[5], linewidth=1.6, zorder=4)
            ax.hlines(r["ic_before"], 0, pos, color=SERIES[5],
                      linestyle="--", linewidth=1.6, zorder=4)
            ax.hlines(r["ic_after"], pos, uniq.size - 1, color=SERIES[5],
                      linestyle="--", linewidth=1.6, zorder=4)
            ax.annotate(
                f"{r['break_day']}\nIC {r['ic_before']:.3f} → {r['ic_after']:.3f}"
                f"  ({r['ic_after'] / r['ic_before'] - 1:+.0%})",
                (pos, r["ic_before"]), xytext=(-150, 26),
                textcoords="offset points", color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=SERIES[5], linewidth=1.2))
            sub = "Shaded band: 90% bootstrap interval for the first reported classical break."

    ax.axhline(0, color=INK_2, linewidth=1.0)
    ticks = np.linspace(0, uniq.size - 1, 8).astype(int)
    ax.set_xticks(ticks, [uniq[t][2:] for t in ticks], fontsize=8.5)
    _finish(ax, f"Daily IC at the {horizons[hi]/1000:g} s forecast horizon",
            sub or None, ylabel="daily IC")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_maker(tbl: pl.DataFrame, out: Path):
    """Compare markouts for a range of assumed queue fractions."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    def pooled(phi, regime, col):
        sel = tbl.filter((pl.col("queue_pos") == phi) & (pl.col("regime") == regime))
        if sel.height == 0:
            return np.nan
        count = "marked_" + col.split("_")[-1]
        sel = sel.filter(pl.col(count) > 0)
        if not sel.height:
            return np.nan
        return float(np.average(sel[col].to_numpy(), weights=sel[count].to_numpy()))

    qs = sorted(tbl["queue_pos"].unique().to_list())
    ax = axes[0]
    for i, h in enumerate([1000, 5000, 30000]):
        y = [pooled(q, "always", f"adverse_{h}ms") for q in qs]
        ax.plot(qs, y, color=SERIES[i], marker="o", zorder=3)
        ax.annotate(f"{h // 1000}s", (qs[-1], y[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, fontsize=9,
                    fontweight="bold", va="center")
    ax.axhline(0, color=INK_2, linewidth=1.0)
    ax.set_xticks(qs, ["front" if q == 0 else ("back" if q == 1 else f"{q:g}")
                       for q in qs])
    _finish(ax, "Adverse selection by queue position",
            "Two-sided quotes. The horizontal axis gives the assumed\n"
            "fraction of displayed quantity ahead of the order.",
            xlabel="position in the queue", ylabel="adverse selection (bp per fill)")

    ax = axes[1]
    width = 0.26
    xs = np.arange(len(qs))
    for i, regime in enumerate(["always", "signal", "inverted"]):
        y = [pooled(q, regime, "pnl_5000ms") for q in qs]
        ax.bar(xs + (i - 1) * width, y, width=width * 0.88,
               color=[SERIES[0], SERIES[3], SERIES[5]][i], label=regime, zorder=3)
    ax.axhline(0, color=INK_2, linewidth=1.0)
    ax.set_xticks(xs, ["front" if q == 0 else ("back" if q == 1 else f"{q:g}")
                       for q in qs])
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(axis="x", visible=False)
    _finish(ax, "Five-second markout by quoting rule",
            "The inverted rule quotes on the opposite side. Values are\n"
            "before fees and do not include an exit trade.",
            xlabel="position in the queue", ylabel="markout (bp per fill)")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--in", dest="indir", default="reports/full")
    ap.add_argument("--placebo", default=None, help="override the D+7 results directory")
    args = ap.parse_args()

    cfg = load_config()
    indir = Path(cfg.root) / args.indir
    s = args.symbol
    outdir = Path(cfg.root) / "reports" / "figures"
    if s != "BTCUSDT":
        outdir = outdir / s
    outdir.mkdir(parents=True, exist_ok=True)

    real = pl.read_csv(indir / f"ic_{s}.csv")
    made = []

    # Every placebo run that exists on disk, across symbols and label lags.
    reals, placebos = {}, []
    for sym in cfg.symbols:
        f = indir / f"ic_{sym}.csv"
        if f.exists():
            reals[sym] = pl.read_csv(f)
        for lag in (3, 7, 11):
            d = Path(cfg.root) / ((args.placebo or "reports/placebo") if lag == 7
                                  else f"reports/placebo_lag{lag}")
            pf = d / f"ic_{sym}.csv"
            if pf.exists():
                placebos.append((sym, str(lag), pl.read_csv(pf)))
    if reals and placebos:
        fig_placebo(reals, placebos, outdir / "01_placebo.png")
        made.append("01_placebo.png")
    fig_decay(real, outdir / "02_decay.png")
    made.append("02_decay.png")

    fees = indir / f"breakeven_{s}.csv"
    if fees.exists():
        fig_fee_sweep(pl.read_csv(fees), s, outdir / "03_fee_sweep.png")
        made.append("03_fee_sweep.png")

    st, gs = indir / f"structure_{s}.npz", indir / f"greedy_selection_{s}.csv"
    if st.exists() and gs.exists():
        fig_structure(np.load(st, allow_pickle=False), pl.read_csv(gs),
                      outdir / "04_structure.png")
        made.append("04_structure.png")

    bi = indir / f"block_ic_{s}.npz"
    if bi.exists():
        cp = indir / f"changepoints_{s}.csv"
        fig_ic_stability(np.load(bi, allow_pickle=False),
                         pl.read_csv(cp) if cp.exists() else None,
                         outdir / "05_ic_stability.png")
        made.append("05_ic_stability.png")

    mk = indir / f"maker_{s}.csv"
    if mk.exists():
        fig_maker(pl.read_csv(mk), outdir / "06_maker.png")
        made.append("06_maker.png")

    other = [x for x in cfg.symbols if x != s and {x, s} == {"BTCUSDT", "ETHUSDT"}]
    if other and all((indir / f"{part}_{sym}.csv").exists()
                     for sym in (s, other[0]) for part in ("ic", "breakeven", "robustness")):
        s, o = "BTCUSDT", "ETHUSDT"

        def _m(sym, path, col, agg="max"):
            d = pl.read_csv(indir / f"{path}_{sym}.csv")
            v = d[col] if col == "breakeven_fee_bps" else d[col].abs()
            return float(v.max() if agg == "max" else v.median())

        metrics = [
            ("best edge (bp per sd)", _m(s, "ic", "beta_bps"),
             _m(o, "ic", "beta_bps"), "{:.3f}"),
            ("break-even fee (bp)", _m(s, "breakeven", "breakeven_fee_bps"),
             _m(o, "breakeven", "breakeven_fee_bps"), "{:.3f}"),
            ("max IC", _m(s, "ic", "ic_mean"), _m(o, "ic", "ic_mean"), "{:.3f}"),
            ("median naive/block inflation", _m(s, "ic", "inflation", "med"),
             _m(o, "ic", "inflation", "med"), "{:.1f}x"),
            ("HAC se / iid se", _m(s, "ic", "hac_se_ratio", "med"),
             _m(o, "ic", "hac_se_ratio", "med"), "{:.2f}"),
            ("slope kept, 1% trimmed", _m(s, "robustness", "trim_1pct", "med"),
             _m(o, "robustness", "trim_1pct", "med"), "{:.2f}"),
        ]
        fig_replication(metrics, outdir / "07_replication.png")
        made.append("07_replication.png")

    print(f"wrote {len(made)} figures to {outdir}")
    for m in made:
        print(f"  {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
