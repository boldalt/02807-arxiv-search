"""Figures for results/README.md, made from the scaling records in results/scaling/.

Usage:  uv run scripts/scaling_figures.py [--results results/scaling] [--out results/figures]

Six figures, each with one message (the README explains them):
    fig1_time_to_quality   time to reach Lloyd's 30-iteration loss, Lloyd vs e-means, against n
    fig2_convergence       loss over time at each n: Lloyd's long tail vs e-means
    fig3_tolerance         speed-up of e-means for stricter and looser quality targets
    fig4_passes_and_cost   where the speed-up comes from: fewer passes, not cheaper ones
    fig5_tradeoff          time vs final loss for every epoch budget T (the sweet spot)
    fig6_search            IVF recall@10 and share of the data scanned per query

Only runs with the default k = floor(sqrt(n)) are used; the k = 4*sqrt(n) check is in the
README's table. Colours: Lloyd orange, e-means blue, the e-means epoch budget T as a
light-to-dark blue ramp (checked with a colour-vision-deficiency validator).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from arxiv_search import scaling

# chart chrome and ink (light theme)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# identity: Lloyd orange, e-means blue; T as an ordinal blue ramp (light = few epochs)
LLOYD = "#eb6834"
EMEANS = "#2a78d6"
T_RAMP = {1: "#86b6ef", 2: "#5598e7", 3: "#2a78d6", 5: "#1c5cab", 10: "#104281"}
WASH = 0.12

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": INK_2,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
})


def n_label(n) -> str:
    return f"{n / 1e6:.3g}M" if n >= 1e6 else f"{n / 1e3:.3g}k"


def n_axis(ax, ns):
    """Log x axis with one tick per n, labelled 20k ... 3.24M."""
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: n_label(v)))
    ax.set_xlim(ns[0] / 1.6, ns[-1] * 1.6)
    ax.grid(axis="x", visible=False)


def dot(ax, x, y, color, size=46, z=4, **kw):
    """Filled marker with a surface-coloured ring, so it stays readable on top of lines."""
    ax.scatter(x, y, s=size, color=color, edgecolor=SURFACE, linewidth=1.6, zorder=z, **kw)


def title(fig, text, sub, top_in=0.95):
    """Figure title + one-line subtitle at fixed distances (inches) from the top edge;
    the plot area starts top_in below the top edge."""
    H = fig.get_figheight()
    fig.text(0.012, 1 - 0.14 / H, text, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.012, 1 - 0.42 / H, sub, ha="left", va="top", fontsize=9.5, color=INK_2)
    fig.subplots_adjust(top=1 - top_in / H)


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}.png")


def lloyd_final(runs):
    """(n, seed) -> Lloyd's final loss, the reference every gap is measured against."""
    return runs[runs.method == "lloyd"].set_index(["n", "seed"]).final_loss


# ---------------------------------------------------------------- figure 1
def fig_time_to_quality(runs, hist, out):
    ttt = scaling.time_to_target(runs, hist)
    lloyd = ttt[ttt.method == "lloyd"].set_index(["n", "seed"]).time_to_target_s
    em = ttt[(ttt.method == "emeans") & ttt.reached].groupby(["n", "seed"]).time_to_target_s.min()
    both = pd.DataFrame({"lloyd": lloyd, "emeans": em}).reset_index()
    g = both.groupby("n").agg(["median", "min", "max"])
    ns = list(g.index)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    fig.subplots_adjust(left=0.09, right=0.86, bottom=0.11)
    for key, colour, label in [("lloyd", LLOYD, "Lloyd"), ("emeans", EMEANS, "e-means")]:
        med, lo, hi = g[key]["median"], g[key]["min"], g[key]["max"]
        ax.fill_between(ns, lo, hi, color=colour, alpha=WASH, linewidth=0)
        ax.plot(ns, med, color=colour)
        dot(ax, ns, med, colour)
        ax.annotate(label, (ns[-1], med.iloc[-1]), xytext=(12, 0), textcoords="offset points",
                    va="center", fontsize=10, fontweight="bold", color=INK)
    for n in ns:
        lo_, hi_ = g.loc[n, ("emeans", "median")], g.loc[n, ("lloyd", "median")]
        ax.plot([n, n], [lo_ * 1.18, hi_ / 1.18], color=AXIS, linewidth=1, zorder=1)
        ax.text(n * 1.07, np.sqrt(lo_ * hi_), f"{hi_ / lo_:.0f}×", va="center", fontsize=9.5,
                fontweight="bold", color=INK_2)
    n_axis(ax, ns)
    ax.set_yscale("log")
    ticks = [0.3, 1, 3, 10, 30, 60, 300, 1200]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s" if v < 60 else f"{v / 60:g} min"))
    ax.set_ylim(0.2, 2400)
    ax.set_ylabel("clustering time to reach Lloyd's 30-iteration loss")
    ax.set_xlabel("papers clustered (n), k = √n clusters")
    title(fig, "e-means reaches Lloyd's quality 7–13× faster, at every scale",
          "Median over 3 seeds (1 seed on the full set), band = min–max. e-means: the fastest epoch "
          "budget T that reaches Lloyd's loss.")
    save(fig, out, "fig1_time_to_quality")


# ---------------------------------------------------------------- figure 2
def fig_convergence(runs, hist, out):
    ref = lloyd_final(runs)
    ns = sorted(runs.n.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(13.5, 4.3), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, wspace=0.08)
    for ax, n in zip(axes, ns):
        h = hist[(hist.n == n) & (hist.seed == 0) & (hist.k == int(np.sqrt(n)))]
        L = ref.loc[(n, 0)]
        lt = h[h.method == "lloyd"].sort_values("pass")
        x, y = lt.cum_time_s.values, 100 * (lt.loss.values / L - 1)
        ax.plot(x, y, color=LLOYD, zorder=3)
        tail = x[9]   # Lloyd after 10 iterations
        ax.axvspan(tail, x[-1], color=LLOYD, alpha=0.07, linewidth=0, zorder=0)
        for T, colour in T_RAMP.items():
            e = h[(h.method == "emeans") & (h.n_epochs == T)].sort_values("pass")
            if e.empty:
                continue
            ex, ey = e.cum_time_s.values, 100 * (e.loss.values / L - 1)
            ax.plot(ex, ey, color=colour, linewidth=1.4, zorder=4)
            dot(ax, ex[-1:], ey[-1:], colour, size=34, z=5)
        ax.axhline(0, color=INK_2, linewidth=0.8, zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(h.cum_time_s.min() / 1.5, x[-1] * 1.25)
        ax.set_ylim(-0.8, 3.0)
        ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(f"n = {n_label(n)}", fontsize=10)
        ax.set_xlabel("time (s, log)")
        ax.grid(axis="x", visible=False)
        share = 1 - tail / x[-1]
        ax.text(np.sqrt(tail * x[-1]), 2.75, f"Lloyd it. 11–30\n{share:.0%} of its time\n"
                f"{y[9] - y[-1]:.2f} pts better", ha="center", va="top", fontsize=7.5, color=INK_2)
    axes[0].set_ylabel("loss above Lloyd's final loss (%)")
    handles = [plt.Line2D([], [], color=LLOYD, label="Lloyd (one point per iteration)")]
    handles += [plt.Line2D([], [], color=c, marker="o", markersize=5, linewidth=1.4,
                           markeredgecolor=SURFACE, label=f"e-means T={T}") for T, c in T_RAMP.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0))
    title(fig, "Lloyd spends two thirds of its time on the last 0.5 % of the loss",
          "Seed 0. Each e-means curve is its own run (one point per epoch). Shaded: Lloyd's iterations "
          "11–30. Below 0 = better than Lloyd after 30 iterations.", top_in=1.3)
    save(fig, out, "fig2_convergence")


# ---------------------------------------------------------------- figure 3
def fig_tolerance(runs, hist, out):
    tols = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    rows = []
    for tol in tols:
        ttt = scaling.time_to_target(runs, hist, tol=tol / 100)
        lloyd = ttt[ttt.method == "lloyd"].set_index(["n", "seed"]).time_to_target_s
        em = ttt[(ttt.method == "emeans") & ttt.reached].groupby(["n", "seed"]).time_to_target_s.min()
        sp = (lloyd / em).groupby("n").median()
        rows += [{"tol": tol, "n": n, "speedup": v} for n, v in sp.items()]
    df = pd.DataFrame(rows)
    g = df.groupby("tol").speedup.agg(["median", "min", "max"])

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.12)
    xs = np.arange(len(tols))
    ax.fill_between(xs, g["min"], g["max"], color=EMEANS, alpha=WASH, linewidth=0)
    ax.plot(xs, g["median"], color=EMEANS)
    dot(ax, xs, g["median"], EMEANS)
    for x, v in zip(xs, g["median"]):
        ax.text(x, v + 0.55, f"{v:.1f}×", ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(xs[0] + 0.08, g["max"].iloc[0] + 0.35, "band: range over the 5 sizes", ha="left", fontsize=8, color=MUTED)
    ax.set_xticks(xs, ["exactly\nLloyd's loss" if t == 0 else f"within\n{t:g} %" for t in tols])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(13, g["max"].max() + 1.5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_ylabel("speed-up of e-means over Lloyd")
    ax.set_xlabel("quality target (loss relative to Lloyd's 30-iteration loss)")
    title(fig, "The stricter the quality target, the bigger e-means' lead",
          "Speed-up = Lloyd's time ÷ the fastest e-means time to reach the target. Median over the "
          "5 sizes (20k – 3.24M) of the median over seeds.")
    save(fig, out, "fig3_tolerance")


# ---------------------------------------------------------------- figure 4
def fig_passes_and_cost(runs, hist, out):
    ttt = scaling.time_to_target(runs, hist)
    best = (ttt[(ttt.method == "emeans") & ttt.reached].sort_values("time_to_target_s")
            .groupby(["n", "seed"]).first().reset_index())
    passes = best.groupby("n").passes_to_target.median()
    d = runs.assign(per_pass=runs.build_time_s / runs.n_passes)
    per = d.groupby(["n", "setting"]).per_pass.median().unstack()
    ratio = per["emeans_T5"] / per["lloyd"]
    ns = list(per.index)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.13, wspace=0.22)
    w = 0.26
    xs = np.arange(len(ns))
    for off, vals, colour, lab in [(-w / 2 - 0.02, [30] * len(ns), LLOYD, "Lloyd"),
                                   (w / 2 + 0.02, passes.values, EMEANS, "e-means (fastest T)")]:
        a.bar(xs + off, vals, width=w, color=colour, label=lab, zorder=3)
        for x, v in zip(xs + off, vals):
            a.text(x, v + 0.6, f"{v:g}", ha="center", fontsize=8.5, color=INK_2)
    a.set_xticks(xs, [n_label(n) for n in ns])
    a.grid(axis="x", visible=False)
    a.set_ylim(0, 36)
    a.set_ylabel("passes over the data")
    a.set_xlabel("n")
    a.set_title("Passes needed to reach Lloyd's loss")
    a.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0))

    b.axhline(1, color=INK_2, linewidth=0.8)
    b.plot(ns, ratio.values, color=EMEANS)
    dot(b, ns, ratio.values, EMEANS)
    for n, v in zip(ns, ratio.values):
        b.text(n, v + 0.04, f"{v:.2f}", ha="center", fontsize=8.5, color=INK_2)
    n_axis(b, ns)
    b.set_ylim(0.6, 1.6)
    b.text(ns[0], 1.02, "same cost as a Lloyd pass", fontsize=8, color=MUTED, va="bottom")
    b.set_ylabel("time per e-means pass ÷ time per Lloyd pass")
    b.set_xlabel("n")
    b.set_title("Cost of one pass, e-means T=5 relative to Lloyd")
    title(fig, "The speed-up comes from needing about 3 passes instead of 30, not from cheaper passes",
          "Left: median over seeds. Right: from 300k up an e-means pass costs 6–33 % more than a "
          "Lloyd pass, yet e-means still reaches Lloyd's loss 7–9× sooner.", top_in=1.3)
    save(fig, out, "fig4_passes_and_cost")


# ---------------------------------------------------------------- figure 5
def fig_tradeoff(runs, out):
    lt = runs[runs.method == "lloyd"].set_index(["n", "seed"]).build_time_s
    e = runs[runs.method == "emeans"].copy()
    e["time_pct"] = 100 * e.build_time_s / [lt.loc[(n, s)] for n, s in zip(e.n, e.seed)]
    g = e.groupby(["n", "n_epochs"]).agg(t=("time_pct", "median"), gap=("gap_to_lloyd_pct", "median")).reset_index()

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.11)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.axhspan(-0.45, 0, color=EMEANS, alpha=0.06, linewidth=0, zorder=0)
    for n, gn in g.groupby("n"):
        gn = gn.sort_values("n_epochs")
        ax.plot(gn.t, gn.gap, color=AXIS, linewidth=1, zorder=2)
        first = gn.iloc[0]
        ax.text(first.t / 1.07, first.gap, n_label(n), ha="right", va="center", fontsize=8, color=INK_2)
    for T, colour in T_RAMP.items():
        gt = g[g.n_epochs == T]
        dot(ax, gt.t, gt.gap, colour, size=58, label=f"T = {T}")
    dot(ax, [100], [0], LLOYD, size=70, label="Lloyd (30 iterations)")
    ax.text(100 / 1.08, 0.07, "Lloyd", ha="right", fontsize=9, fontweight="bold", color=INK)
    ax.text(1.35, -0.04, "lower loss than Lloyd", fontsize=8, color=MUTED, va="top")
    ax.set_xscale("log")
    ax.set_xlim(1.2, 160)
    ax.set_ylim(-0.45, 1.42)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %"))
    ax.set_xlabel("clustering time as a share of Lloyd's (log scale)")
    ax.set_ylabel("final loss above Lloyd's (%)")
    ax.legend(loc="upper right", ncol=2, title="e-means epoch budget", title_fontsize=8.5)
    title(fig, "T = 3–5 is the sweet spot: Lloyd's quality at 9–22 % of its time",
          "Median over seeds; grey lines join the settings of one n. T = 10 costs twice T = 5 "
          "and gains at most 0.08 percentage points.")
    save(fig, out, "fig5_tradeoff")


# ---------------------------------------------------------------- figure 6
def fig_search(runs, out):
    ns = sorted(runs.n.unique())
    show = [("lloyd", LLOYD, "Lloyd"), ("emeans_T1", T_RAMP[1], "e-means T=1"),
            ("emeans_T5", T_RAMP[5], "e-means T=5")]
    g = runs.groupby(["setting", "n"]).agg(rec=("recall_at_10", "median"), scan=("scanned_share", "median"))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.13, wspace=0.25)
    for s, colour, lab in show:
        r = g.loc[s]
        a.plot(r.index, r.rec, color=colour, linewidth=1.6, label=lab)
        dot(a, r.index, r.rec, colour, size=36)
    n_axis(a, ns)
    a.set_ylim(0.91, 0.955)
    a.yaxis.set_major_locator(FixedLocator([0.91, 0.92, 0.93, 0.94, 0.95]))
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    a.set_ylabel("recall@10 (8 lists probed)")
    a.set_xlabel("n")
    a.set_title("Search quality: the method hardly matters")
    a.legend(loc="lower left")

    r = g.loc["lloyd"]
    b.plot(r.index, 100 * r.scan, color=INK_2)
    dot(b, r.index, 100 * r.scan, INK_2)
    for n, v in zip(r.index, 100 * r.scan):
        b.text(n, v * 1.25, f"{v:.2g} %", ha="center", fontsize=8.5, color=INK_2)
    n_axis(b, ns)
    b.set_yscale("log")
    b.set_ylim(0.3, 12)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %"))
    b.set_ylabel("share of all papers scanned per query")
    b.set_xlabel("n")
    b.set_title("Work per query: 8 of √n lists")
    title(fig, "Recall falls only 2.4 points while each query scans 12× less of the data",
          "Median over seeds. Recall differences between Lloyd and e-means are below 0.6 points at every n; "
          "the share scanned is the same for both.", top_in=1.3)
    save(fig, out, "fig6_search")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results/scaling"))
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs, hist = scaling.load_results(args.results)
    keep = runs.k == np.sqrt(runs.n).astype(int)          # default k only
    runs, hist = runs[keep], hist[hist.run_id.isin(runs[keep].run_id)]

    fig_time_to_quality(runs, hist, args.out)
    fig_convergence(runs, hist, args.out)
    fig_tolerance(runs, hist, args.out)
    fig_passes_and_cost(runs, hist, args.out)
    fig_tradeoff(runs, args.out)
    fig_search(runs, args.out)


if __name__ == "__main__":
    main()
