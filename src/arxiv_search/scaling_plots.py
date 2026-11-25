"""Figures for the scaling experiment (Mathias).

Every function takes the DataFrames from scaling.load_results() and returns the
matplotlib Figure. Colours follow the notebook: Lloyd orange, e-means blue. When the
e-means epoch budgets T are shown as separate series they use one blue ramp, light
(few epochs) to dark (many), because T is ordered.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from arxiv_search import scaling

LLOYD, EMEANS, AQUA = "#eb6834", "#2a78d6", "#1baf7a"  # same as BLUE/ORANGE/AQUA in the notebook
MUTED = "#6b6a66"
T_RAMP = ["#8db8ee", "#5a97e3", "#2a78d6", "#1d5aa6", "#123c70"]  # ordinal blue, checked light->dark


def _t_colours(Ts):
    """Colour per epoch budget T, from the blue ramp, spread over the ramp in order."""
    Ts = sorted(int(t) for t in Ts)
    if len(Ts) == 1:
        return {Ts[0]: EMEANS}
    pos = np.linspace(0, len(T_RAMP) - 1, len(Ts)).round().astype(int)
    return {t: T_RAMP[p] for t, p in zip(Ts, pos)}


def _n_label(n):
    return f"{n / 1e6:.3g}M" if n >= 1e6 else f"{n / 1e3:.3g}k"   # 3235742 -> 3.24M


def _emeans_Ts(runs):
    return sorted(int(t) for t in runs.loc[runs.method == "emeans", "n_epochs"].dropna().unique())


def loss_vs_time(runs: pd.DataFrame, history: pd.DataFrame, ns=None, ncols: int = 3):
    """Figure 1: loss (MSE) against cumulative clustering time, one panel per n.

    Lloyd: one curve per seed (every iteration). e-means: one point per (T, seed) at its
    final loss and total time, labelled with T. Dashed line: Lloyd's final loss (mean
    over seeds).
    """
    ns = sorted(ns or runs["n"].unique())
    ncols = min(ncols, len(ns))
    nrows = int(np.ceil(len(ns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False)
    for ax, n in zip(axes.flat, ns):
        r, h = runs[runs.n == n], history[history.n == n]
        for i, (_, g) in enumerate(h[h.method == "lloyd"].groupby("seed")):
            ax.plot(g["cum_time_s"], g["loss"] / n, color=LLOYD, lw=1.5, alpha=0.8,
                    marker="o", ms=2.5, label="Lloyd (per iteration)" if i == 0 else None)
        em = r[r.method == "emeans"]
        ax.scatter(em["build_time_s"], em["final_mse"], color=EMEANS, s=36, zorder=3,
                   edgecolor="white", linewidth=1, label="e-means (one run per T)")
        for T, g in em.groupby("n_epochs"):  # one label per T, at the seed-mean position
            ax.annotate(f"T={int(T)}", (g["build_time_s"].mean(), g["final_mse"].mean()),
                        textcoords="offset points", xytext=(4, 4), fontsize=8, color=MUTED)
        lloyd_final = r.loc[r.method == "lloyd", "final_mse"]
        if len(lloyd_final):
            ax.axhline(lloyd_final.mean(), color=MUTED, ls="--", lw=1, label="Lloyd final loss")
        ax.set(xscale="log", title=f"n = {_n_label(n)}, k = {int(r.k.iloc[0])}",
               xlabel="clustering time (s, log scale)")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("loss per point (MSE)")
    for ax in list(axes.flat)[len(ns):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def _fit_slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


def time_to_quality(runs: pd.DataFrame, history: pd.DataFrame, tol: float = 0.0):
    """Figure 2: (left) clustering time to reach Lloyd's final loss against n, log-log, with
    fitted slopes and the speed-up written above each n; (right) passes over the data needed.

    For e-means the fastest epoch budget T that reaches the target is used. Points are
    means over seeds; bars show the min-max range.
    """
    sp = scaling.speedups(scaling.time_to_target(runs, history, tol))
    g = sp.groupby("n")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ns = np.array(sorted(sp.n.unique()), dtype=float)
    for col, pcol, name, colour in [("lloyd_time_s", "lloyd_passes", "Lloyd", LLOYD),
                                    ("emeans_time_s", "emeans_passes", "e-means (best T)", EMEANS)]:
        mean, lo, hi = g[col].mean(), g[col].min(), g[col].max()
        slope = _fit_slope(ns, mean.reindex(ns).to_numpy())
        ax1.errorbar(ns, mean, yerr=[mean - lo, hi - mean], color=colour, marker="o", ms=5,
                     capsize=3, label=f"{name}, slope {slope:.2f}")
        ax2.errorbar(ns, g[pcol].mean(), yerr=[g[pcol].mean() - g[pcol].min(), g[pcol].max() - g[pcol].mean()],
                     color=colour, marker="o", ms=5, capsize=3, label=name)
    top = g["lloyd_time_s"].max()
    for n, s in g["speedup"].mean().items():
        if np.isfinite(s):
            ax1.annotate(f"{s:.1f}x", (n, top[n]), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8, color=MUTED)
    target = "Lloyd's final loss" if tol == 0 else f"Lloyd's final loss + {100 * tol:g}%"
    ax1.set(xscale="log", yscale="log", xlabel="n (log scale)", ylabel="time (s, log scale)",
            title=f"Time to reach {target}")
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi * 2)  # room for the speed-up labels
    ax2.set(xscale="log", xlabel="n (log scale)", ylabel="passes over the data",
            title="Passes needed", ylim=(0, None))
    for ax in (ax1, ax2):
        ax.set_xticks(ns, [_n_label(n) for n in ns])
        ax.minorticks_off()
    ax1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def loss_gap(runs: pd.DataFrame):
    """Figure 3: final loss of e-means relative to Lloyd (same n, k, seed), in percent, per T.

    Below 0 = e-means ends lower than Lloyd. The shaded band is +-1 %.
    """
    em = runs[runs.method == "emeans"]
    colours = _t_colours(_emeans_Ts(runs))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhspan(-1, 1, color="#e6e5e1", alpha=0.6, lw=0)
    ax.axhline(0, color=LLOYD, lw=1.5, label="Lloyd")
    for T, g in em.groupby("n_epochs"):
        s = g.groupby("n")["gap_to_lloyd_pct"]
        ns = s.mean().index.to_numpy()
        ax.errorbar(ns, s.mean(), yerr=[s.mean() - s.min(), s.max() - s.mean()], color=colours[int(T)],
                    marker="o", ms=5, capsize=3, label=f"e-means T={int(T)}")
    ns = np.array(sorted(runs.n.unique()), dtype=float)
    ax.set_xscale("log")
    ax.set_xticks(ns, [_n_label(n) for n in ns])
    ax.minorticks_off()
    ax.set(xlabel="n (log scale)", ylabel="final loss vs Lloyd (%)",
           title="e-means final loss relative to Lloyd (band: +-1 %)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    return fig


def index_quality(runs: pd.DataFrame):
    """Figure 4: IVF recall@10 (at the nprobe used in the runs) and Davies-Bouldin against n,
    Lloyd vs e-means per T. Two panels, because they are different measures."""
    colours = _t_colours(_emeans_Ts(runs))
    panels = [c for c in ("recall_at_10", "davies_bouldin") if c in runs and runs[c].notna().any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6), squeeze=False)
    ns = np.array(sorted(runs.n.unique()), dtype=float)
    series = [("lloyd", None, "Lloyd", LLOYD)] + [("emeans", T, f"e-means T={T}", colours[T])
                                                  for T in _emeans_Ts(runs)]
    for ax, col in zip(axes.flat, panels):
        for method, T, name, colour in series:
            sel = runs[(runs.method == method) & ((runs.n_epochs == T) if T else True)]
            s = sel.groupby("n")[col]
            if not len(s):
                continue
            ax.errorbar(s.mean().index, s.mean(), yerr=[s.mean() - s.min(), s.max() - s.mean()],
                        color=colour, marker="o", ms=5, capsize=3, label=name)
        ax.set_xscale("log")
        ax.set_xticks(ns, [_n_label(n) for n in ns])
        ax.minorticks_off()
        if col == "recall_at_10":
            nprobe = int(runs["nprobe"].dropna().iloc[0]) if "nprobe" in runs else None
            ax.set(xlabel="n (log scale)", ylabel="recall@10",
                   title=f"IVF recall@10 at nprobe = {nprobe}")
        else:
            ax.set(xlabel="n (log scale)", ylabel="Davies-Bouldin (lower is better)",
                   title="Davies-Bouldin index")
    axes.flat[-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    return fig


def cluster_sizes(folder, n: int, seed: int = 0, T: int = 5):
    """Figure 5 (optional): cluster sizes sorted from largest to smallest, Lloyd vs e-means
    (epoch budget T) at one n and seed. Shows whether one method gives more balanced lists."""
    sizes = scaling.load_cluster_sizes(folder, n)
    pick = {"Lloyd": next((v for k, v in sizes.items() if "_lloyd_" in k and k.endswith(f"_s{seed}")), None),
            f"e-means T={T}": next((v for k, v in sizes.items() if f"_emeans_T{T}_" in k and k.endswith(f"_s{seed}")), None)}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for (name, s), colour in zip(pick.items(), (LLOYD, EMEANS)):
        if s is None:
            continue
        s = np.sort(s)[::-1]
        ax.plot(np.arange(1, len(s) + 1), s, color=colour, label=f"{name} (largest/mean {s.max() / s.mean():.1f})")
    ax.set(yscale="log", xlabel="cluster rank (largest first)", ylabel="points in cluster (log scale)",
           title=f"Cluster sizes, n = {_n_label(n)}, seed {seed}")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
