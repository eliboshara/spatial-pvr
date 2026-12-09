# draws figures 19 and 20 from data/representativeness.npz into figures/: metrics.pdf, four
# statistics of the committees against the number of candidates, for uniform (top) and gaussian
# (bottom) candidates (figure 19), and quadrants.pdf, the number of winners per quadrant for
# uniform candidates and the variance of these counts for both candidate distributions (figure 20).
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

LABELS = {"random_voters": "Random voter\npositions", "kborda": "$k$-Borda", "kapproval_m10": "$K$-approval,\n$K = m/10$",
          "sntv": "SNTV"}
SHORT = {"random_voters": "Random", "kborda": "$k$-Borda", "kapproval_m10": "$K$-approval", "sntv": "SNTV"}
COLORS = {"random_voters": pl.RULE_CHARCOAL, "kborda": pl.RULE_OCHRE, "kapproval_m10": pl.VIOLET, "sntv": pl.RULE_TERRA}
ORDER = ["sntv", "kapproval_m10", "kborda", "random_voters"]
METRICS = ["Average pairwise\ndistance", "Minimum pairwise\ndistance", "Dissatisfaction", "Smallest wedge\n(radians)"]
N, M_VALUES, TRIALS, QUAD_M = 500, [20, 100, 250, 500], 2500, 100
METRICS_WIDTH, QUAD_WIDTH = 0.84 * pl.TEXTWIDTH, 0.8 * pl.TEXTWIDTH  # metrics: the legend adds about 0.15
FIGURES = os.path.join(HERE, "figures")


def plot_metrics(data, rules):
    plt.rcdefaults()
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig, axes = plt.subplots(2, 4, figsize=(METRICS_WIDTH, 0.56 * METRICS_WIDTH), sharex=True, sharey="col")
        for row, (cand, name) in enumerate((("unif", "Uniform\ncandidates"), ("gauss", "Gaussian\ncandidates"))):
            for idx in range(4):
                ax = axes[row, idx]
                for rule in ORDER:
                    vals = [data[f"{cand}_{m}"][:, rules.index(rule), idx] for m in M_VALUES]
                    means = np.array([v.mean() for v in vals])
                    lo = means - np.array([np.percentile(v, 1) for v in vals])
                    hi = np.array([np.percentile(v, 99) for v in vals]) - means
                    ax.errorbar(M_VALUES, means, yerr=[lo, hi], color=COLORS[rule], marker="o", markersize=2.0,
                                capsize=1.2, linewidth=0.9, elinewidth=0.5, capthick=0.5, label=LABELS[rule])
                ax.set_xticks([20, 250, 500])
                ax.yaxis.set_major_locator(MaxNLocator(4))
                pl.light_grid(ax, linewidth=0.5)
                if row == 0:
                    ax.set_title(METRICS[idx], fontsize=6.5)
            axes[row, 0].set_ylabel(name)
        fig.supxlabel("Number of candidates $m$", fontsize=7, y=0.02)
        fig.suptitle("Spatial Grouping Metrics", fontsize=8)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False,
                   handlelength=1.6, labelspacing=0.8)
        fig.tight_layout(rect=(0, 0.03, 1, 1), pad=0.3, h_pad=0.5, w_pad=0.6)
        fig.savefig(os.path.join(FIGURES, "metrics.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def quadrant_variance(q):
    # variance of the four quadrant counts within an election, averaged over elections
    return q.var(axis=2).mean(axis=0)


def plot_quadrants(data, rules):
    q = data["unif_quad"]
    vu, vg = quadrant_variance(data["unif_quad"]), quadrant_variance(data["gauss_quad"])
    plt.rcdefaults()
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig = plt.figure(figsize=(QUAD_WIDTH, 0.42 * QUAD_WIDTH))
        left, right = fig.subfigures(1, 2, width_ratios=[1.0, 1.15], wspace=0.05)
        hist_order = ["random_voters", "sntv", "kapproval_m10", "kborda"]
        axes = left.subplots(len(hist_order), 1, sharex=True, sharey=True)
        x_bins = np.arange(11)
        for ax, rule in zip(axes, hist_order):
            pct = 100 * np.bincount(q[:, rules.index(rule), :].ravel(), minlength=11)[:11] / q[:, 0, :].size
            ax.bar(x_bins, pct, width=0.75, color=COLORS[rule], edgecolor="none")
            ax.text(0.98, 0.9, SHORT[rule], transform=ax.transAxes, ha="right", va="top", fontsize=6)
            ax.yaxis.set_major_locator(MaxNLocator(2, integer=True))
            pl.light_grid(ax, linewidth=0.5)
            ax.grid(axis="x", visible=False)
        axes[-1].set_xticks(x_bins[::2])
        axes[-1].set_xlabel("Winners in a quadrant")
        left.subplots_adjust(left=0.2, right=0.97, bottom=0.18, top=0.88, hspace=0.25)
        left.supylabel("Percent of quadrants", fontsize=7, x=0.01)
        left.suptitle("Uniform candidates", fontsize=7)
        ax = right.subplots()
        right.subplots_adjust(left=0.17, right=0.98, bottom=0.18, top=0.88)
        order = ["sntv", "kapproval_m10", "kborda"]
        x = np.arange(len(order))
        for i, r in enumerate(order):
            light, dark = pl.ramp(COLORS[r], (0.78, 0.45))
            ax.bar(i - 0.19, vu[rules.index(r)], width=0.36, color=light)
            ax.bar(i + 0.19, vg[rules.index(r)], width=0.36, color=dark)
        ax.axhline(vu[rules.index("random_voters")], color=pl.MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xticks(x, [SHORT[r] for r in order], fontsize=6.5)
        ax.set_ylabel("Variance of the quadrant counts")
        ax.set_ylim(0, 8.6)
        pl.light_grid(ax, linewidth=0.5)
        ax.grid(axis="x", visible=False)
        handles = [Patch(color="#c9c8c3", label="Uniform candidates"), Patch(color="#6f6e6a", label="Gaussian candidates"),
                   Line2D([], [], color=pl.MUTED, linestyle=(0, (3, 2)), linewidth=0.8, label="Random voter positions")]
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6, handlelength=1.4)
        right.suptitle("Both candidate distributions", fontsize=7)
        fig.savefig(os.path.join(FIGURES, "quadrants.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    data = dict(np.load(os.path.join(HERE, "data", "representativeness.npz")))
    rules = list(data["rules"])
    os.makedirs(FIGURES, exist_ok=True)
    plot_metrics(data, rules)
    plot_quadrants(data, rules)
