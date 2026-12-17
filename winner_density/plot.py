# draws figure 5 from data/winner_density.npz into figures/winner_density.pdf: winners per unit
# area on 50 equal-area annuli, rows by candidate distribution, columns by rule, in the layout and
# colors of figure 4. the dotted line is the density of the voters, 1/pi on the unit disc.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

RULES = ["sntv", "kapproval_5", "kapproval_m10", "kborda", "random_committee"]
TITLE = {**pl.RULE_LABEL, "kapproval_5": "$K$-approval,\n$K = 5$", "kapproval_m10": "$K$-approval,\n$K = m/10$",
         "random_committee": "Random\ncommittee", "sntv": "SNTV\n", "kborda": "$k$-Borda\n"}
M_VALUES = [10, 100, 500]
M_STYLE = {10: (0, (1, 1.3)), 100: (0, (5, 1.5, 1, 1.5)), 500: "-"}
BINS = 50


def density(radii):
    edges = np.sqrt(np.linspace(0, 1, BINS + 1))
    counts, _ = np.histogram(radii, bins=edges)
    return edges, counts / (len(radii) * np.pi / BINS)


def plot(res):
    plt.rcdefaults()
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "axes.titlesize": 6.8}):
        fig, axes = plt.subplots(2, 5, figsize=(pl.TEXTWIDTH, 3.0), sharex=True)
        for j, rule in enumerate(RULES):
            cols = pl.ramp(pl.RULE_COLOR[rule])
            for i, cand in enumerate(["unif", "gauss"]):
                ax = axes[i, j]
                ax.axhline(1 / np.pi, color=pl.GRAY, linestyle=(0, (1, 1.5)), linewidth=0.8)
                top = 0.0
                for m, col in zip(M_VALUES, cols):
                    edges, dens = density(res[f"{cand}_{m}_{rule}"])
                    ax.stairs(dens, edges, color=col, linewidth=1.1, baseline=None, linestyle=M_STYLE[m], zorder=2)
                    top = max(top, dens.max())
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1.1 * max(top, 1 / np.pi))
                ax.set_xticks([0, 0.5, 1])
                ax.set_xticklabels(["0", "0.5", "1"])
                pl.light_grid(ax, linewidth=0.5)
            axes[0, j].set_title(TITLE[rule])
        axes[0, 0].set_ylabel("Uniform candidates")
        axes[1, 0].set_ylabel("Gaussian candidates")
        fig.align_ylabels(axes[:, 0])
        fig.supylabel("Winners per unit area", fontsize=7, x=0.0)
        fig.supxlabel("Distance $r$ of the winner from the center", fontsize=7, y=0.0)
        gray = pl.ramp("#454440")
        handles = [Line2D([], [], color=c, linestyle=M_STYLE[m], linewidth=1.15, label=f"$m = {m}$, $k = {max(1, m // 10)}$")
                   for m, c in zip(M_VALUES, gray)]
        handles.append(Line2D([], [], color=pl.GRAY, linestyle=(0, (1, 1.5)), linewidth=0.8, label=r"voters, $1/\pi$"))
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   handlelength=2.2, columnspacing=1.2, fontsize=6)
        fig.tight_layout(pad=0.3, rect=(0.01, 0.02, 1, 0.93), w_pad=0.4, h_pad=0.6)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "winner_density.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "winner_density.npz"))))
