# draws figure 4 from data/score_profiles.npz and data/limits.npz into figures/score_profiles.pdf.
# columns are the rules of figure 5, in the same order and colors (one color per class), so the two
# figures can be read side by side. the wide gray band is each rule's limit as m -> infinity
# (limits.py): p_v/p_c for sntv and 5-approval, proposition 4.6(ii) for k = m/10, 2 beta for
# borda, and one for the random committee, the positional rule with equal weights, whose normalized
# score is exactly one for every candidate (nothing to simulate).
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
M_VALUES = [10, 100, 500, 2000]
M_STYLE = {10: (0, (1, 1.3)), 100: (0, (5, 1.5, 1, 1.5)), 500: (0, (4, 1.5)), 2000: "-"}
LIMIT = "#c9c8c3"
LIGHTNESS = (0.72, 0.61, 0.50, 0.36)


def panel(ax, res, lim, cand, rule, cols):
    ax.plot(lim["radii"], lim[f"{cand}_{rule}"], color=LIMIT, linewidth=3.2, solid_capstyle="butt", zorder=1)
    ax.axhline(1, color=pl.MUTED, linewidth=0.5, zorder=1)
    for m, col in zip(M_VALUES, cols):
        mean = res[f"{cand}_{m}_{rule}_mean"] if rule != "random_committee" else np.ones(len(res["edges"]) - 1)
        ax.stairs(mean, res["edges"], color=col, linestyle=M_STYLE[m], linewidth=1.1, baseline=None, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.set_ylim(0, max(1.5, ax.get_ylim()[1]))
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    pl.light_grid(ax, linewidth=0.5)


def plot(res, lim):
    plt.rcdefaults()
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "axes.titlesize": 6.8}):
        fig, axes = plt.subplots(2, 5, figsize=(pl.TEXTWIDTH, 3.0), sharex=True)
        for j, rule in enumerate(RULES):
            cols = pl.ramp(pl.RULE_COLOR[rule], lightness=LIGHTNESS)
            for i, cand in enumerate(["unif", "gauss"]):
                panel(axes[i, j], res, lim, cand, rule, cols)
            axes[0, j].set_title(TITLE[rule])
        axes[0, 0].set_ylabel("Uniform candidates")
        axes[1, 0].set_ylabel("Gaussian candidates")
        fig.align_ylabels(axes[:, 0])
        fig.supylabel("Mean normalized score $(m/n)\\,V_m$", fontsize=7, x=0.0)
        fig.supxlabel("Distance $r$ of the candidate from the center", fontsize=7, y=0.0)
        gray = pl.ramp("#454440", lightness=LIGHTNESS)
        handles = [Line2D([], [], color=c, linestyle=M_STYLE[m], linewidth=1.15, label=f"$m = {m}$")
                   for m, c in zip(M_VALUES, gray)]
        handles.append(Line2D([], [], color=LIMIT, linewidth=3.2, solid_capstyle="butt", label=r"limit as $m \to \infty$"))
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   handlelength=2.4, columnspacing=1.6, fontsize=6)
        fig.tight_layout(pad=0.3, rect=(0.01, 0.02, 1, 0.93), w_pad=0.4, h_pad=0.6)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "score_profiles.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "score_profiles.npz"))),
         dict(np.load(os.path.join(HERE, "data", "limits.npz"))))
