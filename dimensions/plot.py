# draws figure 8 from data/dimensions.npz into figures/dimensions.pdf: the density of the
# winners' radial quantiles, relative to the voters, in 2, 5, 10 and 20 dimensions, for
# candidates that follow the voters (top) or crowd the center (bottom). a density of one
# everywhere means winners distributed like the voters.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

RULES = ["sntv", "limited", "block", "kborda"]
LABEL = {"sntv": "SNTV", "limited": "Limited vote, $K = 5$", "block": "Block vote, $K = k$", "kborda": "$k$-Borda"}
# one color per class (relatively proportional red, moderate-focused purple, concave brown); the two
# relatively proportional rules differ by line style
STYLE = {"sntv": dict(color=pl.CLASS_RED), "limited": dict(color=pl.CLASS_RED, linestyle=(0, (3, 1.5))),
         "block": dict(color=pl.CLASS_PURPLE), "kborda": dict(color=pl.CLASS_BROWN)}
ROWS = {"agree": "Candidates follow\nthe voters", "clash": "Candidates crowd\nthe center"}
YTICKS = [0.1, 1, 10]


def plot(res):
    plt.rcdefaults()
    bins = int(res["bins"])
    edges = np.linspace(0, 1, bins + 1)
    dims = res["dims"]
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig, axes = plt.subplots(2, len(dims), figsize=(pl.TEXTWIDTH, 0.42 * pl.TEXTWIDTH), sharex=True, sharey=True)
        for i, setting in enumerate(["agree", "clash"]):
            for j, d in enumerate(dims):
                ax = axes[i, j]
                ax.axhline(1, color=pl.MUTED, linewidth=0.5, zorder=1)
                ax.stairs(np.maximum(res[f"{setting}_{d}_candidates"], 1e-3), edges, color=pl.GRAY, linewidth=0.8,
                          linestyle=(0, (1, 1.2)), baseline=None, zorder=2)
                for r in RULES:
                    ax.stairs(np.maximum(res[f"{setting}_{d}_{r}"], 1e-3), edges, linewidth=1.0, baseline=None, zorder=3,
                              **STYLE[r])
                ax.set_yscale("log")
                ax.set_ylim(0.04, 30)
                ax.yaxis.set_major_locator(FixedLocator(YTICKS))
                ax.set_yticklabels([f"{t:g}" for t in YTICKS])
                ax.yaxis.set_minor_locator(NullLocator())
                ax.set_xlim(0, 1)
                ax.set_xticks([0, 0.5, 1])
                ax.set_xticklabels(["0", "0.5", "1"])
                pl.light_grid(ax, linewidth=0.5)
                if i == 0:
                    ax.set_title(f"$d = {d}$")
            axes[i, 0].set_ylabel(ROWS[setting], fontsize=6.3)
        fig.supylabel("Winner density relative to voters", fontsize=7, x=0.0)
        fig.supxlabel("Radial quantile of the winner (share of voters closer to the center)", fontsize=7, y=0.0)
        handles = [Line2D([], [], linewidth=1.1, label=LABEL[r], **STYLE[r]) for r in RULES]
        handles.append(Line2D([], [], color=pl.GRAY, linewidth=0.9, linestyle=(0, (1, 1.2)), label="Candidates"))
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   handlelength=2.2, columnspacing=1.4, fontsize=6)
        fig.tight_layout(pad=0.3, rect=(0.015, 0.03, 1, 0.92), w_pad=0.5, h_pad=0.6)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "dimensions.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "dimensions.npz"))))
