# draws figure 14 from data/borda_winner.npz into figures/borda_winner.pdf: the probability that
# the borda winner lies within distance r of the center, against the approximation 1 - (1 - r^2)^m.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

N, TRIALS, M_VALUES = 1000, 1000, [1, 5, 10, 25, 50, 100]
WIDTH = 0.6 * pl.TEXTWIDTH
# one hue (the borda ochre of the paper) from light to dark as the number of candidates grows
COLORS = pl.ramp(pl.CLASS_BROWN, tuple(np.linspace(0.84, 0.32, len(M_VALUES))))


def plot(data):
    r_eval = np.linspace(0, 1, 100)
    plt.rcdefaults()
    with plt.rc_context(pl.multipanel_rc()):
        fig, ax = plt.subplots(figsize=(WIDTH, 0.62 * WIDTH))
        for m, color in zip(M_VALUES, COLORS):
            radii = data[f"radii_{m}"]
            cdf = np.array([np.mean(radii <= r) for r in r_eval])
            p = cdf[::4]
            ax.plot(r_eval, 1 - (1 - r_eval ** 2) ** m, color=color, linewidth=1.0, zorder=1)
            ax.errorbar(r_eval[::4], p, yerr=np.sqrt(p * (1 - p) / TRIALS), fmt="o", color=color,
                        markersize=2.0, capsize=1.0, elinewidth=0.5, capthick=0.5, zorder=2)
        handles = [Line2D([], [], color=c, linewidth=1.0, label=f"$m = {m}$") for m, c in zip(M_VALUES, COLORS)]
        handles += [Line2D([], [], color="none", label=" "),
                    Line2D([], [], color=pl.MUTED, linewidth=1.0, label="Approximation"),
                    Line2D([], [], color=pl.MUTED, marker="o", markersize=2.0, linestyle="none",
                           label="Simulation")]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, ncol=1,
                  handlelength=1.6, labelspacing=0.35)
        ax.set_xlabel("Distance $r$ from the center")
        ax.set_ylabel("Probability the Borda\nwinner is within $r$")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.02)
        pl.light_grid(ax, linewidth=0.5)
        fig.tight_layout(pad=0.3)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "borda_winner.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "borda_winner.npz"))))
