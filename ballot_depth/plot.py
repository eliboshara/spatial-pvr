# draws figure 10 from data/ballot_depth.npz into figures/ballot_depth.pdf. the seat share of the
# larger bloc (60% of the voters) and the one-sidedness of committees in a uniform electorate,
# each against k/k and against k/m, one curve per committee size k/m. the outcome collapses onto
# one curve against the ratio that governs it.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

M_SHOW = (400, 1600)
M_STYLE = {400: (0, (3, 1.5)), 1600: "-"}
LIGHTNESS = (0.78, 0.66, 0.53, 0.40)


def plot(res):
    plt.rcdefaults()
    fractions = res["seat_fractions"]
    cols = pl.ramp(pl.VIOLET, lightness=LIGHTNESS)
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig, axes = plt.subplots(1, 4, figsize=(pl.TEXTWIDTH, 0.3 * pl.TEXTWIDTH))
        panels = [("blocs", "kk"), ("blocs", "km"), ("disc", "kk"), ("disc", "km")]
        for ax, (setting, xaxis) in zip(axes, panels):
            for m in M_SHOW:
                K = res[f"{setting}_{m}_K"]
                mean = res[f"{setting}_{m}_mean"] if setting == "blocs" else res[f"{setting}_{m}_rms"]
                for a, c in enumerate(fractions):
                    k = m // c
                    x = K / k if xaxis == "kk" else K / m
                    ax.plot(x, mean[a], color=cols[a], linestyle=M_STYLE[m], linewidth=1.0, marker="o",
                            markersize=1.8 if m == 1600 else 0, zorder=3)
            ax.set_xscale("log")
            pl.light_grid(ax, linewidth=0.5)
            if setting == "blocs":
                ax.axhline(float(res["blocs_1600_vote"]), color=pl.MUTED, linewidth=0.6, linestyle=(0, (1, 1.2)))
                ax.set_ylim(0.5, 1.02)
                ax.set_title("Larger bloc's seat share", fontsize=6.8)
            else:
                ax.axhline(1, color=pl.MUTED, linewidth=0.6, linestyle=(0, (1, 1.2)))
                ax.set_ylim(0, None)
                ax.set_title("Committee one-sidedness", fontsize=6.8)
            ax.set_xlabel("$K/k$" if xaxis == "kk" else "$K/m$")
            if xaxis == "kk":
                ax.axvline(1, color=pl.GRAY, linewidth=0.5)
        handles = [Line2D([], [], color=cols[a], linewidth=1.1, label=f"$k = m/{c}$") for a, c in enumerate(fractions)]
        handles += [Line2D([], [], color=pl.MUTED, linewidth=1.0, linestyle=M_STYLE[m], label=f"$m = {m}$") for m in M_SHOW]
        fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02),
                   handlelength=2.2, columnspacing=1.3, fontsize=6)
        fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88), w_pad=0.6)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "ballot_depth.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "ballot_depth.npz"))))
