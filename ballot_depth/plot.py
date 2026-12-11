# draws figure 10 from data/ballot_depth.npz into figures/ballot_depth.pdf. left pair: the two
# gaussian blocs of figure 9 (60% and 40% of the voters, candidates uniform on [-1,1]^2), seat
# share of the larger bloc. right pair: voters and candidates both uniform on the unit disc,
# one-sidedness of the committee (distance of the winners' mean from the center times sqrt(2k),
# so that random committees score about one). each pair plots the same elections twice, against
# k/k and against k/m, one curve per committee size k/m. along a curve only k changes, so both
# ratios grow together; the ratio against which the curves line up is the one that governs.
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
GROUPS = [("blocs", "Two blocs of Figure 9 (60% and 40% of the voters)", "Larger bloc's seat share"),
          ("disc", "Uniform voters and candidates on the disc", "Committee one-sidedness")]


def curves(ax, res, setting, xaxis, cols):
    for m in M_SHOW:
        K = res[f"{setting}_{m}_K"]
        mean = res[f"{setting}_{m}_mean"] if setting == "blocs" else res[f"{setting}_{m}_rms"]
        for a, c in enumerate(res["seat_fractions"]):
            k = m // c
            x = K / k if xaxis == "kk" else K / m
            ax.plot(x, mean[a], color=cols[a], linestyle=M_STYLE[m], linewidth=1.0, marker="o",
                    markersize=1.8 if m == 1600 else 0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("$K/k$" if xaxis == "kk" else "$K/m$")
    pl.light_grid(ax, linewidth=0.5)


def plot(res):
    plt.rcdefaults()
    cols = pl.ramp(pl.VIOLET, lightness=LIGHTNESS)
    rc = {**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8, "axes.labelsize": 6.4}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(pl.TEXTWIDTH, 0.34 * pl.TEXTWIDTH), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
        subfigs = fig.subfigures(1, 2, wspace=0.04)
        for sf, (setting, title, ylabel) in zip(subfigs, GROUPS):
            sf.suptitle(title, fontsize=6.8)
            axes = sf.subplots(1, 2, sharey=True)
            for ax, xaxis in zip(axes, ("kk", "km")):
                curves(ax, res, setting, xaxis, cols)
                if setting == "blocs":
                    ref, ref_label = float(res["blocs_1600_vote"]), "Vote share"
                else:
                    ref, ref_label = 1.0, "Random"
                ax.axhline(ref, color=pl.MUTED, linewidth=0.6, linestyle=(0, (1, 1.2)))
                if xaxis == "kk":
                    ax.axvline(1, color=pl.GRAY, linewidth=0.5)
                # labels for the dotted reference lines, placed where no curve passes
                if setting == "blocs" and xaxis == "kk":
                    ax.text(0.97, ref - 0.008, ref_label, transform=ax.get_yaxis_transform(), ha="right",
                            va="top", fontsize=5.4, color=pl.MUTED)
                    ax.text(1.12, 0.03, "$K = k$", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                            fontsize=5.4, color=pl.MUTED)
                if setting == "disc" and xaxis == "km":
                    ax.text(0.004, ref - 0.06, ref_label, ha="left", va="top", fontsize=5.4,
                            color=pl.MUTED)
            axes[0].set_ylabel(ylabel)
            axes[1].tick_params(labelleft=False)
            if setting == "blocs":
                axes[0].set_ylim(0.5, 1.02)
            else:
                axes[0].set_ylim(0, None)
        handles = [Line2D([], [], color=cols[a], linewidth=1.1, label=f"$k = m/{c}$")
                   for a, c in enumerate(res["seat_fractions"])]
        handles += [Line2D([], [], color=pl.MUTED, linewidth=1.0, linestyle=M_STYLE[m], label=f"$m = {m}$")
                    for m in M_SHOW]
        fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False, handlelength=2.2,
                   columnspacing=1.3, fontsize=6)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "ballot_depth.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "ballot_depth.npz"))))
