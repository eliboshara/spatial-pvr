# draws figure 5 from data/calibration.npz into figures/calibration.pdf. left: mean normalized
# first-place vote score against p_v/p_c for six pairs of voter and candidate distributions in the
# plane, with m = 100 (open) and m = 1000 (filled) candidates; the diagonal is the limit of
# theorem 4.3. right: slope of the log mean score against log p_v/p_c as m grows, in d dimensions;
# the gray line at slope one is the limit of theorem 4.3.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

PAIRS = {"disc_gauss": ("Uniform / Gaussian", "o"),
         "factions_uniform": ("Factions / uniform", "s"),
         "uniform_factions": ("Uniform / factions", "D"),
         "elongated_round": ("Elongated / round", "^"),
         "heavy_gauss": ("Heavy-tailed / Gaussian", "v"),
         "factions_factions": ("Factions / factions", "*")}
LIGHTNESS = (0.80, 0.70, 0.60, 0.50, 0.40, 0.30)


def plot(res):
    plt.rcdefaults()
    centers = 0.5 * (res["edges"][1:] + res["edges"][:-1])
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(pl.TEXTWIDTH, 0.4 * pl.TEXTWIDTH),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
        lim = (10 ** -1.05, 10 ** 1.05)
        a.plot(lim, lim, color=pl.GRAY, linewidth=2.6, solid_capstyle="butt", alpha=0.45, zorder=1)
        for name, (label, mk) in PAIRS.items():
            for m, filled in ((100, False), (1000, True)):
                cnt = res[f"{name}_{m}_count"]
                ok = cnt >= 150
                a.plot(10 ** centers[ok], res[f"{name}_{m}_s1"][ok], linestyle="none", marker=mk,
                       markersize=2.8 if mk != "*" else 4, markeredgewidth=0.6, color=pl.RULE_TERRA,
                       markerfacecolor=pl.RULE_TERRA if filled else "white", zorder=3 if filled else 2)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(*lim)
        a.set_ylim(*lim)
        a.set_xlabel("$p_v/p_c$ at the candidate")
        a.set_ylabel("Mean normalized first-place vote score")
        pl.light_grid(a, linewidth=0.5)
        handles = [Line2D([], [], linestyle="none", marker=mk, color=pl.RULE_TERRA, markersize=3 if mk != "*" else 4.2,
                          label=label) for label, mk in PAIRS.values()]
        a.legend(handles=handles, loc="upper left", fontsize=5.3, frameon=False, handletextpad=0.3, borderaxespad=0.3,
                 title="Voters / candidates", title_fontsize=5.3, alignment="left")
        cols = pl.ramp(pl.RULE_TERRA, lightness=LIGHTNESS)
        for d, c in zip(res["dims"], cols):
            ms = res["dim_m"]
            y = [res[f"dim_{d}_{m}_slope"] for m in ms]
            b.plot(ms, y, color=c, marker="o", markersize=2.2, linewidth=1.0)
            if d >= 3:
                b.annotate("$d \\leq 3$" if d == 3 else f"$d = {d}$", (ms[-1], y[-1]), xytext=(4, 3 if d == 3 else -1),
                           textcoords="offset points", fontsize=5.6, color=c, va="center")
        b.axhline(1, color=pl.GRAY, linewidth=2.6, alpha=0.45, zorder=1)
        b.text(330, 0.955, "Limit", fontsize=5.8, color=pl.MUTED, ha="left", va="top")
        b.axhline(0, color=pl.MUTED, linewidth=0.5)
        b.set_xscale("log")
        b.set_xlim(20, 9000)
        b.set_xlabel("Number of candidates $m$")
        b.set_ylabel("Slope of log score on log $p_v/p_c$")
        pl.light_grid(b, linewidth=0.5)
        fig.tight_layout(pad=0.3, w_pad=1.0)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "calibration.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "calibration.npz"))))
