# draws figure 6 from data/borda_centrism.npz into figures/borda_centrism.pdf and prints the
# table of appendix c.5 (table 2). left: the expected borda score along rays from the center, relative to
# its value at the center, for voters and candidates following the same distribution (the
# highest profile over the rays of each electorate). right: for two gaussian blocs of voters at
# (+-s, 0) with standard deviation sigma and candidates uniform on the unit disc, the position
# where the expected borda score is nonincreasing along the axis through the blocs and the
# perpendicular axis (centrist) or not; the black segment is the only part covered by theorem 4.2.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

GROUPS = {"Convex bodies in the plane": (["disc", "square", "hexagon", "ellipse", "diamond"], pl.RULE_OCHRE, "-"),
          "Cubes in 3, 5, 10 dimensions": (["cube3", "cube5", "cube10"], pl.TEAL, (0, (4, 1.5))),
          "Gaussians in 2 and 10 dimensions": (["gauss2", "gauss2_aniso", "gauss10"], pl.VIOLET, (0, (1, 1.2))),
          "Annulus": (["annulus"], pl.RULE_TERRA, (0, (5, 1.5, 1, 1.5))),
          "Two separate discs": (["two_discs"], pl.RULE_TERRA, "-")}
NAMES = {"disc": "Disc", "square": "Square", "hexagon": "Hexagon", "ellipse": "Ellipse (1 : 0.4)",
         "diamond": "City-block ball", "cube3": "Cube, $d = 3$", "cube5": "Cube, $d = 5$", "cube10": "Cube, $d = 10$",
         "gauss2": "Gaussian, $d = 2$", "gauss2_aniso": "Gaussian (1 : 0.4)", "gauss10": "Gaussian, $d = 10$",
         "annulus": "Annulus", "two_discs": "Two discs"}


def mean_rule(res, name, rule):
    return 0.5 * (res[f"{name}_{rule}_rep0"] + res[f"{name}_{rule}_rep1"])


def table(res):
    # largest step along any ray, relative to the value at the center (negative: decreasing), and
    # the largest disagreement between the two replicates on any step (monte carlo error)
    rules = ["borda"] + [f"veto{m}" for m in res["veto_m"]]
    print("electorate & " + " & ".join(rules) + " & mc error (borda)")
    for name in NAMES:
        row = []
        for r in rules:
            v = mean_rule(res, name, r)
            row.append(np.max(np.diff(v, axis=1) / v[:, :1]))
        err = np.max(np.abs(np.diff(res[f"{name}_borda_rep0"], axis=1) - np.diff(res[f"{name}_borda_rep1"], axis=1)))
        print(f"{NAMES[name]} & " + " & ".join(f"{x:.2e}" for x in row) + f" & {err:.1e}")


def centrist(res):
    # true where the expected borda score is nonincreasing along both axes, for every (sigma, s)
    beta = res["blocs_beta"]
    return np.all(np.diff(beta, axis=-1) <= 1e-12, axis=(-1, -2))


def plot(res):
    plt.rcdefaults()
    T = np.linspace(0, 1, int(res["n_t"]))
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 5.8}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(pl.TEXTWIDTH, 0.36 * pl.TEXTWIDTH),
                                   gridspec_kw={"width_ratios": [1, 1.12]})
        for label, (names, col, ls) in GROUPS.items():
            for name in names:
                v = mean_rule(res, name, "borda")
                a.plot(T, (v / v[:, :1]).max(0), color=col, linestyle=ls, linewidth=0.9)
        a.set_xlim(0, 1)
        a.set_xlabel("Distance from the center, relative to the edge")
        a.set_ylabel("Expected Borda score / value at center")
        pl.light_grid(a, linewidth=0.5)
        a.legend(handles=[Line2D([], [], color=c, linestyle=ls, linewidth=1.0, label=lab)
                          for lab, (_, c, ls) in GROUPS.items()], fontsize=5.5, frameon=False, loc="lower left")
        S, SIG = res["blocs_s"], res["blocs_sigma"]
        ok = centrist(res)
        ds, dg = S[1] - S[0], SIG[1] - SIG[0]
        cmap = ListedColormap([pl.ramp(pl.RULE_TERRA)[1], "#efe7cf"])
        b.imshow(ok.astype(float), origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1,
                 extent=(S[0] - ds / 2, S[-1] + ds / 2, SIG[0] - dg / 2, SIG[-1] + dg / 2), interpolation="nearest")
        b.plot([0, 1 / 3], [0, 0], color=pl.INK, linewidth=2.6, solid_capstyle="butt", clip_on=False, zorder=3)
        b.annotate("Theorem 4.2", (1 / 6, 0.0), xytext=(1 / 6, 0.06), ha="center", fontsize=5.6,
                   arrowprops=dict(arrowstyle="-", color=pl.INK, linewidth=0.5))
        b.annotate("not centrist", (0.54, 0.02), xytext=(0.72, 0.08), ha="left", fontsize=5.6,
                   arrowprops=dict(arrowstyle="-", color=pl.INK, linewidth=0.5))
        b.text(0.5, 0.2, "centrist", ha="center", fontsize=6.5, color=pl.MUTED)
        b.set_xlim(S[0] - ds / 2, S[-1] + ds / 2)
        b.set_ylim(SIG[0] - dg / 2, SIG[-1] + dg / 2)
        b.set_xlabel("Distance $s$ of each bloc from the center")
        b.set_ylabel("Standard deviation $\\sigma$ of each bloc")
        fig.tight_layout(pad=0.3, w_pad=1.0)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "borda_centrism.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    data = dict(np.load(os.path.join(HERE, "data", "borda_centrism.npz")))
    table(data)
    plot(data)
