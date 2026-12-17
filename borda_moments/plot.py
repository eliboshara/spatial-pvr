# draws figures 12 and 13 from data/borda_moments.npz into figures/: borda_moments_disc.pdf, the
# monte carlo mean (top) and variance (bottom) of the borda score on the unit disc against the
# exact values, and borda_moments_square.pdf, the monte carlo mean (left) and variance (right) on
# the unit square [-1,1]^2.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter, MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

N_VALUES, M_VALUES = [100, 500, 1000], [2, 5, 10]
DISC_WIDTH, SQUARE_WIDTH = 0.9 * pl.TEXTWIDTH, pl.TEXTWIDTH
FIGURES = os.path.join(HERE, "figures")
COLORS = pl.ramp(pl.CLASS_BROWN, (0.82, 0.62, 0.40))  # n = 100, 500, 1000 from light to dark, the borda hue of the paper


def exact_variance(p1, p2, p3, n, m):
    return n * (m - 1) * (p1 + (n - 1) * p2 + (m - 2) * p3 - (n + m - 2) * p1 ** 2)


def plot_disc(data):
    unpack = lambda name: {(m, n): data[f"{name}_{m}_{n}"] for m in M_VALUES for n in N_VALUES}
    radii, xs, base, r_vals = data["radii"], data["xs"], data["base"], data["r_vals"]
    p1, p2, p3 = data["p1"], data["p2"], data["p3"]
    rows = [("Mean score", unpack("mean"), xs, lambda n, m: n * (m - 1) / np.pi ** 2 * base),
            ("Variance", unpack("var"), r_vals, lambda n, m: exact_variance(p1, p2, p3, n, m))]
    plt.rcdefaults()
    with plt.rc_context(pl.multipanel_rc()):
        fig, axes = plt.subplots(2, 3, figsize=(DISC_WIDTH, 0.52 * DISC_WIDTH), sharex=True)
        for i, (name, sim, x_exact, exact) in enumerate(rows):
            for j, m in enumerate(M_VALUES):
                ax = axes[i, j]
                for c, n in zip(COLORS, N_VALUES):
                    ax.plot(radii, sim[(m, n)], color=c, linewidth=1.0)
                    ax.plot(x_exact, exact(n, m), color=pl.INK, linewidth=0.6, linestyle=(0, (2.5, 2)))
                ax.set_xlim(0, 1)
                ax.set_ylim(0, None)
                ax.yaxis.set_major_locator(MaxNLocator(3))
                ax.yaxis.set_major_formatter(EngFormatter(sep=""))
                pl.light_grid(ax, linewidth=0.5)
                if i == 0:
                    ax.set_title(f"$m = {m}$")
                if j == 0:
                    ax.set_ylabel(name)
        fig.supxlabel("Distance $r$ of the candidate from the center", fontsize=7, y=0.02)
        handles = [Line2D([], [], color=c, linewidth=1.0, label=f"$n = {n}$") for c, n in zip(COLORS, N_VALUES)]
        handles += [Line2D([], [], color=pl.INK, linewidth=0.6, linestyle=(0, (2.5, 2)), label="Exact")]
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   handlelength=2.0, columnspacing=1.6)
        fig.tight_layout(rect=(0, 0.03, 1, 0.93), pad=0.3, h_pad=0.6, w_pad=0.8)
        fig.savefig(os.path.join(FIGURES, "borda_moments_disc.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def plot_square(data, res=40):
    unpack = lambda name: {(m, n): data[f"{name}_{m}_{n}"] for m in M_VALUES for n in N_VALUES}
    plt.rcdefaults()
    with plt.rc_context({**pl.print_rc(), "xtick.labelsize": 5.5, "ytick.labelsize": 5.5}):
        # constrained layout reserves room for each colorbar's tick labels, so they do not run into
        # the panel to their right
        fig = plt.figure(figsize=(SQUARE_WIDTH, 0.45 * SQUARE_WIDTH), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)
        for k, (sub, (name, key)) in enumerate(zip(fig.subfigures(1, 2, wspace=0.04),
                                                   (("Mean", "mean_sq"), ("Variance", "var_sq")))):
            results = unpack(key)
            axes = sub.subplots(3, 3, sharex=True, sharey=True)
            for col, m in enumerate(M_VALUES):
                for row, n in enumerate(N_VALUES):
                    ax = axes[row, col]
                    im = ax.imshow(results[(m, n)].reshape(res, res), extent=[-1, 1, -1, 1], origin="lower",
                                   cmap="viridis", rasterized=True)
                    cb = sub.colorbar(im, ax=ax, fraction=0.08, pad=0.03, aspect=15)
                    cb.locator = MaxNLocator(2)
                    cb.formatter = EngFormatter(sep="")
                    cb.update_ticks()
                    cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, pad=1)
                    cb.outline.set_linewidth(0.3)
                    ax.set_xticks([-1, 1])
                    ax.set_yticks([-1, 1])
                    ax.tick_params(length=1.5, pad=1)
                    for sp in ax.spines.values():
                        sp.set_linewidth(0.3)
                    if row == 0:
                        ax.set_title(f"$m = {m}$", fontsize=6.5, pad=2)
                    if col == 0 and k == 0:
                        ax.set_ylabel(f"$n = {n}$", fontsize=6.5, labelpad=1)
            sub.suptitle(f"{name} of the Borda score", fontsize=7)
        fig.savefig(os.path.join(FIGURES, "borda_moments_square.pdf"), bbox_inches="tight", pad_inches=0.02, dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    data = dict(np.load(os.path.join(HERE, "data", "borda_moments.npz")))
    os.makedirs(FIGURES, exist_ok=True)
    plot_disc(data)
    plot_square(data)
