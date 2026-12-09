# draws figure 3 from data/borda_surfaces.npz into figures/borda_surfaces.pdf: the expected borda
# score for uniform voters and candidates on the unit disc (left) and the unit square [-1,1]^2 (right),
# as 3d surfaces side by side.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

WIDTH = 0.8 * pl.TEXTWIDTH
FIGURES = os.path.join(HERE, "figures")


def surfaces_plot(panels):
    # the 3d panels' labels stick out, so the figure comes out wider than WIDTH and latex shrinks
    # it; fonts are 10% larger to compensate
    rc = pl.print_rc()
    rc.update({key: 1.1 * rc[key] for key in ("xtick.labelsize", "ytick.labelsize", "axes.labelsize", "axes.titlesize")})
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(WIDTH, 0.42 * WIDTH))
        for i, (X1, X2, F, title) in enumerate(panels):
            ax = fig.add_axes([-0.04 + 0.5 * i, -0.08, 0.56, 1.0], projection="3d")
            ax.plot_surface(X1, X2, F, cmap="viridis", edgecolor="none", antialiased=True, rasterized=True)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.zaxis.set_major_locator(MaxNLocator(4))
            for axis in ("x", "y", "z"):
                ax.tick_params(axis=axis, pad=-2)
            ax.set_xlabel("$x_1$", labelpad=-5)
            ax.set_ylabel("$x_2$", labelpad=-5)
            fig.text(0.25 + 0.5 * i, 0.93, title, ha="center", va="bottom", fontsize=plt.rcParams["axes.titlesize"])
        fig.savefig(os.path.join(FIGURES, "borda_surfaces.pdf"), dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    data = np.load(os.path.join(HERE, "data", "borda_surfaces.npz"))
    os.makedirs(FIGURES, exist_ok=True)
    panels = []
    for key, title in (("disc", "Unit disc"), ("square", "Unit square")):
        X1, X2 = np.meshgrid(data[f"g_{key}"], data[f"g_{key}"])
        panels.append((X1, X2, data[f"F_{key}"], title))
    surfaces_plot(panels)
