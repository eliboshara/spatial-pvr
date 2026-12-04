# draws figure 8 from data/factions.npz into figures/factions.pdf: where the winners of each rule
# lie, for three factions of voters (gray contours) and candidates that follow the voters (top)
# or are uniform (bottom), with each rule's seat shares by faction.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import distributions as dist
from common import plotting as pl

RULES = ["sntv", "limited", "block", "kborda"]
TITLE = {"sntv": "SNTV", "limited": "Limited vote, $K = 5$", "block": "Block vote, $K = k$", "kborda": "$k$-Borda"}
COLOR = {"sntv": pl.RULE_TERRA, "limited": pl.VIOLET, "block": pl.VIOLET, "kborda": pl.RULE_OCHRE}
ROWS = {"agree": "Candidates follow\nthe voters", "clash": "Candidates\nuniform"}


def plot(res):
    plt.rcdefaults()
    ext = float(res["extent"])
    mix = dist.Mixture(res["weights"], res["centers"], float(res["sd"]))
    g = np.linspace(-ext, ext, 200)
    G = np.stack(np.meshgrid(g, g), -1)
    dens = mix.density(G)
    with plt.rc_context(pl.print_rc()):
        fig, axes = plt.subplots(2, 4, figsize=(0.92 * pl.TEXTWIDTH, 0.5 * pl.TEXTWIDTH))
        for i, setting in enumerate(["agree", "clash"]):
            for j, rule in enumerate(RULES):
                ax = axes[i, j]
                H = gaussian_filter(res[f"{setting}_{rule}_hist"].T, 0.8)
                cmap = LinearSegmentedColormap.from_list(rule, ["#ffffff", pl.ramp(COLOR[rule])[1], pl.ramp(COLOR[rule])[2]])
                ax.imshow(H / H.max(), origin="lower", extent=(-ext, ext, -ext, ext), cmap=cmap, vmin=0, vmax=1,
                          interpolation="bilinear")
                ax.contour(g, g, dens, levels=dens.max() * np.array([0.15, 0.5]), colors=pl.GRAY, linewidths=0.45)
                if setting == "clash":
                    ax.add_patch(plt.Circle((0, 0), ext, fill=False, color=pl.GRAY, linewidth=0.45, linestyle=(0, (2, 2))))
                s = 100 * res[f"{setting}_{rule}_seats"]
                ax.text(0.5, 0.02, f"{s[0]:.0f} / {s[1]:.0f} / {s[2]:.0f}%", transform=ax.transAxes, ha="center",
                        va="bottom", fontsize=6, color=pl.INK)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect("equal")
                for sp in ax.spines.values():
                    sp.set_color(pl.MUTED)
                    sp.set_linewidth(0.4)
                if i == 0:
                    ax.set_title(TITLE[rule])
            axes[i, 0].set_ylabel(ROWS[setting], fontsize=6.5)
        fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.3)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "factions.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "factions.npz"))))
