# draws figure 2 from data/factions.npz into figures/factions.pdf: where the winners of each rule
# lie, for three gaussian factions of voters and candidates that follow the voters (top) or are
# uniform on the disc of radius 1.4 (bottom). solid circles are where each faction's own voter
# density reaches two common levels (15% and 30% of the largest faction's peak), so larger factions
# have larger circles; dotted ones are the candidates' (in the top row they coincide with the
# voters'). below each panel are the factions' voter shares (gray) and seat shares (black).
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

RULES = ["sntv", "limited", "block", "kborda"]
TITLE = {"sntv": "SNTV", "limited": "Limited vote, $K = 5$", "block": "Block vote, $K = k$", "kborda": "$k$-Borda"}
# one color per class: relatively proportional red, moderate-focused purple, concave brown
COLOR = {"sntv": pl.CLASS_RED, "limited": pl.CLASS_RED, "block": pl.CLASS_PURPLE, "kborda": pl.CLASS_BROWN}
ROWS = {"agree": "Candidates and voters\ndistributed identically", "clash": "Voters as three Gaussians,\nCandidates uniform"}
DOT = (0, (1, 1.6))
LEVELS = (0.15, 0.3)
SAMPLE = "X / Y / Z%"


def radii(weights, sd):
    # a faction with share w has density w exp(-d^2 / 2 sd^2) / (2 pi sd^2) at distance d from its
    # center; solve for the d at which it equals each common level
    peak = np.asarray(weights) / (2 * np.pi * sd ** 2)
    return [[sd * np.sqrt(2 * np.log(p / (f * peak.max()))) for f in LEVELS] for p in peak]


def legend(fig, size=6):
    # one row of keys: line samples for the two kinds of contours, and for the two rows of shares a
    # generic sample in the color of the numbers below the panels (a text sample is wider than a line,
    # so each key gets its own width, which a matplotlib legend does not allow)
    def line(style):
        box = DrawingArea(2 * size, size)
        box.add_artist(Line2D([0, 2 * size], [size / 2, size / 2], color=pl.MUTED, linewidth=0.7, linestyle=style))
        return box

    def text(s, color=pl.INK, fontsize=size):
        return TextArea(s, textprops={"color": color, "fontsize": fontsize})

    keys = [(line("-"), "Voter contours"), (line(DOT), "Candidate contours"),
            (text(SAMPLE, pl.GRAY, 5.8), "Voter shares"), (text(SAMPLE, pl.INK, 5.8), "Seat shares")]
    row = HPacker(children=[HPacker(children=[key, text(label)], sep=0.8 * size, align="center") for key, label in keys],
                  sep=1.6 * size, align="center")
    fig.add_artist(AnchoredOffsetbox("upper center", child=row, pad=0, borderpad=0, frameon=False,
                                     bbox_to_anchor=(0.5, 0.98), bbox_transform=fig.transFigure))


def shares(s):
    return " / ".join(f"{100 * v:.0f}" for v in s) + "%"


def plot(res):
    plt.rcdefaults()
    ext = float(res["extent"])
    rings = radii(res["weights"], float(res["sd"]))
    with plt.rc_context(pl.print_rc()):
        fig, axes = plt.subplots(2, 4, figsize=(0.92 * pl.TEXTWIDTH, 0.6 * pl.TEXTWIDTH))
        for i, setting in enumerate(["agree", "clash"]):
            for j, rule in enumerate(RULES):
                ax = axes[i, j]
                H = gaussian_filter(res[f"{setting}_{rule}_hist"].T, 0.8)
                ramp = pl.ramp(COLOR[rule])
                cmap = LinearSegmentedColormap.from_list(rule, ["#ffffff", ramp[1], ramp[2]])
                ax.imshow(H / H.max(), origin="lower", extent=(-ext, ext, -ext, ext), cmap=cmap, vmin=0, vmax=1,
                          interpolation="bilinear")
                # candidate contours first, so that in the top row the voter contours cover them
                if setting == "clash":
                    ax.add_patch(plt.Circle((0, 0), ext, fill=False, color=pl.MUTED, linewidth=0.5, linestyle=DOT,
                                            clip_on=False))
                for c, faction in zip(res["centers"], rings):
                    for rad in faction:
                        if setting == "agree":
                            ax.add_patch(plt.Circle(c, rad, fill=False, color=pl.MUTED, linewidth=0.5, linestyle=DOT))
                        ax.add_patch(plt.Circle(c, rad, fill=False, color=pl.MUTED, linewidth=0.6))
                ax.text(0.5, -0.03, shares(res["voter_seats"]), transform=ax.transAxes, ha="center", va="top",
                        fontsize=5.8, color=pl.GRAY)
                ax.text(0.5, -0.13, shares(res[f"{setting}_{rule}_seats"]), transform=ax.transAxes, ha="center",
                        va="top", fontsize=5.8, color=pl.INK)
                ax.set_xlim(-ext, ext)
                ax.set_ylim(-ext, ext)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_aspect("equal")
                for sp in ax.spines.values():
                    sp.set_color(pl.MUTED)
                    sp.set_linewidth(0.4)
                if i == 0:
                    ax.set_title(TITLE[rule])
            axes[i, 0].set_ylabel(ROWS[setting], fontsize=6.2)
        legend(fig)
        fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=2.9, rect=(0, 0.05, 1, 0.9))
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "factions.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(dict(np.load(os.path.join(HERE, "data", "factions.npz"))))
