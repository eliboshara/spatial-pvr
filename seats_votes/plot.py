# draws figure 9 from data/seats_votes.json into figures/seats_votes.pdf.
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl


def plot(res):
    plt.rcdefaults()
    pl.vector_fonts()
    width = 0.6 * pl.TEXTWIDTH
    rc = {**pl.print_rc(), "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": pl.MUTED}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(width, 0.74 * width))
        x = np.array([r["vote_share"] for r in res])
        ax.plot([0.45, 0.85], [0.45, 0.85], color=pl.GRAY, linestyle="--", linewidth=0.8)
        # one color per class: the relatively proportional sntv and 5-approval in red (5-approval dashed
        # with hollow markers), the moderate-focused block vote in purple and borda in brown
        look = [("sntv", pl.CLASS_RED, "s", "-", True, "SNTV"),
                ("kapproval_5", pl.CLASS_RED, "s", (0, (3, 1.5)), False, "$K$-approval, $K = 5$"),
                ("kapproval_m10", pl.CLASS_PURPLE, "^", "-", True, "$K$-approval, $K = k = 30$"),
                ("kborda", pl.CLASS_BROWN, "D", "-", True, "$k$-Borda"),
                ("random_committee", pl.GRAY, "x", "-", True, "Random committee")]
        for rule, col, mk, ls, filled, label in look:
            y = np.array([r["seat_share"][rule] for r in res])
            e = np.array([r["seat_share_sd"][rule] for r in res])
            ax.errorbar(x, y, yerr=e, color=col, marker=mk, markersize=3.2, capsize=1.5, linewidth=1.0,
                        elinewidth=0.6, capthick=0.6, linestyle=ls, label=label,
                        markerfacecolor=col if filled else "white", markeredgewidth=0.8)
        ax.set_xlim(0.47, 0.83)
        ax.set_ylim(0.4, 1.03)
        # horizontal label just below the diagonal, where no curve or error bar passes
        ax.text(0.755, 0.725, "Seats = votes", ha="left", va="top", fontsize=6, color=pl.MUTED)
        ax.set_xlabel("Vote share of the larger bloc")
        ax.set_ylabel("Seat share of the larger bloc")
        ax.legend(loc="upper left", frameon=False, fontsize=5.8, handlelength=2.2, borderaxespad=0.2)
        pl.light_grid(ax)
        fig.tight_layout(pad=0.2)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "seats_votes.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot(json.load(open(os.path.join(HERE, "data", "seats_votes.json"))))
