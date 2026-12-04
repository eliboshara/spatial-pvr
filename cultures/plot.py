# draws figures 12 and 13 from the files in data/ into figures/:
# cultures_maps.pdf, one fitted map per culture and a scottish ward, with the voters (gray,
# sized by the number casting each ballot), the candidates (circles) and the winners of sntv,
# the block vote and k-borda; cultures_summary.pdf, how central and how spread out the winners of
# each rule are in the maps of all elections; and prints the numbers quoted in section 5.6.
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl

NAMES = {"euclid2": "Euclidean, $d = 2$", "euclid10": "Euclidean, $d = 10$", "single_peaked": "Single-peaked",
         "mallows": "Mallows", "mallows_mix": "Mallows mixture", "urn": "Urn", "ic": "Impartial culture",
         "scot": "Scottish councils"}
GALLERY = ["euclid2", "single_peaked"]
SCOT_WARDS = ("glasgow_2017_ward19", "edinburgh_2022_ward5")
RULES = ["sntv", "limited", "block", "kborda", "random_committee"]
LABEL = {"sntv": "SNTV", "limited": "Limited vote", "block": "Block vote", "kborda": "$k$-Borda",
         "random_committee": "Random committee"}
MARK = {"sntv": dict(marker="o", color=pl.RULE_TERRA, markerfacecolor=pl.RULE_TERRA),
        "limited": dict(marker="o", color=pl.VIOLET, markerfacecolor="white"),
        "block": dict(marker="s", color=pl.VIOLET, markerfacecolor=pl.VIOLET),
        "kborda": dict(marker="^", color=pl.RULE_OCHRE, markerfacecolor=pl.RULE_OCHRE),
        "random_committee": dict(marker="x", color=pl.RULE_CHARCOAL, markerfacecolor=pl.RULE_CHARCOAL)}
VOTERS = "#b9b8b3"


def normalize(V, C, w):
    # center at the voters' mean, rotate to the voters' principal axes, scale candidates to unit rms
    mu = (w[:, None] * V).sum(0) / w.sum()
    V, C = V - mu, C - mu
    cov = (w[:, None, None] * V[:, :, None] * V[:, None, :]).sum(0) / w.sum()
    _, vec = np.linalg.eigh(cov)
    R = vec[:, ::-1]
    V, C = V @ R, C @ R
    s = np.sqrt((C ** 2).sum(1).mean())
    return V / s, C / s


def draw_map(ax, mp, fit, title, parties=None):
    V, C = normalize(mp["V"], mp["C"], mp["w"])
    w = mp["w"]
    size = 0.6 + 5.0 * np.sqrt(w / w.max())
    ax.scatter(V[:, 0], V[:, 1], s=size, color=VOTERS, alpha=0.45, linewidths=0, rasterized=True, zorder=1)
    ax.scatter(C[:, 0], C[:, 1], s=7, facecolors="white", edgecolors=pl.MUTED, linewidths=0.4, zorder=2)
    for r, size, z in (("kborda", 22, 3), ("block", 9, 4), ("sntv", 4, 5)):
        st = MARK[r]
        won = mp[f"won_{r}"]
        ax.scatter(C[won, 0], C[won, 1], s=size, marker=st["marker"], facecolors="none" if r != "sntv" else st["color"],
                   edgecolors=st["color"], linewidths=0.7, zorder=z)
    if parties is not None:
        # one label per party at the mean position of its candidates, with parties that sit at
        # nearly the same point sharing a label
        spots = []
        for p in sorted(set(parties)):
            idx = [i for i, q in enumerate(parties) if q == p]
            ab = re.findall(r"\(([^()]*)\)\s*$", str(p))
            spots.append([C[idx].mean(0), (ab[0] if ab else str(p)[:3]) + (f" ({len(idx)})" if len(idx) > 1 else "")])
        span = (C.max(0) - C.min(0)).max()
        groups = []
        for pos, lab in spots:
            for g in groups:
                if np.linalg.norm(g[0] - pos) < 0.08 * span:
                    g[1].append(lab)
                    break
            else:
                groups.append([pos, [lab]])
        for pos, labs in groups:
            ax.annotate(", ".join(labs), pos, xytext=(3, 2), textcoords="offset points", fontsize=4.6,
                        color=pl.MUTED, zorder=6)
    # frame the candidates, with room for the voters around them
    lo, hi = C.min(0), C.max(0)
    mid, half = (lo + hi) / 2, 0.68 * (hi - lo).max()
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(pl.MUTED)
        sp.set_linewidth(0.4)
    ax.set_title(title, fontsize=6.2, pad=2)
    ax.text(0.5, -0.02, f"fit {fit:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=5.6, color=pl.INK)


def plot_maps(res, maps):
    plt.rcdefaults()
    with plt.rc_context(pl.print_rc()):
        fig, axes = plt.subplots(1, len(GALLERY) + len(SCOT_WARDS), figsize=(pl.TEXTWIDTH, 0.3 * pl.TEXTWIDTH))
        for ax, c in zip(axes, GALLERY):
            mp = {key[len(f"{c}_0_"):]: maps[key] for key in maps if key.startswith(f"{c}_0_")}
            draw_map(ax, mp, float(res[f"{c}_fit"][0]), NAMES[c])
        for ax, ward in zip(axes[len(GALLERY):], SCOT_WARDS):
            mp = {key[len(f"scot_{ward}_"):]: maps[key] for key in maps if key.startswith(f"scot_{ward}_")}
            i = list(res["scot_files"]).index(ward + ".csv")
            council, year = ward.split("_")[0].capitalize(), ward.split("_")[1]
            draw_map(ax, mp, float(res["scot_fit"][i]), f"{council} {year}", parties=mp["parties"])
        handles = [Line2D([], [], linestyle="none", marker=MARK[r]["marker"], color=MARK[r]["color"],
                          markerfacecolor=MARK[r]["color"] if r == "sntv" else "none", markersize=ms, label=LABEL[r])
                   for r, ms in (("sntv", 2.6), ("block", 3.2), ("kborda", 4.2))]
        handles += [Line2D([], [], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=pl.MUTED,
                           markersize=3, label="Candidates"),
                    Line2D([], [], linestyle="none", marker="o", color=VOTERS, markersize=3, label="Voters")]
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   fontsize=6, handletextpad=0.3, columnspacing=1.4)
        fig.tight_layout(pad=0.2, w_pad=0.4, rect=(0, 0, 1, 0.9))
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "cultures_maps.pdf"), bbox_inches="tight", pad_inches=0.02, dpi=600)
        plt.close(fig)


def summary_rows(res):
    rows = list(res["cultures"]) + ["scot"]
    fit = {c: np.median(res[f"{c}_fit"]) for c in rows}
    return sorted(rows, key=lambda c: -fit[c]), fit


def report(res):
    rows, fit = summary_rows(res)
    for c in rows:
        line = f"{NAMES[c]:20s} fit {fit[c]:.3f}"
        for r in RULES:
            line += (f" | {r[:5]} c {np.median(res[f'{c}_{r}_central']):.2f} d {np.median(res[f'{c}_{r}_dist']):.2f}"
                     f" s {np.nanmedian(res[f'{c}_{r}_spread']):.2f}")
        line += f" | vor {np.nanmedian(res[f'{c}_sntv_voronoi']):.2f}"
        if f"{c}_sntv_ratio" in res:
            line += f" ratio {np.nanmedian(res[f'{c}_sntv_ratio']):.2f}"
        print(line)
    for c in ("mallows_mix", "scot"):
        print(c, "largest group seat share:", {r: round(float(np.mean(res[f"{c}_big_seats_{r}"])), 3) for r in RULES
                                                if f"{c}_big_seats_{r}" in res})
    print("scottish: votes of largest party", np.mean(res["scot_big_votes"]).round(3),
          "copartisan nearest", res["scot_copartisan"].sum() / res["scot_copartisan_n"].sum(),
          "chance", res["scot_copartisan_chance"].sum() / res["scot_copartisan_n"].sum(),
          "elections", len(res["scot_fit"]))


def plot_summary(res):
    rows, fit = summary_rows(res)
    plt.rcdefaults()
    with plt.rc_context({**pl.multipanel_rc(), "xtick.labelsize": 5.8, "ytick.labelsize": 6}):
        fig, axes = plt.subplots(1, 2, figsize=(pl.TEXTWIDTH, 0.3 * pl.TEXTWIDTH), sharey=True)
        offsets = dict(zip(RULES, np.linspace(-0.28, 0.28, len(RULES))))
        for ax, metric, xlabel in ((axes[0], "spread", "Mean distance between winners, relative to all candidates"),
                                   (axes[1], "central", "Share of candidates closer to the voters' center")):
            for i, c in enumerate(rows):
                for r in RULES:
                    v = res[f"{c}_{r}_{metric}"]
                    lo, med, hi = np.nanquantile(v, [0.25, 0.5, 0.75])
                    y = i + offsets[r]
                    ax.plot([lo, hi], [y, y], color=MARK[r]["color"], linewidth=0.6, zorder=2)
                    ax.plot([med], [y], linestyle="none", markersize=2.6, markeredgewidth=0.6, zorder=3, **MARK[r])
            ax.axvline(0.5 if metric == "central" else 1, color=pl.MUTED, linewidth=0.5, zorder=1)
            ax.set_xlabel(xlabel, fontsize=6)
            pl.light_grid(ax, linewidth=0.5)
        axes[0].set_yticks(range(len(rows)))
        axes[0].set_yticklabels([f"{NAMES[c]} ({fit[c]:.2f})" for c in rows])
        axes[0].invert_yaxis()
        handles = [Line2D([], [], linestyle="none", markersize=3, label=LABEL[r], **MARK[r]) for r in RULES]
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.55, 1.04),
                   fontsize=6, handletextpad=0.3, columnspacing=1.4)
        fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.93), w_pad=0.8)
        fig.savefig(os.path.join(HERE, "figures", "cultures_summary.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def load():
    # synthetic and scottish results in one dictionary, the scottish keys prefixed with scot_
    data = dict(np.load(os.path.join(HERE, "data", "cultures.npz")))
    data.update({f"scot_{k}": v for k, v in np.load(os.path.join(HERE, "data", "scottish.npz")).items()})
    maps = dict(np.load(os.path.join(HERE, "data", "maps.npz")))
    maps.update({f"scot_{k}": v for k, v in np.load(os.path.join(HERE, "data", "scottish_maps.npz")).items()})
    return data, maps


if __name__ == "__main__":
    data, maps = load()
    report(data)
    plot_maps(data, maps)
    plot_summary(data)
