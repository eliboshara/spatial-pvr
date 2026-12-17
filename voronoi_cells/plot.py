# first-place vote scores as voronoi cells (figure 1). voters are uniform on the unit disc and each
# ranks the nearest candidate first, so given the candidates a candidate's expected first-place vote score is n
# times the voter share of its voronoi cell, here the area of the cell inside the disc over pi.
# each cell is colored by that score relative to the average candidate, m * area / pi, on a log
# scale. left: m = 60 candidates uniform on the disc (p_v/p_c = 1); right: 60 gaussian
# candidates conditioned on the disc, crowded at the center. writes figures/voronoi_sntv.pdf;
# there is no data.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle
from scipy.spatial import Voronoi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common import plotting as pl
from common.elections import sample_disc, sample_gaussian_disc

WIDTH = 0.8 * pl.TEXTWIDTH
M, SEED = 60, 7
NEUTRAL = "#e9e7e2"
LOG2_LIM = 2.0
DISC = np.c_[np.cos(np.linspace(0, 2 * np.pi, 721)[:-1]), np.sin(np.linspace(0, 2 * np.pi, 721)[:-1])]


def intersect(p, q, a, b):
    d1, d2 = q - p, b - a
    t = ((a[0] - p[0]) * d2[1] - (a[1] - p[1]) * d2[0]) / (d1[0] * d2[1] - d1[1] * d2[0])
    return p + t * d1


def clip_convex(subject, clip):
    # sutherland-hodgman: intersection of a polygon with a convex counterclockwise polygon
    out = subject
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

        pts, out = out, []
        for j in range(len(pts)):
            p, q = pts[j], pts[(j + 1) % len(pts)]
            if inside(q):
                if not inside(p):
                    out.append(intersect(p, q, a, b))
                out.append(q)
            elif inside(p):
                out.append(intersect(p, q, a, b))
        if not out:
            break
    return np.array(out)


def area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def cells_in_disc(C):
    # voronoi cells of the points, clipped to the unit disc; far points close the outer cells
    far = 8.0 * np.c_[np.cos(np.linspace(0, 2 * np.pi, 17)[:-1]), np.sin(np.linspace(0, 2 * np.pi, 17)[:-1])]
    vor = Voronoi(np.vstack([C, far]))
    polys = []
    for i in range(len(C)):
        P = vor.vertices[vor.regions[vor.point_region[i]]]
        P = P[np.argsort(np.arctan2(P[:, 1] - C[i, 1], P[:, 0] - C[i, 0]))]
        polys.append(clip_convex(list(P), DISC))
    return polys


def plot():
    plt.rcdefaults()
    pl.vector_fonts()
    rng = np.random.default_rng(SEED)
    panels = [("Uniform voters, Uniform candidates", sample_disc(M, rng)),
              ("Uniform voters, Gaussian candidates", sample_gaussian_disc(M, rng))]
    cmap = LinearSegmentedColormap.from_list("rel", [pl.TEAL, NEUTRAL, pl.TERRA])
    norm = Normalize(-LOG2_LIM, LOG2_LIM)
    with plt.rc_context(pl.print_rc()):
        fig = plt.figure(figsize=(WIDTH, 0.43 * WIDTH))
        # the discs sit far enough apart that their titles do not run into each other
        axes = [fig.add_axes([0.03, 0.03, 0.36, 0.80]), fig.add_axes([0.55, 0.03, 0.36, 0.80])]
        cax = fig.add_axes([0.965, 0.12, 0.022, 0.62])
        for ax, (title, C) in zip(axes, panels):
            polys = cells_in_disc(C)
            rel = np.array([M * area(P) / np.pi for P in polys])
            coll = PolyCollection(polys, array=np.clip(np.log2(rel), -LOG2_LIM, LOG2_LIM), cmap=cmap, norm=norm,
                                  edgecolors="white", linewidths=0.45)
            ax.add_collection(coll)
            ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=pl.MUTED, linewidth=0.6))
            ax.scatter(C[:, 0], C[:, 1], s=2.2, color=pl.INK, linewidths=0, zorder=3)
            ax.set_xlim(-1.03, 1.03)
            ax.set_ylim(-1.03, 1.03)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(title, pad=3)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_ticks([-2, -1, 0, 1, 2])
        cb.set_ticklabels(["1/4", "1/2", "1", "2", "4"])
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(width=0.5, length=2)
        cb.set_label("first-place votes,\nrelative to the average", labelpad=3)
        os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "figures", "voronoi_sntv.pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


if __name__ == "__main__":
    plot()
