# numerical evidence for conjecture 4.7: is the expected score of a concave rule nonincreasing
# along every ray from the center when the theorems' covering condition fails?
# part 1. voters and candidates follow the same distribution: uniform on the disc (a check of
# theorem 4.1), the square, a hexagon, an ellipse, the city-block ball, cubes in 3, 5 and 10
# dimensions, an annulus and two separate discs (not convex), and gaussians in 2 and 10
# dimensions, isotropic or not. for a candidate at x, phat(x, z) is the chance that a random
# rival is closer than x to a voter at z; the expected borda score is n (m-1) E[1 - phat] and the
# expected veto score n E[1 - phat^(m-1)], for every number of candidates m. both are computed
# along rays with 30000 voter and 30000 candidate draws, symmetrized through the origin and
# shared by all positions, so that differences along a ray are accurate; two independent
# replicates estimate the monte carlo error.
# part 2. voters in two gaussian blocs at (+-s, 0) with standard deviation sigma, candidates
# uniform on the unit disc, so that phat(x, z) is the area of the intersection of two discs
# over pi, in closed form. the expected borda score along the axis through the blocs and along
# the perpendicular axis is averaged over 400000 voters, symmetrized through both axes
# (exact for point blocs, sigma = 0). the theorem covers only point blocs with s <= 1/3.
# writes data/borda_centrism.npz.
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import distributions as dist

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "borda_centrism.npz")
N_DRAWS, N_T, CHUNK = 15000, 41, 500
VETO_M = (3, 10, 30)


def plane_rays(k):
    th = np.pi * np.arange(k) / k
    return np.c_[np.cos(th), np.sin(th)]


def space_rays(d, k, seed):
    g = np.random.default_rng(seed).normal(size=(k, d))
    return np.vstack([np.eye(d)[:1], np.ones((1, d)) / np.sqrt(d), g / np.linalg.norm(g, axis=1, keepdims=True)])


def electorates():
    # name: (distribution, rays)
    return {"disc": (dist.Ball(2), plane_rays(4)),
            "square": (dist.cube(2), plane_rays(12)),
            "hexagon": (dist.hexagon(), plane_rays(12)),
            "ellipse": (dist.Ellipse(1.0, 0.4), plane_rays(12)),
            "diamond": (dist.diamond(), plane_rays(12)),
            "cube3": (dist.cube(3), space_rays(3, 10, 3)),
            "cube5": (dist.cube(5), space_rays(5, 10, 5)),
            "cube10": (dist.cube(10), space_rays(10, 10, 10)),
            "gauss2": (dist.Gaussian([1.0, 1.0]), plane_rays(4)),
            "gauss2_aniso": (dist.Gaussian([1.0, 0.4]), plane_rays(12)),
            "gauss10": (dist.Gaussian(np.ones(10)), space_rays(10, 4, 11)),
            "annulus": (dist.Ball(2, 1.0, 0.5), plane_rays(4)),
            "two_discs": (dist.TwoDiscs(0.6, 0.5), plane_rays(12)[:3])}


def profiles(D, rays, seed):
    # expected borda and veto scores per voter, at N_T points along each ray up to its reach
    rng = np.random.default_rng(seed)
    Z = D.sample(N_DRAWS, rng)
    Y = D.sample(N_DRAWS, rng)
    Z, Y = np.vstack([Z, -Z]), np.vstack([Y, -Y])
    reach = np.array([D.reach(u) for u in rays])
    T = np.linspace(0, 1, N_T)
    X = (T[None, :, None] * reach[:, None, None] * rays[:, None, :]).reshape(-1, rays.shape[1])
    ny = len(Y)
    sums = {"borda": np.zeros(len(X)), **{f"veto{m}": np.zeros(len(X)) for m in VETO_M}}
    for a in range(0, len(Z), CHUNK):
        Zc = Z[a:a + CHUNK]
        sq = (Zc ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - 2 * Zc @ Y.T
        Dsort = np.sort(np.sqrt(np.maximum(sq, 0)), axis=1)
        big = Dsort.max() + 1.0
        flat = (Dsort + big * np.arange(len(Zc))[:, None]).ravel()
        R = np.sqrt(((X[:, None, :] - Zc[None, :, :]) ** 2).sum(-1)) + big * np.arange(len(Zc))[None, :]
        cnt = np.searchsorted(flat, R.ravel(), side="left").reshape(R.shape) - ny * np.arange(len(Zc))[None, :]
        p = cnt / ny
        sums["borda"] += (1 - p).sum(1)
        for m in VETO_M:
            sums[f"veto{m}"] += (1 - p ** (m - 1)).sum(1)
    return {r: (s / len(Z)).reshape(len(rays), N_T) for r, s in sums.items()}, reach


def run_electorate(args):
    name, rep = args
    D, rays = electorates()[name]
    prof, reach = profiles(D, rays, seed=[17, rep, sum(map(ord, name))])
    return name, rep, prof, reach


def lens(c, r):
    # area of the intersection of the unit disc and the disc of radius r at distance c from its center
    c, r = np.broadcast_arrays(np.asarray(c, float), np.asarray(r, float))
    out = np.where(c + r <= 1, np.pi * r ** 2, np.where(c + 1 <= r, np.pi, 0.0))
    part = (c + r > 1) & (c + 1 > r) & (c < 1 + r)
    cc, rr = np.maximum(c[part], 1e-15), np.maximum(r[part], 1e-15)
    a1 = np.clip((cc ** 2 + rr ** 2 - 1) / (2 * cc * rr), -1, 1)
    a2 = np.clip((cc ** 2 + 1 - rr ** 2) / (2 * cc), -1, 1)
    k = np.sqrt(np.maximum((-cc + rr + 1) * (cc + rr - 1) * (cc - rr + 1) * (cc + rr + 1), 0))
    out[part] = rr ** 2 * np.arccos(a1) + np.arccos(a2) - 0.5 * k
    return out


def bloc_voters(s, sigma):
    if sigma == 0:
        return np.array([[-s, 0.0], [s, 0.0]])
    W = np.random.default_rng(23).normal(size=(50000, 2)) * sigma
    W = np.vstack([W, -W, W * [1, -1], W * [-1, 1]])
    return np.vstack([W - [s, 0], W + [s, 0]])


def bloc_profile(args):
    # expected borda score per voter and opponent along the bloc axis (row 0) and the
    # perpendicular axis (row 1), for blocs at (+-s, 0)
    s, sigma, T = args
    Z = bloc_voters(s, sigma)
    cz = np.linalg.norm(Z, axis=1)
    out = np.zeros((2, len(T)))
    for i in range(2):
        for j, t in enumerate(T):
            x = np.array([t, 0.0]) if i == 0 else np.array([0.0, t])
            out[i, j] = 1 - lens(cz, np.linalg.norm(Z - x, axis=1)).mean() / np.pi
    return out


def run():
    res = {"n_t": N_T, "veto_m": np.array(VETO_M)}
    names = list(electorates())
    with Pool() as pool:
        for name, rep, prof, reach in pool.map(run_electorate, [(nm, r) for nm in names for r in (0, 1)]):
            res[f"{name}_reach"] = reach
            for rule, v in prof.items():
                res[f"{name}_{rule}_rep{rep}"] = v
        # part 2: two gaussian blocs
        S = np.round(np.linspace(0, 1, 41), 4)
        SIG = np.round(np.linspace(0, 0.3, 25), 4)
        T = np.linspace(0, 1, 101)
        out = pool.map(bloc_profile, [(s, sg, T) for sg in SIG for s in S])
        res["blocs_s"], res["blocs_sigma"], res["blocs_t"] = S, SIG, T
        res["blocs_beta"] = np.array(out).reshape(len(SIG), len(S), 2, len(T))
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **res)


if __name__ == "__main__":
    run()
