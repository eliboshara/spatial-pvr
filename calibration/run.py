# do normalized scores follow p_v/p_c? (figure 5, appendix b.8)
# part 1, the plane: six pairs of voter and candidate distributions, where voters and candidates
# agree or clash: uniform voters on the unit disc with gaussian candidates (figure 4), three
# factions with uniform candidates and the reverse, an elongated gaussian electorate with round
# gaussian candidates, heavy-tailed voters (student t with 3 degrees of freedom) with gaussian
# candidates, and three factions for both. m in {100, 1000} candidates and n = 50 m voters; every
# candidate's normalized first-choice score (m/n) times its votes and its normalized 5-approval
# score are recorded with p_v/p_c at its position, and averaged in bins of log p_v/p_c.
# part 2, dimension: voters N(0, I) and candidates N(0, 0.8^2 I) in d in {1, 2, 3, 5, 10, 20},
# m in {30, 100, 300, 1000, 3000}, n = 20 m; the slope of the log of the mean normalized
# first-place vote score against log p_v/p_c, which tends to one as m grows (theorem 4.3).
# writes data/calibration.npz.
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import distributions as dist
from common.elections import GAUSS_SIGMA, candidate_density, sample_disc, sample_gaussian_disc

EDGES = np.linspace(-1.5, 1.5, 31)
PAIR_M = {100: 400, 1000: 60}
DIMS, DIM_M, SIGMA_C = (1, 2, 3, 5, 10, 20), (30, 100, 300, 1000, 3000), 0.8
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "calibration.npz")
FACTIONS = dist.Mixture((0.5, 0.3, 0.2), 0.7 * np.c_[np.cos(np.deg2rad([90, 210, 330])),
                                                     np.sin(np.deg2rad([90, 210, 330]))], 0.25)


class DiscGauss:
    # gaussian candidates conditioned on the unit disc, as in figures 4 and 7
    def sample(self, n, rng):
        return sample_gaussian_disc(n, rng)

    def density(self, x):
        return candidate_density(np.linalg.norm(x, axis=-1), "gauss")


class UnitDisc:
    def sample(self, n, rng):
        return sample_disc(n, rng)

    def density(self, x):
        return np.where(np.linalg.norm(x, axis=-1) <= 1, 1 / np.pi, 0.0)


def pairs():
    # name: (voters, candidates)
    return {"disc_gauss": (UnitDisc(), DiscGauss()),
            "factions_uniform": (FACTIONS, dist.Ball(2, 1.4)),
            "uniform_factions": (dist.Ball(2, 1.4), FACTIONS),
            "elongated_round": (dist.Gaussian([0.6, 0.25]), dist.Gaussian([0.45, 0.45])),
            "heavy_gauss": (dist.StudentT(2, 3, 0.4), dist.Gaussian([0.5, 0.5])),
            "factions_factions": (FACTIONS, FACTIONS)}


def scores(V, C, K):
    # first-choice and K-approval counts, from each voter's K nearest candidates
    _, idx = cKDTree(C).query(V, k=K)
    idx = idx.reshape(len(V), K)
    return np.bincount(idx[:, 0], minlength=len(C)), np.bincount(idx.ravel(), minlength=len(C))


def pair_batch(args):
    name, m, seeds = args
    nu, mu = pairs()[name]
    n = 50 * m
    tot = {key: np.zeros(len(EDGES) - 1) for key in ("count", "s1", "s5")}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        V, C = nu.sample(n, rng), mu.sample(m, rng)
        s1, s5 = scores(V, C, 5)
        logr = np.log10(nu.density(C) / mu.density(C))
        b = np.searchsorted(EDGES, logr) - 1
        ok = (b >= 0) & (b < len(EDGES) - 1)
        tot["count"] += np.bincount(b[ok], minlength=len(EDGES) - 1)
        tot["s1"] += np.bincount(b[ok], weights=(m / n * s1)[ok], minlength=len(EDGES) - 1)
        tot["s5"] += np.bincount(b[ok], weights=(m / (5 * n) * s5)[ok], minlength=len(EDGES) - 1)
    return tot


def dim_batch(args):
    d, m, seeds = args
    n = 20 * m
    logr_all, s_all = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        V, C = rng.normal(size=(n, d)), SIGMA_C * rng.normal(size=(m, d))
        if d <= 5:
            first = cKDTree(C).query(V, k=1)[1]
        else:
            first = np.concatenate([np.argmin((C ** 2).sum(1)[None, :] - 2 * V[a:a + 4000] @ C.T, axis=1)
                                    for a in range(0, n, 4000)])
        s_all.append(m / n * np.bincount(first, minlength=m))
        r2 = (C ** 2).sum(1)
        logr_all.append(d * np.log(SIGMA_C) - 0.5 * r2 * (1 - 1 / SIGMA_C ** 2))
    return np.concatenate(logr_all), np.concatenate(s_all)


def slope(logr, s, nbins=20):
    # least-squares slope of the log of the binned mean score against the bin's mean log ratio,
    # over the central 90% of candidates
    lo, hi = np.quantile(logr, [0.05, 0.95])
    edges = np.linspace(lo, hi, nbins + 1)
    b = np.clip(np.searchsorted(edges, logr) - 1, 0, nbins - 1)
    keep = (logr >= lo) & (logr <= hi)
    cnt = np.bincount(b[keep], minlength=nbins)
    x = np.bincount(b[keep], weights=logr[keep], minlength=nbins) / np.maximum(cnt, 1)
    y = np.log(np.bincount(b[keep], weights=s[keep], minlength=nbins) / np.maximum(cnt, 1))
    good = cnt > 50
    return np.polyfit(x[good], y[good], 1, w=np.sqrt(cnt[good]))[0], x, y, cnt


def run():
    res = {"edges": EDGES, "dims": np.array(DIMS), "dim_m": np.array(DIM_M), "sigma_c": SIGMA_C}
    with Pool() as pool:
        for name in pairs():
            for m, trials in PAIR_M.items():
                seeds = [int(s) for s in np.random.SeedSequence([81, m, sum(map(ord, name))]).generate_state(trials)]
                parts = pool.map(pair_batch, [(name, m, seeds[i::20]) for i in range(20)])
                tot = {key: sum(p[key] for p in parts) for key in parts[0]}
                res[f"{name}_{m}_count"] = tot["count"]
                res[f"{name}_{m}_s1"] = tot["s1"] / np.maximum(tot["count"], 1)
                res[f"{name}_{m}_s5"] = tot["s5"] / np.maximum(tot["count"], 1)
        for d in DIMS:
            for m in DIM_M:
                trials = max(10, 40000 // m)
                seeds = [int(s) for s in np.random.SeedSequence([82, d, m]).generate_state(trials)]
                parts = pool.map(dim_batch, [(d, m, seeds[i::10]) for i in range(10)])
                logr = np.concatenate([p[0] for p in parts])
                s = np.concatenate([p[1] for p in parts])
                b, x, y, cnt = slope(logr, s)
                res[f"dim_{d}_{m}_slope"], res[f"dim_{d}_{m}_x"], res[f"dim_{d}_{m}_y"] = b, x, y
                res[f"dim_{d}_{m}_count"] = cnt
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **res)


if __name__ == "__main__":
    run()
