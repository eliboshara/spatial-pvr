# where the winners lie in an electorate of three factions (figure 2).
# voters: a mixture of three gaussian factions with 50%, 30% and 20% of the voters, standard
# deviation 0.25, centered on the circle of radius 0.7 (at 90, 210 and 330 degrees).
# candidates either follow the voters ("agree") or are uniform on the disc of radius 1.4
# ("clash"). n = 2000 voters, m = 200 candidates, k = 20 seats, 4000 elections per setting.
# every election elects five committees from the same voters and candidates: sntv, the limited
# vote with k = 5, the block vote (k = k = 20), k-borda and k candidates drawn at random.
# writes 2d histograms of the winners and each rule's seat shares to data/factions.npz: a winner
# counts for the faction whose center is nearest ("seats"), or for no faction if it lies more
# than two standard deviations from every center ("core", whose fourth share lies between them).
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import distributions as dist
from common.elections import approval_scores, borda_scores, top_k

N, M, K_SEATS, TRIALS = 2000, 200, 20, 4000
WEIGHTS, RADIUS, SD = (0.5, 0.3, 0.2), 0.7, 0.25
ANGLES = np.deg2rad([90, 210, 330])
CENTERS = RADIUS * np.c_[np.cos(ANGLES), np.sin(ANGLES)]
EXTENT, BINS = 1.4, 56
RULES = ["sntv", "limited", "block", "kborda", "random_committee"]
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "factions.npz")


def voters():
    return dist.Mixture(WEIGHTS, CENTERS, SD)


def candidates(setting):
    return voters() if setting == "agree" else dist.Ball(2, EXTENT)


def batch(args):
    setting, seeds = args
    edges = np.linspace(-EXTENT, EXTENT, BINS + 1)
    hist = {r: np.zeros((BINS, BINS)) for r in RULES}
    seats = {r: np.zeros(3) for r in RULES}
    core = {r: np.zeros(4) for r in RULES}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        V = voters().sample(N, rng)
        C = candidates(setting).sample(M, rng)
        D = (C ** 2).sum(1)[None, :] - 2 * V @ C.T
        order = np.argsort(D, axis=1)
        won = {"sntv": top_k(approval_scores(order, 1), K_SEATS, rng),
               "limited": top_k(approval_scores(order, 5), K_SEATS, rng),
               "block": top_k(approval_scores(order, K_SEATS), K_SEATS, rng),
               "kborda": top_k(borda_scores(order), K_SEATS, rng),
               "random_committee": rng.choice(M, K_SEATS, replace=False)}
        dc = np.sqrt(((C[:, None, :] - CENTERS[None]) ** 2).sum(-1))
        nearest = np.argmin(dc, axis=1)
        in_core = np.where(dc.min(1) <= 2 * SD, nearest, 3)
        for r, w in won.items():
            hist[r] += np.histogram2d(C[w, 0], C[w, 1], bins=[edges, edges])[0]
            seats[r] += np.bincount(nearest[w], minlength=3)
            core[r] += np.bincount(in_core[w], minlength=4)
    return hist, seats, core


def run():
    res = {"weights": np.array(WEIGHTS), "centers": CENTERS, "sd": SD, "extent": EXTENT, "bins": BINS,
           "n": N, "m": M, "k": K_SEATS, "trials": TRIALS}
    with Pool() as pool:
        for setting, base in [("agree", 61), ("clash", 62)]:
            seeds = [int(s) for s in np.random.SeedSequence([base]).generate_state(TRIALS)]
            parts = pool.map(batch, [(setting, seeds[i::100]) for i in range(100)])
            for r in RULES:
                res[f"{setting}_{r}_hist"] = sum(p[0][r] for p in parts)
                for i, key in ((1, "seats"), (2, "core")):
                    tot = sum(p[i][r] for p in parts)
                    res[f"{setting}_{r}_{key}"] = tot / tot.sum()
        # voter shares, counted in the same two ways
        V = voters().sample(400000, np.random.default_rng(60))
        dv = np.sqrt(((V[:, None, :] - CENTERS[None]) ** 2).sum(-1))
        res["voter_seats"] = np.bincount(np.argmin(dv, axis=1), minlength=3) / len(V)
        res["voter_core"] = np.bincount(np.where(dv.min(1) <= 2 * SD, np.argmin(dv, axis=1), 3), minlength=4) / len(V)
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **res)


if __name__ == "__main__":
    run()
