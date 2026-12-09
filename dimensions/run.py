# where the winners lie in higher dimensions (figure 8).
# voters gaussian N(0, I) in d in {2, 5, 10, 20} dimensions; candidates N(0, I) ("agree") or
# N(0, 0.8^2 I) ("clash", candidates crowd the center). n = 2000 voters, m = 200 candidates,
# k = 20 seats, 2000 elections per setting. rules: sntv, the limited vote with k = 5, the block
# vote (k = k = 20), k-borda and a random committee.
# every winner is recorded by its radial quantile, the share of voters closer to the center:
# for N(0, I) voters, the chi-squared distribution function with d degrees of freedom at |x|^2.
# winners distributed like the voters have uniform radial quantiles in every dimension.
# writes histograms of the radial quantiles to data/dimensions.npz.
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.elections import approval_scores, borda_scores, top_k

N, M, K_SEATS, TRIALS, BINS = 2000, 200, 20, 2000, 20
DIMS = (2, 5, 10, 20)
SETTINGS = {"agree": 1.0, "clash": 0.8}
RULES = ["sntv", "limited", "block", "kborda", "random_committee"]
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dimensions.npz")


def batch(args):
    setting, d, seeds = args
    edges = np.linspace(0, 1, BINS + 1)
    hist = {r: np.zeros(BINS) for r in RULES}
    hist["candidates"] = np.zeros(BINS)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        V = rng.normal(size=(N, d))
        C = rng.normal(size=(M, d)) * SETTINGS[setting]
        D = (C ** 2).sum(1)[None, :] - 2 * V @ C.T
        order = np.argsort(D, axis=1)
        won = {"sntv": top_k(approval_scores(order, 1), K_SEATS, rng),
               "limited": top_k(approval_scores(order, 5), K_SEATS, rng),
               "block": top_k(approval_scores(order, K_SEATS), K_SEATS, rng),
               "kborda": top_k(borda_scores(order), K_SEATS, rng),
               "random_committee": rng.choice(M, K_SEATS, replace=False)}
        q = chi2.cdf((C ** 2).sum(1), d)
        for r, w in won.items():
            hist[r] += np.histogram(q[w], bins=edges)[0]
        hist["candidates"] += np.histogram(q, bins=edges)[0]
    return hist


def run():
    res = {"dims": np.array(DIMS), "bins": BINS, "n": N, "m": M, "k": K_SEATS, "trials": TRIALS}
    with Pool() as pool:
        for setting, base in [("agree", 71), ("clash", 72)]:
            for d in DIMS:
                seeds = [int(s) for s in np.random.SeedSequence([base, d]).generate_state(TRIALS)]
                parts = pool.map(batch, [(setting, d, seeds[i::40]) for i in range(40)])
                for r in RULES + ["candidates"]:
                    h = sum(p[r] for p in parts)
                    res[f"{setting}_{d}_{r}"] = h / h.sum() * BINS
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **res)


if __name__ == "__main__":
    run()
