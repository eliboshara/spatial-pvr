# where the one-sidedness of k-approval committees in figure 10 (right) comes from (section 5.5).
# voters and candidates uniform on the unit disc, n = 10000, m = 400, k = 40 seats and
# k in {1, 8, 32, 128} approvals. each election is also rerun with its voters, or its candidates,
# made centrally symmetric (the first half of the points and their reflections through the
# center), which removes the chance imbalance of that group between the two sides of the disc.
# reports the one-sidedness (distance of the winners' mean from the center times sqrt(2k), root
# mean square over elections) and the mean cosine between the winners' mean and the candidates'
# mean, which is negative when the winners sit on the side with fewer candidates.
# writes data/symmetry_check.json and prints the results.
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.elections import sample_disc, top_k

N, M, SEATS, TRIALS = 10000, 400, 40, 200
KS = (1, 8, 32, 128)
MODES = ("as drawn", "symmetric voters", "symmetric candidates")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "symmetry_check.json")


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15))


def trial(seed):
    rng = np.random.default_rng(seed)
    V0, C0 = sample_disc(N, rng), sample_disc(M, rng)
    out = {}
    for mode in MODES:
        V = np.r_[V0[:N // 2], -V0[:N // 2]] if mode == "symmetric voters" else V0
        C = np.r_[C0[:M // 2], -C0[:M // 2]] if mode == "symmetric candidates" else C0
        D = (C ** 2).sum(1)[None, :] - 2 * V @ C.T
        order = np.argsort(D, axis=1)[:, :max(KS)]
        for K in KS:
            scores = np.bincount(order[:, :K].ravel(), minlength=M).astype(float)
            w = C[top_k(scores, SEATS, rng)].mean(0)
            out[(mode, K)] = (np.linalg.norm(w) * np.sqrt(2 * SEATS), cosine(w, C.mean(0)))
    return out


def run():
    seeds = np.random.SeedSequence(53).generate_state(TRIALS)
    with Pool() as pool:
        outs = pool.map(trial, [int(s) for s in seeds], chunksize=4)
    res = {}
    for mode in MODES:
        for K in KS:
            side = np.array([o[(mode, K)][0] for o in outs])
            cos = np.array([o[(mode, K)][1] for o in outs])
            res[f"{mode}, K = {K}"] = {"one_sidedness_rms": float(np.sqrt((side ** 2).mean())),
                                      "cosine_with_candidate_mean": float(cos.mean())}
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    json.dump(res, open(DATA, "w"), indent=1)
    for key, v in res.items():
        print(f"{key:32s} one-sidedness {v['one_sidedness_rms']:.2f}   "
              f"cosine with candidates' mean {v['cosine_with_candidate_mean']:+.2f}")


if __name__ == "__main__":
    run()
