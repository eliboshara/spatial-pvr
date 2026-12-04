# ballot depth against field size and committee size: k-approval with k approvals per voter,
# m candidates and k seats, over a grid in which the ratios k/m and k/k vary independently
# (figure 11). m in {100, 400, 1600}; k = m/40, m/20, m/10 and m/5; k = 1, 2, 4, ... up to m/2.
# two electorates, each with n = 10000 voters and candidates uniform on its domain:
# - two blocs as in figure 10 (60% of the voters around (-0.5, 0), the rest around (0.5, 0), on
#   [-1,1]^2): the seat share of the larger bloc, the fraction of winners with x < 0;
# - voters uniform on the unit disc: how one-sided the committee is, measured by the distance of
#   the winners' mean position from the center, times sqrt(2k) so that a random committee of
#   uniform points scores about one in root mean square.
# every election scores all approval counts at once from each candidate's histogram of ranks.
# writes data/ballot_depth.npz.
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.elections import sample_disc, sample_square, sample_two_blocs, top_k

N, W_LEFT = 10000, 0.6
M_TRIALS = {100: 400, 400: 200, 1600: 60}
SEAT_FRACTIONS = (40, 20, 10, 5)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ballot_depth.npz")


def approvals(m):
    return 2 ** np.arange(int(np.log2(m // 2)) + 1)


def trial(args):
    setting, m, seed = args
    rng = np.random.default_rng(seed)
    if setting == "blocs":
        V, C = sample_two_blocs(N, W_LEFT, rng), sample_square(m, rng)
    else:
        V, C = sample_disc(N, rng), sample_disc(m, rng)
    Ks = approvals(m)
    D = (C ** 2).sum(1)[None, :] - 2 * V @ C.T
    order = np.argsort(D, axis=1)[:, :Ks[-1]]
    # hist[j, l]: voters ranking candidate j in position l; scores for k approvals are cumulative sums
    hist = np.bincount((order * Ks[-1] + np.arange(Ks[-1])[None, :]).ravel(), minlength=m * Ks[-1]).reshape(m, Ks[-1])
    cum = np.cumsum(hist, axis=1)
    out = np.zeros((len(SEAT_FRACTIONS), len(Ks)))
    for a, c in enumerate(SEAT_FRACTIONS):
        k = m // c
        for b, K in enumerate(Ks):
            won = top_k(cum[:, K - 1].astype(float), k, rng)
            if setting == "blocs":
                out[a, b] = np.mean(C[won, 0] < 0)
            else:
                out[a, b] = np.linalg.norm(C[won].mean(0)) * np.sqrt(2 * k)
    vote = np.mean(V[:, 0] < 0) if setting == "blocs" else np.nan
    return out, vote


def run():
    res = {"n": N, "seat_fractions": np.array(SEAT_FRACTIONS)}
    with Pool() as pool:
        for setting, base in [("blocs", 51), ("disc", 52)]:
            for m, trials in M_TRIALS.items():
                seeds = np.random.SeedSequence([base, m]).generate_state(trials)
                out = pool.map(trial, [(setting, m, int(s)) for s in seeds], chunksize=2)
                vals = np.array([o for o, _ in out])
                res[f"{setting}_{m}_K"] = approvals(m)
                res[f"{setting}_{m}_mean"] = vals.mean(0)
                res[f"{setting}_{m}_se"] = vals.std(0) / np.sqrt(trials)
                if setting == "blocs":
                    res[f"{setting}_{m}_vote"] = np.mean([v for _, v in out])
                else:
                    res[f"{setting}_{m}_rms"] = np.sqrt((vals ** 2).mean(0))
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **res)


if __name__ == "__main__":
    run()
