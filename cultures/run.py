# statistical cultures and real elections, fitted with maps (figures 11 and 12).
# synthetic elections: n = 500 voters, m = 100 candidates, k = 10 seats, 100 elections from each
# of seven statistical cultures sampled with prefsampling: euclidean in two and ten dimensions
# (voters and candidates uniform on the cube), single-peaked (conitzer), normalized mallows with
# norm-phi = 0.5, a mixture of three mallows groups (250, 150 and 100 voters, norm-phi = 0.2,
# independent central orders), the polya-eggenberger urn with alpha = 0.1, and impartial culture.
# rules: sntv, the limited vote with k = 5, the block vote (k = k = 10) and k-borda.
# real elections: the 1062 scottish local council elections of 2007-2022 with three or four
# seats (scot-elex, loaded with votekit; cloned into data/scot-elex if absent). ballots rank
# some of the 4-14 candidates; rules: sntv, the limited vote with k = 2, the block vote (k = k)
# and k-borda, where unranked candidates share the points of the remaining positions.
# every election is fitted with a map (common/unfolding.py), and the winners are located in it:
# the share of candidates closer to the voters' mean position than each winner (centrality),
# their mean distance to that center and their mean pairwise distance, both relative to all
# candidates, and, for sntv, how well first-place vote scores follow the voters in each candidate's
# voronoi cell of the map and the ratio of voter to candidate density there.
# writes data/cultures.npz and data/scottish.npz (one row per election), and data/maps.npz and
# data/scottish_maps.npz (maps of the first three elections of each culture and of the scottish
# elections with at least ten candidates).
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import glob
import re
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import prefsampling.ordinal as po
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common.unfolding import agreement, unfold

N, M, K_SEATS, TRIALS = 500, 100, 10, 100
CULTURES = ["euclid2", "euclid10", "single_peaked", "mallows", "mallows_mix", "urn", "ic"]
RULES = ["sntv", "limited", "block", "kborda", "random_committee"]
SCOT = os.path.join(HERE, "data", "scot-elex")


def sample_culture(name, seed):
    if name == "euclid2":
        return po.euclidean(N, M, 2, po.EuclideanSpace.UNIFORM_CUBE, po.EuclideanSpace.UNIFORM_CUBE, seed=seed)
    if name == "euclid10":
        return po.euclidean(N, M, 10, po.EuclideanSpace.UNIFORM_CUBE, po.EuclideanSpace.UNIFORM_CUBE, seed=seed)
    if name == "single_peaked":
        return po.single_peaked_conitzer(N, M, seed=seed)
    if name == "mallows":
        return po.norm_mallows(N, M, 0.5, seed=seed)
    if name == "mallows_mix":
        rng = np.random.default_rng(seed)
        groups = [po.norm_mallows(g, M, 0.2, central_vote=rng.permutation(M), seed=seed + i)
                  for i, g in enumerate((250, 150, 100))]
        return np.vstack(groups)
    if name == "urn":
        return po.urn(N, M, 0.1, seed=seed)
    return po.impartial(N, M, seed=seed)


def scores(ballots, w, m, K, k):
    # first-place, limited-vote (top K), block-vote (top k) and borda scores; on a ballot of
    # length L, unranked candidates share the borda points of positions L+1, ..., m
    sc = {r: np.zeros(m) for r in ("sntv", "limited", "block", "kborda")}
    for b, wi in zip(ballots, w):
        b = list(b)
        sc["sntv"][b[0]] += wi
        sc["limited"][b[:K]] += wi
        sc["block"][b[:k]] += wi
        L = len(b)
        pts = np.full(m, (m - L - 1) / 2)
        pts[b] = m - 1 - np.arange(L)
        sc["kborda"] += wi * pts
    return sc


def top_k(s, k, rng):
    return np.lexsort((rng.random(len(s)), -s))[:k]


def analyze(ballots, w, m, k, K, seed):
    rng = np.random.default_rng(seed)
    V, C = unfold(ballots, w, m)
    out = {"fit": agreement(ballots, w, V, C)}
    sc = scores(ballots, w, m, K, k)
    won = {r: top_k(s, k, rng) for r, s in sc.items()}
    won["random_committee"] = rng.choice(m, size=k, replace=False)
    center = (w[:, None] * V).sum(0) / w.sum()
    dist_c = np.linalg.norm(C - center, axis=1)
    spread_all = pdist(C).mean()
    for r, wn in won.items():
        out[f"{r}_dist"] = dist_c[wn].mean() / dist_c.mean()
        out[f"{r}_spread"] = pdist(C[wn]).mean() / spread_all if k > 1 else np.nan
        # centrality: for each winner, the share of the other candidates closer to the center
        out[f"{r}_central"] = np.mean([(dist_c < dist_c[j]).sum() / (m - 1) for j in wn])
    near = np.argmin(((V[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1)
    cell = np.bincount(near, weights=w, minlength=m)
    out["sntv_voronoi"] = spearmanr(sc["sntv"], cell)[0]
    if m >= 30:
        dens_v = gaussian_kde(V.T, weights=w)(C.T)
        dens_c = gaussian_kde(C.T)(C.T)
        out["sntv_ratio"] = spearmanr(sc["sntv"], dens_v / dens_c)[0]
    out["map"] = {"V": V, "C": C, "w": w, **{f"won_{r}": wn for r, wn in won.items()}}
    return out


def unique_ballots(B):
    u, cnt = np.unique(np.asarray(B), axis=0, return_counts=True)
    return [list(b) for b in u], cnt.astype(float)


def culture_trial(args):
    name, t = args
    seed = 1000 * CULTURES.index(name) + t
    profile = np.asarray(sample_culture(name, seed))
    ballots, w = unique_ballots(profile)
    out = analyze(ballots, w, M, K_SEATS, 5, seed)
    if name == "mallows_mix":
        # seat share of the largest group (half of the voters): winners it ranks highest on average
        pos = np.argsort(profile, axis=1)
        mean_pos = np.array([pos[a:b].mean(0) for a, b in ((0, 250), (250, 400), (400, 500))])
        for r in RULES:
            out[f"big_seats_{r}"] = np.mean(np.argmin(mean_pos[:, out["map"][f"won_{r}"]], axis=0) == 0)
    if t >= 3:
        del out["map"]
    return name, t, out


def load_scottish(path):
    from votekit.cvr_loaders import load_scottish as load
    prof, seats, cands, party, ward = load(path)
    idx = {c: i for i, c in enumerate(cands)}
    ballots, w = [], []
    for b in prof.ballots:
        r = [idx[next(iter(s))] for s in b.ranking if len(s) == 1 and next(iter(s)) in idx]
        if r:
            ballots.append(r)
            w.append(float(b.weight))
    return ballots, np.array(w), len(cands), seats, [party[c] for c in cands], ward


def scottish_trial(path):
    ballots, w, m, k, parties, ward = load_scottish(path)
    seed = sum(map(ord, os.path.basename(path)))
    out = analyze(ballots, w, m, k, 2, seed)
    # largest party by first-place votes: its first-place share and its seat share under each rule
    fc = scores(ballots, w, m, 2, k)["sntv"]
    names = sorted(set(parties))
    party_fc = {p: fc[[i for i in range(m) if parties[i] == p]].sum() for p in names}
    big = max(party_fc, key=party_fc.get)
    out["big_votes"] = party_fc[big] / w.sum()
    rng = np.random.default_rng(seed)
    for r, s in scores(ballots, w, m, 2, k).items():
        out[f"big_seats_{r}"] = np.mean([parties[i] == big for i in top_k(s, k, rng)])
    # is each candidate's nearest candidate in the map from the same party, against chance
    C = out["map"]["C"]
    D = np.linalg.norm(C[:, None] - C[None], axis=-1) + np.diag(np.full(m, np.inf))
    same, chance = [], []
    for i in range(m):
        mates = sum(parties[j] == parties[i] for j in range(m)) - 1
        if mates > 0 and parties[i] != "Independent (Ind)":
            same.append(parties[int(np.argmin(D[i]))] == parties[i])
            chance.append(mates / (m - 1))
    out["copartisan"], out["copartisan_chance"], out["copartisan_n"] = np.sum(same), np.sum(chance), len(same)
    out["m"], out["k"], out["year"] = m, k, int(re.search(r"_(20\d\d)_", os.path.basename(path)).group(1))
    out["map"]["parties"] = np.array(parties)
    out["map"]["name"] = f"{os.path.basename(path)[:-4]}: {ward}"
    if m < 10:
        del out["map"]
    return os.path.basename(path), out


def run_cultures(pool):
    res, maps = {"cultures": np.array(CULTURES), "rules": np.array(RULES)}, {}
    rows = pool.map(culture_trial, [(c, t) for c in CULTURES for t in range(TRIALS)], chunksize=2)
    for c in CULTURES:
        block = sorted([(t, o) for name, t, o in rows if name == c], key=lambda x: x[0])
        for key in block[0][1]:
            if key != "map":
                res[f"{c}_{key}"] = np.array([o[key] for _, o in block])
        for t, o in block[:3]:
            for key, val in o["map"].items():
                maps[f"{c}_{t}_{key}"] = val
    np.savez_compressed(os.path.join(HERE, "data", "cultures.npz"), **res)
    np.savez_compressed(os.path.join(HERE, "data", "maps.npz"), **maps)


def run_scottish(pool):
    if not os.path.isdir(SCOT):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/mggg/scot-elex", SCOT], check=True)
    files = sorted(glob.glob(os.path.join(SCOT, "3_seats", "*.csv")) + glob.glob(os.path.join(SCOT, "4_seats", "*.csv")))
    scot = pool.map(scottish_trial, files, chunksize=4)
    res, maps = {"files": np.array([f for f, _ in scot])}, {}
    for key in scot[0][1]:
        if key != "map":
            res[key] = np.array([o[key] for _, o in scot])
    for f, o in scot:
        for key, val in o.get("map", {}).items():
            maps[f"{f[:-4]}_{key}"] = val
    np.savez_compressed(os.path.join(HERE, "data", "scottish.npz"), **res)
    np.savez_compressed(os.path.join(HERE, "data", "scottish_maps.npz"), **maps)


def run():
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with Pool() as pool:
        run_cultures(pool)
        run_scottish(pool)


if __name__ == "__main__":
    run()
