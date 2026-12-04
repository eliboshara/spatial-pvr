# checks the committees of run.py against votekit's own elections on all scottish elections:
# sntv, the limited vote with k = 2 and the block vote (votekit's block plurality with a budget of
# 2 and of k ranked candidates), and k-borda with unranked candidates sharing the remaining
# points (votekit's borda with the "average" tie convention, on ballots completed by a final tied
# group of the unranked candidates; votekit otherwise gives unranked candidates no points).
# committees can differ only through ties at the last seat, which are reported separately.
# prints a summary; there is no data.
import glob
import os
import sys

import numpy as np
from votekit import RankBallot, RankProfile
from votekit.cvr_loaders import load_scottish as vk_load
from votekit.elections import SNTV, BlockPlurality, Borda

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from run import SCOT, load_scottish, scores  # noqa: E402


def committee(election):
    return {c for s in election.get_elected() for c in s}


def completed(prof, cands):
    # every ballot followed by one tied group of the candidates it leaves unranked
    out = []
    for b in prof.ballots:
        ranked = [next(iter(s)) for s in b.ranking if len(s) == 1]
        rest = [c for c in cands if c not in ranked]
        out.append(RankBallot(ranking=tuple(frozenset({c}) for c in ranked) + ((frozenset(rest),) if rest else ()),
                              weight=b.weight))
    return RankProfile(ballots=out, candidates=cands, max_ranking_length=len(cands))


def main():
    files = sorted(glob.glob(os.path.join(SCOT, "3_seats", "*.csv")) + glob.glob(os.path.join(SCOT, "4_seats", "*.csv")))
    same = {r: 0 for r in ("sntv", "limited", "block", "kborda")}
    ties = {r: 0 for r in same}
    for f in files:
        prof, k, cands, _, _ = vk_load(f)
        ballots, w, m, _, _, _ = load_scottish(f)
        ours = scores(ballots, w, m, 2, k)
        theirs = {"sntv": SNTV(prof, n_seats=k, tiebreak="random", rng_seed=0),
                  "limited": BlockPlurality(prof, n_seats=k, budget=2, tiebreak="random", rng_seed=0),
                  "block": BlockPlurality(prof, n_seats=k, budget=k, tiebreak="random", rng_seed=0),
                  "kborda": Borda(completed(prof, cands), n_seats=k, scoring_tie_convention="average", tiebreak="random",
                                  rng_seed=0)}
        for r, e in theirs.items():
            s = ours[r]
            cut = np.sort(s)[::-1]
            if cut[k - 1] == cut[k]:
                ties[r] += 1
                continue
            same[r] += committee(e) == {cands[i] for i in np.argsort(-s)[:k]}
    n = len(files)
    for r in same:
        print(f"{r}: {same[r]} of {n - ties[r]} committees agree with votekit ({ties[r]} elections tied at the last seat)")


if __name__ == "__main__":
    main()
