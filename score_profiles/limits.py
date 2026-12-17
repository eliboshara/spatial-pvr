# limits as m -> infinity of each rule's mean normalized score (the gray bands of figure 4),
# computed by numerical integration in common/limits.py on 201 distances from the center, for
# uniform and gaussian candidates. writes data/limits.npz.
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import limits as lim

RADII = np.linspace(0, 1, 201)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "limits.npz")


def chunk(args):
    cand, radii = args
    return lim.limits(cand, radii)


def run():
    out = {"radii": RADII}
    with Pool() as pool:
        for cand in ("unif", "gauss"):
            parts = pool.map(chunk, [(cand, RADII[i::10]) for i in range(10)])
            for rule in parts[0]:
                vals = np.empty(len(RADII))
                for i, p in enumerate(parts):
                    vals[i::10] = p[rule]
                out[f"{cand}_{rule}"] = vals
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    np.savez_compressed(DATA, **out)


if __name__ == "__main__":
    run()
