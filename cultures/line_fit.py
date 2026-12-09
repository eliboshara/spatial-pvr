# single-peaked elections fitted on a line (section 5.6). the two-dimensional maps of figure 11
# place the candidates of single-peaked elections along an arc rather than a line. this fits the
# same 100 single-peaked elections of run.py (same seeds) with one-dimensional maps, using the same
# unfolding, and compares the fits with those of the plane in data/cultures.npz. a voter off a
# straight line ranks the candidates on it as the voter's projection onto the line does, so a
# straight axis in the plane fits no better than a line, and the plane improves on a line only by
# bending the axis. writes data/single_peaked_line.npz and prints the median fits.
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from common.unfolding import agreement, unfold
from run import CULTURES, K_SEATS, M, TRIALS, sample_culture, unique_ballots


def trial(t):
    seed = 1000 * CULTURES.index("single_peaked") + t
    ballots, w = unique_ballots(np.asarray(sample_culture("single_peaked", seed)))
    V, C = unfold(ballots, w, M, dim=1)
    return agreement(ballots, w, V, C)


def run():
    with Pool() as pool:
        fit_line = np.array(pool.map(trial, range(TRIALS)))
    np.savez_compressed(os.path.join(HERE, "data", "single_peaked_line.npz"), fit_line=fit_line)


def report():
    line = np.load(os.path.join(HERE, "data", "single_peaked_line.npz"))["fit_line"]
    plane = np.load(os.path.join(HERE, "data", "cultures.npz"))["single_peaked_fit"]
    print(f"single-peaked: median fit on a line {np.median(line):.3f} (range {line.min():.3f}-{line.max():.3f}), "
          f"in the plane {np.median(plane):.3f}; plane better in {np.mean(plane > line):.0%} of elections")


if __name__ == "__main__":
    if not os.path.exists(os.path.join(HERE, "data", "single_peaked_line.npz")):
        run()
    report()
