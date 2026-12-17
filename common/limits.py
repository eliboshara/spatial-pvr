# limits as m -> infinity of the normalized expected score (m/n) v_m(x) of a candidate at distance r
# from the center, for voters uniform on the unit disc and candidates uniform or gaussian conditioned
# on the disc (the setting of figures 4 and 5). each rule's weights sum to one, so the score of the
# average candidate is one.
#   sntv and k-approval with a fixed k: p_v / p_c (theorem 4.3, proposition 4.6(i))
#   k-approval with k = alpha m: (1 / alpha) nu(phat(x, z) < alpha) (proposition 4.6(ii))
#   borda: 2 beta(x) = 2 E[1 - phat(x, Z)], which is exact for every m (proposition 3.1)
#   random committee: the rule with equal weights, so every candidate scores exactly one
# here phat(x, z) = mu(B(z, |z - x|)). since mu is radial, mu(B(z, r)) depends only on |z| and r; it is
# tabulated once as F(rho, r) by integrating the candidate density over circles about the origin.
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from common.elections import candidate_density

ALPHA = 0.1


def ball_mass_table(cand, n_rho=401, n_r=801, n_s=6000):
    # F[i, j] = mu(B(z, r_j)) for |z| = rho_i: the circle of radius s about the origin lies in B(z, r)
    # along an arc of length 2 s acos((s^2 + rho^2 - r^2) / (2 s rho))
    rho, r = np.linspace(0, 1, n_rho), np.linspace(0, 2, n_r)
    s = (np.arange(n_s) + 0.5) / n_s
    w = candidate_density(s, cand) / n_s
    F = np.empty((n_rho, n_r))
    for i, p in enumerate(rho):
        if p == 0:
            arc = 2 * np.pi * s[None, :] * (s[None, :] < r[:, None])
        else:
            c = (s[None, :] ** 2 + p ** 2 - r[:, None] ** 2) / (2 * s[None, :] * p)
            arc = 2 * s[None, :] * np.arccos(np.clip(c, -1, 1))
        F[i] = arc @ w
    return RegularGridInterpolator((rho, r), np.clip(F, 0, 1))


def voter_grid(n_rho=500, n_theta=500):
    # voters uniform on the unit disc, on a polar midpoint grid; candidates sit on the positive axis,
    # so the half disc with angle in [0, pi] suffices
    rho = (np.arange(n_rho) + 0.5) / n_rho
    th = (np.arange(n_theta) + 0.5) / n_theta * np.pi
    R, T = np.meshgrid(rho, th, indexing="ij")
    weight = R / (n_rho * n_theta)  # rho drho dtheta / pi over the half disc sums to one
    return R.ravel(), T.ravel(), weight.ravel()


def limits(cand, radii):
    # limit profiles of every rule at the given distances from the center
    F = ball_mass_table(cand)
    R, T, W = voter_grid()
    W = W / W.sum()
    alpha_share, borda = np.empty(len(radii)), np.empty(len(radii))
    for i, t in enumerate(radii):
        dist = np.sqrt(R ** 2 + t ** 2 - 2 * R * t * np.cos(T))
        phat = F(np.c_[R, np.minimum(dist, 2.0)])
        alpha_share[i] = W @ (phat < ALPHA) / ALPHA
        borda[i] = 2 * W @ (1 - phat)
    local = (1 / np.pi) / candidate_density(radii, cand)
    return {"sntv": local, "kapproval_5": local, "kapproval_m10": alpha_share, "kborda": borda,
            "random_committee": np.ones(len(radii))}

