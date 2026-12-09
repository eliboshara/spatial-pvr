# fitting voters and candidates to points in the plane from rankings alone (an unfolding).
# a ballot ranks some or all candidates; ranked candidates are preferred to unranked ones, and
# unranked candidates are not compared with each other. we look for voter points v_i and
# candidate points c_j such that each voter is closer to the candidates they prefer, by
# minimizing the logistic loss of every preference between consecutive candidates on a ballot
# (and between the last ranked candidate and each unranked one),
#     (1/W) sum_i w_i sum_(a over b) log(1 + exp(g (|v_i - c_a|^2 - |v_i - c_b|^2)))
#         + lam (1/W) sum_i w_i |v_i|^2,
# where identical ballots share a point, with the number of voters casting them as their weight
# w_i (W is the total; appendix b.11 writes kappa for g and gamma for lam = penalty = 0.05).
# the candidates are centered and scaled to unit root mean square, which rules out the
# degenerate fits in which all candidates collapse to one point, and the scale g of the loss (the
# sharpness factor) is fitted too (between 0.1 and 1000). the fit starts from classical multidimensional
# scaling of the candidates by the mean difference of their positions on the ballots, with each
# voter at the mean of their top three candidates, and runs l-bfgs.
import numpy as np
from scipy.optimize import minimize


def ballot_pairs(ballots, m):
    # voter, preferred and less preferred candidate for every constraint of the loss
    I, A, B = [], [], []
    for i, b in enumerate(ballots):
        b = list(b)
        rest = np.setdiff1d(np.arange(m), b)
        I += [i] * (len(b) - 1 + len(rest))
        A += b[:-1] + [b[-1]] * len(rest)
        B += b[1:] + list(rest)
    return np.array(I), np.array(A), np.array(B)


def positions(ballots, m):
    # position of every candidate on every ballot, unranked candidates sharing the mean of the rest
    P = np.empty((len(ballots), m))
    for i, b in enumerate(ballots):
        P[i] = (len(b) + 1 + m) / 2 - 1
        P[i, list(b)] = np.arange(len(b))
    return P


def classical_mds(D, dim=2):
    n = len(D)
    J = np.eye(n) - 1 / n
    G = -0.5 * J @ (D ** 2) @ J
    val, vec = np.linalg.eigh(G)
    idx = np.argsort(val)[::-1][:dim]
    return vec[:, idx] * np.sqrt(np.maximum(val[idx], 1e-12))


def unfold(ballots, weights, m, dim=2, penalty=0.05, maxiter=3000):
    ballots = [list(b) for b in ballots]
    w = np.asarray(weights, float)
    n, W = len(ballots), w.sum()
    I, A, B = ballot_pairs(ballots, m)
    wp = w[I]
    P = positions(ballots, m)
    D = (w[:, None, None] * np.abs(P[:, :, None] - P[:, None, :])).sum(0) / W
    C0 = classical_mds(D, dim)
    C0 -= C0.mean(0)
    C0 /= np.sqrt((C0 ** 2).sum(1).mean() + 1e-12)
    V0 = np.array([C0[b[:3]].mean(0) for b in ballots])

    def unpack(theta):
        V = theta[:n * dim].reshape(n, dim)
        Cc = theta[n * dim:(n + m) * dim].reshape(m, dim)
        Cc = Cc - Cc.mean(0)
        s = np.sqrt((Cc ** 2).sum(1).mean())
        return V, Cc, s, Cc / s, np.exp(theta[-1])

    def loss(theta):
        V, Cc, s, C, g = unpack(theta)
        da = V[I] - C[A]
        db = V[I] - C[B]
        delta = g * ((da ** 2).sum(1) - (db ** 2).sum(1))
        L = (wp * np.logaddexp(0, delta)).sum() / W + penalty * (w * (V ** 2).sum(1)).sum() / W
        q = wp * 0.5 * (1 + np.tanh(0.5 * delta)) / W
        gV = np.zeros((n, dim))
        gC = np.zeros((m, dim))
        # d delta / dV = 2 g (c_b - c_a), d delta / dc_a = -2 g (v - c_a), d delta / dc_b = 2 g (v - c_b)
        for k in range(dim):
            gV[:, k] = np.bincount(I, weights=q * g * 2 * (C[B, k] - C[A, k]), minlength=n)
            gC[:, k] = (np.bincount(A, weights=-q * g * 2 * da[:, k], minlength=m)
                        + np.bincount(B, weights=q * g * 2 * db[:, k], minlength=m))
        gV += penalty * 2 * w[:, None] * V / W
        # through the centering and the scaling C = Cc / s
        gCc = gC / s - Cc * (gC * Cc).sum() / (m * s ** 3)
        return L, np.concatenate([gV.ravel(), (gCc - gCc.mean(0)).ravel(), [(q * delta).sum()]])

    theta0 = np.concatenate([V0.ravel(), C0.ravel(), [np.log(5.0)]])
    bounds = [(None, None)] * (len(theta0) - 1) + [(np.log(0.1), np.log(1000.0))]
    res = minimize(loss, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter, "maxcor": 30})
    V, _, _, C, _ = unpack(res.x)
    return V, C


def agreement(ballots, weights, V, C):
    # share of the preferences on the ballots (all ranked pairs, and ranked over unranked) that the
    # fitted points reproduce, weighted by the number of voters casting each ballot
    m = len(C)
    w = np.asarray(weights, float)
    agree = total = 0.0
    for b, wi, v in zip(ballots, w, V):
        d = ((C - v) ** 2).sum(1)
        b = list(b)
        rest = np.setdiff1d(np.arange(m), b)
        db = d[b]
        good = (db[:, None] < db[None, :])[np.triu_indices(len(b), 1)].sum()
        good += (db[:, None] < d[rest][None, :]).sum()
        cnt = len(b) * (len(b) - 1) / 2 + len(b) * len(rest)
        agree += wi * good
        total += wi * cnt
    return agree / total
