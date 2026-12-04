# voter and candidate distributions beyond the unit disc, for the experiments in several
# dimensions and with voters and candidates that agree or clash.
# every distribution samples points (sample), evaluates its density (density), and, for the
# centrally symmetric ones used along rays, returns how far a ray from the center stays in
# its support (reach; for unbounded ones, a multiple of the standard deviation along the ray).
import numpy as np
from scipy.special import gammaln


class Gaussian:
    # centered gaussian with covariance diag(scales^2)
    def __init__(self, scales):
        self.s = np.asarray(scales, float)
        self.d = len(self.s)

    def sample(self, n, rng):
        return rng.normal(size=(n, self.d)) * self.s

    def density(self, x):
        z = x / self.s
        return np.exp(-0.5 * (z ** 2).sum(-1)) / ((2 * np.pi) ** (self.d / 2) * np.prod(self.s))

    def reach(self, u, sd=2.5):
        return sd * np.sqrt(((u * self.s) ** 2).sum())


class Mixture:
    # mixture of isotropic gaussians with the given weights, means and standard deviations
    def __init__(self, weights, means, sds):
        self.w = np.asarray(weights, float) / np.sum(weights)
        self.mu = np.asarray(means, float)
        self.sd = np.broadcast_to(np.asarray(sds, float), self.w.shape)
        self.d = self.mu.shape[1]

    def sample(self, n, rng):
        comp = rng.choice(len(self.w), size=n, p=self.w)
        return self.mu[comp] + rng.normal(size=(n, self.d)) * self.sd[comp, None]

    def density(self, x):
        out = 0.0
        for w, mu, sd in zip(self.w, self.mu, self.sd):
            z2 = (((x - mu) / sd) ** 2).sum(-1)
            out = out + w * np.exp(-0.5 * z2) / ((2 * np.pi) ** (self.d / 2) * sd ** self.d)
        return out


class StudentT:
    # isotropic multivariate t with df degrees of freedom and scale s
    def __init__(self, d, df, s):
        self.d, self.df, self.s = d, df, s

    def sample(self, n, rng):
        g = rng.chisquare(self.df, size=n) / self.df
        return rng.normal(size=(n, self.d)) * self.s / np.sqrt(g)[:, None]

    def density(self, x):
        d, df = self.d, self.df
        q = (x ** 2).sum(-1) / self.s ** 2
        logc = gammaln((df + d) / 2) - gammaln(df / 2) - 0.5 * d * np.log(df * np.pi) - d * np.log(self.s)
        return np.exp(logc - 0.5 * (df + d) * np.log1p(q / df))


class Ball:
    # uniform on the euclidean ball of the given radius, or on the shell between two radii
    def __init__(self, d, radius=1.0, inner=0.0):
        self.d, self.R, self.r0 = d, radius, inner
        self.vol = np.pi ** (d / 2) / np.exp(gammaln(d / 2 + 1)) * (radius ** d - inner ** d)

    def sample(self, n, rng):
        g = rng.normal(size=(n, self.d))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        r = (self.r0 ** self.d + rng.random(n) * (self.R ** self.d - self.r0 ** self.d)) ** (1 / self.d)
        return g * r[:, None]

    def density(self, x):
        r = np.linalg.norm(x, axis=-1)
        return np.where((r <= self.R) & (r >= self.r0), 1 / self.vol, 0.0)

    def reach(self, u):
        return self.R


class Ellipse:
    # uniform on the ellipse with semi-axes a and b
    def __init__(self, a, b):
        self.a, self.b, self.d = a, b, 2

    def sample(self, n, rng):
        return Ball(2).sample(n, rng) * np.array([self.a, self.b])

    def density(self, x):
        inside = (x[..., 0] / self.a) ** 2 + (x[..., 1] / self.b) ** 2 <= 1
        return np.where(inside, 1 / (np.pi * self.a * self.b), 0.0)

    def reach(self, u):
        return 1 / np.sqrt((u[0] / self.a) ** 2 + (u[1] / self.b) ** 2)


class Polytope:
    # uniform on {x : |<x, a_i>| <= 1 for all rows a_i}, sampled by rejection from a box
    def __init__(self, normals, box):
        self.A = np.asarray(normals, float)
        self.box = np.asarray(box, float)
        self.d = self.A.shape[1]

    def inside(self, x):
        return (np.abs(x @ self.A.T) <= 1 + 1e-12).all(-1)

    def sample(self, n, rng):
        out, tot = [], 0
        while tot < n:
            P = rng.uniform(-1, 1, size=(2 * n + 16, self.d)) * self.box
            P = P[self.inside(P)]
            out.append(P)
            tot += len(P)
        return np.concatenate(out)[:n]

    def reach(self, u):
        return 1 / np.abs(self.A @ u).max()


def cube(d):
    return Polytope(np.eye(d), np.ones(d))


def hexagon():
    # regular hexagon with circumradius 1 and two vertices on the horizontal axis
    angles = np.pi / 6 + np.pi / 3 * np.arange(3)
    return Polytope(np.c_[np.cos(angles), np.sin(angles)] / (np.sqrt(3) / 2), [1, np.sqrt(3) / 2])


def diamond():
    # the unit ball of the city-block norm in the plane
    return Polytope([[1, 1], [1, -1]], [1, 1])


class TwoDiscs:
    # uniform on two discs of radius r centered at (-c, 0) and (c, 0)
    def __init__(self, c, r):
        self.c, self.r, self.d = c, r, 2

    def sample(self, n, rng):
        P = Ball(2, self.r).sample(n, rng)
        P[:, 0] += np.where(rng.random(n) < 0.5, -self.c, self.c)
        return P

    def reach(self, u):
        # farthest point of the union along the ray through u
        return abs(u[0]) * self.c + np.sqrt(self.r ** 2 - (u[1] * self.c) ** 2) if abs(u[1] * self.c) < self.r else 0.0
