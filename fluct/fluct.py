# Copyright 2027 Munim, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Growth rates of populations in a moving habitat whose speed fluctuates.

Habitat frame, yearly model (integrodifference equation, IDE):
    n_{t+1}(x) = R * int k(x - y + c_t) g(y) n_t(y) dy           (A_c, see ide_matrix)
Habitat frame, diffusion model (reaction-diffusion, RD):
    U_t = D U_xx + c(t) U_x + r(x) U      on (-L, L), Dirichlet   (rd_operator)

Theory: THEORY-FLUCT-2027-01-01.md. Plan and predictions: PLAN-FLUCTCHECK-2027-01-01.md.
"""
import math

import numpy as np

SQRT2PI = math.sqrt(2.0 * math.pi)


# ----------------------------------------------------------------------------- kernels
def k_gauss(z, s=1.0):
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * (z / s) ** 2) / (s * SQRT2PI)


def k_laplace(z, s=1.0):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.abs(z) / s) / (2.0 * s)


def k_logistic(z, s=1.0):
    a = np.abs(np.asarray(z, dtype=float)) / s
    e = np.exp(-a)
    return e / (s * (1.0 + e) ** 2)


def k_uniform(z, s=1.0):
    z = np.asarray(z, dtype=float)
    return np.where(np.abs(z) <= s, 0.5 / s, 0.0)


def k_student(z, nu=1.0, s=1.0):
    u = np.asarray(z, dtype=float) / s
    c = math.gamma((nu + 1.0) / 2.0) / (math.sqrt(nu * math.pi) * math.gamma(nu / 2.0))
    return c * (1.0 + u * u / nu) ** (-(nu + 1.0) / 2.0) / s


def k_cauchy(z):
    return k_student(z, 1.0)


def k_student3(z):
    return k_student(z, 3.0)


def k_bimodal(z, a=2.0, s=0.3):
    z = np.asarray(z, dtype=float)
    return 0.5 * (k_gauss(z - a, s) + k_gauss(z + a, s))


# name -> (function, is_log_concave)
KERNELS = {
    "gauss": (k_gauss, True),
    "laplace": (k_laplace, True),
    "logistic": (k_logistic, True),
    "uniform": (k_uniform, True),
    "cauchy": (k_cauchy, False),
    "student3": (k_student3, False),
    "bimodal": (k_bimodal, False),
}


# ----------------------------------------------------------------------------- habitats (IDE grids)
def grid_patch(width, n, center=0.0):
    dx = width / n
    ys = center - width / 2.0 + (np.arange(n) + 0.5) * dx
    return ys, np.full(n, dx), np.ones(n)


def grid_union(parts):
    ys = np.concatenate([p[0] for p in parts])
    ws = np.concatenate([p[1] for p in parts])
    gs = np.concatenate([p[2] for p in parts])
    return ys, ws, gs


def grid_gausshab(w, n, half):
    dx = 2.0 * half / n
    ys = -half + (np.arange(n) + 0.5) * dx
    return ys, np.full(n, dx), np.exp(-ys * ys / (2.0 * w * w))


def grid_tent(w, n):
    dx = 2.0 * w / n
    ys = -w + (np.arange(n) + 0.5) * dx
    return ys, np.full(n, dx), np.maximum(0.0, 1.0 - np.abs(ys) / w)


def make_habitat(spec, n, room=0.0):
    """spec: dict with 'kind' in patch|gauss|tent|twopatch. Returns (ys, ws, gs, is_log_concave)."""
    kind = spec["kind"]
    if kind == "patch":
        ys, ws, gs = grid_patch(spec["w"], n)
        return ys, ws, gs, True
    if kind == "gauss":
        half = 6.0 * spec["w"] + room
        ys, ws, gs = grid_gausshab(spec["w"], n, half)
        return ys, ws, gs, True
    if kind == "tent":
        ys, ws, gs = grid_tent(spec["w"], n)
        return ys, ws, gs, True
    if kind == "twopatch":
        half_n = max(2, n // 2)
        ys, ws, gs = grid_union([grid_patch(spec["h"], half_n, 0.0),
                                 grid_patch(spec["h"], half_n, spec["d"])])
        return ys, ws, gs, False
    raise ValueError(kind)


def ide_matrix(kern, ys, ws, gs, c, R=1.0):
    """Matrix of A_c: entry (i, j) = R k(y_i - y_j + c) g(y_j) dy_j (midpoint rule)."""
    Z = ys[:, None] - ys[None, :] + c
    return R * kern(Z) * (gs * ws)[None, :]


# ----------------------------------------------------------------------------- rates
def log_spectral_radius(M):
    ev = np.linalg.eigvals(M)
    r = float(np.max(np.abs(ev)))
    return math.log(r) if r > 0.0 else -math.inf


def periodic_rate(mats, zero_tol=None):
    """(1/p) log rho(M_{p-1} ... M_0): mats[0] acts first.
    zero_tol (only for compactly supported kernels): a scaled product with spectral radius below it
    is treated as nilpotent (rate -inf)."""
    n = mats[0].shape[0]
    P = np.eye(n)
    logscale = 0.0
    for M in mats:
        P = M @ P
        s = float(np.max(np.abs(P)))
        if not s > 0.0:
            return -math.inf
        P = P / s
        logscale += math.log(s)
    lr = log_spectral_radius(P)
    if lr == -math.inf or (zero_tol is not None and lr < math.log(zero_tol)):
        return -math.inf
    return (logscale + lr) / len(mats)


def random_rate(mats, index_seq, burn=200, batches=20):
    """Lyapunov exponent along a given index sequence (power iteration, L1 normalisation).
    Returns (estimate, standard error from batch means)."""
    n = mats[0].shape[0]
    v = np.ones(n) / n
    logs = []
    for t, i in enumerate(index_seq):
        v = mats[int(i)] @ v
        s = float(v.sum())
        if not s > 0.0:
            return -math.inf, 0.0
        v = v / s
        if t >= burn:
            logs.append(math.log(s))
    arr = np.asarray(logs)
    m = len(arr) // batches
    bm = arr[: m * batches].reshape(batches, m).mean(axis=1)
    return float(arr.mean()), float(bm.std(ddof=1) / math.sqrt(batches))


def jitter_indices(T, rng):
    """Bouhours-Lewis jitter: sigma_t i.i.d. +-J, c_t = cbar + sigma_{t+1} - sigma_t.
    Returns indices into [cbar - 2J, cbar, cbar + 2J]."""
    sig = rng.choice(np.array([-1, 1]), size=T + 1)
    d = sig[1:] - sig[:-1]           # in {-2, 0, 2}
    return (d // 2 + 1).astype(int)  # in {0, 1, 2}


# ----------------------------------------------------------------------------- diffusion (RD)
def rd_grid(Lbox, n):
    h = 2.0 * Lbox / (n + 1)
    xs = -Lbox + h * np.arange(1, n + 1)
    return xs, h


def rd_operator(xs, h, D, c, r):
    n = len(xs)
    A = np.zeros((n, n))
    i = np.arange(n)
    A[i, i] = -2.0 * D / h ** 2 + r
    A[i[:-1], i[:-1] + 1] = D / h ** 2 + c / (2.0 * h)
    A[i[1:], i[1:] - 1] = D / h ** 2 - c / (2.0 * h)
    return A


def rd_const_rate(A):
    return float(np.max(np.linalg.eigvals(A).real))


def rd_lambda0(xs, h, D, r):
    A = rd_operator(xs, h, D, 0.0, r)
    return float(np.max(np.linalg.eigvalsh(A)))


def rd_periodic_rate(ops, taus):
    from scipy.linalg import expm
    n = ops[0].shape[0]
    P = np.eye(n)
    logscale = 0.0
    for A, tau in zip(ops, taus):
        P = expm(tau * A) @ P
        s = float(np.max(np.abs(P)))
        P = P / s
        logscale += math.log(s)
    return (logscale + log_spectral_radius(P)) / float(sum(taus))


def rd_habitat(kind, xs):
    if kind == "patch":
        return np.where(np.abs(xs) < 1.0, 1.0, -1.0)
    if kind == "twopatch":
        return np.where((np.abs(xs - 1.5) < 0.5) | (np.abs(xs + 1.5) < 0.5), 2.0, -1.0)
    if kind == "gaussq":
        return 1.0 - xs * xs
    if kind == "asym":
        return np.where(xs < 0.0, 1.0 - xs * xs, 1.0 - 4.0 * xs * xs)
    raise ValueError(kind)


# ----------------------------------------------------------------------------- exact Gaussian formulas
def lag_ms_square(kappa, c1, t1, c2, t2, iters=600):
    """Time-mean of ell^2 on the periodic orbit of ell' = -kappa ell - c(t),
    c = c1 on [0, t1), c2 on [t1, t1 + t2). Closed form per segment."""
    def seg(l0, c, t):
        linf = -c / kappa
        e1 = math.exp(-kappa * t)
        d = l0 - linf
        integral = (linf * linf * t + 2.0 * linf * d * (1.0 - e1) / kappa
                    + d * d * (1.0 - e1 * e1) / (2.0 * kappa))
        return linf + d * e1, integral
    l = 0.0
    for _ in range(iters):
        l, _ = seg(l, c1, t1)
        l, _ = seg(l, c2, t2)
    l1, i1 = seg(l, c1, t1)
    _, i2 = seg(l1, c2, t2)
    return (i1 + i2) / (t1 + t2)


def rd_gauss_rate(r0, s, D, mean_ell2):
    return r0 - math.sqrt(s * D) - s * mean_ell2


def ide_gg_params(sig, w):
    V = (sig ** 2 + math.sqrt(sig ** 4 + 4.0 * sig ** 2 * w ** 2)) / 2.0
    theta = w ** 2 / (V + w ** 2)
    return V, theta


def ide_gg_rate(R, sig, w, mean_mu2):
    V, th = ide_gg_params(sig, w)
    return math.log(R) + 0.5 * math.log(th) - mean_mu2 / (2.0 * (V + w ** 2))


def ide_gg_mu2_periodic(theta, cs, iters=3000):
    mu = 0.0
    for _ in range(iters):
        for c in cs:
            mu = theta * mu - c
    acc = 0.0
    for c in cs:
        acc += mu * mu
        mu = theta * mu - c
    return acc / len(cs)


def ide_gg_mu2_iid(theta, cbar, var):
    return (cbar / (1.0 - theta)) ** 2 + var / (1.0 - theta ** 2)


def ide_gg_mu2_jitter(theta, cbar, var_sigma):
    return (cbar / (1.0 - theta)) ** 2 + 2.0 * var_sigma / (1.0 + theta)


# ----------------------------------------------------------------------------- certified small-patch bounds
def sym_interval_minmax(kfun, center, h):
    """min/max of a symmetric kernel that is nonincreasing in |z|, over [center-h, center+h]."""
    lo, hi = center - h, center + h
    near = 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))
    far = max(abs(lo), abs(hi))
    return float(kfun(far)), float(kfun(near))


def smallpatch_bounds(kfun, centers, h, R, seq):
    """Lemma S: rigorous (lower, upper) bounds on the periodic growth rate for patches of width h
    centred at `centers` (g = 1 on them), fecundity R, shift sequence seq (seq[0] first)."""
    m = len(centers)
    los, his = [], []
    for c in seq:
        Mlo = np.zeros((m, m))
        Mhi = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                a, b = sym_interval_minmax(kfun, centers[i] - centers[j] + c, h)
                Mlo[i, j], Mhi[i, j] = a, b
        los.append(Mlo)
        his.append(Mhi)
    base = math.log(R * h)
    return base + periodic_rate(los), base + periodic_rate(his)
