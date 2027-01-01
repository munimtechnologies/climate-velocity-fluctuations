# Copyright 2027 Munim, Inc.
# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

import fluct as F


def riemann(f, a, b, n=400001):
    x = np.linspace(a, b, n)
    y = f(x)
    return float((y[:-1] + y[1:]).sum() * 0.5 * (x[1] - x[0]))


class TestKernels(unittest.TestCase):
    def test_normalised(self):
        for name in ("gauss", "laplace", "logistic", "bimodal"):
            self.assertAlmostEqual(riemann(F.KERNELS[name][0], -60, 60), 1.0, places=5, msg=name)
        self.assertAlmostEqual(riemann(F.k_uniform, -2, 2), 1.0, places=4)
        # heavy tails: mass beyond |z| = 1e4 is about 2/(pi*1e4) for Cauchy
        self.assertAlmostEqual(riemann(F.k_cauchy, -1e4, 1e4, 4000001), 1.0 - 2.0 / (math.pi * 1e4), places=4)
        self.assertAlmostEqual(riemann(F.k_student3, -1e3, 1e3, 2000001), 1.0, places=4)

    def test_symmetric(self):
        z = np.linspace(0.01, 7, 50)
        for name, (k, _) in F.KERNELS.items():
            self.assertTrue(np.allclose(k(z), k(-z)), name)


class TestIDE(unittest.TestCase):
    def test_gauss_tilt_identity(self):
        # discretised Gaussian kernel: A_c is exactly similar to exp(-c^2/2) A_0 on any grid
        ys, ws, gs = F.grid_union([F.grid_patch(1.0, 40, 0.0), F.grid_patch(0.5, 30, 2.5)])
        a0 = F.log_spectral_radius(F.ide_matrix(F.k_gauss, ys, ws, gs, 0.0))
        for c in (0.3, 0.7, 1.9):
            ac = F.log_spectral_radius(F.ide_matrix(F.k_gauss, ys, ws, gs, c))
            self.assertAlmostEqual(ac, a0 - c * c / 2.0, places=8)

    def test_periodic_rate_consistency(self):
        ys, ws, gs = F.grid_patch(2.0, 60)
        A = F.ide_matrix(F.k_laplace, ys, ws, gs, 0.8, R=3.0)
        self.assertAlmostEqual(F.periodic_rate([A, A, A]), F.log_spectral_radius(A), places=9)

    def test_random_rate_single_matrix(self):
        ys, ws, gs = F.grid_patch(2.0, 60)
        A = F.ide_matrix(F.k_logistic, ys, ws, gs, 0.5, R=2.0)
        est, se = F.random_rate([A], np.zeros(3000, dtype=int), burn=200)
        self.assertAlmostEqual(est, F.log_spectral_radius(A), places=6)

    def test_gg_formula_constant(self):
        sig, w = 1.0, 2.0
        V, th = F.ide_gg_params(sig, w)
        self.assertAlmostEqual(V * w * w / (V + w * w) + sig * sig, V, places=12)
        for c in (0.0, 0.5, 1.0):
            lhs = F.ide_gg_rate(1.0, sig, w, (c / (1.0 - th)) ** 2)
            self.assertAlmostEqual(lhs, 0.5 * math.log(th) - c * c / (2.0 * sig * sig), places=12)
            ys, ws, gs = F.grid_gausshab(w, 600, 20.0)
            num = F.log_spectral_radius(F.ide_matrix(F.k_gauss, ys, ws, gs, c))
            self.assertAlmostEqual(num, lhs, places=5)

    def test_gg_mu2(self):
        th = 0.6
        self.assertAlmostEqual(F.ide_gg_mu2_periodic(th, [0.7, 0.7]), (0.7 / 0.4) ** 2, places=10)
        self.assertAlmostEqual(F.ide_gg_mu2_iid(th, 0.7, 0.0), (0.7 / 0.4) ** 2, places=12)

    def test_jitter_indices(self):
        rng = np.random.default_rng(1)
        idx = F.jitter_indices(10000, rng)
        self.assertEqual(set(np.unique(idx).tolist()), {0, 1, 2})
        # c_t - cbar = sigma_{t+1} - sigma_t has mean ~0, P(0) ~ 1/2
        self.assertLess(abs(np.mean(idx == 1) - 0.5), 0.03)
        self.assertLess(abs(np.mean(idx - 1)), 0.03)

    def test_smallpatch_sandwich(self):
        lo, hi = F.smallpatch_bounds(F.k_laplace, [0.0, 2.0], 0.05, 20.0, [0.0, 2.0])
        self.assertLess(lo, hi)
        parts = [F.grid_patch(0.05, 20, 0.0), F.grid_patch(0.05, 20, 2.0)]
        ys, ws, gs = F.grid_union(parts)
        mats = [F.ide_matrix(F.k_laplace, ys, ws, gs, c, R=20.0) for c in (0.0, 2.0)]
        num = F.periodic_rate(mats)
        self.assertLessEqual(lo, num + 1e-9)
        self.assertLessEqual(num, hi + 1e-9)


class TestRD(unittest.TestCase):
    def test_liouville(self):
        xs, h = F.rd_grid(8.0, 400)
        r = 1.0 - xs * xs
        l0 = F.rd_lambda0(xs, h, 1.0, r)
        self.assertAlmostEqual(l0, 0.0, delta=1e-2)  # continuum value r0 - sqrt(sD) = 0
        # the Liouville shift -c^2/(4D) is exact on the grid up to the shared discretisation of lambda0
        for c in (0.5, 1.0, 1.5):
            lc = F.rd_const_rate(F.rd_operator(xs, h, 1.0, c, r))
            self.assertAlmostEqual(lc - l0, -c * c / 4.0, delta=3e-3)

    def test_lag_constant(self):
        k = 2.0
        self.assertAlmostEqual(F.lag_ms_square(k, 0.8, 1.0, 0.8, 0.5), (0.8 / k) ** 2, places=12)

    def test_periodic_equals_constant(self):
        xs, h = F.rd_grid(6.0, 120)
        r = F.rd_habitat("patch", xs)
        A = F.rd_operator(xs, h, 1.0, 0.5, r)
        self.assertAlmostEqual(F.rd_periodic_rate([A, A], [0.3, 0.7]), F.rd_const_rate(A), places=7)


if __name__ == "__main__":
    unittest.main()
