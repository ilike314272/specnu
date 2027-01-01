"""One-dimensional large-amplitude motion against exact solutions, Mathieu functions, the sinc DVR and
the structure of ammonia."""
import unittest

import numpy as np
from scipy.special import mathieu_a, mathieu_b

from specnu.models import tensorial as tn
from specnu.rovib import dvr, units
from specnu.rovib.large_amplitude import (Umbrella, double_minimum, inversion_constants, inversion_levels,
                                          torsion_constants, torsion_levels)


class Interval(unittest.TestCase):
    def test_box_and_harmonic_oscillator(self):
        lv = inversion_levels(0.0, 2.0, -1.0, 2.0, levels=6)
        np.testing.assert_allclose(lv.energy, 2 * (np.pi * np.arange(1, 7) / 3) ** 2, rtol=1e-12)
        lv = inversion_levels(lambda x: 50 * x * x, 0.5, -4, 4, levels=8, symmetric=True)
        np.testing.assert_allclose(lv.energy, 10 * (np.arange(8) + .5), rtol=1e-11)
        np.testing.assert_array_equal(lv.parity, [1, -1] * 4)
        np.testing.assert_allclose(lv.expectation(lambda x: 50 * x * x), lv.energy / 2, rtol=1e-10)
        np.testing.assert_allclose(lv.matrix(1.0), np.eye(8), atol=1e-11)
        # <v|x|v+1> = sqrt((v + 1)/2) in units of the oscillator length (F/k')^(1/4), k' = 50
        np.testing.assert_allclose(np.abs(np.diag(lv.matrix(lambda x: x), 1)),
                                   np.sqrt(np.arange(1, 8) / 2) * (.5 / 50) ** .25, rtol=1e-10)

    def test_mass_that_depends_on_the_coordinate(self):
        """- d/dx x^2 d/dx on [1, e^2]: psi = x^(-1/2) sin(k pi ln x / 2), E = 1/4 + (k pi/2)^2."""
        lv = inversion_levels(0.0, lambda x: x * x, 1.0, np.exp(2.0), levels=6, n=300)
        np.testing.assert_allclose(lv.energy, .25 + (np.pi * np.arange(1, 7) / 2) ** 2, rtol=1e-6)

    def test_double_minimum_against_the_sinc_dvr(self):
        V = double_minimum(1500.0, .4)
        lv = inversion_levels(V, 8.0, -1.2, 1.2, levels=8)
        x, dx = dvr.sinc_grid(-1.2, 1.2, 241)
        want = np.linalg.eigvalsh(8.0 * dvr.sinc_kinetic(241, dx) + np.diag(V(x)))[:8]
        np.testing.assert_allclose(lv.energy, want, rtol=1e-9)
        even = inversion_levels(V, 8.0, -1.2, 1.2, levels=8, symmetric=True)
        np.testing.assert_allclose(even.energy, lv.energy, rtol=1e-10)
        gaps = lv.splittings()
        self.assertTrue((np.diff(gaps) > 0).all() and 0 < gaps[0] < 5)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            inversion_levels(0.0, 1.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            inversion_levels(0.0, lambda x: x, -1.0, 1.0)
        with self.assertRaises(ValueError):
            inversion_levels(lambda x: x, 1.0, -1.0, 1.0, symmetric=True)
        with self.assertRaises(ValueError):
            inversion_levels(lambda x: np.where(x > 0, np.nan, 1.0), 1.0, -1.0, 1.0)


class Period(unittest.TestCase):
    def test_free_rotor(self):
        for sigma in (0, 1, -1):
            for shift in (0.0, .7, -2.3):
                lv = torsion_levels((0.0,), 5.3, sigma=sigma, shift=shift, levels=5)
                m = 3 * np.arange(-10, 11) + sigma
                np.testing.assert_allclose(lv.energy, np.sort(5.3 * (m - shift) ** 2)[:5], atol=1e-9)

    def test_mathieu(self):
        """F psi'' = (V3/2 (1 - cos 3a) - E) psi is Mathieu's equation in z = 3a/2 + pi/2 with
        characteristic values 4 (E - V3/2)/(9 F) and q = V3/(9 F)."""
        F, V3 = 5.27, 373.0
        q = V3 / (9 * F)

        def energy(a):
            return V3 / 2 + 9 * F / 4 * a
        a = torsion_levels((V3,), F, levels=6, size=15).energy
        want = sorted([mathieu_a(0, q), mathieu_b(2, q), mathieu_a(2, q), mathieu_b(4, q), mathieu_a(4, q),
                       mathieu_b(6, q)])
        np.testing.assert_allclose(a, energy(np.array(want)), rtol=1e-9)
        # the E levels are Mathieu functions of fractional order 2/3, 4/3, ...: between those of the
        # A levels and, at a high barrier, a third of the way down from the edge of the band
        e = torsion_levels((V3,), F, sigma=1, levels=6, size=15).energy
        edges = [(mathieu_a(0, q), mathieu_b(1, q)), (mathieu_a(1, q), mathieu_b(2, q)),
                 (mathieu_a(2, q), mathieu_b(3, q))]
        for x, (lo, up) in zip(e, edges):
            self.assertTrue(energy(lo) < x < energy(up))
        np.testing.assert_allclose(torsion_levels((V3,), F, sigma=-1, levels=6, size=15).energy, e, atol=1e-9)

    def test_high_barrier(self):
        """3 sqrt(V3 F) (v + 1/2) - 9F/8 (2 v^2 + 2 v + 1)/2, and no A-E splitting."""
        F, V3 = 5.0, 50000.0
        a, e = (torsion_levels((V3,), F, sigma=s, levels=4, size=40).energy for s in (0, 1))
        v = np.arange(4)
        np.testing.assert_allclose(a, e, atol=1e-8)
        np.testing.assert_allclose(a, 3 * np.sqrt(V3 * F) * (v + .5) - 9 * F / 16 * (2 * v * v + 2 * v + 1),
                                   atol=1.0)

    def test_variable_mass_against_the_interval(self):
        """The odd A levels vanish at 0 and pi/3, so they are levels of that interval."""
        def F(a):
            return 5 * (1 + .2 * np.cos(3 * a))

        def V(a):
            return 200 * (1 - np.cos(3 * a)) + 15 * (1 - np.cos(6 * a))
        want = inversion_levels(V, F, 0.0, np.pi / 3, levels=3).energy
        lv = torsion_levels(V, F, levels=8, size=20)
        odd = np.abs(lv.functions + lv.functions[np.r_[0, len(lv.x) - 1:0:-1]]).max(0) < 1e-8
        np.testing.assert_allclose(lv.energy[odd][:3], want, rtol=1e-9)
        with self.assertRaises(ValueError):
            torsion_levels(lambda a: np.cos(a), 5.0)


class Molecules(unittest.TestCase):
    def test_ammonia(self):
        """Two parameters describe the five lowest inversion levels of NH3 to 1 % (0.79, 932.4, 968.1,
        1597 and 1882 cm-1) and place those of ND3 (745.6 and 749.1)."""
        V = double_minimum(1950.7, np.radians(23.13))
        e = Umbrella(1.0156).levels(V).energy
        e = e - e[0]
        np.testing.assert_allclose(e[2:6], [932.4, 968.1, 1597.0, 1882.0], rtol=.02)
        self.assertAlmostEqual(e[1], .79, delta=.08)
        d = Umbrella(1.0156, "N", "D").levels(V).energy
        np.testing.assert_allclose(d[2:4] - d[0], [745.6, 749.1], rtol=.02)
        self.assertLess(d[1] - d[0], .06)
        c = inversion_constants(Umbrella(1.0156), V)
        self.assertAlmostEqual(c["B"], 9.94, delta=.1)
        self.assertAlmostEqual(c["C"], 6.23, delta=.15)
        self.assertLess(c["invJ"], 0)           # the (J, K) splittings fall with J(J+1) and rise
        self.assertGreater(c["invK"], 0)        # with K^2, as in the microwave spectrum
        up = inversion_constants(Umbrella(1.0156), V, pair=1)
        self.assertAlmostEqual(up["inv0"], e[3] - e[2], places=8)
        self.assertAlmostEqual(up["G"], (e[3] + e[2]) / 2, places=8)

    def test_kinetic_energy_of_the_umbrella(self):
        """I(beta) from the velocities of the four atoms, with the centre of mass at rest."""
        m = np.array([units.mass("N")] + [units.mass("H")] * 3)

        def atoms(b):
            p = 2 * np.pi * np.arange(3) / 3
            x = np.vstack([[0, 0, 1.01 * np.sin(b)],
                           np.column_stack([1.01 * np.cos(b) * np.cos(p), 1.01 * np.cos(b) * np.sin(p), 0 * p])])
            return x - m @ x / m.sum()
        u = Umbrella(1.01)
        for b in (0.0, .3, .9):
            v = (atoms(b + 1e-5) - atoms(b - 1e-5)) / 2e-5
            self.assertAlmostEqual(units.F / (m @ (v ** 2).sum(1)) / u.F(b), 1, places=8)
            x = atoms(b)
            self.assertAlmostEqual(units.F / (m @ (x[:, 0] ** 2 + x[:, 2] ** 2)) / u.B(b), 1, places=10)
            self.assertAlmostEqual(units.F / (m @ (x[:, 0] ** 2 + x[:, 1] ** 2)) / u.C(b), 1, places=10)

    def test_rho_axis_system(self):
        """Both axis systems give one Hamiltonian: the full matrix in |K> exp(i m alpha), in the
        principal axes with rho_a and rho_b, and along rho with Dab."""
        A, B, C, angle, F0 = 1.9, .36, .31, 28.0, 5.3
        k = torsion_constants(A, B, C, angle, F0=F0)
        u = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        rho = u[0] * A / F0, u[1] * B / F0
        self.assertAlmostEqual(np.hypot(*rho), k["rho"])
        J, m = 3, 3 * np.arange(-8, 9) + 1
        Jb, Jc, Ja = tn.jmat(J)
        one, p, cos = np.eye(2 * J + 1), np.diag(m).astype(complex), np.eye(len(m), k=1) / 2
        cos = np.kron(one, cos + cos.T)
        V = 200 * (np.eye(len(cos)) - cos)

        def torsion(ra, rb):
            q = np.kron(one, p) - np.kron(ra * Ja + rb * Jb, np.eye(len(m)))
            return k["F"] * q @ q
        principal = np.kron(A * Ja @ Ja + B * Jb @ Jb + C * Jc @ Jc, np.eye(len(m))) + torsion(*rho) + V
        along = np.kron(k["A"] * Ja @ Ja + k["B"] * Jb @ Jb + k["C"] * Jc @ Jc
                        + k["Dab"] * (Ja @ Jb + Jb @ Ja), np.eye(len(m))) + torsion(k["rho"], 0) + V
        np.testing.assert_allclose(np.linalg.eigvalsh(principal), np.linalg.eigvalsh(along), atol=1e-9)

    def test_a_linear_arrangement(self):
        """Top axis along a: rho = A/F0 = I_top/I_a, and no rotation of the axes."""
        k = torsion_constants(2.0, .3, .28, 0.0, inertia=units.F / 8.0)
        self.assertAlmostEqual(k["rho"], .25)
        self.assertAlmostEqual(k["F"], 8.0 / .75)
        self.assertEqual((k["A"], k["B"], k["C"]), (2.0, .3, .28))
        self.assertAlmostEqual(k["Dab"], 0)
        with self.assertRaises(ValueError):
            torsion_constants(2.0, .3, .28, 0.0)
        with self.assertRaises(ValueError):
            torsion_constants(9.0, .3, .28, 0.0, F0=8.0)


if __name__ == "__main__":
    unittest.main()
