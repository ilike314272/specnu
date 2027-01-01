"""Variational diatomic calculations (specnu.rovib): analytic limits, two solvers, line strengths,
Dunham fits, VPT2, the specnu model adapters and a Session."""
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from specnu.core import simulate as core_simulate
from specnu.rovib import (Diatomic, Dunham, ExtendedMorse, Grid, Harmonic, LennardJones, Morse,
                          band_constants, dunham_fit, herman_wallis, native, numerov, partition_function,
                          radial, units, vpt2)
from specnu.rovib import dvr, rotor
from specnu.rovib.models import MODELS, DiatomicMorse, grid_model, morse_constants

CO_MU = 6.85621


class Units(unittest.TestCase):
    def test_constants(self):
        self.assertAlmostEqual(units.F, 16.8576292, places=6)
        self.assertAlmostEqual(units.A_PREFACTOR * 1e7, 3.136189, places=5)
        self.assertAlmostEqual(units.C2, 1.438776877, places=8)
        self.assertAlmostEqual(units.reduced_mass("12C", "16O"), 6.856209, places=5)
        with self.assertRaisesRegex(ValueError, "Unknown isotope"):
            units.mass("Xx")


class DVR(unittest.TestCase):
    def test_derivative_squared_is_kinetic_away_from_the_edges(self):
        n, dx = 201, 0.1
        D, T = dvr.sinc_derivative(n, dx), dvr.sinc_kinetic(n, dx)
        self.assertLess(np.abs(D + D.T).max(), 1e-14)
        mid = slice(90, 111)
        self.assertLess(np.abs((D.T @ D - T)[mid, mid]).max() / T[100, 100], 0.02)

    def test_radial_variant_gives_the_3d_oscillator(self):
        # -chi'' + r^2 chi, l = 0: E = 4n + 3 in units hbar = 1, m = 1/2
        n, dx = 120, 0.06
        T = dvr.radial_kinetic(n, dx)
        r = dx * np.arange(1, n + 1)
        e = np.linalg.eigvalsh(T + np.diag(r * r))[:4]
        np.testing.assert_allclose(e, [3, 7, 11, 15], atol=1e-8)

    def test_legendre_angular_eigenvalues(self):
        _, Th = dvr.legendre_angular(12)
        np.testing.assert_allclose(np.linalg.eigvalsh(Th), [l * (l + 1) for l in range(12)], atol=1e-9)


class MorseAnalytic(unittest.TestCase):
    def test_v1_all_fifty_bound_levels(self):
        """V1: omega 1000, omega x 10, De 25000: E0 = 497.5, spacings 980 and 960, 50 levels."""
        pot = Morse.from_constants(1000.0, 10.0, 6.0, 1.0)     # re far from 0: the full-line Morse
        mol = Diatomic(pot, mu=1.0)
        lv = mol.levels(0, None)
        e = lv.energy[0]
        self.assertEqual(len(e), 50)
        self.assertEqual(pot.constants(1.0)["bound_levels"], 50)
        self.assertAlmostEqual(e[0], 497.5, places=6)
        self.assertAlmostEqual(e[1] - e[0], 980.0, places=6)
        self.assertAlmostEqual(e[2] - e[1], 960.0, places=6)
        np.testing.assert_allclose(e, pot.levels(1.0, np.arange(50)), atol=1e-6)

    def test_harmonic_levels_are_equally_spaced(self):
        mol = Diatomic(Harmonic(5e5, 2.0), mu=1.0)
        e = mol.levels(0, 5).energy[0]
        w = math.sqrt(2 * units.F * 5e5 / 1.0)
        np.testing.assert_allclose(e, w * (np.arange(6) + 0.5), rtol=1e-9)

    def test_rigid_rotor_limit(self):
        """A very stiff harmonic well: E(J) - E(0) = B0 J(J+1) with B0 = Be (1 + 3 Be/omega), the
        vibrational average of 1/r^2 of a harmonic oscillator (alpha_e = -6 Be^2/omega)."""
        mol = Diatomic(Harmonic(1e9, 1.5), mu=10.0)
        lv = mol.levels(6, 0)
        B = units.rotational_constant(10.0, 1.5)
        w = math.sqrt(2 * units.F * 1e9 / 10.0)
        J = np.arange(7)
        got = np.array([lv.E(0, j) for j in J]) - lv.E(0, 0)
        np.testing.assert_allclose(got, B * (1 + 3 * B / w) * J * (J + 1), rtol=1e-7)   # next order ~ (B/w)^2
        self.assertGreater(abs(got[6] / (B * 42) - 1), 1e-5)      # the correction is seen


class CarbonMonoxide(unittest.TestCase):
    """V4: the Morse model of 12C16O."""

    @classmethod
    def setUpClass(cls):
        cls.pot = Morse.from_constants(2169.81, 13.29, 1.1283, CO_MU)
        cls.mol = Diatomic(cls.pot, mu=CO_MU, dipole=[0.112, 3.1])
        cls.lv = cls.mol.levels(40, 4)

    def test_be_and_band_origin(self):
        self.assertAlmostEqual(self.mol.Be, 1.9313, delta=1e-4)
        self.assertAlmostEqual(self.lv.E(1, 0) - self.lv.E(0, 0), 2143.23, places=2)

    def test_numerov_agrees_with_the_dvr(self):
        for v, J in ((0, 0), (3, 0), (2, 17)):
            E, _, chi = self.mol.numerov(v, J, self.lv.E(v, J) + 2.0)
            self.assertLess(abs(E - self.lv.E(v, J)), 1e-6, (v, J))

    def test_numerov_python_and_compiled_sweeps_agree(self):
        if not native.available():
            self.skipTest("the rovibrational kernels are not built")
        q = np.linspace(-3, 40, 500) ** 2 / 50 - 2
        a = numerov._sweep_py(q, 1e-4, 0, 400, 1)
        b = native.numerov_sweep(q, 1e-4, 0, 400, 1)
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=0)
        a = numerov._sweep_py(q, 1e-4, 499, 100, -1)
        b = native.numerov_sweep(q, 1e-4, 499, 100, -1)
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=0)

    def test_convergence_with_the_grid(self):
        coarse = self.mol.levels(10, 4, density=0.6)
        fine = self.mol.levels(10, 4, density=0.25)
        for J in (0, 10):
            np.testing.assert_allclose(self.lv.energy[J], fine.energy[J], atol=1e-6)
            self.assertLess(np.abs(coarse.energy[J] - fine.energy[J]).max(), 1e-2)

    def test_dunham_fit(self):
        c = self.pot.constants(CO_MU)
        fit = dunham_fit(self.lv, 3, 3, jmax=30)
        self.assertAlmostEqual(fit[1, 0], c["we"], delta=1e-3)
        self.assertAlmostEqual(fit[2, 0], -c["wexe"], delta=1e-3)
        self.assertAlmostEqual(fit[0, 1] / c["Be"], 1, delta=1e-4)
        self.assertAlmostEqual(fit[1, 1] / -c["alpha_e"], 1, delta=2e-3)
        self.assertAlmostEqual(fit[0, 2] / -c["De_cent"], 1, delta=2e-3)
        self.assertTrue(all(s >= 0 for s in fit.sigma.values()))
        b0 = band_constants(self.lv, 0, 3, jmax=30)
        self.assertAlmostEqual(b0["B"], c["Be"] - c["alpha_e"] / 2, delta=2e-5)

    def test_honl_london_sum_rule(self):
        """With a constant dipole mu0 and no vibration change, sum over the upper levels of S from one
        level is mu0^2 (2J''+1) when all v' are included (closure)."""
        mol = Diatomic(self.pot, mu=CO_MU, dipole=[1.0])
        lv = mol.levels(6, None)
        for J in (1, 4):
            total = 0.0
            for Ju in (J - 1, J + 1):
                M = radial.moments(lv, J, lv, Ju, mol.dipole)
                total += max(J, Ju) * (M[0] ** 2).sum()
            self.assertAlmostEqual(total / (2 * J + 1), 1.0, places=6)

    def test_lines_einstein_a_and_intensities(self):
        lines = self.mol.lines(self.lv, 296.0)
        self.assertTrue(((lines.v_upper == 1) & (lines.v_lower == 0)).any())      # fundamental
        self.assertTrue(((lines.v_upper == 2) & (lines.v_lower == 0)).any())      # overtone
        self.assertTrue(((lines.v_upper == 0) & (lines.v_lower == 0)).any())      # pure rotation
        k = np.flatnonzero((lines.v_upper == 1) & (lines.v_lower == 0))[0]
        self.assertAlmostEqual(lines.A[k], units.A_PREFACTOR * lines.nu[k] ** 3 * lines.S[k]
                               / (2 * lines.J_upper[k] + 1), delta=1e-12 * lines.A[k])
        # integrated intensity from A, the ExoMol form, equals the specnu form
        kt = 296.0 / units.C2
        alt = ((2 * lines.J_upper + 1) * lines.A / (8 * math.pi * units.C_CM * lines.nu ** 2)
               * np.exp(-lines.E_lower / kt) * -np.expm1(-lines.nu / kt) / lines.Q)
        np.testing.assert_allclose(lines.intensity, alt, rtol=1e-9)

    def test_herman_wallis_emerges(self):
        lines = self.mol.lines(self.lv, 296.0)
        C, D, M0 = herman_wallis(lines, 1, 0)
        self.assertNotEqual(C, 0.0)
        self.assertLess(abs(C), 0.05)

    def test_overtones_vanish_in_the_harmonic_limit_with_a_linear_dipole(self):
        mol = Diatomic(Harmonic(1.9e6, 1.1283), mu=CO_MU, dipole=[0.0, 1.0])
        lv = mol.levels(1, 3)
        M = radial.moments(lv, 0, lv, 0, mol.dipole)     # same J: no rotation-vibration mixing
        self.assertLess(abs(M[0, 2]) / abs(M[0, 1]), 1e-6)

    def test_partition_function_of_a_rigid_rotor(self):
        mol = Diatomic(Harmonic(1e9, 1.1283), mu=CO_MU)
        lv = mol.levels(120, 0)
        B = mol.Be
        T = 300.0
        Q = partition_function(lv, T)
        self.assertAlmostEqual(Q / (T / units.C2 / B + 1 / 3), 1, delta=2e-4)


class OtherPotentials(unittest.TestCase):
    def test_extended_morse_reduces_to_morse(self):
        m = Morse(30000.0, 2.0, 1.2)
        e = ExtendedMorse(30000.0, 1.2, [2.0], q=3)
        r = np.linspace(0.8, 3, 50)
        np.testing.assert_allclose(m(r), e(r), rtol=1e-13)

    def test_dunham_series_of_the_morse_curve(self):
        m = Morse(30000.0, 2.0, 1.2)
        b = 2.0 * 1.2
        a0 = 30000.0 * b * b
        d = Dunham(a0, 1.2, [-b, 7 / 12 * b * b, -b ** 3 / 4, 31 / 360 * b ** 4])
        r = np.linspace(1.15, 1.25, 11)
        np.testing.assert_allclose(d(r), m(r), rtol=2e-5, atol=1e-6)

    def test_grid_potential_reproduces_morse_levels(self):
        m = Morse.from_constants(2169.81, 13.29, 1.1283, CO_MU)
        r = np.linspace(0.8, 2.2, 300)
        g = Grid(r, m(r), asymptote=m.De)
        a = Diatomic(m, mu=CO_MU).levels(5, 3)
        b = Diatomic(g, mu=CO_MU).levels(5, 3)
        np.testing.assert_allclose(a.energy[5], b.energy[5] - g.minimum, atol=2e-3)

    def test_lennard_jones_has_a_minimum_of_minus_epsilon(self):
        lj = LennardJones(100.0, 3.4)
        self.assertAlmostEqual(float(lj(np.array([lj.re]))[0]), -100.0, places=10)


class PerturbationTheory(unittest.TestCase):
    def test_morse_anharmonicity_is_exact(self):
        m = Morse.from_constants(2169.81, 13.29, 1.1283, CO_MU)
        r = vpt2.diatomic(m, CO_MU)
        c = m.constants(CO_MU)
        self.assertAlmostEqual(r["we"], c["we"], delta=1e-2)
        self.assertAlmostEqual(r["wexe"], c["wexe"], delta=1e-3)
        self.assertAlmostEqual(r["alpha_e"] / c["alpha_e"], 1, delta=1e-4)

    def test_separable_oscillators(self):
        w = np.array([1000.0, 1500.0])
        phi3 = np.zeros((2, 2, 2))
        phi4 = np.zeros((2, 2, 2, 2))
        phi4[0, 0, 0, 0], phi4[1, 1, 1, 1] = -160.0, -320.0
        r = vpt2.anharmonic(w, phi3, phi4)
        np.testing.assert_allclose(np.diag(r.x), [-10.0, -20.0])
        self.assertEqual(r.x[0, 1], 0.0)
        np.testing.assert_allclose(r.fundamentals, [980.0, 1460.0])


class Rotor(unittest.TestCase):
    def test_anomalous_commutation(self):
        for J in (1, 3):
            x, y, z = rotor.matrices(J)
            self.assertLess(np.abs(x @ y - y @ x + 1j * z).max(), 1e-13)
            self.assertLess(np.abs(x @ x + y @ y + z @ z - J * (J + 1) * np.eye(2 * J + 1)).max(), 1e-12)

    def test_3j_orthogonality(self):
        J1, J2 = 3, 1
        for J3 in (2, 3, 4):
            s = sum((2 * J3 + 1) * rotor.wigner3j(J1, J2, J3, m1, m2, -m1 - m2) ** 2
                    for m1 in range(-J1, J1 + 1) for m2 in range(-J2, J2 + 1) if abs(m1 + m2) <= J3)
            self.assertAlmostEqual(s, 2 * J3 + 1, places=10)


def _defaults(m):
    return np.array([c.default for c in m.constants], float)


class Models(unittest.TestCase):
    def test_contract(self):
        for m in MODELS:
            if m.name == "triatomic-pes":
                continue
            with self.subTest(m.name):
                c = _defaults(m)
                lv = m.levels(c, 8)
                self.assertEqual(lv.qn.shape[1], len(m.qn_names))
                self.assertEqual(len(set(map(tuple, lv.qn.tolist()))), len(lv))
                self.assertTrue(all(v.shape[1] == n for v, n in zip(lv.vectors, np.diff(lv.offset))))
                pairs = m.block_pairs(lv, lv)
                self.assertTrue(pairs)
                S = m.strengths(lv, *pairs[0][:1], lv, pairs[0][1], m.dipole((0.1, 0, 0), c, c))
                self.assertEqual(S.shape, (np.diff(lv.offset)[pairs[0][0]], np.diff(lv.offset)[pairs[0][1]]))
                m.format_qn(lv.qn[0])

    def test_morse_model_matches_the_python_api(self):
        m = DiatomicMorse()
        c = _defaults(m)
        lv = m.levels(c, 10)
        pot = Morse.from_constants(c[1], c[2], 1.1283, CO_MU)
        mu = units.F / (c[0] * 1.1283 ** 2)
        ref = Diatomic(Morse.from_constants(c[1], c[2], 1.1283, mu), mu=mu).levels(10, 3)
        for J in (0, 7, 10):
            got = lv.energy[lv.J == J]
            np.testing.assert_allclose(got, ref.energy[J], atol=1e-6)
        del pot

    def test_derivatives_against_finite_differences(self):
        for m in MODELS[:4]:
            with self.subTest(m.name):
                c = _defaults(m)
                lv = m.levels(c, 5)
                idx = np.arange(len(lv))
                d = m.derivatives(lv, idx)
                for k, q in enumerate(m.constants):
                    if q.kind != "energy":
                        continue
                    h = 1e-5 * abs(c[k])
                    cp, cm = c.copy(), c.copy()
                    cp[k] += h
                    cm[k] -= h
                    fd = (m.levels(cp, 5).energy - m.levels(cm, 5).energy) / (2 * h)
                    scale = np.abs(fd).max() + 1e-12
                    self.assertLess(np.abs(d[:, k] - fd).max() / scale, 1e-4, q.name)

    def test_single_potential_gives_rotation_fundamental_and_overtone(self):
        m = DiatomicMorse()
        c = _defaults(m)
        lv = m.levels(c, 30)
        lines = core_simulate.line_list(m, lv, lv, origin=0.0, temperature=296.0,
                                        dipole=m.dipole((0.11, 0, 0), c, c), units="cm-1", cutoff=1e-7)
        f = lines.freq
        for lo, hi in ((0, 200), (2000, 2300), (4100, 4350)):
            self.assertTrue(((f > lo) & (f < hi)).any(), (lo, hi))

    def test_strengths_are_honl_london_times_moments(self):
        m = DiatomicMorse()
        c = _defaults(m)
        lv = m.levels(c, 5)
        mu = m.dipole((1.0, 0, 0), c, c)       # constant dipole 1 D plus mu1
        jb = lv.J[lv.offset[:-1]]
        a, b = int(np.flatnonzero(jb == 2)[0]), int(np.flatnonzero(jb == 3)[0])
        S = m.strengths(lv, a, lv, b, (1.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(S[0, 0], 3.0, delta=0.02)            # ~ (J''+1) mu0^2, v = 0
        self.assertLess(S[0, 1], 1e-6)
        del mu

    def test_electronic_band_franck_condon(self):
        """Two identical potentials: only Delta v = 0 bands."""
        m = DiatomicMorse()
        c = _defaults(m)
        lo, up = m.levels(c, 4), m.levels(c.copy(), 4)
        jl, ju = lo.J[lo.offset[:-1]], up.J[up.offset[:-1]]
        a, b = int(np.flatnonzero(jl == 1)[0]), int(np.flatnonzero(ju == 2)[0])
        S = m.strengths(lo, a, up, b, (1.0, 0.0, 0.0, 0.0))
        # J'' = 1 and J' = 2 differ only by the centrifugal term: nearly diagonal
        np.testing.assert_allclose(S, 2 * np.eye(S.shape[0]), atol=1e-4)
        # a shifted upper potential spreads the intensity over v'
        c2 = c.copy()
        c2[0] *= 0.9
        up2 = m.levels(c2, 4)
        S2 = m.strengths(lo, a, up2, int(np.flatnonzero(up2.J[up2.offset[:-1]] == 2)[0]), (1.0, 0, 0, 0))
        self.assertAlmostEqual(S2[0].sum() / 2, 1.0, delta=0.05)
        self.assertGreater(S2[0, 1], 1e-3)

    def test_grid_model_and_isotopologue_helper(self):
        pot = Morse(27000.0, 2.0, 1.27)
        r = np.linspace(0.9, 3.0, 400)
        g = grid_model("test-grid-hcl", r, pot(r), "H", "35Cl", asymptote=27000.0)
        lv = g.levels(_defaults(g), 3)
        mol = Diatomic(pot, "H", "35Cl")
        ref = mol.levels(3, 3)
        np.testing.assert_allclose(lv.energy[lv.J == 3], ref.energy[3], atol=5e-3)
        a = morse_constants(27000.0, 2.0, 1.27, "H", "35Cl")
        b = morse_constants(27000.0, 2.0, 1.27, "D", "35Cl")
        self.assertAlmostEqual(a["we"] / b["we"], math.sqrt(units.reduced_mass("D", "35Cl")
                                                            / units.reduced_mass("H", "35Cl")), places=12)

    def test_bad_constants_are_reported(self):
        m = DiatomicMorse()
        c = _defaults(m)
        c[1] = -5
        with self.assertRaisesRegex(core_simulate.SimulationError, "we and wexe"):
            m.levels(c, 3)


class InSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"SPECNU_CACHE": self.tmp.name})
        self.env.start()
        from specnu import rovib
        rovib.register()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_rotational_mode_and_units(self):
        from specnu.session import Session
        s = Session("diatomic-morse")
        s.update({"mode": "rotational", "units": "cm-1",
                  "params": {"jmax": 30, "temperature": 296.0, "mu_a": 0.11, "cutoff": 1e-6}})
        r = s.simulate()
        f = r.lines.freq
        self.assertTrue(((f > 2000) & (f < 2300)).any() and (f < 150).any() and (f > 4100).any())
        s.update({"units": "GHz"})
        r2 = s.simulate()
        np.testing.assert_allclose(r2.lines.freq, f * 29.9792458, rtol=1e-9)
        np.testing.assert_allclose(r2.lines.intensity, r.lines.intensity, rtol=1e-7)

    def test_line_fit_recovers_the_constants(self):
        from specnu.fit import fit_lines
        m = DiatomicMorse()
        truth = _defaults(m)
        lv = m.levels(truth, 12)
        L = core_simulate.line_list(m, lv, lv, origin=0.0, temperature=296.0,
                                    dipole=m.dipole((0.11, 0, 0), truth, truth), units="cm-1", cutoff=1e-6)
        assignments = [{"id": f"a{i}", "lower": lv.qn[a].tolist(), "upper": lv.qn[b].tolist(),
                        "observed": float(f), "weight": 1.0}
                       for i, (f, a, b) in enumerate(zip(L.freq, L.lower, L.upper))]
        start = truth.copy()
        start[:3] *= [1.001, 0.9995, 1.01]
        r = fit_lines(m, mode="rotational", te=0.0, constants={"ground": start, "excited": start},
                      vary=[("ground", "Be"), ("ground", "we"), ("ground", "wexe")],
                      assignments=assignments)
        got = [p["value"] for p in r.params]
        np.testing.assert_allclose(got, truth[:3], rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
