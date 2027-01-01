"""The anharmonic force field from ab initio calculations."""
import json
import threading
import unittest

import numpy as np

from specnu.abinitio import Molecule, anharmonic as A, run
from specnu.abinitio.api import Cancelled
from specnu.abinitio.elements import InputError

WATER = "3\n\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n"


class ForceConstants(unittest.TestCase):
    def setUp(self):
        """A random quartic polynomial in 3 coordinates, without the constants phi_ijkl that the
        method does not determine (there are none with 4 different indices for 3 modes)."""
        rng = np.random.default_rng(5)
        self.n, self.h = 3, 0.05
        sym = lambda a: sum(np.transpose(a, p) for p in self.permutations(a.ndim)) / len(list(self.permutations(a.ndim)))
        self.w = np.array([1500.0, 3000.0, 3200.0])
        self.f3, self.f4 = sym(rng.normal(0, 300, (3,) * 3)), sym(rng.normal(0, 90, (3,) * 4))

    @staticmethod
    def permutations(k):
        from itertools import permutations
        return list(permutations(range(k)))

    def energy(self, y):
        return (0.5 * self.w @ (y * y) + np.einsum("abc,a,b,c", self.f3, y, y, y) / 6
                + np.einsum("abcd,a,b,c,d", self.f4, y, y, y, y) / 24)

    def gradient(self, y):
        return self.w * y + np.einsum("abc,b,c->a", self.f3, y, y) / 2 + np.einsum("abcd,b,c,d->a", self.f4, y, y, y) / 6

    def at(self, p):
        y = np.zeros(self.n)
        for i, s in p:
            y[i] = s * self.h
        return y

    def test_from_gradients(self):
        g = {p: self.gradient(self.at(p)) for p in A.points(self.n)}
        self.assertEqual(len(g), 2 * 3 * 4 + 1)
        f3, f4, spread = A.force_constants(g, self.n, self.h)
        np.testing.assert_allclose(f3, self.f3, atol=1e-7)
        np.testing.assert_allclose(f4, self.f4, atol=1e-6)
        self.assertLess(spread, 1e-6)

    def test_from_energies(self):
        needed, convert = A.gradients_from_energies(self.n, self.h)
        g = convert({p: self.energy(self.at(p)) for p in needed})
        f3, f4, _ = A.force_constants(g, self.n, self.h)
        np.testing.assert_allclose(f3, self.f3, atol=1e-6)
        np.testing.assert_allclose(f4, self.f4, atol=1e-4)

    def test_dipole_derivatives(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(3, 3)), rng.normal(size=(3, 3, 3))
        b = (b + b.transpose(1, 0, 2)) / 2
        mu = {p: 0.3 + y @ a + 0.5 * np.einsum("i,j,ijk->k", y, y, b)
              for p in A.points(3) for y in [self.at(p)]}
        d1, d2 = A.dipole_derivatives(mu, 3, self.h)
        np.testing.assert_allclose(d1, a, atol=1e-10)
        np.testing.assert_allclose(d2, b, atol=1e-9)


class Water(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, anharmonic=True)

    def test_consistent_with_the_harmonic_results(self):
        r, a = self.r, self.r.anharmonic
        np.testing.assert_allclose(a.field.omega, r.vibrations.frequencies)
        c, d = r.constants("cm-1"), a.distortion()
        for k in ("DJ", "DJK", "DK", "dJ", "dK"):
            self.assertAlmostEqual(d[k] / c[k], 1, places=5)
        np.testing.assert_allclose(a.field.B, [c[k] for k in "ABC"], rtol=1e-8)
        # dipole derivatives by y and by Q are the same numbers in other units
        from specnu.abinitio.constants import AU_DEBYE, IR_KMMOL
        from specnu.rovib.units import BOHR, F
        by_q = a.field.mu1 / AU_DEBYE / (np.sqrt(2 * F / a.field.omega)[:, None] / BOHR)
        np.testing.assert_allclose((by_q ** 2).sum(1) * IR_KMMOL, r.vibrations.intensities, rtol=2e-3)

    def test_perturbation_theory_and_variational_levels(self):
        a = self.r.anharmonic
        self.assertTrue((a.fundamentals < a.field.omega).all())
        v = a.field.variational(10)
        got = [v.position(q) for q in np.eye(3, dtype=int)]
        np.testing.assert_allclose(a.fundamentals, got, rtol=0.015)
        # the harmonic intensities are close to those of the variational states
        ir = v.band_intensities(8)
        i = [int(np.flatnonzero((v.states == q).all(1))[0]) for q in np.eye(3, dtype=int)]
        np.testing.assert_allclose(ir[i], self.r.vibrations.intensities, rtol=0.35, atol=2.0)

    def test_isotopologue_through_the_hessian_free_route(self):
        """B_0 below B_e for the stretches; the bend raises A: known behaviour of bent XH2."""
        a = self.r.anharmonic.field.alpha()
        self.assertLess(a[0, 0], 0)
        self.assertGreater(a[1:].min(), 0)

    def test_document_and_summary(self):
        d = json.loads(json.dumps(self.r.to_dict(), allow_nan=False))["anharmonic"]
        self.assertEqual(len(d["fundamentals"]), 3)
        self.assertEqual(set(d["sextic"]), {"HJ", "HJK", "HKJ", "HK", "hJ", "hJK", "hK"})
        self.assertEqual(d["bands"][0]["label"], "v1")
        self.assertIn("Ground-state rotational constants", self.r.summary())

    def test_into_a_session(self):
        from specnu import Session
        s = Session()
        self.r.apply_to_session(s, ground=True)
        c = s.state["constants"]["ground"]
        for k, v in self.r.anharmonic.rotational().items():
            self.assertAlmostEqual(c[k], v, places=9)
        self.assertAlmostEqual(c["HK"], self.r.anharmonic.distortion()["HK"], places=12)
        b = self.r.anharmonic.band(0)
        self.assertAlmostEqual(b["excited"]["A"] - b["ground"]["A"], -self.r.anharmonic.field.alpha()[0, 0], places=10)

    def test_a_band_in_a_session(self):
        from specnu import Session
        s, a = Session(), self.r.anharmonic
        self.r.apply_band_to_session(s, 1)
        self.assertAlmostEqual(s.state["te"], a.fundamentals[0], places=9)
        c = s.state["constants"]
        self.assertAlmostEqual(c["excited"]["A"] - c["ground"]["A"], -a.field.alpha()[0, 0], places=9)
        # the symmetric bend has a b-type transition dipole, and its square gives the band strength
        mu = s.state["params"]["mu_b"]
        self.assertEqual(s.state["params"]["mu_a"], 0)
        self.assertAlmostEqual(2.506641 * a.field.omega[0] * mu ** 2 / self.r.vibrations.intensities[0], 1, places=2)
        # the bend's rotational structure agrees with the variational levels
        lv = a.field.variational(8)
        v1, j1 = lv.position((1, 0, 0)), lv.levels(1, 20)
        k = int(np.flatnonzero((lv.states == (1, 0, 0)).all(1))[0])
        e = np.sort(j1.energy[j1.vibration == k] - lv.energy[0] - v1)
        got = np.sort([c["excited"]["B"] + c["excited"]["C"], c["excited"]["A"] + c["excited"]["C"],
                       c["excited"]["A"] + c["excited"]["B"]])
        np.testing.assert_allclose(got, e, rtol=0.01)
        with self.assertRaisesRegex(InputError, "from 1 to 3"):
            self.r.apply_band_to_session(s, 4)

    def test_errors(self):
        with self.assertRaisesRegex(InputError, "imaginary"):
            run(Molecule.from_xyz("3\n\nO 0 0 0\nH 0 0 1.0\nH 0 0 -1.0\n"), "hf", "sto-3g", anharmonic=True)
        plain = run(Molecule.from_xyz(WATER), "hf", "sto-3g")
        with self.assertRaisesRegex(InputError, "anharmonic=True"):
            plain.constants(ground=True)
        stop = threading.Event()
        def progress(info):
            if info["stage"] == "anharmonic" and info["done"] >= 3:
                stop.set()
        with self.assertRaises(Cancelled):
            run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, anharmonic=True, progress=progress, cancel=stop)


class OtherMolecules(unittest.TestCase):
    def test_mp2_through_energies(self):
        """For H2 (one mode) a fit to the energy curve gives the same constants."""
        h2 = Molecule.from_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n")
        r = run(h2, "mp2", "6-31g", optimize=True, anharmonic=True)
        from specnu.abinitio.constants import HARTREE_CM
        d = A.displacements(r.vibrations)[0]
        t = np.linspace(-0.3, 0.3, 9)
        e = [run(r.molecule.copy(coords=r.molecule.coords + y * d), "mp2", "6-31g").energy for y in t]
        p = np.polynomial.polynomial.polyfit(t, (np.array(e) - r.energy) * HARTREE_CM, 7)
        f = r.anharmonic.field
        sign = np.sign(f.phi3[0, 0, 0] * p[3])
        self.assertAlmostEqual(f.omega[0] / (2 * p[2]), 1, places=3)
        self.assertAlmostEqual(f.phi3[0, 0, 0] * sign / (6 * p[3]), 1, places=2)
        self.assertAlmostEqual(f.phi4[0, 0, 0, 0] / (24 * p[4]), 1, places=1)

    def test_symmetric_top(self):
        """Ammonia: degenerate fundamentals stay degenerate, and B_0 = C_0."""
        nh3 = Molecule.from_xyz("4\n\nN 0 0 0\nH 0.94 0 0.45\nH -0.47 0.814 0.45\nH -0.47 -0.814 0.45\n")
        r = run(nh3, "hf", "sto-3g", optimize=True, anharmonic=True)
        a = r.anharmonic
        pairs = [g for g in a.field.groups if len(g) == 2]
        self.assertEqual(len(pairs), 2)
        for i, j in pairs:
            self.assertAlmostEqual(a.fundamentals[i], a.fundamentals[j], delta=0.5)
        b = sorted(a.rotational().values())
        self.assertLess(b[2] - b[1], 1e-4)         # oblate: A = B


if __name__ == "__main__":
    unittest.main()
