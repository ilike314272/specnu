"""Franck-Condon factors against closed formulas, numerical integrals and sum rules."""
import math
import unittest

import numpy as np

from specnu.rovib import units
from specnu.rovib.franck_condon import FranckCondon, from_results


def oscillator(n, y):
    """Harmonic-oscillator function of the dimensionless coordinate y."""
    a, b = np.pi ** -0.25 * np.exp(-y * y / 2), None
    for k in range(n):
        a, b = math.sqrt(2 / (k + 1)) * y * a - (math.sqrt(k / (k + 1)) * b if k else 0), a
    return a


class Overlaps(unittest.TestCase):
    def test_displaced_oscillator_is_a_poisson_distribution(self):
        w, k = 900.0, 0.35
        fc = FranckCondon(w, w, K=k)
        S = fc.displacement[0] ** 2 / 2
        for n in (0, 1, 2, 7, 30):
            self.assertAlmostEqual(fc.factor(n), math.exp(-S) * S ** n / math.factorial(n), places=12)

    def test_changed_frequency(self):
        a, b = 1000.0, 400.0
        fc = FranckCondon(a, b)
        self.assertAlmostEqual(fc.factor(0), 2 * math.sqrt(a * b) / (a + b), places=12)
        self.assertEqual(fc.factor(1), 0)
        self.assertAlmostEqual(fc.factor(2) / fc.factor(0), 0.5 * ((a - b) / (a + b)) ** 2, places=12)

    def test_two_mixed_modes_by_integration(self):
        wl, wu = np.array([500.0, 900.0]), np.array([620.0, 800.0])
        c, s = math.cos(0.5), math.sin(0.5)
        J, K = np.array([[c, s], [-s, c]]), np.array([0.15, -0.1])
        fc = FranckCondon(wl, wu, J, K)
        q = np.linspace(-2.2, 2.2, 301)
        h = q[1] - q[0]
        scale = lambda w: math.sqrt(w / (2 * units.F))
        Q1, Q2 = np.meshgrid(q, q, indexing="ij")
        P1, P2 = J[0, 0] * Q1 + J[0, 1] * Q2 + K[0], J[1, 0] * Q1 + J[1, 1] * Q2 + K[1]
        for v, w in (((0, 0), (0, 0)), ((1, 0), (0, 0)), ((2, 1), (0, 1)), ((0, 3), (2, 0)), ((1, 1), (1, 1))):
            f = (oscillator(w[0], scale(wl[0]) * Q1) * oscillator(w[1], scale(wl[1]) * Q2)
                 * oscillator(v[0], scale(wu[0]) * P1) * oscillator(v[1], scale(wu[1]) * P2))
            norm = math.sqrt(np.prod([scale(x) for x in (*wl, *wu)]))
            self.assertAlmostEqual(fc.overlap(v, w), f.sum() * h * h * norm, places=9)

    def test_sum_rule_and_temperature(self):
        fc = FranckCondon([300.0, 700.0], [350.0, 650.0], K=[0.2, 0.1])
        self.assertAlmostEqual(fc.bands(quanta=14).covered, 1, places=6)
        hot = fc.bands(20000.0, quanta=12, temperature=400.0, hot_quanta=10, threshold=1e-6)
        self.assertAlmostEqual(hot.covered, 1, places=4)
        self.assertLess(hot.position.min(), 20000.0)
        i = hot.labels().index("v1 <- ground")
        self.assertAlmostEqual(hot.position[i], 20350.0)
        x = np.linspace(15000, 30000, 6001)
        self.assertAlmostEqual(hot.spectrum(x, 60).sum() * (x[1] - x[0]), hot.intensity.sum(), places=6)

    def test_bad_input(self):
        for bad in (lambda: FranckCondon([1.0], [1.0, 2.0]), lambda: FranckCondon([1.0], [-1.0]),
                    lambda: FranckCondon([1.0], [1.0]).factor((1, 2)), lambda: FranckCondon([1.0], [1.0]).factor(-1)):
            self.assertRaises(ValueError, bad)


class FromAbInitio(unittest.TestCase):
    def test_ionisation_of_water(self):
        """The geometry may be turned and moved: the factors stay. The 2B1 cation has nearly the shape of
        the molecule, so the 0-0 band is the strongest."""
        from specnu.abinitio import Molecule, run
        water = Molecule.from_xyz("3\n\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n")
        a = run(water, "hf", "sto-3g", optimize=True, frequencies=True)
        ion = Molecule(water.symbols, a.molecule.coords, units="bohr", charge=1, multiplicity=2)
        b = run(ion, "uhf", "sto-3g", optimize=True, frequencies=True)
        fc, t00 = from_results(a, b)
        # not exactly orthogonal, because the two geometries have slightly different axes
        np.testing.assert_allclose(fc.J @ fc.J.T, np.eye(3), atol=0.02)
        self.assertGreater(t00, 50000)
        bands = fc.bands(t00, quanta=8)
        self.assertGreater(bands.covered, 0.999)
        c, s = math.cos(1.0), math.sin(1.0)
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        b.molecule = b.molecule.copy(coords=b.molecule.coords @ turn.T + 1.5)
        b.vibrations.modes_mw = (b.vibrations.modes_mw.reshape(3, 3, 3) @ turn.T).reshape(3, 9)
        again, _ = from_results(a, b)
        for v in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0)):
            self.assertAlmostEqual(fc.factor(v), again.factor(v), places=8)


if __name__ == "__main__":
    unittest.main()
