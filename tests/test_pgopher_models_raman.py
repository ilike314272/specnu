"""Raman and two-photon models (models/raman.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.core import units as U
from specnu.models.raman import (GEOMETRIES, RamanAsymmetricTop, RamanLinear, RamanSymmetricTop,
                                 depolarisation_ratio, placzek_teller, raman_lines)


def values(model, **kw):
    c = np.array([k.default for k in model.constants], float)
    names = [k.name for k in model.constants]
    for k, v in kw.items():
        c[names.index(k)] = v
    return c


def all_strengths(m, L, R, pol):
    out = np.zeros((len(L), len(R)))
    for a, b in m.block_pairs(L, R):
        out[L.offset[a]:L.offset[a + 1], R.offset[b]:R.offset[b + 1]] = m.strengths(L, a, R, b, pol)
    return out


class PlaczekTeller(unittest.TestCase):
    def test_linear(self):
        m = RamanLinear()
        c = values(m, geometry=4)
        L = m.levels(c, 12)
        S = all_strengths(m, L, L, m.dipole((0.0, 1.0, 0.0), c, c))
        for J in range(10):
            b = 3 * (J + 1) * (J + 2) / (2 * (2 * J + 1) * (2 * J + 3))
            self.assertAlmostEqual(S[J, J + 2] / ((2 * J + 1) * 2 / 3), b, 12)
            self.assertAlmostEqual(placzek_teller(J, 0, J + 2), b, 12)
            q = J * (J + 1) / ((2 * J - 1) * (2 * J + 3)) if J else 0.0
            self.assertAlmostEqual(S[J, J] / ((2 * J + 1) * 2 / 3), q, 12)
            self.assertEqual(S[J, J + 1], 0.0)

    def test_symmetric_top(self):
        """b(J,K) for Delta J = 0, 1, 2 (Placzek and Teller 1933; Herzberg vol. II)."""
        m = RamanSymmetricTop()
        c = values(m, geometry=4)
        L = m.levels(c, 10)
        S = all_strengths(m, L, L, m.dipole((0.0, 1.0, 0.0), c, c))
        J, K = L.qn[:, 0], L.qn[:, 1]
        for i in range(len(L)):
            j, k = int(J[i]), int(K[i])
            if j > 7:
                continue
            for dj, f in ((2, 3 * ((j + 1) ** 2 - k * k) * ((j + 2) ** 2 - k * k)
                           / (2 * (j + 1) * (j + 2) * (2 * j + 1) * (2 * j + 3))),
                          (1, 3 * k * k * ((j + 1) ** 2 - k * k) / (j * (j + 1) * (j + 2) * (2 * j + 1)) if j else 0),
                          (0, (j * (j + 1) - 3 * k * k) ** 2 / (j * (j + 1) * (2 * j - 1) * (2 * j + 3)) if j else 0)):
                cols = np.flatnonzero((J == j + dj) & (K == k))
                # both members of a K doublet start from the same K: sum over final levels
                self.assertAlmostEqual(S[i, cols].sum() / ((2 * j + 1) * 2 / 3), f, 10, msg=(j, k, dj))


class Invariants(unittest.TestCase):
    def test_sum_over_final_states(self):
        """sum_f S_0 = 3 abar^2 (2J+1), sum_f S_2 = (2/3 gamma^2 + delta^2/2)(2J+1)."""
        m = RamanAsymmetricTop()
        c = values(m, geometry=4)
        L = m.levels(c, 9)
        for pol, total in (((1.0, 0, 0), 3.0), ((0, 1.0, 0), 2 / 3), ((0, 0, 1.0), 0.5),
                           ((0, 0.6, 0.8), 2 / 3 * .36 + .5 * .64)):
            S = all_strengths(m, L, L, m.dipole(pol, c, c))
            low = L.J <= 7
            np.testing.assert_allclose(S[low].sum(1), total * (2 * L.J[low] + 1), rtol=1e-10)

    def test_depolarisation_ratio(self):
        """A vibrational band summed over its rotational structure gives the classical ratio."""
        a, g = 1.3, 0.8
        for m in (RamanLinear(), RamanSymmetricTop(), RamanAsymmetricTop()):
            out = []
            for geometry in (0, 1, 3):
                c = values(m, geometry=geometry)
                L = m.levels(c, 9)
                S = all_strengths(m, L, L, m.dipole((a, g, 0), c, c))
                out.append(S[L.J <= 6].sum() / (2 * L.J[L.J <= 6] + 1).sum())
            self.assertAlmostEqual(out[1] / out[0], depolarisation_ratio(a, g), 12, m.name)
            # natural light at 90 degrees: the component in the scattering plane is I_perp of a
            # polarised laser; the rest of the total is the component perpendicular to the plane
            self.assertAlmostEqual(out[1] / (out[2] - out[1]), depolarisation_ratio(a, g, unpolarised=True), 12)
            self.assertAlmostEqual(out[0], (45 * a * a + 4 * g * g) / 45, 12)

    def test_geometries(self):
        for p0, p2 in GEOMETRIES.values():
            self.assertGreaterEqual(p0, 0)
            self.assertGreater(p2, 0)


class Spectra(unittest.TestCase):
    def test_n2_alternation(self):
        """14N2: even J have spin weight 6, odd J 3, so the S lines alternate 2:1 once the
        Boltzmann factor, the frequency factor and the Placzek-Teller factor are divided out."""
        m = RamanLinear()
        c = values(m, B=1.98957, geometry=0)
        L = m.levels(c, 30)
        spin = np.array([6.0, 3.0])[m.spin_class(L)]
        lines = simulate.line_list(m, L, L, origin=0.0, temperature=295.0, dipole=m.dipole((0, 1.0, 0), c, c),
                                   units="cm-1", cutoff=1e-8, spin=spin)
        kt = U.kt(295.0, "cm-1")
        J = L.qn[lines.lower, 0]
        s = lines.upper - lines.lower == 2
        nu = lines.freq[s]
        base = [placzek_teller(j, 0, j + 2) * (2 * j + 1) for j in J[s]]
        rest = lines.intensity[s] / (np.array(base) * np.exp(-L.energy[lines.lower[s]] / kt) * nu * -np.expm1(-nu / kt))
        even, odd = rest[J[s] % 2 == 0], rest[J[s] % 2 == 1]
        np.testing.assert_allclose(even / even[0], 1, rtol=1e-10)
        np.testing.assert_allclose(odd / even[0], 0.5, rtol=1e-10)

    def test_stokes_anti_stokes(self):
        m = RamanLinear()
        c = values(m, B=2.0)
        L = m.levels(c, 25)
        laser = 18797.0
        lines = raman_lines(m, L, L, laser=laser, temperature=300.0, units="cm-1",
                            polarisability=m.dipole((0.5, 1.0, 0), c, c), cutoff=0.0)
        kt = U.kt(300.0, "cm-1")
        for J in range(5):
            d = L.energy[J + 2] - L.energy[J]
            s = lines.intensity[(lines.lower == J) & (lines.upper == J + 2)][0]
            a = lines.intensity[(lines.lower == J + 2) & (lines.upper == J)][0]
            self.assertAlmostEqual(a / s, np.exp(-d / kt) * ((laser + d) / (laser - d)) ** 4, 10)
        self.assertFalse(((lines.freq == 0)).any())

    def test_vibrational_band_branches(self):
        """A vibrational Raman band has O, Q and S branches (and P, R for a symmetric top)."""
        m = RamanLinear()
        g, x = values(m, B=2.0), values(m, B=1.98)
        L, U2 = m.levels(g, 15), m.levels(x, 15)
        lines = simulate.line_list(m, L, U2, origin=2330.0, temperature=300.0,
                                   dipole=m.dipole((1.0, 0.5, 0), g, x), units="cm-1", cutoff=1e-6)
        dJ = set((U2.qn[lines.upper, 0] - L.qn[lines.lower, 0]).tolist())
        self.assertEqual(dJ, {-2, 0, 2})
        r = raman_lines(m, L, U2, laser=18797.0, temperature=300.0, units="cm-1", origin=2330.0,
                        polarisability=m.dipole((1.0, 0.5, 0), g, x), cutoff=0.0)
        self.assertTrue((r.freq > 2000).any() and (r.freq < -2000).any())

    def test_derivatives(self):
        for m in (RamanLinear(), RamanSymmetricTop(), RamanAsymmetricTop()):
            c = values(m)
            c[2] = 1e-5
            L = m.levels(c, 5)
            d = m.derivatives(L, np.arange(len(L)))
            energy = [k for k, x in enumerate(m.constants) if x.kind == "energy"]
            np.testing.assert_allclose(d[:, energy] @ c[energy], L.energy, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
