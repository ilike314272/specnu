"""Rovibrational polyads with Fermi and Coriolis interactions (models/rovib_bands.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.linear import LinearSinglet
from specnu.models.rovib_bands import LinearPolyad


def values(model, excited=False, **kw):
    c = np.array([(k.excited if excited and k.excited is not None else k.default) for k in model.constants], float)
    names = [k.name for k in model.constants]
    for k, v in kw.items():
        c[names.index(k)] = v
    return c


def table(m, L, U, mu, **kw):
    out = {}
    for a, b in m.block_pairs(L, U):
        S = m.strengths(L, a, U, b, mu)
        for i, j in zip(*np.nonzero(S > 1e-14)):
            out[(tuple(L.qn[L.offset[a] + i]), tuple(U.qn[U.offset[b] + j]))] = S[i, j]
    return out


class Energies(unittest.TestCase):
    m = LinearPolyad()

    def test_fermi_two_level(self):
        """At J = 0: 1/2 (E1 + E2) +- sqrt((E1 - E2)^2/4 + W^2)."""
        c = values(self.m, states=2, G1=0.0, G2=3.0, W12=1.2, B1=.39, B2=.38)
        L = self.m.levels(c, 4)
        e = np.sort(L.energy[L.qn[:, 1] == 0])
        np.testing.assert_allclose(e, 1.5 + np.array([-1, 1]) * np.sqrt(2.25 + 1.44), atol=1e-13)
        for J in range(5):           # and the 2 x 2 matrix at every J
            x = J * (J + 1.0)
            H = np.array([[0.39 * x, 1.2], [1.2, 3 + .38 * x]])
            np.testing.assert_allclose(np.sort(L.energy[L.qn[:, 1] == J]), np.linalg.eigvalsh(H), atol=1e-12)

    def test_pi_state_l_doubling(self):
        c = values(self.m, states=1, l1=1, B1=.39, q1=1e-3, G1=667.0)
        L = self.m.levels(c, 8)
        for J in range(1, 9):
            e = L.energy[(L.qn[:, 1] == J) & (L.qn[:, 2] == 1)][0]
            f = L.energy[(L.qn[:, 1] == J) & (L.qn[:, 2] == -1)][0]
            self.assertAlmostEqual(e - f, 1e-3 * J * (J + 1), 12)
            self.assertAlmostEqual((e + f) / 2, 667 + .39 * (J * (J + 1) - 1), 10)
        self.assertFalse((L.qn[:, 1] == 0).any())

    def test_sigma_pi_coriolis(self):
        """X couples the Sigma+ state to the e levels of the Pi state only."""
        c = values(self.m, states=2, l2=1, G2=5.0, X12=0.05, B1=.39, B2=.39, W12=0.0)
        L = self.m.levels(c, 6)
        for J in range(1, 7):
            x = J * (J + 1.0)
            H = np.array([[.39 * x, np.sqrt(2 * x) * .05], [np.sqrt(2 * x) * .05, 5 + .39 * (x - 1)]])
            e = np.sort(L.energy[(L.qn[:, 1] == J) & (L.qn[:, 2] == 1)])
            np.testing.assert_allclose(e, np.linalg.eigvalsh(H), atol=1e-12)
            f = L.energy[(L.qn[:, 1] == J) & (L.qn[:, 2] == -1)]
            np.testing.assert_allclose(f, 5 + .39 * (x - 1), atol=1e-12)

    def test_derivatives(self):
        c = values(self.m, states=3, l2=1, l3=1, G2=5.0, G3=7.0, X12=.05, W23=.3, WJ23=1e-3, q2=1e-3,
                   qJ3=1e-7, D1=1e-6, B3=.37)
        L = self.m.levels(c, 6)
        d = self.m.derivatives(L, np.arange(len(L)))
        energy = [k for k, x in enumerate(self.m.constants) if x.kind == "energy"]
        np.testing.assert_allclose(d[:, energy] @ c[energy], L.energy, atol=1e-10)
        names = [k.name for k in self.m.constants]
        for name in ("X12", "W23", "B2", "q2"):
            k = names.index(name)
            up, dn = c.copy(), c.copy()
            up[k] += 1e-6
            dn[k] -= 1e-6
            a, b = self.m.levels(up, 6), self.m.levels(dn, 6)
            np.testing.assert_allclose((a.energy - b.energy) / 2e-6, d[:, k], atol=1e-6)


class Bands(unittest.TestCase):
    m = LinearPolyad()
    kw = dict(temperature=100.0, units="cm-1", cutoff=0.0)

    def test_no_interaction_is_a_single_band(self):
        g = values(self.m, states=1, B1=.39)
        x = values(self.m, states=2, B1=.387, G2=50.0, W12=0.0, w2=0.0)
        L, U = self.m.levels(g, 20), self.m.levels(x, 20)
        a = simulate.line_list(self.m, L, U, origin=2000.0, dipole=self.m.dipole((0.3, 0, 0), g, x), **self.kw)
        s = LinearSinglet()
        cg = values(s, Lambda=0, B=.39)
        cx = values(s, Lambda=0, B=.387)
        Ls, Us = s.levels(cg, 20), s.levels(cx, 20)
        b = simulate.line_list(s, Ls, Us, origin=2000.0, dipole=s.dipole((0.3, 0, 0), cg, cx), **self.kw)
        np.testing.assert_allclose(a.freq, b.freq, atol=1e-10)
        np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-10)

    def test_intensity_borrowing(self):
        """Equal B: the two Fermi partners share the strength of the bright state, cos^2 : sin^2."""
        g = values(self.m, states=1, B1=.39)
        x = values(self.m, states=2, B1=.39, B2=.39, G2=4.0, W12=1.5, w2=0.0)
        L, U = self.m.levels(g, 10), self.m.levels(x, 10)
        t = table(self.m, L, U, self.m.dipole((1.0, 0, 0), g, x))
        theta = 0.5 * np.arctan2(2 * 1.5, 4.0)
        for J in range(0, 9):
            r = [t[((1, J, 1), (s, J + 1, 1))] for s in (1, 2)]
            hl = J + 1.0
            self.assertAlmostEqual(r[0] / hl, np.cos(theta) ** 2, 12)
            self.assertAlmostEqual(r[1] / hl, np.sin(theta) ** 2, 12)

    def test_herman_wallis(self):
        g = values(self.m, states=1, B1=.39)
        x = values(self.m, states=1, B1=.387, HW1=0.01)
        L, U = self.m.levels(g, 15), self.m.levels(x, 15)
        t = table(self.m, L, U, self.m.dipole((1.0, 0, 0), g, x))
        for m_ in range(1, 12):
            R = t[((1, m_ - 1, 1), (1, m_, 1))]
            P = t[((1, m_, 1), (1, m_ - 1, 1))]
            self.assertAlmostEqual(R / P, (1 + .01 * m_) ** 2 / (1 - .01 * m_) ** 2, 12)
            self.assertAlmostEqual(R, m_ * (1 + .01 * m_) ** 2, 12)

    def test_perpendicular_band(self):
        """Sigma+ -> Pi: P and R lines end on e levels, Q lines on f levels; strengths are the
        Hoenl-London factors. With mu_b = <Pi, l = +-1|mu_(+-1)|Sigma> as in LinearSinglet, the lines
        from one level add up to 2(2J+1) mu_b^2, and the band is the one of LinearSinglet."""
        g = values(self.m, states=1, B1=.39)
        x = values(self.m, states=1, l1=1, B1=.39, q1=1e-3)
        L, U = self.m.levels(g, 12), self.m.levels(x, 12)
        t = table(self.m, L, U, self.m.dipole((0.0, 1.0, 0), g, x))
        for (lo, up), s in t.items():
            dJ = up[1] - lo[1]
            self.assertEqual(up[2], -1 if dJ == 0 else 1)
        for J in range(1, 10):
            total = sum(s for (lo, up), s in t.items() if lo[1] == J)
            self.assertAlmostEqual(total, 2 * (2 * J + 1), 10)
        s = LinearSinglet()
        cg, cx = values(s, Lambda=0, B=.39), values(s, Lambda=1, B=.39, q=1e-3)
        Ls, Us = s.levels(cg, 12), s.levels(cx, 12)
        for a, b in s.block_pairs(Ls, Us):
            S = s.strengths(Ls, a, Us, b, s.dipole((0, 1.0, 0), cg, cx))
            for i, j in zip(*np.nonzero(S > 1e-14)):
                lo, up = Ls.qn[Ls.offset[a] + i], Us.qn[Us.offset[b] + j]
                self.assertAlmostEqual(t[((1, lo[0], lo[1]), (1, up[0], up[1]))], S[i, j], 12)



class SymmetricTopPolyadTests(unittest.TestCase):
    from specnu.models.rovib_bands import SymmetricTopPolyad
    m = SymmetricTopPolyad()
    kw = dict(temperature=30.0, units="cm-1", cutoff=0.0)

    def test_blocks_are_the_full_matrix(self):
        """The symmetry blocks together have the eigenvalues of the whole matrix of each J."""
        c = values(self.m, states=3, E2=1, G2=4.0, G3=6.0, X12=.2, W13=.7, Azeta2=1.5, q2=.03, B3=.84,
                   A3=5.0, DJK1=1e-4)
        L = self.m.levels(c, 5)
        n, types = self.m._key(c)
        for J in range(6):
            _, raw = self.m._raw(J, n, types)
            H = sum(c[self.m._at(name)] * mat for name, mat in raw.items())
            np.testing.assert_allclose(np.sort(L.energy[L.qn[:, 1] == J]), np.linalg.eigvalsh(H), atol=1e-11)

    def test_l_doubling(self):
        """The kl = +1, K = 1 pair of an E state splits by q J(J+1)."""
        c = values(self.m, states=1, E1=1, q1=0.02, Azeta1=1.0)
        L = self.m.levels(c, 6)
        for J in range(1, 7):
            at = (L.qn[:, 1] == J) & (L.qn[:, 2] == 1) & (L.qn[:, 3] == 1)
            e = np.sort(L.energy[at])
            self.assertAlmostEqual(e[1] - e[0], 0.02 * J * (J + 1), 12)

    def test_single_states_are_the_symmetric_top(self):
        from specnu.models.symmetric_top import SymmetricTop
        s = SymmetricTop()
        for E, mu in ((0, (1.0, 0, 0)), (1, (0, 1.0, 0))):
            g = values(self.m, states=1, B1=.85, A1=5.1)
            x = values(self.m, states=1, B1=.84, A1=5.0, E1=E, Azeta1=1.2 * E)
            gs = values(s, B=.85, A=5.1, **{"E state": 0})
            xs = values(s, B=.84, A=5.0, Azeta=1.2 * E, **{"E state": E})
            L, U = self.m.levels(g, 8), self.m.levels(x, 8)
            Ls, Us = s.levels(gs, 8), s.levels(xs, 8)
            np.testing.assert_allclose(np.sort(U.energy), np.sort(Us.energy), atol=1e-11)
            a = simulate.line_list(self.m, L, U, origin=1000.0, dipole=self.m.dipole(mu, g, x), **self.kw)
            b = simulate.line_list(s, Ls, Us, origin=1000.0, dipole=mu, **self.kw)
            fa, ia = np.unique(np.round(a.freq, 8), return_inverse=True)
            fb, ib = np.unique(np.round(b.freq, 8), return_inverse=True)
            np.testing.assert_allclose(fa, fb)
            np.testing.assert_allclose(np.bincount(ia, a.intensity), np.bincount(ib, b.intensity), rtol=1e-9)

    def test_fermi_and_derivatives(self):
        c = values(self.m, states=2, G2=3.0, W12=1.2)
        L = self.m.levels(c, 4)
        e = np.sort(L.energy[L.qn[:, 1] == 0])
        np.testing.assert_allclose(e, 1.5 + np.array([-1, 1]) * np.sqrt(2.25 + 1.44), atol=1e-13)
        c = values(self.m, states=3, E2=1, G2=4.0, G3=6.0, X12=.2, W13=.7, Azeta2=1.5, q2=.03, DK3=1e-5)
        L = self.m.levels(c, 4)
        d = self.m.derivatives(L, np.arange(len(L)))
        energy = [k for k, x in enumerate(self.m.constants) if x.kind == "energy"]
        np.testing.assert_allclose(d[:, energy] @ c[energy], L.energy, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
