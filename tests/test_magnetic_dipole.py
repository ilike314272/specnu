"""Magnetic dipole transitions of linear molecules (models/magnetic_dipole.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.linear_open import G_S, MAGNETON_DEBYE, LinearOpenHyperfine
from specnu.models.magnetic_dipole import LinearMagneticDipole
from specnu.session import Session

m = LinearMagneticDipole()
NAMES = [c.name for c in m.constants]
#: 16-O2, v = 0, rounded, in MHz
OXYGEN = {"mult": 3, "minus": 1, "B": 43100.44, "D": .1451, "gamma": -252.586, "lambda": 59501.34, "lambdaD": .0585}


def values(kw):
    c = np.zeros(len(NAMES))
    for k, v in kw.items():
        c[NAMES.index(k)] = v
    return c


def total(model, lower, upper, mu):
    S = np.zeros((len(lower), len(upper)))
    for a, b in model.block_pairs(lower, upper):
        S[lower.offset[a]:lower.offset[a + 1], upper.offset[b]:upper.offset[b + 1]] = \
            model.strengths(lower, a, upper, b, mu)
    return S


class Oxygen(unittest.TestCase):
    def test_frequencies(self):
        """The 1- line, lines of the 60 GHz band, and N = 1 - 3, 3 - 5 lines in the submillimetre range."""
        L = m.levels(values(OXYGEN), 12)
        e = {(q[0], q[2] // 2): x for q, x in zip(L.qn.tolist(), L.energy)}
        for a, b, f in (((1, 0), (1, 1), 118750.34), ((1, 2), (1, 1), 56264.77), ((3, 2), (3, 3), 62486.25),
                        ((3, 4), (3, 3), 58446.59), ((1, 1), (3, 2), 368498.2), ((1, 2), (3, 2), 424763.0),
                        ((1, 2), (3, 3), 487249.3)):
            self.assertAlmostEqual(e[b] - e[a], f, delta=.2, msg=f"{a} {b}")

    def test_spectrum_in_a_session(self):
        s = Session("linear-multiplet-m1")
        s.update({"units": "MHz", "mode": "rotational", "constants": {"ground": OXYGEN},
                  "params": {"mu_a": 1.0, "mu_b": 0.0, "jmax": 40, "temperature": 296.0, "spin_1": 1.0, "spin_2": 0.0}})
        r = s.simulate()
        N = r.lower.qn[r.lines.lower, 0]
        self.assertTrue((N % 2 == 1).all())             # only odd N has the right symmetry in 16-O2
        band = (r.lines.freq > 5e4) & (r.lines.freq < 7e4)
        self.assertGreater(r.lines.intensity[band].sum(), .9 * r.lines.intensity[r.lines.freq < 2e5].sum())


class Strengths(unittest.TestCase):
    def test_case_b(self):
        c = values({"mult": 3, "minus": 1, "B": 1.4, "gamma": 1e-6})
        L = m.levels(c, 8)
        S = total(m, L, L, m.dipole((1.0, 0, 0), c, c)) / (G_S * MAGNETON_DEBYE) ** 2
        at = {(q[0], q[2] // 2): i for i, q in enumerate(L.qn.tolist())}
        for N in range(1, 6):
            self.assertAlmostEqual(S[at[N, N], at[N, N + 1]], N * (2 * N + 3) / (N + 1), 6)
            self.assertAlmostEqual(S[at[N, N], at[N, N - 1]], (N + 1) * (2 * N - 1) / N, 6)
        self.assertLess(S[L.qn[:, 0][:, None] != L.qn[:, 0]].max(), 1e-6)

    def test_sum_rule_and_parity(self):
        """Sigma states: g^2 S(S+1) (2J+1). A 2-Pi state in case (a): (Lambda + g Sigma)^2 along the axis."""
        for mult in (2, 3, 4):
            c = values({"mult": mult, "minus": 1, "B": 1.4, "lambda": 2.0, "gamma": -.01})
            L = m.levels(c, 8)
            S, s = total(m, L, L, m.dipole((1.0, 0, 0), c, c)), (mult - 1) / 2
            low = L.J <= 6
            np.testing.assert_allclose(S.sum(1)[low], (G_S * MAGNETON_DEBYE) ** 2 * s * (s + 1) * (2 * L.J[low] + 1))
            p = m.spin_class(L)
            self.assertEqual(S[p[:, None] != p].max(), 0)
        c = values({"mult": 2, "Lambda": 1, "B": 1e-6, "Aso": 100.0})
        L = m.levels(c, 8)
        S = total(m, L, L, m.dipole((1.0, 0, 0), c, c)) / MAGNETON_DEBYE ** 2
        for omega, upper in ((.5, L.energy < 0), (1.5, L.energy > 0)):
            at = np.flatnonzero(upper & (L.J <= 6))
            want = (1 + G_S * (omega - 1)) ** 2 * (2 * L.J[at] + 1)
            np.testing.assert_allclose(S[np.ix_(at, upper)].sum(1), want, atol=1e-5)

    def test_same_as_the_hyperfine_model(self):
        h = LinearOpenHyperfine()
        names = [k.name for k in h.constants]
        d = np.zeros(len(names))
        for k, v in (OXYGEN | {"M1": 1}).items():
            d[names.index(k)] = v
        c, kw = values(OXYGEN), dict(origin=0.0, temperature=100.0, units="MHz", cutoff=1e-6)
        a, b = m.levels(c, 10), h.levels(d, 10)
        a = simulate.line_list(m, a, a, dipole=m.dipole((1.0, 0, 0), c, c), **kw)
        b = simulate.line_list(h, b, b, dipole=h.dipole((1.0, 0, 0), d, d), **kw)
        np.testing.assert_allclose(a.freq, b.freq, atol=1e-4)
        np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
