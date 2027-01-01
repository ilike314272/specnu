"""Atoms (models/atoms.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.atoms import Atom, AtomField
from specnu.models.fields import zeeman_energy
from specnu.models.linear_open import G_S, MAGNETON_DEBYE
from specnu.session import Session

from .uncoupled import dot, spin

atom, field = Atom(), AtomField()


def values(model, **kw):
    """All constants 0 (multiplicities 1) but those given. I2 is 2I."""
    c = np.array([1.0 if k.name[:4] == "mult" or k.name == "terms" else 0.0 for k in model.constants])
    names = [k.name for k in model.constants]
    for k, v in kw.items():
        c[names.index({"I2": "2I"}.get(k, k))] = v
    return c


def total(model, lower, upper, mu):
    S = np.zeros((len(lower), len(upper)))
    for a, b in model.block_pairs(lower, upper):
        S[lower.offset[a]:lower.offset[a + 1], upper.offset[b]:upper.offset[b + 1]] = \
            model.strengths(lower, a, upper, b, mu)
    return S


class Levels(unittest.TestCase):
    def test_fine_structure(self):
        """A L.S in the product basis, and free levels of a triplet."""
        for L, S2 in ((1, 1), (2, 2), (1, 4), (3, 3), (0, 2)):
            e = atom.levels(values(atom, L1=L, mult1=S2 + 1, E1=5.0, A1=.7), 0)
            l, s = ([np.kron(x, np.eye(S2 + 1)) for x in spin(2 * L)], [np.kron(np.eye(2 * L + 1), x) for x in spin(S2)])
            want = np.linalg.eigvalsh(5 * np.eye((2 * L + 1) * (S2 + 1)) + .7 * dot(l, s))
            np.testing.assert_allclose(np.sort(np.repeat(e.energy, (2 * e.J + 1).astype(int))), want, atol=1e-12)
        e = atom.levels(values(atom, L1=1, mult1=3, E1=5.0, A1=.7, d1_3=.2), 0)
        np.testing.assert_allclose(e.energy, [5 - 1.4, 5 - .7, 5 + .7 + .2], atol=1e-12)
        self.assertEqual(atom.format_qn(e.qn[2]), "[1] 3P J=2")

    def test_sodium_hyperfine_structure(self):
        """3s 2S1/2, A = 885.813 MHz: 1771.626 MHz. 3p 2P3/2, A = 18.534 and B = 2.724 MHz: intervals of 15.81,
        34.34 and 58.33 MHz."""
        g = atom.levels(values(atom, L1=0, mult1=2, I2=3, a1_1=885.813), 0)
        self.assertAlmostEqual(np.ptp(g.energy), 1771.626, 9)
        x = atom.levels(values(atom, L1=1, mult1=2, I2=3, a1_2=18.534, b1_2=2.724), 0)
        e = x.energy[x.qn[:, 4] == 3]
        np.testing.assert_allclose(np.diff(e), [15.810, 34.344, 58.326], atol=2e-3)

    def test_breit_rabi(self):
        """The ground state of hydrogen in a field."""
        A, b_s, b_i = 1420.4, 700.0, 2.0
        L = field.levels(values(field, mult1=2, I2=1, a1_1=A, gB_S=b_s, gB_I=b_i), 0)
        root = np.sqrt(A ** 2 + (b_s + b_i) ** 2)
        want = {2: A / 4 + (b_s - b_i) / 2, -2: A / 4 - (b_s - b_i) / 2}
        for M2, e in want.items():
            self.assertAlmostEqual(L.energy[L.qn[:, 6] == M2][0], e, 9)
        np.testing.assert_allclose(L.energy[L.qn[:, 6] == 0], [-A / 4 - root / 2, -A / 4 + root / 2], atol=1e-9)

    def test_field_in_the_uncoupled_basis(self):
        """A 2-P and a 3-D term with hyperfine constants for every J, from |M_L>|M_S>|M_I>."""
        for L, S2, I2 in ((1, 1, 3), (2, 2, 1)):
            n = (2 * L + 1, S2 + 1, I2 + 1)
            l = [np.kron(np.kron(x, np.eye(n[1])), np.eye(n[2])) for x in spin(2 * L)]
            s = [np.kron(np.kron(np.eye(n[0]), x), np.eye(n[2])) for x in spin(S2)]
            i = [np.kron(np.eye(n[0] * n[1]), x) for x in spin(I2)]
            j = [x + y for x, y in zip(l, s)]
            one, JJ, IJ = np.eye(len(i[0])), dot(j, j), dot(i, j)
            kw, H = dict(L1=L, mult1=S2 + 1, I2=I2, A1=1.3, gB_L=.4, gB_S=.81, gB_I=.05), 1.3 * dot(l, s)
            H = H + .4 * l[2] + .81 * s[2] - .05 * i[2]
            for k, J2 in enumerate(range(abs(2 * L - S2), 2 * L + S2 + 1, 2), 1):
                J, I = J2 / 2, I2 / 2
                P = one
                for K2 in range(abs(2 * L - S2), 2 * L + S2 + 1, 2):
                    if K2 != J2:
                        P = P @ (JJ - K2 / 2 * (K2 / 2 + 1) * one) / (J * (J + 1) - K2 / 2 * (K2 / 2 + 1))
                kw[f"a{1}_{k}"] = a = .1 * k
                H = H + a * P @ IJ @ P
                if I2 > 1 and J2 > 1:
                    kw[f"b{1}_{k}"] = b = .07
                    H = H + b * P @ (3 * IJ @ IJ + 1.5 * IJ - I * (I + 1) * J * (J + 1) * one) @ P \
                        / (2 * I * (2 * I - 1) * J * (2 * J - 1))
            e = field.levels(values(field, **kw), 0).energy
            np.testing.assert_allclose(np.sort(e), np.linalg.eigvalsh(H), atol=1e-11)

    def test_derivatives(self):
        kw = dict(terms=2, L1=1, mult1=3, L2=2, mult2=3, odd2=1, E2=9.0, A1=1.3, A2=.6, d1_3=.1, I2=3, a1_2=.05, b1_3=.03,
                  a2_1=-.04)
        for model, more in ((atom, {}), (field, dict(gB_L=.3, gB_S=.6, gB_I=.01))):
            c = values(model, **kw, **more)
            L = model.levels(c, 0)
            d = model.derivatives(L, np.arange(len(L)))
            at = [i for i, k in enumerate(model.constants) if k.kind == "energy"]
            np.testing.assert_allclose(d[:, at] @ c[at], L.energy, atol=1e-10)


class Strengths(unittest.TestCase):
    def test_multiplets(self):
        """The doublet S - P has the ratio 1 : 2; a whole multiplet adds up to (2S+1) <mu>^2, from each level
        in proportion to 2J+1."""
        g, x = values(atom, L1=0, mult1=2), values(atom, L1=1, mult1=2, odd1=1, A1=3.0)
        S = total(atom, atom.levels(g, 0), atom.levels(x, 0), atom.dipole((0, 1.5, 0), g, x))
        np.testing.assert_allclose(S, [[1.5, 3.0]], rtol=1e-12)
        for L, M, S2, I2 in ((1, 2, 2, 0), (2, 2, 3, 2), (2, 1, 1, 3)):
            g = values(atom, L1=L, mult1=S2 + 1, A1=1.0, I2=I2)
            x = values(atom, L1=M, mult1=S2 + 1, odd1=1, A1=2.0, I2=I2)
            lo, up = atom.levels(g, 0), atom.levels(x, 0)
            S = total(atom, lo, up, atom.dipole((0, 1.5, 0), g, x))
            self.assertAlmostEqual(S.sum(), (S2 + 1) * (I2 + 1) * 2.25, 10)
            np.testing.assert_allclose(S.sum(1) / (2 * lo.J + 1), 2.25 / (2 * L + 1), rtol=1e-10)
            np.testing.assert_allclose(S.sum(0) / (2 * up.J + 1), 2.25 / (2 * M + 1), rtol=1e-10)

    def test_forbidden(self):
        mu = (0.0, 1.0, 0.0)
        for kw in (dict(L1=1, mult1=2, odd1=0), dict(L1=2, mult1=2, odd1=1), dict(L1=0, mult1=2, odd1=1),
                   dict(L1=1, mult1=4, odd1=1)):
            g, x = values(atom, L1=0, mult1=2), values(atom, **kw)
            self.assertEqual(total(atom, atom.levels(g, 0), atom.levels(x, 0), atom.dipole(mu, g, x)).max(), 0, kw)

    def test_magnetic_dipole_lines_of_a_triplet_p_term(self):
        """3-P: the strengths of J = 0 - 1 and 1 - 2 are 2 and 5/2 (g_S - 1)^2 mu_B^2."""
        c = values(atom, L1=1, mult1=3, A1=-1.0)
        L = atom.levels(c, 0)
        S = total(atom, L, L, atom.dipole((1.0, 0, 0), c, c)) / MAGNETON_DEBYE ** 2
        J = {int(j): i for i, j in enumerate(L.J)}
        self.assertAlmostEqual(S[J[0], J[1]], 2 * (G_S - 1) ** 2, 10)
        self.assertAlmostEqual(S[J[1], J[2]], 2.5 * (G_S - 1) ** 2, 10)
        self.assertEqual(S[J[0], J[2]], 0)
        # diagonal elements: g_J^2 J(J+1)(2J+1) with g_J = (1 + g_S)/2 for J = S = L ... and J = 2
        self.assertAlmostEqual(S[J[1], J[1]], ((1 + G_S) / 2) ** 2 * 6, 10)

    def test_field(self):
        """The M components add up to the line without field, for every polarisation, and lines split by
        mu_B B (g' M' - g'' M'')."""
        kw = dict(temperature=8000.0, units="cm-1", cutoff=0.0, origin=17000.0)
        lower, upper = dict(L1=0, mult1=2, I2=1, a1_1=.02), dict(L1=1, mult1=2, odd1=1, A1=11.0, I2=1, a1_2=.01)
        g, x = values(atom, **lower), values(atom, **upper)
        plain = simulate.line_list(atom, atom.levels(g, 0), atom.levels(x, 0), dipole=atom.dipole((0, 2.0, 0), g, x), **kw)
        for pol in (0, 1, 2):
            g, x = values(field, polarisation=pol, **lower), values(field, **upper)
            m = simulate.line_list(field, field.levels(g, 0), field.levels(x, 0), dipole=field.dipole((0, 2., 0), g, x), **kw)
            self.assertAlmostEqual(m.intensity.sum() / plain.intensity.sum(), 1, 10)
        b = 1e-4
        g = values(field, L1=0, mult1=2, gB_L=b, gB_S=G_S * b, polarisation=2)
        x = values(field, L1=1, mult1=2, odd1=1, A1=11.0, gB_L=b, gB_S=G_S * b)
        L, V = field.levels(g, 0), field.levels(x, 0)
        m = simulate.line_list(field, L, V, dipole=field.dipole((0, 2.0, 0), g, x), **kw)
        d1 = V.qn[m.upper, 4] == 1
        gl, gu = G_S, 1 + (G_S - 1) * (.75 + .75 - 2) / 1.5
        want = b * (gu * V.qn[m.upper, 6] - gl * L.qn[m.lower, 6])[d1] / 2
        np.testing.assert_allclose(m.freq[d1] - 17000 + 11.0, want, atol=1e-9)
        self.assertEqual(d1.sum(), 4)

    def test_atomic_oxygen_in_a_session(self):
        """The 63.18 and 145.53 micrometre lines of O, without a warning about J max."""
        s = Session("atom")
        s.update({"units": "cm-1", "mode": "rotational", "params": {"mu_a": 1.0, "mu_b": 0.0, "temperature": 300.0},
                  "constants": {"ground": {"L1": 1, "mult1": 3, "E1": 89.553, "A1": -68.712, "d1_3": -20.841}}})
        r = s.simulate()
        self.assertEqual(r.warnings, [])
        np.testing.assert_allclose(1e4 / r.lines.freq, [145.53, 63.18], atol=.01)

    def test_field_strength(self):
        self.assertAlmostEqual(zeeman_energy(1.0, 1.0, "cm-1", "bohr"), .46686, 5)


if __name__ == "__main__":
    unittest.main()
