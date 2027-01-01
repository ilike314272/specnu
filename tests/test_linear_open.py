"""Linear molecules with spin and hyperfine structure (models/linear_open.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.hyperfine import HyperfineLinear
from specnu.models.linear_open import G_S, MAGNETON_DEBYE, LinearOpenHyperfine
from specnu.models.multiplet import LinearMultiplet

from . import uncoupled

m = LinearOpenHyperfine()
NAMES = [c.name for c in m.constants]


def values(**kw):
    """All constants 0 but those given. I2 is 2I."""
    c = np.zeros(len(NAMES))
    for k, v in kw.items():
        c[NAMES.index({"I2": "2I", "lam": "lambda"}.get(k, k))] = v
    return c


def total(model, lower, upper, mu):
    S = np.zeros((len(lower), len(upper)))
    for a, b in model.block_pairs(lower, upper):
        S[lower.offset[a]:lower.offset[a + 1], upper.offset[b]:upper.offset[b + 1]] = \
            model.strengths(lower, a, upper, b, mu)
    return S


HYPERFINE = dict(a=.23, bF=.17, c=-.11, d=.21, cI=.05, eQq0=-.12, eQq2=.3)


class Energies(unittest.TestCase):
    def test_uncoupled_basis(self):
        """A p electron on a rotor: in the Pi (Sigma) state <3 cos^2 - 1> is -2/5 (4/5), so a dipolar
        interaction K (3 r.I r.S - I.S) is c = 3/2 K <3 cos^2 - 1>, d = 3/2 K <sin^2>, and a field gradient X
        (3 r r - 1) is eQq0 = X <3 cos^2 - 1>, eQq2 = 3 X <sin^2> with <sin^2> = 4/5."""
        B, A, g, a, bF, K, X, cI = 1.3, -2.1, .11, .23, .17, .19, .31, .05
        for S2, I2, pi in ((1, 1, 1), (1, 2, 1), (2, 1, 1), (1, 2, 0), (2, 1, 0), (0, 2, 1)):
            M = uncoupled.Molecule(4, [2, S2, I2], (S2 + I2) % 2)
            dot, (l, S, I), one = uncoupled.dot, M.j, np.eye(len(M.parity))
            ln = dot(l, M.n)
            P = ln @ ln if pi else one - ln @ ln
            N = [x + y for x, y in zip(M.R, l)]
            # 3 r_i r_k - delta_ik inside l = 1
            Q = [[-.6 * (l[i] @ l[k] + l[k] @ l[i]) + .8 * (i == k) * one for k in range(3)] for i in range(3)]
            pairs = [(i, k) for i in range(3) for k in range(3)]
            H = B * dot(N, N) + A * dot(l, S) + g * dot(N, S) + a * dot(l, I) + bF * dot(I, S) + cI * dot(I, N)
            H = H + K * sum(Q[i][k] @ I[i] @ S[k] for i, k in pairs)
            if I2 > 1:
                s = I2 / 2
                H = H + X / (2 * s * (2 * s - 1)) * sum(Q[i][k] @ (I[i] @ I[k] + I[k] @ I[i]) / 2 for i, k in pairs)
            F = [x + y + z for x, y, z in zip(N, S, I)]
            # the parity is (-1)^(R + l)
            want = uncoupled.levels(M.cut(P @ H @ P), M.cut(dot(F, F)), M.cut(-M.parity), M.cut(P), 6 - S2 - I2)
            s2 = .8 if pi else 0.0
            c3 = -.4 if pi else .8
            L = m.levels(values(mult=S2 + 1, Lambda=pi, B=B, Aso=A, gamma=g, I2=I2, a=a, bF=bF, c=1.5 * K * c3,
                                d=1.5 * K * s2, cI=cI, eQq0=X * c3, eQq2=3 * X * s2), 8)
            self.assertGreaterEqual(len(want), 4)
            for (F2, sign), e in want.items():
                got = np.sort(L.energy[(2 * L.J == F2) & (m.spin_class(L) == (sign < 0))])
                np.testing.assert_allclose(got, e, atol=1e-12, err_msg=f"2S={S2} 2I={I2} Lambda={pi} 2F={F2}")

    def test_hydroxyl(self):
        """The Lambda doublets of OH at 1612.231, 1665.402, 1667.359 and 1720.530 MHz (J = 3/2) and at 4660.242,
        4750.656 and 4765.562 MHz (J = 1/2), with rounded constants: the hyperfine shifts between them depend
        on the signs of all four magnetic constants."""
        w = 29979.2458
        L = m.levels(values(mult=2, Lambda=1, I2=1, B=18.535 * w, D=1.909e-3 * w, Aso=-139.05 * w, gamma=-.119 * w,
                            p=.235 * w, q=-.0387 * w, a=86.1, bF=-73.2, c=130.6, d=56.7), 7)
        level = {tuple(q): e for q, e in zip(L.qn.tolist(), L.energy)}

        def line(J2, lower, upper):
            N = 1
            return level[N, -1, J2, 2 * upper] - level[N, 1, J2, 2 * lower]
        f = {(a, b): line(3, a, b) for a in (1, 2) for b in (1, 2)}
        self.assertAlmostEqual(f[1, 1], 1665.4, delta=10)
        self.assertAlmostEqual(f[2, 2] - f[1, 1], 1667.359 - 1665.402, delta=.03)
        self.assertAlmostEqual(f[1, 2] - f[2, 1], 1720.530 - 1612.231, delta=.6)
        self.assertAlmostEqual(line(1, 1, 1) - line(1, 1, 0), 4750.656 - 4660.242, delta=.4)
        self.assertAlmostEqual(line(1, 0, 1) - line(1, 1, 1), 4765.562 - 4750.656, delta=.2)

    def test_without_the_nucleus(self):
        """Every level of linear-multiplet, in 2I + 1 components."""
        plain = LinearMultiplet()
        for S2, lam, minus, I2 in ((1, 1, 0, 1), (2, 0, 1, 2), (1, 0, 0, 3), (2, 1, 0, 0), (3, 2, 0, 1)):
            kw = dict(mult=S2 + 1, Lambda=lam, minus=minus, B=1.3, D=1e-4, gamma=.02, Aso=3.0 * bool(lam),
                      lam=.3, lambdaD=1e-3, p=.01, q=.02, o=.03)
            c = values(I2=I2, **kw)
            L, T = m.levels(c, 5), plain.levels(c[:13], 5)
            energy = {tuple(q): e for q, e in zip(T.qn.tolist(), T.energy)}
            self.assertEqual(sum(2 * L.J + 1), (I2 + 1) * sum(2 * T.J + 1))
            np.testing.assert_allclose(L.energy, [energy[tuple(q[:3])] for q in L.qn.tolist()], atol=1e-10)
            self.assertEqual(m._key_of(L), ((S2, lam, minus, I2), 5))

    def test_closed_shell(self):
        h = HyperfineLinear()
        names = [k.name for k in h.constants]
        c = np.zeros(len(names))
        for k, v in {"B": 1.3, "D": 1e-4, "2I_1": 3, "eQq_1": .2, "C_1": .03}.items():
            c[names.index(k)] = v
        L, T = m.levels(values(mult=1, B=1.3, D=1e-4, I2=3, eQq0=.2, cI=.03), 6), h.levels(c, 6)
        np.testing.assert_allclose(np.sort(L.energy), np.sort(T.energy), atol=1e-11)

    def test_derivatives(self):
        for kw in (dict(mult=2, Lambda=1, Aso=3.0), dict(mult=3, minus=1, lam=.7)):
            c = values(B=1.3, D=1e-4, gamma=.02, p=.01, q=.02, I2=2, **HYPERFINE, **kw)
            L = m.levels(c, 5)
            d = m.derivatives(L, np.arange(len(L)))
            energy = [i for i, k in enumerate(m.constants) if k.kind == "energy"]
            np.testing.assert_allclose(d[:, energy] @ c[energy], L.energy, atol=1e-10)
            for name in ("a", "d", "eQq2", "bF"):
                i, e = NAMES.index(name), []
                for s in (1e-6, -1e-6):
                    x = c.copy()
                    x[i] += s
                    e.append(m.levels(x, 5).energy)
                np.testing.assert_allclose((e[0] - e[1]) / 2e-6, d[:, i], atol=1e-5, err_msg=name)


class Intensities(unittest.TestCase):
    def test_sum_rules(self):
        """Far from J max all strength of one level: (2F+1) mu^2, for a perpendicular moment 2 mu_b^2."""
        cs = [values(mult=2, Lambda=lam, B=1.3, Aso=2.0 * lam, gamma=.05, p=.02 * lam, I2=2, **HYPERFINE)
              for lam in (0, 1)]
        A, B = (m.levels(c, 8) for c in cs)
        for L, U, cl, cu, mu, want in ((A, A, 0, 0, (.5, 9.0, 9.0), .25), (A, B, 0, 1, (9.0, .5, 9.0), .5),
                                       (B, A, 1, 0, (9.0, .5, 9.0), .25), (B, B, 1, 1, (.5, 9.0, 9.0), .25)):
            S = total(m, L, U, m.dipole(mu, cs[cl], cs[cu]))
            low = L.J <= 4
            np.testing.assert_allclose(S.sum(1)[low], want * (2 * L.J[low] + 1), rtol=1e-10)
            # the dipole changes the parity
            same = np.equal.outer(m.spin_class(L), m.spin_class(U))
            self.assertEqual(S[same].max(initial=0), 0)

    def test_magnetic_dipole(self):
        """Sum rule: (2F+1) <(L_z n + g S)^2> and no change of parity. For a Sigma state this is g^2 S(S+1)."""
        c = values(mult=3, minus=1, B=1.4, lam=2.0, gamma=-.01, I2=5, bF=-.002, c=.005, M1=1)
        L = m.levels(c, 9)
        S = total(m, L, L, m.dipole((1.0, 1.0, 0.0), c, c))
        low = L.J <= 4.5
        np.testing.assert_allclose(S.sum(1)[low], 2 * (G_S * MAGNETON_DEBYE) ** 2 * (2 * L.J[low] + 1), rtol=1e-10)
        self.assertEqual(S[np.not_equal.outer(m.spin_class(L), m.spin_class(L))].max(), 0)
        self.assertAlmostEqual(MAGNETON_DEBYE, 0.0092740, 7)

    def test_unresolved_band(self):
        """Without couplings the band is that of linear-multiplet with the same total intensity."""
        kw = dict(mult=2, B=1.3, gamma=.02)
        g, x = values(I2=3, **kw), values(I2=3, Lambda=1, Aso=5.0, p=.1, **kw)
        plain = LinearMultiplet()
        lists = []
        for model, a, b in ((m, g, x), (plain, g[:13], x[:13])):
            lists.append(simulate.line_list(model, model.levels(a, 7), model.levels(b, 7), origin=900.0,
                                            temperature=5.0, units="cm-1", cutoff=0.0,
                                            dipole=model.dipole((0.0, .7, 0.0), a, b)))
        bins = [np.histogram(l.freq, 400, (850, 950), weights=l.intensity)[0] for l in lists]
        np.testing.assert_allclose(*bins, atol=1e-10 * bins[1].max())


if __name__ == "__main__":
    unittest.main()
