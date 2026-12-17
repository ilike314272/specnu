"""Molecules of any spin and 2-E states, against models that are verified on their own."""
import unittest

import numpy as np
import scipy.sparse as sp

from specnu.core import units as U
from specnu.core.simulate import line_list
from specnu.models import get_model
from specnu.models.doublet import _angular

ANY, LIN, TOP = (get_model(n) for n in ("asymmetric-multiplet", "linear-multiplet", "symmetric-top-e"))


def vec(m, **kw):
    names = [c.name for c in m.constants]
    assert set(kw) <= set(names), kw
    return np.array([kw.get(n, 0.0) for n in names], float)


ROT = dict(A=5.1, B=1.3, C=1.0, DJ=1e-5, DJK=2e-5, DK=3e-5, dJ=1e-6, dK=4e-6)
EPS = dict(eaa=-.3, ebb=.1, ecc=.05, eab=.07, ebc=.04, eac=-.06)


def by_j(levels, J2=None):
    J = np.round(2 * levels.J).astype(int)
    return {j: np.sort(levels.energy[J == j]) for j in np.unique(J)}


def spectrum(m, g, x, jmax, mu):
    if hasattr(m, "dipole"):
        mu = m.dipole(mu, g, x)
    l = line_list(m, m.levels(g, jmax), m.levels(x, jmax), origin=1000., temperature=30., dipole=mu,
                  units="cm-1", cutoff=0.0)
    keep = l.intensity > 1e-9 * l.intensity.max()
    f, s = l.freq[keep], l.intensity[keep]
    start = np.flatnonzero(np.append(True, np.diff(f) > 1e-7))      # merge coinciding lines
    return f[start], np.add.reduceat(s, start)


class Shared(unittest.TestCase):
    def slopes(self, m, c, jmax=4):
        L = m.levels(c, jmax)
        D = m.derivatives(L, np.arange(len(L)))
        for k, q in enumerate(m.constants):
            if q.kind != "energy":
                continue
            h = 1e-6 * max(1, abs(c[k])) / max(1, np.abs(D[:, k]).max() / 100)
            e = [np.concatenate(list(by_j(m.levels(c + s * h * (np.arange(len(c)) == k), jmax)).values()))
                 for s in (1, -1)]
            J = np.round(2 * L.J).astype(int)
            mine = np.concatenate([D[J == j, k][np.argsort(L.energy[J == j])] for j in np.unique(J)])
            # sums over groups of close levels do not depend on how those are ordered
            np.testing.assert_allclose(mine.sum(), ((e[0] - e[1]) / 2 / h).sum(),
                                       atol=1e-4 * (1 + np.abs(mine).max()), err_msg=q.name)
            np.testing.assert_allclose(np.sort(mine), np.sort((e[0] - e[1]) / 2 / h),
                                       atol=2e-2 * (1 + np.abs(mine).max()), err_msg=q.name)


class AnySpin(Shared):
    def test_singlet_is_the_asymmetric_top(self):
        m = get_model("asymmetric-top")
        a, b = m.levels(vec(m, **ROT), 9), ANY.levels(vec(ANY, mult=1, **ROT), 9)
        i, k = np.lexsort(a.qn.T), np.lexsort(b.qn[:, :3].T)
        np.testing.assert_array_equal(a.qn[i], b.qn[k, :3])
        np.testing.assert_allclose(a.energy[i], b.energy[k], atol=1e-10)
        x = ROT | {"A": 4.9}
        for mu in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.4, 1, .7)):
            p = spectrum(m, vec(m, **ROT), vec(m, **x), 7, mu)
            q = spectrum(ANY, vec(ANY, mult=1, **ROT), vec(ANY, mult=1, **x), 7, mu)
            np.testing.assert_allclose(p[0], q[0], atol=1e-9)
            np.testing.assert_allclose(p[1], q[1], rtol=1e-6)

    def test_doublet(self):
        m = get_model("spin-rotation-c1")
        a, b = m.levels(vec(m, **ROT, **EPS), 7), ANY.levels(vec(ANY, mult=2, **ROT, **EPS), 7)
        np.testing.assert_allclose(a.energy, b.energy, atol=1e-10)
        np.testing.assert_array_equal(a.qn, b.qn)

    def test_triplet_spin_spin_coupling(self):
        """N = 0, J = 1: second-order shifts apart, the three states of D and E; and the trace."""
        D, E = .1, .02
        c = vec(ANY, mult=3, A=500., B=400., C=350., Dss=D, Ess=E)
        L = ANY.levels(c, 1)
        low = np.sort(L.energy[L.qn[:, 0] == 0])
        # <S_g> terms average out over rotation: N = 0 is only shifted in second order
        self.assertLess(np.abs(low).max(), D * D / 100)
        # a frozen rotor: without rotation the spin levels are D/3 +- E and -2D/3, (2J+1) times
        L = ANY.levels(vec(ANY, mult=3, Dss=D, Ess=E), 4)
        for e in by_j(L).values():
            want = np.sort(np.repeat([D / 3 + E, D / 3 - E, -2 * D / 3], len(e) // 3))
            np.testing.assert_allclose(e, want, atol=1e-13)

    def test_axes_can_be_renamed(self):
        """A permutation of the axes changes names, not energies (without distortion)."""
        import itertools
        B, e = dict(zip("abc", (3.1, 1.7, 1.2))), EPS
        tensor = np.array([[.2, .03, -.05], [.03, -.15, .04], [-.05, .04, -.05]])  # spin-spin
        for mult in (3, 4):
            ref = None
            for p in itertools.permutations("abc"):
                new = {"e" + "".join(sorted(x + y)): e["e" + "".join(sorted(p["abc".index(x)] + p["abc".index(y)]))]
                       for x, y in ("aa", "bb", "cc", "ab", "bc", "ac")}
                d = [tensor["abc".index(q), "abc".index(q)] for q in p]
                c = vec(ANY, mult=mult, A=B[p[0]], B=B[p[1]], C=B[p[2]], **new,
                        Dss=1.5 * d[0], Ess=.5 * (d[1] - d[2]))
                got = np.concatenate(list(by_j(ANY.levels(c, 4)).values()))
                ref = got if ref is None else ref
                np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_derivatives_and_real_matrices(self):
        for mult in (1, 2, 3, 4):
            c = vec(ANY, mult=mult, **ROT, **EPS, Dss=.1, Ess=.03)
            self.slopes(ANY, c)
            self.assertTrue(all(v.dtype == float for v in ANY.levels(c, 4).vectors))

    def test_sum_rule_and_spin_change(self):
        c, x = vec(ANY, mult=3, **ROT, **EPS, Dss=.2), vec(ANY, mult=3, A=4.8, B=1.2, C=1., Ess=.1)
        L, V = ANY.levels(c, 4), ANY.levels(x, 6)
        mu = (1., .5, -2.)
        total = np.zeros(len(L))
        for i, j in ANY.block_pairs(L, V):
            total[L.offset[i]:L.offset[i + 1]] += ANY.strengths(L, i, V, j, mu).sum(1)
        np.testing.assert_allclose(total, (2 * L.J + 1) * np.dot(mu, mu), rtol=1e-11)
        self.assertEqual(ANY.block_pairs(L, ANY.levels(vec(ANY, mult=1, **ROT), 4)), [])
        self.assertEqual(ANY.block_pairs(L, ANY.levels(vec(ANY, mult=2, **ROT), 4)), [])


class Linear(Shared):
    def test_doublets(self):
        m = get_model("linear-doublet")
        for kw in (dict(Lambda=0, gamma=.1), dict(Lambda=0, minus=1, gamma=.1),
                   dict(Lambda=1, Aso=30, gamma=.05, p=.02, q=-.01), dict(Lambda=2, Aso=-20)):
            kw |= dict(B=1.7, D=1e-5, H=1e-9)
            a, b = m.levels(vec(m, **kw), 9), LIN.levels(vec(LIN, mult=2, **kw), 9)
            key = lambda x: sorted((*map(int, q), round(float(e), 9)) for q, e in zip(x.qn, x.energy))
            np.testing.assert_allclose(key(a), key(b), atol=1e-8)
        g, x = dict(B=1.7, gamma=.1), dict(Lambda=1, B=1.5, Aso=30, p=.02)
        for minus in (0, 1):
            p = spectrum(m, vec(m, **g, minus=minus), vec(m, **x), 7, (1, 1, 0))
            q = spectrum(LIN, vec(LIN, mult=2, **g, minus=minus), vec(LIN, mult=2, **x), 7, (1, 1, 0))
            np.testing.assert_allclose(p, q, rtol=1e-7)

    def test_singlets(self):
        L = LIN.levels(vec(LIN, mult=1, B=2., D=1e-4), 8)
        J = np.arange(9)
        np.testing.assert_allclose(L.energy, 2 * J * (J + 1) - 1e-4 * (J * (J + 1)) ** 2, atol=1e-11)
        self.assertTrue((L.qn[:, 1] == 1).all())
        L = LIN.levels(vec(LIN, mult=1, Lambda=1, B=2., q=.02), 8)
        e, f = (L.energy[L.qn[:, 1] == s] for s in (1, -1))
        np.testing.assert_allclose(np.abs(e - f), .02 * J[1:] * (J[1:] + 1), atol=1e-11)

    def test_oxygen(self):
        """X 3-Sigma-(g) of O2: microwave lines near 60 and at 118.75 GHz, and the Zeeman-free
        closed form of Schlapp."""
        f = U.PER_WAVENUMBER["MHz"]
        c = vec(LIN, mult=3, minus=1, B=43100.43 / f, D=.145123 / f, gamma=-252.58634 / f,
                **{"lambda": 59501.342 / f})
        L = LIN.levels(c, 12)
        at = {(q[0], q[2] // 2): e * f for q, e in zip(L.qn.tolist(), L.energy)}
        self.assertAlmostEqual(at[1, 1] - at[1, 0], 118750.3, delta=40)
        self.assertAlmostEqual(at[1, 1] - at[1, 2], 56264.8, delta=40)
        self.assertAlmostEqual(at[3, 3] - at[3, 4], 58446.6, delta=40)
        self.assertAlmostEqual(at[9, 9] - at[9, 10], 61150.6, delta=60)
        even = L.qn[:, 0] % 2 == 0              # parity of 3-Sigma-: -(-1)^N
        np.testing.assert_array_equal(LIN.spin_class(L) == 0, ~even)

    def test_triplet_pi_limits(self):
        """Case (a): three ladders spaced by A; the sum of eigenvalues is the trace."""
        L = LIN.levels(vec(LIN, mult=3, Lambda=1, B=.01, Aso=100.), 6)
        for om, want in ((0, -100), (1, 0), (2, 100)):
            self.assertEqual(sum(np.abs(L.energy[L.qn[:, 2] == 12] - want) < 2), 2, om)
        c = vec(LIN, mult=3, Lambda=1, B=.5, Aso=20., o=.3, p=.02, q=.001)
        L = LIN.levels(c, 5)
        low = L.energy[L.qn[:, 2] == 0]         # J = 0 is Omega = 0, split by o + p + q
        self.assertAlmostEqual(np.ptp(low), 2 * .321, delta=1e-9)

    def test_parity_and_sum_rule(self):
        mu = (1., 1., 0)
        for g, x in ((dict(mult=3, minus=1), dict(mult=3, Lambda=1, Aso=5, o=.1)),
                     (dict(mult=3), dict(mult=3, Lambda=1, Aso=5)),
                     (dict(mult=1), dict(mult=1, Lambda=1, q=.01)),
                     (dict(mult=4, Lambda=1, Aso=9, p=.1), dict(mult=4, Lambda=2, Aso=3)),
                     (dict(mult=3, minus=1, **{"lambda": 1}), dict(mult=3, minus=1))):
            g, x = vec(LIN, B=1.5, **g), vec(LIN, B=1.4, **x)
            L, V = LIN.levels(g, 5), LIN.levels(x, 8)
            d, n = LIN.dipole(mu, g, x), 0
            cl, cv = LIN.spin_class(L), LIN.spin_class(V)
            total = np.zeros(len(L))
            for i, j in LIN.block_pairs(L, V):
                S = LIN.strengths(L, i, V, j, d)
                a, b = np.nonzero(S > 1e-9)
                self.assertTrue((cl[L.offset[i] + a] != cv[V.offset[j] + b]).all())
                total[L.offset[i]:L.offset[i + 1]] += S.sum(1)
                n += len(a)
            self.assertGreater(n, 12)
            ratio = total / (2 * L.J + 1)
            self.assertLess(np.ptp(ratio), 1e-9)
            self.assertGreater(ratio.min(), .9)

    def test_derivatives(self):
        for kw in (dict(mult=3, minus=1), dict(mult=3, Lambda=1, Aso=5, o=.1, p=.2, q=.01),
                   dict(mult=1), dict(mult=4, Lambda=2, Aso=3)):
            self.slopes(LIN, vec(LIN, B=1.3, gamma=.1, **{"lambda": .7, "lambdaD": 1e-3}, **kw), 6)


class ElectronicE(Shared):
    C = dict(E=1, A=5.2, B=.93, DN=1e-6, DNK=2e-5, DK=3e-5, eaa=-1.3, ebc=-.05, Aso=-60, Azt=1.7,
             eta=1e-4)
    JT = dict(h1=.05, h2=.09, e1=.04, e2a=-.07, e2b=.03, etaK=-2e-4, aD=3e-3,
              h1N=1e-3, h2N=2e-3, h1K=-1e-3, h2K=1.5e-3, h4=2e-3, HN=1e-6, HNK=2e-5, HKN=3e-5, HK=4e-5)

    def test_without_jahn_teller_terms(self):
        m = get_model("coupled-states")
        a = TOP.levels(vec(TOP, **self.C | {"eta": 0}), 8)
        b = m.levels(vec(m, states=2, A=5.2, B=.93, C=.93, DJ=1e-6, DJK=2e-5, DK=3e-5, eaa=-1.3, ebb=-.05,
                         ecc=-.05, aa=-60, Ga=1.7), 8)
        for x, y in zip(by_j(a).values(), by_j(b).values()):
            np.testing.assert_allclose(x, y, atol=1e-10)

    def test_a1_state(self):
        m = get_model("spin-rotation-c1")
        a = TOP.levels(vec(TOP, E=0, A=5., B=.8, DNK=1e-5, eaa=.1, ebc=.02), 8)
        b = m.levels(vec(m, A=5., B=.8, C=.8, DJK=1e-5, eaa=.1, ebb=.02, ecc=.02), 8)
        for x, y in zip(by_j(a).values(), by_j(b).values()):
            np.testing.assert_allclose(x, y, atol=1e-11)

    def test_threefold_symmetry(self):
        """Every term commutes with exp(2 pi i G/3), G = L - N_a; E levels come in pairs."""
        c = vec(TOP, **self.C, **self.JT)
        for J2 in (1, 3, 9):
            p = TOP._pattern(J2, 1)
            M = lambda k: sp.csr_matrix((np.asarray(k).ravel(), (p.row, p.col)), (p.size,) * 2)
            P = M(p.extra[2])
            self.assertAlmostEqual(abs(P @ P - P).max(), 0, 12)
            for k, q in enumerate(TOP.constants):
                O = M(p.re[:, [k]].toarray())
                self.assertAlmostEqual(abs(O @ P - P @ O).max(), 0, 10, q.name)
                self.assertFalse(k in p.im_terms)
        L = TOP.levels(c, 9)
        for J2 in range(1, 20, 2):
            e = np.sort(L.energy[(L.qn[:, 4] == J2) & (L.qn[:, 2] == 1)])
            np.testing.assert_allclose(e[::2], e[1::2], atol=1e-10)
        a = L.qn[:, 2] == 0
        self.assertEqual(len(np.unique(L.qn, axis=0)), len(L))
        self.assertAlmostEqual(a.sum() / len(L), 1 / 3, delta=.02)

    def test_terms_do_something_and_derivatives(self):
        base = TOP.levels(vec(TOP, **self.C), 5).energy.copy()
        for k, v in self.JT.items():
            self.assertGreater(np.abs(np.sort(TOP.levels(vec(TOP, **self.C, **{k: v}), 5).energy)
                                      - np.sort(base)).max(), 1e-3, k)
        self.slopes(TOP, vec(TOP, **self.C, **self.JT))

    def test_lines(self):
        g, x = vec(TOP, **self.C, **self.JT), vec(TOP, E=0, A=4.9, B=.75, ebc=.01)
        L, V = TOP.levels(g, 4), TOP.levels(x, 6)
        for lo, up, mu, unit in ((L, V, (0, 1., 0), 1), (L, TOP.levels(g, 6), (1., 0, 0), 1)):
            total = np.zeros(len(lo))
            for i, j in TOP.block_pairs(lo, up):
                S = TOP.strengths(lo, i, up, j, mu)
                a, b = np.nonzero(S > 1e-9)
                np.testing.assert_array_equal(lo.qn[lo.offset[i] + a, 2], up.qn[up.offset[j] + b, 2])
                total[lo.offset[i]:lo.offset[i + 1]] += S.sum(1)
            np.testing.assert_allclose(total, (2 * lo.J + 1) * unit, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
