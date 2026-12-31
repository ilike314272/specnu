"""The symmetric top and the quadrupole hyperfine model, checked against independent results."""
import unittest

import numpy as np

from specnu import Session
from specnu.core.simulate import line_list
from specnu.models import get_model
from specnu.models.quadrupole import casimir, sixj2

SYM = get_model("symmetric-top")
ASYM = get_model("asymmetric-top")
QUAD = get_model("asymmetric-top-quadrupole")
SRED = get_model("asymmetric-top-s")


def _sym(**kw):
    c = np.array([c.default for c in SYM.constants])
    for k, v in kw.items():
        c[[x.name for x in SYM.constants].index(k)] = v
    return c


def _asym(A=5.18, B=1.2, C=0.85, D=(1e-5, 2e-5, 3e-5, 0.0, 0.0)):
    c = np.zeros(15)
    c[:8] = [A, B, C, *D]
    return c


class SixJ(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(sixj2(2, 2, 2, 2, 2, 2), 1 / 6, places=15)
        self.assertAlmostEqual(sixj2(1, 1, 2, 1, 1, 2), 1 / 6, places=15)
        self.assertEqual(sixj2(2, 2, 8, 2, 2, 2), 0.0)                # triangle not closed

    def test_orthogonality(self):
        # sum over x of (2x+1)(2f+1) {a b x; d e f}{a b x; d e f'} = delta(f, f')
        a, b, d, e = 5, 3, 4, 6                                         # doubled
        for f in range(1, 10):
            for g in range(1, 10):
                s = sum((x + 1) * (f + 1) * sixj2(a, b, x, d, e, f) * sixj2(a, b, x, d, e, g)
                        for x in range(0, 20))
                expected = 1.0 if f == g and any(sixj2(a, b, x, d, e, f)
                                                 for x in range(20)) else 0.0
                self.assertAlmostEqual(s, expected, places=12)


class SymmetricTop(unittest.TestCase):
    def test_matches_the_asymmetric_top_with_b_equal_c(self):
        c = _sym(B=0.85, A=5.18, DJ=1e-5, DJK=2e-5, DK=3e-5)
        L = SYM.levels(c, 8)
        La = ASYM.levels(_asym(5.18, 0.85, 0.85), 8)
        np.testing.assert_allclose(np.sort(L.energy), np.sort(La.energy), atol=1e-12)
        a = line_list(SYM, L, L, origin=1000, temperature=20, dipole=(1, 0, 0), units="cm-1", cutoff=0)
        b = line_list(ASYM, La, La, origin=1000, temperature=20, dipole=(1, 0, 0), units="cm-1",
                      cutoff=0)
        self.assertEqual(len(a), len(b))
        np.testing.assert_allclose(a.freq, b.freq, atol=1e-10)
        # lines at the same frequency may come in another order
        f = np.round(a.freq, 8)
        for x in np.unique(f):
            self.assertAlmostEqual(a.intensity[f == x].sum() / b.intensity[f == x].sum(), 1, 10)

    def test_coriolis_and_labels(self):
        c = _sym(B=0.8, A=5.0, Azeta=0.3, etaJ=1e-4, etaK=2e-4, **{"E state": 1})
        L = SYM.levels(c, 5)
        for (J, K, l, p), e in zip(L.qn, L.energy):
            x, kl = J * (J + 1), K * l
            expected = 0.8 * x + 4.2 * K * K + (-0.6 + 1e-4 * x + 2e-4 * K * K) * kl
            self.assertAlmostEqual(e, expected, places=12)
        self.assertEqual(len(L), sum(2 * (2 * J + 1) for J in range(6)))

    def test_perpendicular_sum_rule(self):
        A_state = SYM.levels(_sym(), 9)
        E_state = SYM.levels(_sym(**{"E state": 1}), 9)

        def total(lower, upper, J):
            """Strength from each level of J in `lower` to all of `upper`."""
            out = np.zeros(int((lower.J == J).sum()))
            for a, b in SYM.block_pairs(lower, upper):
                if lower.J[lower.offset[a]] == J:
                    at = np.arange(lower.offset[a], lower.offset[a + 1]) - np.flatnonzero(lower.J == J)[0]
                    out[at] += SYM.strengths(lower, a, upper, b, (0, 1, 0)).sum(1)
            return out
        for J in range(1, 8):
            np.testing.assert_allclose(total(A_state, E_state, J), 2 * (2 * J + 1), rtol=1e-12)
            np.testing.assert_allclose(total(E_state, A_state, J), 2 * J + 1, rtol=1e-12)

    def test_derivatives(self):
        c = _sym(Azeta=0.2, DJ=1e-6, HK=1e-9, **{"E state": 1})
        L = SYM.levels(c, 6)
        D = SYM.derivatives(L, np.arange(len(L)))
        np.testing.assert_allclose(D @ c, L.energy, atol=1e-11)

    def test_spin_classes(self):
        L = SYM.levels(_sym(), 4)
        k = SYM.spin_class(L)
        K, J, p = L.qn[:, 1], L.J, L.qn[:, 3]
        self.assertTrue(((k == 2) == (K % 3 != 0)).all())
        self.assertTrue((k[(K == 0) & (J % 2 == 0)] == 0).all())
        self.assertTrue((k[(K == 0) & (J % 2 == 1)] == 1).all())
        self.assertTrue(set(k[(K == 3)].tolist()) == {0, 1})


class Quadrupole(unittest.TestCase):
    def test_symmetric_limit_matches_the_textbook_formula(self):
        rot = _asym(5.18, 0.85, 0.85)
        Q = QUAD.levels(np.r_[rot, -0.1, 0.0, 2], 6)
        R = ASYM.levels(rot, 6)
        for (J, Ka, Kc, F2), e in zip(Q.qn, Q.energy):
            r = R.energy[(R.qn[:, 0] == J) & (R.qn[:, 1] == Ka) & (R.qn[:, 2] == Kc)][0]
            I, F = 1, F2 / 2
            x = J * (J + 1)
            if J:
                Cc = F * (F + 1) - I * (I + 1) - x
                Y = (0.75 * Cc * (Cc + 1) - I * (I + 1) * x) / (2 * I * (2 * I - 1) * (2 * J - 1)
                                                                  * (2 * J + 3))
                r += -0.1 * (3 * Ka * Ka / x - 1) * Y
            self.assertAlmostEqual(e, r, places=10)

    def test_small_coupling_matches_first_order(self):
        rot = _asym()
        R = ASYM.levels(rot, 5)
        chi = np.array([-3e-5, 2e-5])
        Q = QUAD.levels(np.r_[rot, chi, 3], 5)
        D = QUAD.derivatives(Q, np.arange(len(Q)))
        for i, (J, Ka, Kc, F2) in enumerate(Q.qn):
            r = R.energy[(R.qn[:, 0] == J) & (R.qn[:, 1] == Ka) & (R.qn[:, 2] == Kc)][0]
            self.assertAlmostEqual(Q.energy[i], r + D[i, 15:17] @ chi, delta=1e-9)

    def test_derivatives_against_differences(self):
        c = np.r_[_asym(), -0.05, 0.03, 2]
        Q = QUAD.levels(c, 5)
        D = QUAD.derivatives(Q, np.arange(len(Q)))
        for k in (0, 1, 2, 3, 15, 16):
            h = 1e-5
            up, down = c.copy(), c.copy()
            up[k] += h
            down[k] -= h
            num = (QUAD.levels(up, 5).energy - QUAD.levels(down, 5).energy) / (2 * h)
            np.testing.assert_allclose(D[:, k], num, atol=1e-6)

    def test_without_coupling_the_spectrum_is_the_rotors(self):
        rot = _asym()
        for I2 in (2, 3, 5):
            Q = QUAD.levels(np.r_[rot, 0.0, 0.0, I2], 6)
            R = ASYM.levels(rot, 6)
            a = line_list(QUAD, Q, Q, origin=0, temperature=10, dipole=(1, 0.5, 0.3),
                          units="cm-1", cutoff=0)
            b = line_list(ASYM, R, R, origin=0, temperature=10, dipole=(1, 0.5, 0.3),
                          units="cm-1", cutoff=0)
            self.assertAlmostEqual(a.intensity.sum() / b.intensity.sum(), 1.0, places=10)
            fa = np.round(a.freq, 8)
            for f, s in zip(b.freq, b.intensity):
                self.assertAlmostEqual(a.intensity[fa == np.round(f, 8)].sum() / s, 1.0, places=8)

    def test_strongest_component_follows_delta_f_equal_delta_j(self):
        Q = QUAD.levels(np.r_[_asym(), -0.05, 0.0, 2], 3)
        lines = line_list(QUAD, Q, Q, origin=0, temperature=5, dipole=(1, 0, 0), units="cm-1",
                          cutoff=0)
        lo, up = Q.qn[lines.lower], Q.qn[lines.upper]
        top = np.argmax(lines.intensity)
        self.assertEqual(up[top, 3] - lo[top, 3], 2 * (up[top, 0] - lo[top, 0]))

    def test_casimir_is_zero_for_j_zero(self):
        self.assertEqual(casimir(0, 2, 2), 0.0)


class SReduction(unittest.TestCase):
    def setUp(self):
        a = np.zeros(15)
        a[:8] = [3.1, 1.2, 0.9, 1e-5, 2e-5, 3e-5, 4e-6, 0.0]
        a[8:13] = [1e-9, 2e-9, 3e-9, 4e-9, 5e-10]
        s = np.zeros(15)
        s[:6], s[6], s[8:12], s[12] = a[:6], -a[6], a[8:12], a[12]
        self.a, self.s = a, s

    def test_same_as_the_a_reduction_where_they_agree(self):
        # d1 J^2 (J+^2 + J-^2) is -dJ of the A reduction, h1 is hJ
        La, Ls = ASYM.levels(self.a, 10), SRED.levels(self.s, 10)
        np.testing.assert_array_equal(La.qn, Ls.qn)
        np.testing.assert_allclose(La.energy, Ls.energy, atol=1e-10)

    def test_against_a_full_matrix(self):
        from specnu.models.s_reduction import _operators
        c = self.s.copy()
        c[7], c[13], c[14] = 3e-6, 2e-9, 1e-9
        L = SRED.levels(c, 9)
        for J in range(10):
            H = sum(x * o.toarray() for x, o in zip(c, _operators(J)))
            np.testing.assert_allclose(np.sort(L.energy[L.J == J]), np.linalg.eigvalsh(H), atol=1e-10)
        D = SRED.derivatives(L, np.arange(len(L)))
        np.testing.assert_allclose(D @ c, L.energy, atol=1e-10)

    def test_ladder_operator_matrix(self):
        from specnu.models.s_reduction import _operators
        J = 3
        x = J * (J + 1.0)
        z2, b = _operators(J)[0].toarray(), _operators(J)[1].toarray()
        # coefficient of B is (J^2 - Ja^2)/2 + (J+^2 + J-^2)/4 = Jb^2: its trace is x (2J+1)/3
        self.assertAlmostEqual(np.trace(b), x * (2 * J + 1) / 3, places=12)
        self.assertAlmostEqual(np.trace(z2), x * (2 * J + 1) / 3, places=12)


class InSession(unittest.TestCase):
    def test_both_models_run_in_a_session(self):
        for name in ("symmetric-top", "asymmetric-top-quadrupole", "asymmetric-top-s"):
            s = Session()
            s.update({"model": name, "params": {"jmax": 6}})
            r = s.simulate()
            self.assertGreater(len(r.lines), 10, name)


if __name__ == "__main__":
    unittest.main()
