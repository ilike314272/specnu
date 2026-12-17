"""Doublets without symmetry, coupled electronic states, and linear molecules."""
import itertools
import unittest

import numpy as np

from specnu.models import get_model
from specnu.session import InputError, Session

SR, C1, TWO, LINEAR = (get_model(n) for n in ("spin-rotation", "spin-rotation-c1",
                                              "coupled-states", "linear-doublet"))
SEXTIC = ("HJ", "HJK", "HKJ", "HK", "hJ", "hJK", "hK")
SPIN = np.array([5.6, 1.45, 1.15, 1e-4, 2e-4, 3e-4, 1e-5, 2e-5, -.3, .12, .05, .2] + [0] * 7)


def vector(model, **values):
    c = {k.name: 0.0 for k in model.constants} | ({"states": 2} if model is TWO else {})
    assert not set(values) - set(c)
    return np.array([(c | values)[k.name] for k in model.constants], float)


def spin(model, scale=1.0, **more):
    return vector(model, **dict(zip((c.name for c in SR.constants), (SPIN * scale).tolist())), **more)


def strengths(model, cl, cu, mu, jl=4, ju=5):
    """Energies and the full strength matrix, rows sorted by J and energy."""
    lo, up = model.levels(cl, jl), model.levels(cu, ju)
    if hasattr(model, "dipole"):
        mu = model.dipole(mu, cl, cu)
    S = np.zeros((len(lo), len(up)))
    for i, j in model.block_pairs(lo, up):
        S[lo.offset[i]:lo.offset[i + 1], up.offset[j]:up.offset[j + 1]] = \
            model.strengths(lo, i, up, j, mu)
    a, b = (np.lexsort((x.energy, x.J)) for x in (lo, up))
    return lo, up, S[np.ix_(a, b)], S


class Derivatives(unittest.TestCase):
    def check(self, model, c, jmax=4, h=1e-5, tol=1e-5):
        L = model.levels(c, jmax)
        d = model.derivatives(L, np.arange(len(L)))
        order = np.lexsort((L.energy, L.J))
        for k, q in enumerate(model.constants):
            if q.kind != "energy":      # whole numbers, and dipole components do not move levels
                self.assertFalse(d[:, k].any())
                continue
            step = np.zeros(len(c))
            size = h / max(1, np.abs(d[:, k]).max() / 100)
            step[k] = size
            e = []
            for x in (c + step, c - step):
                m = model.levels(x, jmax)
                e.append(m.energy[np.lexsort((m.energy, m.J))])
            slope = (e[0] - e[1]) / (2 * size)
            err = np.abs(slope - d[order, k]).max() / (1 + np.abs(slope).max())
            self.assertLess(err, tol, q.name)

    def test_c1(self):
        self.check(C1, spin(C1, ebc=.11, eac=.07, Dz=.02, Dx=.03, D3=.001))

    def test_two_states(self):
        rng = np.random.default_rng(2)
        more = {c.name: rng.normal() * .05 for c in TWO.constants[16:] if c.kind == "energy" and c.name not in SEXTIC}
        self.check(TWO, spin(TWO, ebc=.1, eac=.05, dE=20.0, **more))

    def test_linear(self):
        self.check(LINEAR, vector(LINEAR, Lambda=1, B=1.7, D=1e-3, H=1e-6, gamma=.1, Aso=20,
                                  p=.1, q=.03), tol=1e-4)
        self.check(LINEAR, vector(LINEAR, B=2, gamma=.1, minus=1))
        self.check(LINEAR, vector(LINEAR, Lambda=2, B=2, Aso=3, gamma=.2))


class NoSymmetry(unittest.TestCase):
    def test_same_as_the_model_with_a_plane(self):
        for model, more in ((C1, {}), (TWO, {"states": 1})):
            for mu in ((1.2, -.7, 0), (0, 0, .9)):
                a = strengths(SR, SPIN, SPIN * 1.02, mu)
                b = strengths(model, spin(model, **more), spin(model, 1.02, **more), mu)
                for x, y in zip(a[:2], b[:2]):
                    np.testing.assert_allclose(np.sort(x.energy), np.sort(y.energy), atol=1e-11)
                np.testing.assert_allclose(a[2], b[2], atol=1e-10)

    def test_naming_the_axes_differently_changes_nothing(self):
        rng = np.random.default_rng(3)
        R, T, mu = np.array([5., 2, 1]), rng.normal(size=(3, 3)) * .1, np.array([1., .5, -.8])
        T = T + T.T
        ref = None
        for p in itertools.permutations(range(3)):
            p = list(p)
            r, t, m = R[p], T[np.ix_(p, p)], mu[p]
            if np.linalg.det(np.eye(3)[p]) < 0:     # keep the axes right-handed
                t, m = t * np.outer([-1, 1, 1], [-1, 1, 1]), m * [-1, 1, 1]
            def c(f):
                return vector(C1, A=r[0] * f, B=r[1], C=r[2], DJ=1e-3, eaa=t[0, 0], ebb=t[1, 1],
                              ecc=t[2, 2], eab=t[0, 1], ebc=t[1, 2], eac=t[0, 2])
            lo, up, S, _ = strengths(C1, c(1), c(1), tuple(m))
            got = np.sort(lo.energy), S
            ref = ref or got
            np.testing.assert_allclose(got[0], ref[0], atol=1e-11)
            np.testing.assert_allclose(got[1], ref[1], atol=1e-9)

    def test_torsion_terms(self):       # on a symmetric top Dz N_a + D3 N_a^3 are diagonal
        L = C1.levels(vector(C1, A=5, B=1, C=1, Dz=.1, D3=.01), 3)
        want = sorted(n * (n + 1) + 4 * k * k + .1 * k + .01 * k ** 3
                      for J2 in (1, 3, 5, 7) for n in ((J2 - 1) // 2, (J2 + 1) // 2)
                      for k in range(-n, n + 1))
        np.testing.assert_allclose(np.sort(L.energy), want, atol=1e-12)

    def test_sum_rule(self):
        c = spin(C1, ebc=.1, eac=.2, Dz=.1)
        lo, _, _, S = strengths(C1, c, c, (1., .5, -2.))
        np.testing.assert_allclose(S.sum(1), (2 * lo.J + 1) * 5.25, rtol=1e-12)


class CoupledStates(unittest.TestCase):
    def test_without_coupling_there_are_two_spectra(self):
        c = spin(TWO, dE=7.0, **{"A2-A": .3})
        L = TWO.levels(c, 4)
        a, b = SPIN, SPIN.copy()
        b[0] += .3
        for state, want in ((1, SR.levels(a, 4).energy), (2, SR.levels(b, 4).energy + 7)):
            np.testing.assert_allclose(np.sort(L.energy[L.qn[:, 0] == state]), np.sort(want),
                                       atol=1e-11)

    def test_exact_cases(self):
        L = TWO.levels(vector(TWO, dE=3.0, aa=4.0), 2)              # no rotation
        want = 1.5 + np.array([-1, 1]) * np.sqrt(1.5 ** 2 + 2 ** 2)
        np.testing.assert_allclose(np.unique(np.round(L.energy, 10)), want)
        L = TWO.levels(vector(TWO, A=5, B=1, C=1, dE=3.0, Ga=.4), 3)
        want = sorted(n * (n + 1) + 4 * k * k + 1.5 + s * np.hypot(1.5, .8 * k)
                      for J2 in (1, 3, 5, 7) for n in ((J2 - 1) // 2, (J2 + 1) // 2)
                      for k in range(-n, n + 1) for s in (-1, 1))
        np.testing.assert_allclose(np.sort(L.energy), want, atol=1e-11)

    def test_labels_are_unique_and_dipoles_add_up(self):
        one = spin(TWO, states=1)
        c = spin(TWO, dE=20., Ga=.5, Gc=.1, aa=-40., ac=3., ab=2., m2b=.5, m2c=2.)
        lo, up, _, S = strengths(TWO, one, c, (1., 0., 0.))
        self.assertEqual(len(np.unique(up.qn, axis=0)), len(up))
        np.testing.assert_allclose(S.sum(1), (2 * lo.J + 1) * 5.25, rtol=1e-11)


class LinearMolecule(unittest.TestCase):
    def test_oh_ground_state(self):
        """Lambda doubling of the lowest level, measured at 1665-1667 MHz."""
        c = vector(LINEAR, Lambda=1, B=18.5353, D=.00190896, Aso=-139.051, gamma=-.1193,
                   p=.23509, q=-.03868)
        L = LINEAR.levels(c, 3)
        e = np.sort(L.energy[L.qn[:, 2] == 3])
        self.assertAlmostEqual((e[1] - e[0]) * 29979.2458, 1666, delta=3)

    def test_sigma_state(self):
        for minus in (0, 1):
            L = LINEAR.levels(vector(LINEAR, B=2, gamma=.1, minus=minus), 4)
            n, ef, J = L.qn[:, 0], L.qn[:, 1], L.J
            f1 = J > n
            np.testing.assert_allclose(L.energy, 2 * n * (n + 1) + np.where(f1, .05 * n,
                                                                            -.05 * (n + 1)))
            self.assertTrue((ef == np.where(f1, 1, -1) * (-1) ** minus).all())

    def test_lambda_doubling_is_the_textbook_matrix(self):
        """Zare's matrix with R^2 = N^2 - 1, as the SpecView models meant it."""
        from specnu.legacy import _linear
        B, g, A, p, q = 2.0, .1, 15.0, .3, .05
        new, _, offset = _linear([B, 0, 0, g, A, p, q], 1)[0]
        L = LINEAR.levels(vector(LINEAR, **new), 5)
        for J2 in (3, 5, 9, 11):
            x, want = (J2 + 1) / 2, []
            r = np.sqrt(x * x - 1)
            for s in (-1, 1):
                off = -r * (B + q / 2 * (1 + s * x) + p / 4 - g / 2)
                want += np.linalg.eigvalsh(
                    [[B * x * x - A / 2 - g + q / 2 * (1 + s * x) ** 2 + p / 2 * (1 + s * x), off],
                     [off, B * (x * x - 2) + A / 2 + q / 2 * (x * x - 1)]]).tolist()
            np.testing.assert_allclose(np.sort(L.energy[L.qn[:, 2] == J2]) + offset, sorted(want))

    def test_selection_and_sum_rules(self):
        S0, Sm, P, D = (dict(B=2), dict(B=2, minus=1), dict(Lambda=1, B=1.9), dict(Lambda=2, B=1.9))
        for a, b, total in ((S0, P, 2), (Sm, P, 2), (P, S0, 1), (P, Sm, 1), (S0, S0, 1), (P, P, 1),
                            (P, D, 1), (S0, Sm, 0), (S0, D, 0)):
            lo, up, _, S = strengths(LINEAR, vector(LINEAR, **a), vector(LINEAR, **b), (1, 1, 0))
            np.testing.assert_allclose(S.sum(1), total * (2 * lo.J + 1), atol=1e-12, err_msg=f"{a}{b}")
            i, j = np.nonzero(S > 1e-10)
            parity = [x.qn[:, 1] * (-1) ** ((x.qn[:, 2] - 1) // 2) for x in (lo, up)]
            self.assertTrue((parity[0][i] == -parity[1][j]).all())
            self.assertTrue((np.abs(lo.qn[i, 0] - up.qn[j, 0]) <= 1).all())


class InTheSession(unittest.TestCase):
    def test_numbers_are_not_energies(self):
        s = Session("linear-doublet")
        s.update({"constants": {"ground": {"Lambda": 1}}, "units": "MHz"})
        c = s.state["constants"]["ground"]
        self.assertEqual(c["Lambda"], 1)
        self.assertAlmostEqual(c["B"], 1.9 * 29979.2458)
        for bad in ({"constants": {"ground": {"Lambda": 1.5}}}, {"constants": {"ground": {"minus": 2}}},
                    {"vary": {"ground": ["Lambda"]}}):
            with self.assertRaises(InputError):
                s.update(bad)

    def test_fit_recovers_the_constants(self):
        for name, change, fit in (("linear-doublet", {"B": 1.7, "Aso": 60.0}, ["B", "Aso"]),
                                  ("spin-rotation-c1", {"A": 5.5, "ebc": .3}, ["A", "ebc"]),
                                  ("coupled-states", {"aa": 30.0, "A": 4.9}, ["aa", "A"])):
            with self.subTest(name):
                s = Session(name)
                if name == "coupled-states":
                    s.update({"constants": {"excited": {"states": 2, "aa": 29.0}}})
                if name == "spin-rotation-c1":
                    s.update({"constants": {"excited": {"ebc": .25}}})
                start = {k: s.state["constants"]["excited"][k] for k in change}
                s.update({"params": {"jmax": 5}, "constants": {"excited": change}})
                r = s.simulate()
                for i in np.argsort(-r.lines.intensity)[:40]:
                    line = s.line(int(i))
                    s.assign(line["lower"], line["upper"], line["freq"])
                s.update({"constants": {"excited": start},
                          "vary": {"ground": [], "excited": fit, "te": True}})
                s.fit(), s.accept()
                for k, v in change.items():
                    self.assertAlmostEqual(s.state["constants"]["excited"][k], v, places=6)


class HighJ(unittest.TestCase):
    def test_levels_above_2J_150_can_be_fitted(self):
        s = Session("linear-doublet")
        s.update({"params": {"jmax": 90, "temperature": 3000.0},
                  "vary": {"ground": [], "excited": ["B"], "te": True}})
        r = s.simulate()
        for i in np.flatnonzero(r.lower.J[r.lines.lower] > 80)[:6]:
            line = s.line(int(i))
            s.assign(line["lower"], line["upper"], line["freq"])
        self.assertTrue(s.fit().converged)


if __name__ == "__main__":
    unittest.main()
