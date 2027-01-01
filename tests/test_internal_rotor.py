"""The methyl internal rotor: one-step diagonalisation in other axes, free and frozen rotor, labels,
strengths, derivatives and a fit."""
import unittest

import numpy as np

from specnu import Session
from specnu.models import get_model, tensorial as tn
from specnu.rovib.large_amplitude import torsion_constants, torsion_levels

M = get_model("internal-rotor")


def constants(**values):
    c = np.array([k.default for k in M.constants], float)
    for name, v in values.items():
        c[M._names.index(name)] = v
    return c


def product(J, sigma, A, B, C, ra, rb, F, V3, V6=0.0, size=10):
    """H in |K> exp(i m a) with a rho vector in the ab plane: no contraction, no symmetry."""
    m = 3 * np.arange(-size, size + 1) + sigma
    Jb, Jc, Ja = tn.jmat(J)
    one, n = np.eye(2 * J + 1), len(m)
    q = np.kron(one, np.diag(m)) - np.kron(ra * Ja + rb * Jb, np.eye(n))
    V = V3 / 2 * (np.eye(n) - (np.eye(n, k=1) + np.eye(n, k=-1)) / 2) \
        + V6 / 2 * (np.eye(n) - (np.eye(n, k=2) + np.eye(n, k=-2)) / 2)
    return np.kron(A * Ja @ Ja + B * Jb @ Jb + C * Jc @ Jc, np.eye(n)) + F * q @ q + np.kron(one, V)


class Energies(unittest.TestCase):
    def test_one_step_in_the_principal_axes(self):
        """The two-step calculation along rho against the full product basis in the principal axes."""
        A, B, C, angle, F0 = 1.9, .35, .31, 23.0, 5.3
        k = torsion_constants(A, B, C, angle, F0=F0)
        u = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        for V3, V6 in ((400.0, -12.0), (40.0, 3.0)):
            lv = M.levels(constants(**k, V3=V3, V6=V6, **{"vt max": 2, "n_t": 12}), 5)
            for J in range(6):
                for sigma in (0, 1):
                    H = product(J, sigma, A, B, C, u[0] * A / F0, u[1] * B / F0, k["F"], V3, V6)
                    want = np.linalg.eigvalsh(H)
                    got = np.sort(lv.energy[(lv.J == J) & (lv.qn[:, 4] == sigma) & (lv.qn[:, 0] == 0)])
                    self.assertEqual(len(got), 2 * J + 1)
                    every = np.sort(lv.energy[(lv.J == J) & (lv.qn[:, 4] == sigma)])
                    if V3 > 100:                # below the barrier the lowest levels are vt = 0
                        np.testing.assert_allclose(got, want[:2 * J + 1], atol=1e-8)
                    for e in every:
                        self.assertLess(np.abs(want - e).min(), 1e-8)
                    if J == 3 and sigma:        # sigma = -1 is the same
                        np.testing.assert_allclose(np.linalg.eigvalsh(product(
                            J, -1, A, B, C, u[0] * A / F0, u[1] * B / F0, k["F"], V3, V6)), want, atol=1e-9)

    def test_torsion_alone(self):
        """J = 0 against the one-dimensional solver."""
        lv = M.levels(constants(V3=373.0, V6=-10.0, F=5.3, **{"vt max": 4, "n_t": 15}), 0)
        for sigma in (0, 1):
            e = torsion_levels((373.0, -10.0), 5.3, sigma=sigma, levels=5).energy
            got = lv.energy[lv.qn[:, 4] == sigma][np.argsort(lv.qn[lv.qn[:, 4] == sigma, 0])]
            np.testing.assert_allclose(got, e, atol=1e-8)

    def test_free_rotor(self):
        """No barrier and B = C: E = B J(J+1) + (A - B) K^2 + F (m - rho K)^2."""
        lv = M.levels(constants(A=1.9, B=.33, C=.33, Dab=0, F=5.5, rho=.3, V3=0, **{"vt max": 1}), 5)
        m = np.arange(-30, 31)
        for J in range(6):
            K = np.arange(-J, J + 1)
            for sigma in (0, 1):
                e = np.sort((.33 * J * (J + 1) + 1.57 * K[:, None] ** 2
                             + 5.5 * (m[m % 3 == sigma] - .3 * K[:, None]) ** 2), axis=1)[:, :2]
                got = np.sort(lv.energy[(lv.J == J) & (lv.qn[:, 4] == sigma)])
                np.testing.assert_allclose(got, np.sort(e.ravel()), atol=1e-9)

    def test_frozen_rotor(self):
        """A high barrier gives the rigid rotor with A, B, C, Dab and the distortion constants, for A
        and E alike. What is left falls with the amplitude of the torsion, like V3^(-1/2)."""
        d = dict(DJ=1e-5, DJK=-3e-5, DK=2e-4, dJ=3e-6, dK=1e-5)
        c = dict(A=1.9, B=.35, C=.31, F=5.0, rho=.25)
        top = get_model("asymmetric-top")
        names = [k.name for k in top.constants]
        rigid = np.zeros(len(names))
        for k, v in ({k: c[k] for k in "ABC"} | d).items():
            rigid[names.index(k)] = v
        want = top.levels(rigid, 6)
        error, shifts = [], []
        for V3 in (1000.0, 4000.0):
            lv = M.levels(constants(**c, **d, Dab=0, V3=V3, n_t=15), 6)
            shift = []
            for sigma in (0, 1):
                at = lv.qn[:, 4] == sigma
                mine = {tuple(q[1:4]): e for q, e in zip(lv.qn[at].tolist(), lv.energy[at] - lv.energy[at].min())}
                for q, e in zip(want.qn.tolist(), want.energy):     # the labels too are those of the rigid rotor
                    shift.append(mine[tuple(q)] - e)
            shifts.append(np.array(shift))
            error.append(np.abs(shift).max())

        self.assertLess(error[1], 1e-3)
        self.assertAlmostEqual(error[0] / error[1], 2, delta=.1)
        self.assertLess(np.abs(2 * shifts[1] - shifts[0]).max(), 1e-3)     # extrapolated to V3^(-1/2) = 0

    def test_derivatives(self):
        c = constants(V6=-5.0, DJ=1e-5, DJK=1e-5, DK=1e-4, dJ=1e-6, dK=1e-5, FJ=1e-4, FK=-1e-3, V3J=-1e-2, V3K=.02,
                      V3bc=.01, **{"vt max": 1, "n_t": 12})
        lv = M.levels(c, 4)
        d = M.derivatives(lv, np.arange(len(lv)))
        for k, q in enumerate(M.constants):
            if q.kind == "count":
                continue
            h = 1e-4 / max(1, np.abs(d[:, k]).max()) * (np.arange(len(c)) == k)
            up, dn = (M.levels(c + s * h, 4) for s in (1, -1))
            np.testing.assert_array_equal(up.qn, dn.qn)
            np.testing.assert_allclose(d[:, k], (up.energy - dn.energy) / (2 * h[k]),
                                       atol=1e-6 * max(1, np.abs(d[:, k]).max()), err_msg=q.name)


class Strengths(unittest.TestCase):
    def test_frozen_rotor_with_a_turned_dipole(self):
        """Axes turned by an angle with Dab: levels and strengths of the plain asymmetric top whose dipole
        is turned with them. This fixes the relative signs of Dab, mu_a and mu_b."""
        A, B, C, t = 1.9, .5, .4, np.radians(20.0)
        c, s = np.cos(t), np.sin(t)
        top = get_model("asymmetric-top")
        rigid = np.zeros(len(top.constants))
        rigid[:3] = A, B, C
        # z' = c a + s b, x' = -s a + c b
        lv = M.levels(constants(A=A * c * c + B * s * s, B=A * s * s + B * c * c, C=C, Dab=(B - A) * s * c,
                                F=5.0, rho=0.0, V3=4000.0), 4)
        want = top.levels(rigid, 4)
        mu, turned = (.8, .5, .3), (c * .8 + s * .5, -s * .8 + c * .5, .3)

        def lines(model, x, dipole, sigma):
            out = {}
            for a, b in model.block_pairs(x, x):
                S = model.strengths(x, a, x, b, dipole)
                for i, j in np.ndindex(S.shape):
                    p, q = x.qn[x.offset[a] + i], x.qn[x.offset[b] + j]
                    if sigma is None:
                        out[tuple(p), tuple(q)] = S[i, j]
                    elif p[4] == sigma:
                        out[tuple(p[1:4]), tuple(q[1:4])] = S[i, j]
            return out
        rigid_lines = lines(top, want, mu, None)
        for sigma in (0, 1):
            got = lines(M, lv, turned, sigma)
            # pairs A+ A- that the symmetry forbids are left out on one side and zero on the other
            if sigma == 0:
                self.assertEqual(set(got), set(rigid_lines))
                for k, v in rigid_lines.items():
                    self.assertAlmostEqual(got[k], v, places=6, msg=str(k))
            else:
                self.assertAlmostEqual(sum(got.values()), sum(rigid_lines.values()), places=6)

    def test_sum_rule(self):
        """With enough torsional states every level has the total strength (2J+1) mu^2."""
        mu = (.9, .6, .4)
        lv = M.levels(constants(V3=150.0, **{"vt max": 4, "n_t": 12}), 4)
        total = np.zeros(len(lv))
        for a, b in M.block_pairs(lv, lv):
            total[lv.offset[a]:lv.offset[a + 1]] += M.strengths(lv, a, lv, b, mu).sum(1)
        at = (lv.qn[:, 0] == 0) & (lv.J < 4)
        np.testing.assert_allclose(total[at] / (2 * lv.J[at] + 1), np.dot(mu, mu), rtol=1e-4)


class Use(unittest.TestCase):
    def test_labels(self):
        """Every vt has the 2J + 1 labels of an asymmetric top for A and for E."""
        lv = M.levels(constants(**{"vt max": 3}), 7)
        self.assertEqual(len(np.unique(lv.qn, axis=0)), len(lv))
        for J in range(8):
            want = [(k, J - k + h) for k in range(J + 1) for h in ((0,) if k == 0 else (0, 1))]
            for vt in range(4):
                for e in (0, 1):
                    at = (lv.qn[:, [0, 1, 4]] == (vt, J, e)).all(1)
                    self.assertEqual(sorted(map(tuple, lv.qn[at][:, 2:4].tolist())), sorted(want))
        self.assertEqual(M.format_qn((1, 3, 2, 1, 1)), "3(2,1) E vt=1")

    def test_microwave_spectrum_and_fit(self):
        s = Session("internal-rotor")
        truth = {"A": 1.886, "B": .3488, "C": .3031, "Dab": -.123, "F": 7.6, "rho": .3291, "V3": 407.9}
        s.update({"mode": "rotational", "constants": {"ground": truth},
                  "params": {"jmax": 6, "temperature": 20.0, "mu_a": 2.4, "mu_b": 1.2, "cutoff": 1e-3}})
        r = s.simulate()
        lo, up = r.lower.qn[r.lines.lower], r.upper.qn[r.lines.upper]
        np.testing.assert_array_equal(lo[:, 4], up[:, 4])
        pair = {int(a[4]): f for a, b, f in zip(lo, up, r.lines.freq)
                if a[1:4].tolist() == [0, 0, 0] and b[1:4].tolist() == [1, 0, 1]}
        self.assertEqual(set(pair), {0, 1})                 # an A-E doublet
        self.assertLess(abs(pair[0] - pair[1]), .01)
        for i in range(0, len(r.lines), 2):
            q = s.line(i)
            s.assign(q["lower"], q["upper"], q["freq"])
        s.update({"constants": {"ground": {"A": 1.885, "B": .3487, "C": .3030, "Dab": -.121, "rho": .329, "V3": 406.0}},
                  "vary": {"ground": ["A", "B", "C", "Dab", "rho", "V3"]}})
        fit = s.fit()
        self.assertLess(fit.rms, 1e-7)
        for p in fit.params:
            self.assertAlmostEqual(p["value"] / truth[p["name"]], 1, delta=1e-4)

    def test_bad_input(self):
        from specnu.core.simulate import SimulationError
        with self.assertRaises(SimulationError):
            M.levels(constants(V3=np.nan), 2)


if __name__ == "__main__":
    unittest.main()
