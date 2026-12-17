"""The doublet model is checked against an independent calculation in Hund's case (a), where
H is written with J - S in place of N and the dipole does not touch the spin."""
import unittest

import numpy as np

from specnu.models import get_model
from specnu.models.asymmetric_top import _cg

M, TOP = get_model("spin-rotation"), get_model("asymmetric-top")
C = np.array([5.6, 1.9, 1.1, 2e-4, 3e-4, -5e-4, 4e-5, 6e-5, -.23, -1.42, .146, .31, 1e-8, 2e-7, -3e-7, 4e-6, 2e-9, 3e-8, 5e-7])
C2 = np.array([5.2, 1.8, 1.2, 1e-4, 2e-4, 3e-4, 1e-5, -2e-5, .4, .2, -.3, -.17, 2e-8, 1e-7, 3e-7, -2e-6, 1e-9, -3e-8, 2e-7])


def spin(j):
    """Ja, Jb, Jc for normal commutation; projections run from -j to j."""
    m = np.arange(-j, j + 1)
    up = np.diag(np.sqrt((j - m[:-1]) * (j + m[:-1] + 1)), -1)
    return np.diag(m) + 0j, (up + up.T) / 2, (up - up.T) / 2j


def case_a(J, c):
    """H in |J P>|S Sigma>, a complex matrix of size 2(2J+1)."""
    S = [np.kron(np.eye(int(2 * J + 1)), s) for s in spin(.5)]
    # Molecule-fixed J obeys the commutators with the sign of i reversed.
    N = [np.kron(j.conj(), np.eye(2)) - s for j, s in zip(spin(J), S)]
    A, B, Cc, DJ, DJK, DK, dJ, dK, aa, bb, cc, ab, *six = c
    sq = [n @ n for n in N]
    N2, a2, bc = sum(sq), sq[0], sq[1] - sq[2]              # bc = (N+^2 + N-^2)/2
    H = A * sq[0] + B * sq[1] + Cc * sq[2] - DJ * N2 @ N2 - DJK * N2 @ a2 - DK * a2 @ a2
    N4, a4 = N2 @ N2, a2 @ a2
    H = H + six[0] * N4 @ N2 + six[1] * N4 @ a2 + six[2] * N2 @ a4 + six[3] * a4 @ a2
    X = dJ * N2 + dK * a2 - six[4] * N4 - six[5] * N2 @ a2 - six[6] * a4
    H = H - (X @ bc + bc @ X)
    H = H + aa * N[0] @ S[0] + bb * N[1] @ S[1] + cc * N[2] @ S[2]
    return H + .5 * ab * (N[0] @ S[1] + S[1] @ N[0] + N[1] @ S[0] + S[0] @ N[1])


def case_a_strengths(J, v, J2, v2, mu):
    P = np.arange(-J, J + 1)
    amp = 0
    for q, w in ((0, mu[0]), (-1, (mu[1] + 1j * mu[2]) / np.sqrt(2)),
                 (1, (-mu[1] + 1j * mu[2]) / np.sqrt(2))):
        D = np.zeros((len(P), int(2 * J2 + 1)))
        ok = np.abs(P + q) <= J2
        D[np.flatnonzero(ok), (P[ok] + q + J2).astype(int)] = _cg(J, P[ok], q, J2)
        amp = amp + w * v.conj().T @ np.kron(D, np.eye(2)) @ v2
    return (2 * J + 1) * abs(amp) ** 2


def of_J(levels, J):
    return np.flatnonzero(levels.J == J)


class SpinRotationTests(unittest.TestCase):
    def test_energies_match_case_a(self):
        for c in (C, C * (np.arange(19) != 11)):
            lv = M.levels(c, 12)
            for J in np.unique(lv.J):
                got = np.sort(lv.energy[of_J(lv, J)])
                np.testing.assert_allclose(got, np.linalg.eigvalsh(case_a(J, c)), atol=1e-10)

    def test_strengths_match_case_a(self):
        lo, up = M.levels(C, 6), M.levels(C2, 6)
        for mu in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1., -.7, .4)):
            for J in (.5, 1.5, 4.5):
                for J2 in (J - 1, J, J + 1):
                    if J2 < 0:
                        continue
                    (_, v), (_, v2) = (np.linalg.eigh(case_a(j, c)) for j, c in ((J, C), (J2, C2)))
                    want = case_a_strengths(J, v, J2, v2, mu)
                    a, b = of_J(lo, J), of_J(up, J2)
                    got = np.zeros((len(lo), len(up)))
                    for p, q in M.block_pairs(lo, up):
                        got[lo.offset[p]:lo.offset[p + 1], up.offset[q]:up.offset[q + 1]] = \
                            M.strengths(lo, p, up, q, mu)
                    got = got[np.ix_(a[np.argsort(lo.energy[a])], b[np.argsort(up.energy[b])])]
                    with self.subTest(mu=mu, J=J, J2=J2):
                        np.testing.assert_allclose(got, want, atol=1e-10)

    def test_without_spin_rotation_it_is_the_plain_top(self):
        c = C * ~np.isin(np.arange(19), range(8, 12))
        lv, top = M.levels(c, 9), TOP.levels(np.delete(c, range(8, 12)), 10)
        where = {tuple(q): e for q, e in zip(top.qn.tolist(), top.energy)}
        np.testing.assert_allclose(lv.energy, [where[tuple(q[:3])] for q in lv.qn.tolist()],
                                   atol=1e-10)

    def test_every_label_occurs_once(self):
        for c in (C, C2):
            lv = M.levels(c, 10)
            want = {(N, Ka, Kc, J2) for N in range(12) for Ka in range(N + 1)
                    for Kc in (N - Ka, N + 1 - Ka) if 0 <= Kc <= N
                    for J2 in (2 * N - 1, 2 * N + 1) if 0 < J2 <= 21}
            self.assertEqual(sorted(map(tuple, lv.qn.tolist())), sorted(want))
            self.assertEqual(M.jmax_for(lv.qn), 10)

    def test_first_order_splitting(self):
        eps = 1e-5
        c = np.array([5., 3, 3, 0, 0, 0, 0, 0, eps, eps, eps] + [0] * 8)      # eps N.S
        lv = M.levels(c, 5)
        e = dict(zip(map(tuple, lv.qn.tolist()), lv.energy))
        for N, Ka, Kc in ((1, 0, 1), (3, 2, 1), (5, 5, 0)):
            self.assertAlmostEqual(e[N, Ka, Kc, 2 * N + 1] - e[N, Ka, Kc, 2 * N - 1],
                                   eps * (N + .5), places=12)

    def test_derivatives(self):
        lv, n = M.levels(C, 7), 0
        idx = np.arange(0, len(lv), 7)
        d = M.derivatives(lv, idx)
        for i in range(12):
            h = 1e-5 * (np.arange(19) == i)
            num = (M.levels(C + h, 7).energy - M.levels(C - h, 7).energy)[idx] / 2e-5
            np.testing.assert_allclose(d[:, i], num, rtol=1e-4, atol=1e-6)

    def test_sum_rule(self):
        """Absorption out of one level into every J' adds up to (2J+1) mu^2."""
        lo, up = M.levels(C, 4), M.levels(C2, 8)
        mu = (.5, 1.1, -.8)
        total = np.zeros(len(lo))
        for p, q in M.block_pairs(lo, up):
            total[lo.offset[p]:lo.offset[p + 1]] += M.strengths(lo, p, up, q, mu).sum(1)
        np.testing.assert_allclose(total, (2 * lo.J + 1) * np.dot(mu, mu), rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
