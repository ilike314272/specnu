"""Hyperfine structure of several nuclei (models/hyperfine.py).

The coupled-basis matrices are checked against a brute-force calculation in the uncoupled,
M-resolved basis |J K M_J> |I1 m1> |I2 m2>, where every operator is written out in the lab frame,
against the one-nucleus model of models/quadrupole.py, and against textbook formulas.
"""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.angular import cg2, quadrupole_reduced, rotor_tensor, tensor_components, threej2
from specnu.models.hyperfine import HyperfineLinear, HyperfineTop, _AsymmetricRotor
from specnu.models.quadrupole import QuadrupoleTop


def values(model, **kw):
    c = np.array([k.default for k in model.constants], float)
    names = [k.name for k in model.constants]
    for k, v in kw.items():
        c[names.index(k.replace("__", "-"))] = v
    return c


# ---- brute force ---------------------------------------------------------------------------------

def spin_matrices(I2):
    """I_z, I_+, I_- for spin I2/2 in the basis m = I..-I."""
    m = np.arange(I2, -I2 - 1, -2) / 2
    i = I2 / 2
    plus = np.diag(np.sqrt(i * (i + 1) - m[1:] * (m[1:] + 1)), 1)
    return np.diag(m), plus, plus.T, m


def spherical_spin(I2):
    z, p, mi, _ = spin_matrices(I2)
    return {1: -p / np.sqrt(2), 0: z, -1: mi / np.sqrt(2)}


def quadrupole_spin(I2):
    """Nuclear quadrupole tensor Q_p with <I||Q||I> as in the model."""
    s = spherical_spin(I2)
    X = {p: sum(cg2(2, 2 * a, 2, 2 * (p - a), 4, 2 * p) * s[a] @ s[p - a]
                for a in (-1, 0, 1) if abs(p - a) <= 1) for p in range(-2, 3)}
    red = X[0][0, 0] / threej2(I2, 4, I2, -I2, 0, I2)
    return {p: X[p] * quadrupole_reduced(I2) / red for p in X}


def brute(c, jmax, spins, MF2, chi, C, Jss, cross=True):
    """Eigenvalues at total 2M_F = MF2 of the asymmetric top with `spins` (doubled); chi and C
    are per nucleus dicts, Jss the I1.I2 coupling."""
    rot = _AsymmetricRotor()
    basis = []
    ms = [spin_matrices(I)[3] for I in spins]
    for J in range(jmax + 1):
        for K in range(-J, J + 1):
            for MJ in range(-J, J + 1):
                for m1 in ms[0]:
                    for m2 in (ms[1] if len(spins) > 1 else [0.0]):
                        if abs(2 * (MJ + m1 + m2) - MF2) < 1e-9:
                            basis.append((J, K, MJ, m1, m2))
    n = len(basis)
    where = {b: i for i, b in enumerate(basis)}
    H = np.zeros((n, n), complex)
    Hrot = {J: rot.info(J)[0] @ np.tensordot(c[:15], rot.ops(J), 1) @ rot.info(J)[0].T
            for J in range(jmax + 1)}
    sph = [spherical_spin(I) for I in spins]
    quad = [quadrupole_spin(I) if I >= 2 else None for I in spins]

    def spin_index(m, I2):
        return int(round(I2 / 2 - m))

    def nuclear(which, op, a, b):
        """<a|op on nucleus `which`|b> for the nuclear parts only, other nuclei diagonal."""
        out = 1.0
        for k, I2 in enumerate(spins):
            ma, mb = a[3 + k], b[3 + k]
            if k == which:
                out *= op[spin_index(ma, I2), spin_index(mb, I2)]
            elif ma != mb:
                return 0.0
        return out

    for i, a in enumerate(basis):
        for j, b in enumerate(basis):
            Ja, Ka, Ma = a[:3]
            Jb, Kb, Mb = b[:3]
            if a[3:] == b[3:] and Ja == Jb and Ma == Mb:
                H[i, j] += Hrot[Ja][Ka + Ja, Kb + Jb]
            for k, I2 in enumerate(spins):
                if quad[k] is not None and (cross and abs(Ja - Jb) <= 2 or Ja == Jb):
                    comps = tensor_components(chi[k].get("aa", 0), chi[k].get("bbcc", 0), chi[k].get("ab", 0))
                    T = rotor_tensor(Jb, Ja, 2, comps)[Ka + Ja, Kb + Jb]
                    for p in range(-2, 3):
                        g = cg2(2 * Jb, 2 * Mb, 4, 2 * p, 2 * Ja, 2 * Ma) / np.sqrt(2 * Ja + 1)
                        if g and T:
                            H[i, j] += (-1) ** p * T * g * nuclear(k, quad[k][-p], a, b)
    # spin-rotation: V_p = 1/2 (phi_pg J_g + J_g phi_pg) within J, dotted into I
    for k, I2 in enumerate(spins):
        for J in range(1, jmax + 1):
            V = spin_rotation_lab(J, C[k])
            for i, a in enumerate(basis):
                for j, b in enumerate(basis):
                    if a[0] == J and b[0] == J:
                        for p in (-1, 0, 1):
                            v = V[p][(a[1] + J) * (2 * J + 1) + a[2] + J, (b[1] + J) * (2 * J + 1) + b[2] + J]
                            if v:
                                H[i, j] += (-1) ** p * v * nuclear(k, sph[k][-p], a, b)
    if len(spins) > 1 and Jss:
        for i, a in enumerate(basis):
            for j, b in enumerate(basis):
                if a[:3] == b[:3]:
                    for p in (-1, 0, 1):        # I1 . I2 = sum_p (-1)^p I1_p I2_-p
                        x = sph[0][p][spin_index(a[3], spins[0]), spin_index(b[3], spins[0])] \
                            * sph[1][-p][spin_index(a[4], spins[1]), spin_index(b[4], spins[1])]
                        H[i, j] += Jss * (-1) ** p * x
    assert np.abs(H - H.conj().T).max() < 1e-10
    return np.linalg.eigvalsh(H)


def spin_rotation_lab(J, C):
    """Lab spherical components of 1/2 sum_g C_g (phi_g J_g + J_g phi_g) within J, in the basis
    |J K M> with index (K+J)(2J+1) + M+J."""
    K = np.arange(-J, J + 1)
    x = J * (J + 1.0)
    Jz = np.diag(K).astype(complex)
    # molecule-fixed components, anomalous commutation: (Jx + i Jy) lowers K
    lower = np.diag(np.sqrt(x - K[1:] * (K[1:] - 1)), 1)       # <K-1|Jx+iJy|K>
    raise_ = lower.T                                              # <K+1|Jx-iJy|K>
    Jx, Jy = (lower + raise_) / 2, (lower - raise_) / 2j
    unit = {"aa": {0: 1.0}, "bb": {1: -1 / np.sqrt(2), -1: 1 / np.sqrt(2)},
            "cc": {1: -1j / np.sqrt(2), -1: -1j / np.sqrt(2)}}
    n = 2 * J + 1
    out = {}
    for p in (-1, 0, 1):
        total = np.zeros((n * n, n * n), complex)
        for g, Jg in zip(("aa", "bb", "cc"), (Jz, Jx, Jy)):
            if not C.get(g):
                continue
            phi = np.zeros((n * n, n * n), complex)
            for Ka in K:
                for Kb in K:
                    q = Ka - Kb
                    if q not in unit[g]:
                        continue
                    for Ma in K:
                        Mb = Ma - p
                        if abs(Mb) <= J:
                            phi[(Ka + J) * n + Ma + J, (Kb + J) * n + Mb + J] = \
                                unit[g][q] * cg2(2 * J, 2 * Mb, 2, 2 * p, 2 * J, 2 * Ma) \
                                * cg2(2 * J, 2 * Kb, 2, 2 * q, 2 * J, 2 * Ka)
            big = np.kron(Jg, np.eye(n))
            total += C[g] * 0.5 * (phi @ big + big @ phi)
        out[p] = total
    return out


def engine(model, c, jmax, MF2):
    """Eigenvalues the model gives for the states with |M_F| <= F, counting each F level once."""
    L = model.levels(c, jmax)
    return np.sort(L.energy[2 * L.J >= abs(MF2) - 1e-9])


class BruteForce(unittest.TestCase):
    def test_two_nuclei_full_matrix(self):
        m = HyperfineTop()
        c = values(m, A=3.1, B=1.3, C=0.9, **{"2I_1": 2, "2I_2": 3, "chi_aa_1": -0.6, "chi_bb__cc_1": 0.25,
                                             "chi_ab_1": 0.15, "chi_aa_2": 0.35, "chi_bb__cc_2": -0.2,
                                             "C_aa_1": 0.03, "C_bb_1": -0.02, "C_cc_1": 0.01,
                                             "C_aa_2": 0.015, "C_bb_2": 0.02, "C_cc_2": -0.01, "J12": 0.04})
        chi = [{"aa": -0.6, "bbcc": 0.25, "ab": 0.15}, {"aa": 0.35, "bbcc": -0.2}]
        C = [{"aa": 0.03, "bb": -0.02, "cc": 0.01}, {"aa": 0.015, "bb": 0.02, "cc": -0.01}]
        for MF2 in (1, 5):
            a = brute(c, 2, (2, 3), MF2, chi, C, 0.04)
            b = engine(m, c, 2, MF2)
            np.testing.assert_allclose(a, b, atol=1e-10)

    def test_within_j_option(self):
        m = HyperfineTop(cross_j=False)
        c = values(m, A=3.1, B=1.3, C=0.9, **{"2I_1": 3, "chi_aa_1": -0.6, "chi_bb__cc_1": 0.25, "chi_ab_1": 0.1})
        a = brute(c, 3, (3,), 1, [{"aa": -0.6, "bbcc": 0.25, "ab": 0.1}], [{}], 0, cross=False)
        np.testing.assert_allclose(a, engine(m, c, 3, 1), atol=1e-10)

    def test_isotropic_spin_rotation(self):
        """C I.J with an isotropic C: E = C/2 [F(F+1) - I(I+1) - J(J+1)] on top of the rotor."""
        m = HyperfineTop()
        c = values(m, A=3.0, B=2.0, C=1.0, **{"2I_1": 1, "C_aa_1": .02, "C_bb_1": .02, "C_cc_1": .02})
        base = values(m, A=3.0, B=2.0, C=1.0, **{"2I_1": 1})
        L, R = m.levels(c, 4), m.levels(base, 4)
        key = {tuple(q): e for q, e in zip(R.qn.tolist(), R.energy)}
        J, F = L.qn[:, 0], L.qn[:, 5] / 2
        shift = L.energy - np.array([key[tuple(q)] for q in L.qn.tolist()])
        np.testing.assert_allclose(shift, .01 * (F * (F + 1) - .75 - J * (J + 1)), atol=1e-12)


class Limits(unittest.TestCase):
    def test_one_nucleus_is_the_quadrupole_model(self):
        m, q = HyperfineTop(cross_j=False), QuadrupoleTop()
        c = values(m, **{"chi_aa_1": -4.0, "chi_bb__cc_1": 1.3, "2I_1": 3})
        cq = np.array([k.default for k in q.constants], float)
        cq[15:18] = -4.0, 1.3, 3
        L, Q = m.levels(c, 6), q.levels(cq, 6)
        self.assertEqual(sorted(zip(map(tuple, L.qn[:, [0, 1, 2, 5]].tolist()), np.round(L.energy, 9))),
                         sorted(zip(map(tuple, Q.qn.tolist()), np.round(Q.energy, 9))))
        kw = dict(origin=0.0, temperature=10.0, dipole=(1.0, 0.5, 0.3), units="cm-1", cutoff=0.0)
        a = simulate.line_list(m, L, L, **kw)
        b = simulate.line_list(q, Q, Q, **kw)
        np.testing.assert_allclose(a.freq, b.freq, atol=1e-9)
        np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-8, atol=1e-14 * b.intensity.max())

    def test_linear_quadrupole_formula(self):
        """HCN-like 14N quadrupole: E_Q = -eQq Y(J, I, F) for K = 0 (Gordy and Cook, ch. 9)."""
        m = HyperfineLinear(cross_j=False)
        eqq = -4.7091e-3
        c = values(m, B=1.478, **{"eQq_1": eqq})
        L = m.levels(c, 3)
        J, F = L.qn[:, 0], L.qn[:, 5] / 2
        x, I = J * (J + 1.0), 1.0
        Cas = F * (F + 1) - I * (I + 1) - x
        with np.errstate(invalid="ignore", divide="ignore"):
            Y = (0.75 * Cas * (Cas + 1) - I * (I + 1) * x) / (2 * I * (2 * I - 1) * (2 * J - 1) * (2 * J + 3))
        expected = 1.478 * x - eqq * np.where(J > 0, Y, 0.0)       # E_Q = -eQq Y for K = 0
        np.testing.assert_allclose(L.energy, expected, atol=1e-13)

    def test_zero_coupling_degeneracy(self):
        m = HyperfineTop()
        c = values(m, **{"2I_1": 2, "2I_2": 1, "2I_3": 3})
        L = m.levels(c, 3)
        from specnu.models.asymmetric_top import AsymmetricTop
        R = AsymmetricTop().levels(c[:15], 3)
        for q, e in zip(R.qn.tolist(), R.energy):
            at = (L.qn[:, :3] == q).all(1)
            np.testing.assert_allclose(L.energy[at], e, atol=1e-12)
            self.assertAlmostEqual((2 * L.J[at] + 1).sum(), (2 * q[0] + 1) * 3 * 2 * 4)

    def test_spin_order_error(self):
        m = HyperfineTop()
        with self.assertRaises(simulate.SimulationError):
            m.levels(values(m, **{"2I_1": 0, "2I_2": 2}), 2)


class Strengths(unittest.TestCase):
    def test_sum_rule(self):
        """Without coupling, the components of a line from one level add up to (2F+1)/(2J+1) S."""
        m = HyperfineTop()
        c = values(m, **{"2I_1": 2, "2I_2": 1})
        from specnu.models.asymmetric_top import AsymmetricTop
        r = AsymmetricTop()
        R = r.levels(c[:15], 4)
        L = m.levels(c, 4)
        mu = (0.7, 0.4, 0.2)
        total_hf = np.zeros((len(L), len(L)))
        for a, b in m.block_pairs(L, L):
            total_hf[L.offset[a]:L.offset[a + 1], L.offset[b]:L.offset[b + 1]] = m.strengths(L, a, L, b, mu)
        for a, b in r.block_pairs(R, R):
            S = r.strengths(R, a, R, b, mu)
            for i in range(S.shape[0]):
                lo = R.qn[R.offset[a] + i]
                for j in range(S.shape[1]):
                    up = R.qn[R.offset[b] + j]
                    rows = np.flatnonzero((L.qn[:, :3] == lo).all(1))
                    cols = np.flatnonzero((L.qn[:, :3] == up).all(1))
                    got = total_hf[np.ix_(rows, cols)]
                    np.testing.assert_allclose(got.sum(), 6 * S[i, j], atol=1e-10)
                    np.testing.assert_allclose(got.sum(1), (2 * L.J[rows] + 1) / (2 * lo[0] + 1) * S[i, j],
                                               atol=1e-10)

    def test_derivatives(self):
        m = HyperfineTop()
        c = values(m, **{"2I_1": 2, "2I_2": 3, "chi_aa_1": -0.5, "chi_bb__cc_1": 0.2, "chi_ab_1": .1,
                         "chi_aa_2": .3, "C_aa_1": .02, "C_bb_2": -.01, "J12": .05, "DJ": 1e-4})
        L = m.levels(c, 3)
        d = m.derivatives(L, np.arange(len(L)))
        energy = [k for k, x in enumerate(m.constants) if x.kind == "energy"]
        np.testing.assert_allclose(d[:, energy] @ c[energy], L.energy, atol=1e-10)
        for k in (0, 3, energy[-1], [x.name for x in m.constants].index("chi_ab_1")):
            h = 1e-6
            up, dn = c.copy(), c.copy()
            up[k] += h
            dn[k] -= h
            a, b = m.levels(up, 3), m.levels(dn, 3)
            self.assertTrue((a.qn == L.qn).all() and (b.qn == L.qn).all())
            np.testing.assert_allclose((a.energy - b.energy) / (2 * h), d[:, k], atol=1e-6)

    def test_linear_session_and_batch(self):
        from specnu.core.batch import Batch
        m = HyperfineLinear()
        g = values(m, B=1.5, **{"eQq_1": -0.2, "2I_2": 1, "C_1": 0.01, "J12": .02})
        x = values(m, B=1.45, **{"eQq_1": -0.2, "2I_2": 1, "C_1": 0.01, "J12": .02})
        b = Batch(m, g, x, rotational=False, jmax=6, units="cm-1", cutoff=1e-4, x0=14980., dx=.01, n=4000)
        row = np.concatenate([g, x, [15000., 20., .01, .005, .6, 0, 0]])[None]
        fast, ok, _ = b.partitioned(row)
        b.native = None
        slow, ok2, _ = b.partitioned(row)
        self.assertTrue(ok.all() and ok2.all() and fast.any())
        np.testing.assert_allclose(fast, slow, atol=1e-9 * slow.max())


if __name__ == "__main__":
    unittest.main()
