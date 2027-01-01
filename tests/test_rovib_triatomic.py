"""Variational triatomic calculations (specnu.rovib.triatomic): the pointwise kinetic operator,
two coordinate systems, symmetry, the J = 0 contraction, two embeddings, rigid-rotor limits, line
strengths against the asymmetric-top model, VPT2 and the "triatomic-pes" model.

The slowest checks (larger grids) run only with SPECNU_SLOW=1."""
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from specnu.core.simulate import line_list
from specnu.models import get_model
from specnu.rovib import rotor, units, vpt2
from specnu.rovib import triatomic as T
from specnu.rovib.models import TriatomicPES

SLOW = os.environ.get("SPECNU_SLOW") == "1"
H2O = T.Molecule.of("H", "O", "H")
PES = T.MorseBendPES()
SMALL = T.ValenceGrid.uniform((0.62, 1.5), 7, (math.radians(60), math.radians(155)), 9)


class Metric(unittest.TestCase):
    def test_wilson_g_and_inverse(self):
        rng = np.random.default_rng(3)
        r1, r2 = rng.uniform(0.8, 1.2, 20), rng.uniform(0.8, 1.2, 20)
        a = rng.uniform(1.2, 2.6, 20)
        for mol in (H2O, T.Molecule.of("H", "O", "D"), T.Molecule.of("16O", "12C", "32S")):
            dets = []
            for emb in ("bisector", "r1"):
                g = T.metric(mol, r1, r2, a, emb)
                G = np.linalg.inv(g)
                self.assertLess(np.abs(np.einsum("nij,njk->nik", g, G) - np.eye(6)).max(), 1e-10)
                W = T.wilson_g(mol, r1, r2, a)
                self.assertLess(np.abs(G[:, 3:, 3:] - W).max() / np.abs(W).max(), 1e-10)
                dets.append(np.linalg.det(g))
            np.testing.assert_allclose(dets[0], dets[1], rtol=1e-10)
            # det g is proportional to (r1^2 r2^2 sin alpha)^2
            ratio = dets[0] / (r1 ** 2 * r2 ** 2 * np.sin(a)) ** 2
            np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)

    def test_planar_frame_has_no_xy_or_yz_coupling(self):
        G, _ = T.inverse_metric(H2O, 0.9, 1.1, 1.8, "r1")
        self.assertLess(abs(G[0, 1]) + abs(G[1, 2]) + np.abs(G[[0, 2]][:, 3:]).max(), 1e-10)


class JZero(unittest.TestCase):
    def test_symmetry_blocks_equal_the_whole(self):
        tri = T.Triatomic(H2O, PES)
        both = tri.vibrations(SMALL, 30)
        plain = tri.vibrations(SMALL, 30, symmetric=False)
        np.testing.assert_allclose(both.energy, plain.energy, atol=1e-7)
        self.assertEqual(set(both.symmetry.tolist()), {1, -1})

    def test_separable_kinetic_operator_gives_sums_of_1d_levels(self):
        """With a constant diagonal G (and no pseudopotential) and a separable V, the DVR levels are
        sums of 1D DVR levels: a check of the generic assembly D^T G D."""
        g = SMALL
        D = g.derivative_matrices()
        Gd = (1.0, 2.0, 3.0)
        R1, R2, A = g.mesh()
        V = 500 * (R1 - 1) ** 2 + 700 * (R2 - 1.1) ** 2 + 300 * (A - 1.8) ** 2
        H = sum(units.F * Gd[n] * (D[n].T @ D[n]).toarray() for n in range(3)) + np.diag(V.ravel())
        e = np.linalg.eigvalsh(H)[:5]
        one = []
        from specnu.rovib import dvr
        for n, (x, f) in enumerate(((g.r, lambda x: 500 * (x - 1) ** 2), (g.r2, lambda x: 700 * (x - 1.1) ** 2),
                                    (g.alpha, lambda x: 300 * (x - 1.8) ** 2))):
            Dn = dvr.sinc_derivative(len(x), x[1] - x[0])
            one.append(np.linalg.eigvalsh(units.F * Gd[n] * Dn.T @ Dn + np.diag(f(x))))
        sums = np.sort(np.add.outer(np.add.outer(one[0], one[1]), one[2]).ravel())[:5]
        np.testing.assert_allclose(e, sums, atol=1e-8)

    def test_radau_and_valence_coordinates_agree(self):
        """Two different coordinate systems, kinetic operators and grids for one surface."""
        tri = T.Triatomic(H2O, PES)
        if SLOW:
            g = T.ValenceGrid.uniform((0.6, 1.6), 18, (math.radians(40), math.radians(170)), 28)
            radau = tri.radau_levels((0.55, 1.6), 22, 30, 6, sequential=80)
            tol = 5e-3
        else:
            g = T.ValenceGrid.uniform((0.9578 - 0.6 / 2.2, 0.9578 + 1.0 / 2.2), 12,
                                      (math.radians(49.5), math.radians(159.5)), 16)
            radau = tri.radau_levels((0.55, 1.6), 18, 30, 6, sequential=60)
            tol = 2e-2
        val = tri.vibrations(g, 6).energy
        np.testing.assert_allclose(val, radau, atol=tol)

    def test_sequential_radau_equals_the_full_product_basis(self):
        tri = T.Triatomic(H2O, PES)
        full = tri.radau_levels((0.6, 1.5), 8, 12, 5)
        seq = tri.radau_levels((0.6, 1.5), 8, 12, 5, sequential=64)
        np.testing.assert_allclose(seq, full, atol=1e-8)

    def test_labels(self):
        tri = T.Triatomic(H2O, PES)
        vib = tri.vibrations(T.ValenceGrid.uniform((0.68, 1.41), 12, (math.radians(49.5), math.radians(159.5)), 16), 6)
        self.assertEqual(vib.labels.tolist(), [[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [0, 0, 1], [0, 3, 0]])
        self.assertEqual(vib.symmetry.tolist(), [1, 1, 1, 1, -1, 1])

    def test_product_apply_native_and_numpy(self):
        from specnu.rovib import native
        rng = np.random.default_rng(0)
        t = [(lambda a: a + a.T)(rng.normal(size=(n, n))) for n in (4, 5, 6)]
        d, x = rng.normal(size=120), rng.normal(size=(120, 3))
        full = (np.kron(np.kron(t[0], np.eye(5)), np.eye(6)) + np.kron(np.kron(np.eye(4), t[1]), np.eye(6))
                + np.kron(np.eye(20), t[2]) + np.diag(d))
        np.testing.assert_allclose(T.product_apply(*t, d, x), full @ x, atol=1e-12)
        if native.available():
            np.testing.assert_allclose(native.dvr3_apply(*t, d, x), full @ x, atol=1e-12)


class JAboveZero(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tri = {e: T.Triatomic(H2O, PES, T.BondDipole(), embedding=e) for e in ("bisector", "r1")}
        cls.vib = {e: t.vibrations(SMALL, SMALL.size) for e, t in cls.tri.items()}

    def test_full_contraction_equals_the_direct_basis(self):
        tri, vib = self.tri["bisector"], self.vib["bisector"]
        e, _, _ = tri.rotational_levels(vib, 1)
        direct = tri.direct_levels(SMALL, 1, 8)
        np.testing.assert_allclose(e[:8], direct, atol=1e-8)

    def test_embeddings_agree(self):
        """Two frames give different G_ab and Coriolis matrices for one operator; the DVR levels agree
        as the grid converges (0.02 cm-1 on the 7 x 7 x 9 grid, 1e-3 on 9 x 9 x 12)."""
        grid = T.ValenceGrid.uniform((0.62, 1.5), 9, (math.radians(55), math.radians(160)), 12)
        out = []
        for emb in ("bisector", "r1"):
            vib = self.tri[emb].vibrations(grid, 60)
            out.append(self.tri[emb].rotational_levels(vib, 1)[0][:3] - vib.energy[0])
        np.testing.assert_allclose(out[0], out[1], atol=1e-3)

    def test_truncated_contraction_converges_from_above(self):
        tri = self.tri["bisector"]
        full = tri.rotational_levels(self.vib["bisector"], 2)[0][:5]
        prev = None
        for n in (6, 15, 40):
            e = tri.rotational_levels(tri.vibrations(SMALL, n), 2)[0][:5]
            self.assertTrue((e >= full - 1e-8).all())
            if prev is not None:
                self.assertTrue((e <= prev + 1e-8).all())
            prev = e

    def test_line_strengths_do_not_depend_on_the_embedding(self):
        S = []
        for emb in ("bisector", "r1"):
            tri, vib = self.tri[emb], self.tri[emb].vibrations(SMALL, 20)
            mus = tri.dipole_matrices(vib)
            _, c0, _ = tri.rotational_levels(vib, 0)
            _, c1, _ = tri.rotational_levels(vib, 1)
            S.append(T.Triatomic.strengths(c0[:, :1], 0, c1[:, :9], 1, mus)[0])
        np.testing.assert_allclose(S[0], S[1], rtol=2e-3, atol=1e-6 * S[0].max())


def _rigid(G3, dipole):
    """Vibrations of one state with the rotational G (3 x 3, u^-1 A^-2) and a body-fixed dipole."""
    vib = T.Vibrations(None, np.zeros(1), np.ones((1, 1)), np.zeros(1, int))
    vib.operators = {"rot": {"G": np.asarray(G3, float)[:, :, None, None], "A": np.zeros((3, 1, 1))}}
    mx, my, mz = dipole
    mus = np.array([[[(mx - 1j * my) / math.sqrt(2)]], [[mz]], [[-(mx + 1j * my) / math.sqrt(2)]]])
    return vib, mus


def _rigid_lines(G3, dipole, jmax):
    tri = T.Triatomic(H2O, PES)
    vib, mus = _rigid(G3, dipole)
    lv = [tri.rotational_levels(vib, J)[:2] for J in range(jmax + 1)]
    out = []
    for Ji in range(jmax + 1):
        for Jf in range(max(Ji - 1, 0), min(Ji + 1, jmax) + 1):
            S = T.Triatomic.strengths(lv[Ji][1], Ji, lv[Jf][1], Jf, mus)
            nu = lv[Jf][0][None, :] - lv[Ji][0][:, None]
            i, j = np.nonzero((nu > 1e-9) & (S > 1e-12))
            out += list(zip(np.round(nu[i, j], 9), S[i, j]))
    return sorted(out), [e for e, _ in lv]


class RigidRotor(unittest.TestCase):
    A, B, C = 5.6, 1.45, 1.15

    def G(self):
        # z = a, x = b, y = c, as in the asymmetric-top model
        return np.diag([self.B, self.C, self.A]) / units.F

    def test_energies(self):
        _, levels = _rigid_lines(self.G(), (0, 0, 1), 4)
        for J, e in enumerate(levels):
            np.testing.assert_allclose(e, rotor.asymmetric_rotor(self.A, self.B, self.C, J), atol=1e-10)

    def test_strengths_match_the_asymmetric_top_model(self):
        m = get_model("asymmetric-top")
        c = np.array([k.default for k in m.constants], float)
        c[:] = 0
        c[:3] = self.A, self.B, self.C
        lv = m.levels(c, 4)
        for axis, mu in ((0, (0, 0, 1.0)), (1, (1.0, 0, 0)), (2, (0, 1.0, 0))):
            dip = [0.0, 0.0, 0.0]
            dip[axis] = 1.0
            ref = []
            for a, b in m.block_pairs(lv, lv):
                S = m.strengths(lv, a, lv, b, dip)
                ea = lv.energy[lv.offset[a]:lv.offset[a + 1]]
                eb = lv.energy[lv.offset[b]:lv.offset[b + 1]]
                nu = eb[None, :] - ea[:, None]
                i, j = np.nonzero((nu > 1e-9) & (S > 1e-12))
                ref += list(zip(np.round(nu[i, j], 9), S[i, j]))
            ref.sort()
            got, _ = _rigid_lines(self.G(), mu, 4)
            self.assertEqual(len(got), len(ref), axis)
            np.testing.assert_allclose([s for _, s in got], [s for _, s in ref], rtol=1e-9)
            np.testing.assert_allclose([f for f, _ in got], [f for f, _ in ref], atol=1e-8)

    def test_rotated_frame_gives_the_same_lines(self):
        """G and the dipole in a frame turned about y: the phases of the rotor matrices, the 3j symbols
        and the spherical dipole components must agree for the lines to stay the same."""
        phi = 0.37
        R = np.array([[math.cos(phi), 0, math.sin(phi)], [0, 1, 0], [-math.sin(phi), 0, math.cos(phi)]])
        mu = np.array([0.3, 0.0, 0.8])
        a, _ = _rigid_lines(self.G(), mu, 3)
        b, _ = _rigid_lines(R @ self.G() @ R.T, R @ mu, 3)
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-9, atol=1e-10)

    def test_sum_rule(self):
        """sum over all upper levels of S from one level = (2J+1) |mu|^2."""
        vib, mus = _rigid(self.G(), (0.3, 0.0, 0.8))
        tri = T.Triatomic(H2O, PES)
        lv = [tri.rotational_levels(vib, J)[1] for J in range(5)]
        J = 2
        total = sum(T.Triatomic.strengths(lv[J], J, lv[Jf], Jf, mus).sum(1) for Jf in (1, 2, 3))
        np.testing.assert_allclose(total, (2 * J + 1) * (0.3 ** 2 + 0.8 ** 2), rtol=1e-12)


class PerturbationTheory(unittest.TestCase):
    def test_vpt2_fundamentals_near_the_variational_ones(self):
        tri = T.Triatomic(H2O, PES)
        res, info = vpt2.triatomic(tri)
        omega, _, _ = tri.normal_modes()
        np.testing.assert_allclose(np.sort(info["omega"]), np.sort(omega), rtol=1e-4)
        g = T.ValenceGrid.uniform((0.9578 - 0.6 / 2.2, 0.9578 + 1.0 / 2.2), 12,
                                  (math.radians(49.5), math.radians(159.5)), 16)
        e = tri.vibrations(g, 5).energy
        var = np.sort((e - e[0])[[1, 3, 4]])
        np.testing.assert_allclose(np.sort(res.fundamentals), var, atol=5.0)


class Model(unittest.TestCase):
    def setUp(self):
        self.m = TriatomicPES()
        self.c = np.array([k.default for k in self.m.constants], float)

    def test_levels_labels_and_spin_classes(self):
        lv = self.m.levels(self.c, 3)
        self.assertEqual(len(set(map(tuple, lv.qn.tolist()))), len(lv))
        e = {self.m.format_qn(q): x for q, x in zip(lv.qn, lv.energy)}
        e0 = e["0(0,0) v=000"]
        # the test surface is water-like: ground-state J = 1 near 23.8, 37.1, 42.4 cm-1
        for name, ref in (("1(0,1) v=000", 23.79), ("1(1,1) v=000", 37.14), ("1(1,0) v=000", 42.37)):
            self.assertAlmostEqual(e[name] - e0, ref, delta=0.2)
        cls = dict(zip(map(self.m.format_qn, lv.qn), self.m.spin_class(lv)))
        self.assertEqual((cls["0(0,0) v=000"], cls["1(0,1) v=000"], cls["1(1,1) v=000"]), (0, 1, 0))

    def test_derivatives_of_linear_constants(self):
        lv = self.m.levels(self.c, 1)
        d = self.m.derivatives(lv, np.arange(len(lv)))
        for k in (1, 2):
            h = 1e-4 * self.c[k]
            cp, cm = self.c.copy(), self.c.copy()
            cp[k] += h
            cm[k] -= h
            fd = (self.m.levels(cp, 1).energy - self.m.levels(cm, 1).energy) / (2 * h)
            j0 = lv.J == 0
            np.testing.assert_allclose(d[j0, k], fd[j0], rtol=1e-5, atol=1e-6)      # exact for J = 0
            np.testing.assert_allclose(d[:, k], fd, rtol=2e-3, atol=1e-4)

    def test_units_follow_the_unit_constant(self):
        lv = self.m.levels(self.c, 1)
        c2 = self.c.copy()
        c2[:4] *= 29979.2458
        lv2 = self.m.levels(c2, 1)
        np.testing.assert_allclose(lv2.energy, lv.energy * 29979.2458, rtol=1e-10)

    def test_session(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"SPECNU_CACHE": tmp}):
            from specnu import rovib
            from specnu.session import Session
            rovib.register()
            s = Session("triatomic-pes")
            s.update({"mode": "rotational", "units": "cm-1",
                      "params": {"jmax": 4, "temperature": 50.0, "cutoff": 1e-4}})
            r = s.simulate()
            self.assertGreater(len(r.lines), 20)
            lower = r.lower
            f = r.lines.freq
            self.assertTrue((f < 200).any() and ((f > 1500) & (f < 1800)).any())
            # the same intensities as line_list called directly
            L = line_list(self.m, lower, lower, origin=0.0, temperature=50.0,
                          dipole=self.m.dipole(None, self.c, self.c), units="cm-1", cutoff=1e-4,
                          spin=np.ones(2)[self.m.spin_class(lower)])
            np.testing.assert_allclose(np.sort(L.freq), np.sort(f), rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
