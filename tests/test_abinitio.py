"""Ab initio engine: integrals, SCF, MP2, DFT, gradients, frequencies, spectroscopic constants.

Reference values:
* H2, R = 1.4 bohr, RHF/STO-3G: -1.1167 Eh (Szabo and Ostlund, Modern Quantum Chemistry, ch. 3).
* H2O at the geometry of T. D. Crawford's programming projects (STO-3G): RHF -74.942079928192,
  MP2 correlation -0.049149636120 Eh, nuclear repulsion 8.002367061810450 Eh.
* He and Ne near the basis-set limit: HF -2.86167999, -128.547098 Eh; LDA (Slater + VWN5)
  -2.834836, -128.233481 Eh (NIST atomic reference data for electronic-structure calculations).
* H2O HF/STO-3G optimised: E = -74.965901 Eh, r(OH) = 0.989 Å, angle 100.0 degrees, harmonic
  frequencies 2170, 4140, 4391 cm-1 (NIST CCCBDB).
Everything else is checked by invariances, finite differences or independent formulas.
Slow checks run with SPECNU_SLOW=1.
"""
from __future__ import annotations

import io
import itertools
import math
import os
import unittest
from contextlib import redirect_stdout

import numpy as np

from specnu.abinitio import InputError, Molecule, native, run, run_scf
from specnu.abinitio import integrals as I
from specnu.abinitio.basis import _monomial_overlap, build, cart_norms, solid_harmonics
from specnu.abinitio.constants import BOHR_ANGSTROM, MHZ_PER_CM, ROT_MHZ
from specnu.abinitio.engine import Integrals
from specnu.abinitio.gradients import numeric_gradient, scf_gradient
from specnu.abinitio.mp2 import mp2_energy
from specnu.abinitio.spectroscopy import rotational_constants, tau_constants, watson
from specnu.abinitio.symmetry import point_group

SLOW = os.environ.get("SPECNU_SLOW", "") == "1"
CRAWFORD = Molecule(["O", "H", "H"], [[0, -0.143225816552, 0], [1.638036840407, 1.136548822547, 0],
                                      [-1.638036840407, 1.136548822547, 0]], units="bohr")
WATER = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"
TIGHT = dict(conv_energy=1e-12, conv_density=1e-10)


def crooked_water():
    return Molecule.from_xyz("O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.05 -0.7572 -0.4692")


class TestIntegrals(unittest.TestCase):
    def test_boys_function(self):
        # independent formula: F_n(T) = Gamma(n+1/2) P(n+1/2, T) / (2 T^(n+1/2)), F_n(0) = 1/(2n+1)
        from scipy.special import gamma, gammainc
        for t in (0.0, 1e-8, 0.3, 5.0, 29.9, 30.1, 80.0):
            f = I.boys(12, np.array([t]))[:, 0]
            for n in range(13):
                ref = 1 / (2 * n + 1) if t == 0 else \
                    gamma(n + 0.5) * gammainc(n + 0.5, t) / (2 * t ** (n + 0.5))
                self.assertAlmostEqual(f[n] / ref, 1.0, delta=1e-13, msg=(t, n))

    def test_solid_harmonics_orthonormal(self):
        for l in (2, 3, 4):
            c = solid_harmonics(l) * cart_norms(l)[None, :]      # on plain monomials
            m = _monomial_overlap(l)
            np.testing.assert_allclose(c @ m @ c.T, np.eye(2 * l + 1), atol=1e-12)

    def test_normalisation_and_closed_forms(self):
        mol = crooked_water()
        for name in ("sto-3g", "6-31g*", "cc-pvdz"):
            ints = Integrals(mol, build(mol, name))
            np.testing.assert_allclose(np.diag(ints.S), 1.0, atol=1e-12)
        # one normalised s primitive with exponent a: T = 3a/2, V at its nucleus = -2Z sqrt(2a/pi)
        h = Molecule(["He"], [[0, 0, 0]], units="bohr")
        a = 0.7
        ints = Integrals(h, build(h, {"He": [("S", [[a, 1.0]])]}))
        self.assertAlmostEqual(ints.T[0, 0], 1.5 * a, places=13)
        self.assertAlmostEqual(ints.V[0, 0], -2 * 2 * math.sqrt(2 * a / math.pi), places=13)
        # (ss|ss) of four such functions: 2 sqrt(a/pi)
        self.assertAlmostEqual(ints.eri[0, 0, 0, 0], 2 * math.sqrt(a / math.pi), places=13)

    def test_eri_symmetry(self):
        mol = crooked_water()
        e = Integrals(mol, build(mol, "6-31g*"), native=False).eri
        for perm in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)):
            np.testing.assert_allclose(e, e.transpose(perm), atol=1e-14)
        n = e.shape[0]
        w = np.linalg.eigvalsh(e.reshape(n * n, n * n))
        self.assertGreater(w.min(), -1e-10)          # (ab|cd) is a positive semidefinite metric

    def test_dipole_integrals_against_quadrature(self):
        mol = Molecule(["H", "H"], [[0, 0, 0], [0.3, 0.2, 1.1]], units="bohr")
        b = build(mol, "6-31g**")
        d = I.one_electron(b, "D", origin=np.zeros(3))
        s = I.one_electron(b, "S")
        # <a|x|b> for functions on the same centre A equals A_x <a|b> plus <a|(x-A_x)|b>;
        # check the shift rule between two origins instead: D(o) = D(0) - o S
        o = np.array([0.4, -0.3, 0.9])
        d2 = I.one_electron(b, "D", origin=o)
        np.testing.assert_allclose(d2, d - o[:, None, None] * s[None], atol=1e-13)


@unittest.skipUnless(native.available(), "the compiled ab initio kernel is not built")
class TestNative(unittest.TestCase):
    def test_eri_tensor_matches_numpy(self):
        mol = crooked_water()
        for name in ("sto-3g", "6-31g*", "cc-pvdz"):
            b = build(mol, name)
            np.testing.assert_allclose(native.eri_tensor(b), I.eri_tensor(b), rtol=0,
                                       atol=1e-12)

    def test_eri_gradient_matches_numpy(self):
        mol = crooked_water()
        b = build(mol, "6-31g*")
        rng = np.random.default_rng(1)
        p = rng.normal(size=(b.ncart, b.ncart))
        p = p + p.T
        args = (b, mol, p, 0.6 * p, 0.4 * p, 0.3)
        g1, g2 = native.eri_gradient(*args), I.eri_gradient(*args)
        np.testing.assert_allclose(g1, g2, rtol=0, atol=1e-11)
        np.testing.assert_allclose(g1.sum(0), 0.0, atol=1e-11)

    def test_energy_same_with_and_without(self):
        mol = crooked_water()
        e1 = run_scf(mol, "6-31g*", native=True, **TIGHT).energy
        e2 = run_scf(mol, "6-31g*", native=False, **TIGHT).energy
        self.assertAlmostEqual(e1, e2, delta=1e-10)


class TestSCF(unittest.TestCase):
    def test_h2_szabo_ostlund(self):
        m = Molecule(["H", "H"], [[0, 0, 0], [0, 0, 1.4]], units="bohr")
        self.assertAlmostEqual(run_scf(m, "sto-3g").energy, -1.1167, delta=5e-5)

    def test_water_crawford_rhf_mp2(self):
        self.assertAlmostEqual(CRAWFORD.nuclear_repulsion(), 8.002367061810450, places=10)
        r = run_scf(CRAWFORD, "sto-3g", **TIGHT)
        self.assertAlmostEqual(r.energy, -74.942079928192, delta=1e-6)
        self.assertAlmostEqual(mp2_energy(r)["correlation"], -0.049149636120, delta=1e-7)
        u = run_scf(CRAWFORD, "sto-3g", "uhf", **TIGHT)       # closed shell: UHF = RHF
        self.assertAlmostEqual(u.energy, r.energy, delta=1e-9)
        self.assertAlmostEqual(mp2_energy(u)["correlation"], mp2_energy(r)["correlation"],
                               delta=1e-9)

    def test_invariance_rotation_translation(self):
        mol = crooked_water()
        e0 = run_scf(mol, "6-31g*", **TIGHT).energy
        rng = np.random.default_rng(3)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        moved = mol.copy(coords=mol.coords @ q.T + np.array([1.0, -2.0, 0.5]))
        self.assertAlmostEqual(run_scf(moved, "6-31g*", **TIGHT).energy, e0, delta=1e-9)
        # pure d functions make the energy rotationally invariant too
        e1 = run_scf(mol, "cc-pvdz", **TIGHT).energy
        self.assertAlmostEqual(run_scf(moved, "cc-pvdz", **TIGHT).energy, e1, delta=1e-9)

    def test_cartesian_and_pure_d(self):
        # six Cartesian d = five pure d + the s-type function r^2 exp(-a r^2): the pure set is a
        # subspace, so its energy is higher, and that extra function is orthogonal to pure d
        mol = crooked_water()
        ec = run_scf(mol, "6-31g*", cartesian=True, **TIGHT).energy
        ep = run_scf(mol, "6-31g*", cartesian=False, **TIGHT).energy
        self.assertLess(ec, ep)
        self.assertLess(ep - ec, 5e-3)
        bc = build(mol, "6-31g*", cartesian=True)
        bp = build(mol, "6-31g*", cartesian=False)
        sc = I.one_electron(bc, "S")
        np.testing.assert_allclose(bp.c2p.T @ sc @ bp.c2p, Integrals(mol, bp).S, atol=1e-13)
        d = next(k for k, sh in enumerate(bc.shells) if sh.l == 2)
        o = bc.shell_offsets[d]
        blk = sc[o:o + 6, o:o + 6]
        r2 = np.zeros(6)
        r2[[0, 3, 5]] = 1.0 / cart_norms(2)[[0, 3, 5]]        # xx + yy + zz
        pure = solid_harmonics(2)
        np.testing.assert_allclose(pure @ blk @ pure.T, np.eye(5), atol=1e-13)
        np.testing.assert_allclose(pure @ blk @ r2, 0.0, atol=1e-13)

    def test_uhf_open_shell(self):
        oh = Molecule(["O", "H"], [[0, 0, 0], [0, 0, 0.97]], multiplicity=2)
        r = run_scf(oh, "6-31g*", "uhf", **TIGHT)
        self.assertTrue(r.converged)
        self.assertTrue(0.75 < r.spin_contamination() < 0.77)
        m = mp2_energy(r)
        self.assertLess(m["correlation"], -0.1)
        with self.assertRaises(InputError):
            run_scf(oh, "6-31g*", "rhf")
        # triplet CH2: <S^2> near 2
        ch2 = Molecule.from_xyz("C 0 0 0\nH 0 0.99 0.6\nH 0 -0.99 0.6", multiplicity=3)
        self.assertAlmostEqual(run_scf(ch2, "sto-3g", "uhf").spin_contamination(), 2.0,
                               delta=0.05)

    def test_properties(self):
        r = run_scf(CRAWFORD, "sto-3g", **TIGHT)
        q = r.mulliken()
        self.assertAlmostEqual(q.sum(), 0.0, places=10)
        self.assertLess(q[0], 0)
        self.assertAlmostEqual(q[1], q[2], places=8)
        # neutral molecule: dipole does not depend on the origin
        np.testing.assert_allclose(r.dipole(), r.dipole(np.array([3.0, 1.0, -2.0])), atol=1e-10)
        self.assertAlmostEqual(abs(r.dipole()[0]), 0.0, places=8)


class TestDFT(unittest.TestCase):
    def test_lebedev_rules_are_exact(self):
        from specnu.abinitio.data.make_lebedev import STRUCTURES, dfact
        from specnu.abinitio.dft import lebedev, lebedev_orders
        self.assertIn(194, lebedev_orders())
        for n in lebedev_orders():
            p, w = lebedev(n)
            L = STRUCTURES[n][0]
            self.assertEqual(len(p), n)
            self.assertTrue((w > 0).all())
            np.testing.assert_allclose((p * p).sum(1), 1.0, atol=1e-14)
            for a, b, c in itertools.product(range(L + 1), repeat=3):
                if a + b + c > L:
                    continue
                v = (w * p[:, 0] ** a * p[:, 1] ** b * p[:, 2] ** c).sum()
                ref = 0.0 if a % 2 or b % 2 or c % 2 else \
                    dfact(a - 1) * dfact(b - 1) * dfact(c - 1) / dfact(a + b + c + 1)
                self.assertAlmostEqual(v, ref, delta=1e-14, msg=(n, a, b, c))

    def test_product_angular_rule(self):
        from specnu.abinitio.data.make_lebedev import dfact
        from specnu.abinitio.dft import gauss_legendre_sphere
        p, w = gauss_legendre_sphere(6)                    # exact to degree 11
        self.assertAlmostEqual(w.sum(), 1.0, places=14)
        for a, b, c in itertools.product(range(12), repeat=3):
            if a + b + c > 11:
                continue
            v = (w * p[:, 0] ** a * p[:, 1] ** b * p[:, 2] ** c).sum()
            ref = 0.0 if a % 2 or b % 2 or c % 2 else \
                dfact(a - 1) * dfact(b - 1) * dfact(c - 1) / dfact(a + b + c + 1)
            self.assertAlmostEqual(v, ref, delta=1e-14)

    def test_becke_weights(self):
        from specnu.abinitio.dft import Grid, becke_weight_derivatives
        mol = crooked_water()
        g = Grid(mol, (80, 194))
        # radial x angular x partition integrates a normalised Gaussian on each atom
        for c in mol.coords:
            f = (2 / math.pi) ** 1.5 * np.exp(-2 * ((g.points - c) ** 2).sum(1))
            self.assertAlmostEqual((g.weights * f).sum(), 1.0, delta=1e-5)
        pts, own, w0 = g.points[::97], g.atom[::97], g.raw_weights[::97]
        W, dW = becke_weight_derivatives(pts, own, w0, mol.coords, mol.numbers)
        h = 1e-5
        for a in range(3):
            for k in range(3):
                c = mol.coords.copy()
                shift = np.zeros_like(c)
                shift[a, k] = h
                moved = pts + shift[own]           # points follow their atom
                wp, _ = becke_weight_derivatives(moved, own, w0, c + shift, mol.numbers)
                moved = pts - shift[own]
                wm, _ = becke_weight_derivatives(moved, own, w0, c - shift, mol.numbers)
                np.testing.assert_allclose(dW[:, a, k], (wp - wm) / (2 * h), rtol=0,
                                           atol=1e-7 * max(1.0, np.abs(dW).max()))

    def test_functional_derivatives(self):
        from specnu.abinitio.functionals import FUNCTIONALS, evaluate
        rng = np.random.default_rng(0)
        x = [rng.uniform(0.01, 1.0, 20), rng.uniform(0.01, 1.0, 20)]
        ga, gb = rng.normal(size=(20, 3)), rng.normal(size=(20, 3))
        v = x + [(ga * ga).sum(1), (ga * gb).sum(1), (gb * gb).sum(1)]
        for name in ("lda", "svwn", "blyp", "b3lyp"):
            terms = FUNCTIONALS[name][0]
            f, d = evaluate(terms, *v, restricted=False, need_gradient=True)
            for k in range(5):
                h = 1e-6 * np.abs(v[k]).max()
                up = list(v)
                up[k] = v[k] + h
                dn = list(v)
                dn[k] = v[k] - h
                fd = (evaluate(terms, *up, False, False)[0] -
                      evaluate(terms, *dn, False, False)[0]) / (2 * h)
                np.testing.assert_allclose(d[k], fd, rtol=1e-6, atol=1e-8, err_msg=(name, k))

    def test_lyp_vanishes_for_one_electron(self):
        from specnu.abinitio.functionals import lyp
        ra = np.array([0.3, 0.01, 2.0])
        saa = np.array([0.5, 0.001, 3.0])
        z = np.zeros(3)
        np.testing.assert_allclose(lyp(ra, z, saa, z, z), 0.0, atol=1e-16)

    def test_atoms_near_basis_limit(self):
        he = Molecule(["He"], [[0, 0, 0]])
        bas = {"He": [("S", [[0.02 * 2.3 ** k, 1.0]]) for k in range(22)]}
        self.assertAlmostEqual(run_scf(he, bas).energy, -2.86167999, delta=2e-6)
        lda = run_scf(he, bas, "rks", functional="lda", grid=(80, 26))
        self.assertAlmostEqual(lda.energy, -2.834836, delta=2e-6)
        # the same atom open-shell: UKS = RKS for a closed shell
        uks = run_scf(he, bas, "uks", functional="lda", grid=(80, 26))
        self.assertAlmostEqual(uks.energy, lda.energy, delta=1e-9)

    def test_grid_convergence(self):
        mol = crooked_water()
        e = [run_scf(mol, "sto-3g", "rks", functional="b3lyp", grid=g).energy
             for g in ((40, 50), (60, 110), (90, 194))]
        self.assertLess(abs(e[2] - e[1]), abs(e[1] - e[0]) + 1e-7)
        self.assertLess(abs(e[2] - e[1]), 1e-4)

    def test_gradients_match_finite_differences(self):
        mol = crooked_water()
        for f, meth, m in (("lda", "rks", mol),
                           ("blyp", "uks", Molecule(["O", "H"], [[0, 0, 0], [0.1, 0, 0.97]],
                                                    multiplicity=2))):
            kw = dict(functional=f, grid=(40, 50), **TIGHT)
            r = run_scf(m, "sto-3g", meth, **kw)
            ga = scf_gradient(r)
            gn = numeric_gradient(lambda x: run_scf(x, "sto-3g", meth, **kw).energy, m)
            np.testing.assert_allclose(ga, gn, rtol=0, atol=5e-7, err_msg=f)
            np.testing.assert_allclose(ga.sum(0), 0.0, atol=1e-10)


class TestGradientsAndOptimisation(unittest.TestCase):
    def test_hf_gradients(self):
        mol = crooked_water()
        for name, meth, m in (("6-31g*", "rhf", mol), ("cc-pvdz", "rhf", mol),
                              ("sto-3g", "uhf", Molecule(["O", "H"], [[0, 0, 0], [0.1, 0, 0.97]],
                                                         multiplicity=2))):
            r = run_scf(m, name, meth, **TIGHT)
            ga = scf_gradient(r)
            gn = numeric_gradient(lambda x: run_scf(x, name, meth, **TIGHT).energy, m,
                                  step=5e-4)
            np.testing.assert_allclose(ga, gn, rtol=0, atol=2e-7, err_msg=name)
            np.testing.assert_allclose(ga.sum(0), 0.0, atol=1e-10)

    def test_water_hf_sto3g_optimised(self):
        res = run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, frequencies=True)
        m = res.molecule
        self.assertAlmostEqual(res.energy, -74.965901, delta=2e-6)
        self.assertAlmostEqual(m.distance(0, 1), 0.989, delta=1e-3)
        self.assertAlmostEqual(m.angle(1, 0, 2), 100.0, delta=0.1)
        np.testing.assert_allclose(res.vibrations.frequencies, [2170, 4140, 4391], atol=1.5)
        self.assertEqual(res.point_group, "C2v")
        self.assertEqual(len(res.vibrations.intensities), 3)
        self.assertTrue((res.vibrations.intensities > 0).all())
        s = res.spectroscopy()
        self.assertAlmostEqual(s["inertial_defect_uA2"], 0.0, delta=1e-4)   # planar
        self.assertAlmostEqual(abs(s["dipole_D"]["mu_b"]), s["dipole_D"]["total"], places=6)
        # D2O from the same Hessian: rotational constants smaller, frequencies lower
        d = res.spectroscopy({1: 2, 2: 2})
        self.assertLess(d["rotational_MHz"]["B"], s["rotational_MHz"]["B"])
        self.assertTrue(all(a < b for a, b in zip(d["harmonic_cm-1"], s["harmonic_cm-1"])))
        # Teller-Redlich product rule over all modes:
        # prod(w'/w) = prod_atoms (m/m')^(3/2) (M'/M)^(3/2) prod_abc (I'/I)^(1/2)
        m, md = np.array(s["masses"]), np.array(d["masses"])
        lhs = np.prod(np.array(d["harmonic_cm-1"]) / np.array(s["harmonic_cm-1"]))
        rhs = np.prod((m / md) ** 1.5) * (md.sum() / m.sum()) ** 1.5 * np.prod(
            [(d["moments_uA2"][k] / s["moments_uA2"][k]) ** 0.5 for k in "abc"])
        self.assertAlmostEqual(lhs / rhs, 1.0, delta=2e-6)


class TestSpectroscopy(unittest.TestCase):
    def test_rotational_constants_by_hand(self):
        mol = Molecule.from_xyz(WATER)
        rc = rotational_constants(mol)
        m = mol.masses
        r = (mol.coords - m @ mol.coords / m.sum()) * BOHR_ANGSTROM
        # the molecule lies in the yz plane with its C2 axis along z
        iy = (m * r[:, 2] ** 2).sum()           # about y: x^2 + z^2
        iz = (m * r[:, 1] ** 2).sum()           # about z
        ix = iy + iz                           # planar
        mom = sorted([ix, iy, iz])
        np.testing.assert_allclose(rc["moments"], mom, rtol=1e-12)
        np.testing.assert_allclose(rc["MHz"], [ROT_MHZ / v for v in mom], rtol=1e-12)
        self.assertAlmostEqual(ROT_MHZ, 505379.0, delta=0.2)

    def test_diatomic_distortion(self):
        res = run(Molecule.from_xyz("H 0 0 0\nF 0 0 0.92"), "hf", "sto-3g", optimize=True,
                  frequencies=True)
        s = res.spectroscopy()
        self.assertEqual(s["type"], "linear")
        self.assertEqual(res.point_group, "C∞v")
        b = s["rotational_cm-1"]["B"]
        w = s["harmonic_cm-1"][0]
        self.assertAlmostEqual(s["A_reduced_cm-1"]["DJ"] / (4 * b ** 3 / w ** 2), 1.0, delta=1e-6)
        c = res.constants()
        self.assertIsNone(c["A"])

    def test_watson_reductions(self):
        res = run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, frequencies=True)
        tau, _ = tau_constants(res.molecule, res.vibrations)
        rot = rotational_constants(res.molecule)["MHz"]
        r = watson(tau, rot)
        a, s = r["A"], r["S"]
        # Watson's relations between the A and S reductions
        self.assertAlmostEqual(a["DJ"], s["DJ"] - 2 * s["d2"], places=9)
        self.assertAlmostEqual(a["DJK"], s["DJK"] + 12 * s["d2"], places=9)
        self.assertAlmostEqual(a["DK"], s["DK"] - 10 * s["d2"], places=9)
        self.assertAlmostEqual(a["dJ"], -s["d1"], places=12)
        # the A-reduced Hamiltonian reproduces the levels of the full quartic Hamiltonian
        # (tau scaled down so that second-order terms are negligible)
        scale = 1e-3
        tau = tau * scale
        A, B, C = rot

        def mats(J):
            k = np.arange(-J, J + 1.0)
            jp = np.diag(np.sqrt(J * (J + 1) - k[:-1] * (k[:-1] + 1)), -1)
            return (jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(k), jp

        def full(J):
            jx, jy, jz, _ = mats(J)
            js = (jz, jx, jy)                 # a, b, c
            h = A * jz @ jz + B * jx @ jx + C * jy @ jy
            for i in itertools.product(range(3), repeat=4):
                h = h + 0.25 * tau[i] * js[i[0]] @ js[i[1]] @ js[i[2]] @ js[i[3]]
            return np.linalg.eigvalsh((h + h.conj().T) / 2)

        def reduced(J, p):
            a_, b_, c_, dj, djk, dk, dj2, dk2 = p
            jx, jy, jz, jp = mats(J)
            x, one, z2 = J * (J + 1.0), np.eye(2 * J + 1), jz @ jz
            pp = jp @ jp + jp.T @ jp.T
            bar = (b_ + c_) / 2
            q = dj2 * x * one + dk2 * z2
            h = (bar * x * one + (a_ - bar) * z2 + (b_ - c_) / 4 * pp - dj * x * x * one
                 - djk * x * z2 - dk * z2 @ z2 - 0.5 * (q @ pp + pp @ q))
            return np.linalg.eigvalsh(h.real)
        from scipy.optimize import least_squares
        js = range(0, 7)
        target = np.concatenate([full(J) for J in js])
        p0 = [A, B, C] + [a[k] * scale for k in ("DJ", "DJK", "DK", "dJ", "dK")]
        fit = least_squares(lambda p: np.concatenate([reduced(J, p) for J in js]) - target,
                            p0, x_scale=np.abs(p0) + 1e-3, xtol=1e-15, ftol=1e-15)
        np.testing.assert_allclose(fit.x[3:], p0[3:], rtol=3e-4)

    def test_point_groups(self):
        cases = {
            WATER: "C2v",
            "N 0 0 0.1\nH 0.94 0 -0.27\nH -0.47 0.814 -0.27\nH -0.47 -0.814 -0.27": "C3v",
            "C 0 0 0.667\nC 0 0 -0.667\nH 0 0.923 1.238\nH 0 -0.923 1.238\nH 0 0.923 -1.238\n"
            "H 0 -0.923 -1.238": "D2h",
            "O 0 0 1.16\nC 0 0 0\nO 0 0 -1.16": "D∞h",
            "H 0 0 -1.06\nC 0 0 0\nN 0 0 1.15": "C∞v",
            "H 0.9 0.3 0\nO 0 0 0\nCl -0.5 1.6 0": "Cs",
            "C 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\n"
            "H 0.63 -0.63 -0.63": "Td",
            "O 0 0 0\nO 1.2 0.5 0.3\nH -0.3 0.9 0.4\nH 1.5 -0.2 1.1": "C1",
        }
        for xyz, pg in cases.items():
            self.assertEqual(point_group(Molecule.from_xyz(xyz)), pg, xyz)

    def test_distortion_needs_a_minimum(self):
        from specnu.abinitio.vibrations import analyze
        mol = Molecule.from_xyz(WATER)
        h = -np.eye(9) * 0.1
        with self.assertRaises(ValueError):
            tau_constants(mol, analyze(mol, h))


class TestInputAndApi(unittest.TestCase):
    def test_molecule_input(self):
        m = Molecule.from_xyz("3\nwater\nO 0 0 0.1173\nD 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692")
        self.assertAlmostEqual(m.masses[1], 2.01410177812)
        self.assertEqual(Molecule.from_xyz("O18 0 0 0\nH 0 0 0.97").masses[0], 17.99915961286)
        self.assertEqual(Molecule.from_xyz("O 0 0 0\nH 0 0 0.97").multiplicity, 2)
        self.assertAlmostEqual(Molecule.from_xyz("H 0 0 0\nH 0 0 1.4", units="bohr").coords[1, 2],
                               1.4)
        for bad, word in (("Xx 0 0 0", "Unknown element"), ("O 0 0", "Cannot read"),
                          ("O 0 0 0\nH 0 0 0", "same place")):
            with self.assertRaises(InputError) as cm:
                Molecule.from_xyz(bad)
            self.assertIn(word, str(cm.exception))
        with self.assertRaises(InputError):
            Molecule.from_xyz(WATER, multiplicity=2)
        with self.assertRaises(InputError):
            run(Molecule.from_xyz(WATER), "hf", "nonsense-basis")
        with self.assertRaises(InputError):
            run(Molecule.from_xyz(WATER), "xyzzy")

    def test_apply_to_session(self):
        from specnu.session import Session
        res = run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, frequencies=True)
        c = res.constants()
        for k in ("A", "B", "C", "DJ", "DJK", "DK", "dJ", "dK", "mu_a", "mu_b", "mu_c"):
            self.assertIn(k, c)
        s = Session()
        res.apply_to_session(s)
        st = s.state
        self.assertAlmostEqual(st["constants"]["ground"]["A"], c["A"], places=9)
        self.assertAlmostEqual(st["params"]["mu_b"], c["mu_b"], places=9)
        s.update({"units": "MHz"})
        res.apply_to_session(s)
        self.assertAlmostEqual(s.state["constants"]["ground"]["B"], c["B"] * MHZ_PER_CM, places=3)

    def test_command_line(self):
        import tempfile
        from specnu.abinitio.__main__ import main
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "h2.xyz")
            with open(path, "w") as f:
                f.write("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
            out = io.StringIO()
            with redirect_stdout(out):
                code = main([path, "--method", "hf", "--basis", "sto-3g", "--opt", "--freq",
                             "--isotope", "2=2", "--json", os.path.join(tmp, "o.json")])
            self.assertEqual(code, 0)
            self.assertIn("Harmonic frequencies", out.getvalue())
            self.assertIn("Isotopologue", out.getvalue())
            self.assertTrue(os.path.isfile(os.path.join(tmp, "o.json")))
            with redirect_stdout(io.StringIO()):
                import contextlib
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main([os.path.join(tmp, "missing.xyz")]), 1)
            self.assertIn("Error", err.getvalue())


@unittest.skipUnless(SLOW, "slow; set SPECNU_SLOW=1")
class TestSlow(unittest.TestCase):
    def test_neon_near_basis_limit(self):
        ne = Molecule(["Ne"], [[0, 0, 0]])
        bas = {"Ne": [("S", [[0.1 * 2.2 ** k, 1.0]]) for k in range(24)] +
               [("P", [[0.08 * 2.3 ** k, 1.0]]) for k in range(15)]}
        self.assertAlmostEqual(run_scf(ne, bas).energy, -128.547098, delta=5e-5)
        self.assertAlmostEqual(run_scf(ne, bas, "rks", functional="lda", grid=(120, 26)).energy,
                               -128.233481, delta=5e-5)

    def test_mp2_frequencies(self):
        res = run(Molecule.from_xyz("H 0 0 0\nF 0 0 0.92"), "mp2", "sto-3g", optimize=True,
                  frequencies=True)
        self.assertEqual(len(res.vibrations.frequencies), 1)
        self.assertGreater(res.vibrations.frequencies[0], 3000)
        self.assertGreater(abs(res.constants()["mu_a"]), 0.5)

    def test_b3lyp_water(self):
        res = run(Molecule.from_xyz(WATER), "b3lyp", "6-31g*", optimize=True, frequencies=True)
        self.assertAlmostEqual(res.molecule.distance(0, 1), 0.969, delta=2e-3)
        self.assertAlmostEqual(res.molecule.angle(1, 0, 2), 103.6, delta=0.3)
        # Gaussian's B3LYP (with VWN-RPA): -76.408953 Eh, 1713, 3727, 3849 cm-1 (CCCBDB);
        # B3LYP with VWN5 would be 37 mEh higher
        self.assertAlmostEqual(res.energy, -76.408953, delta=2e-5)
        np.testing.assert_allclose(res.vibrations.frequencies, [1713, 3727, 3849], atol=5)


if __name__ == "__main__":
    unittest.main()
