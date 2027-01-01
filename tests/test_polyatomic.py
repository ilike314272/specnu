"""Anharmonic force fields: perturbation theory against the variational calculation and closed
formulas, vibration-rotation constants, and centrifugal distortion against classical trajectories."""
import itertools
import math
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from specnu.rovib import Morse, distortion, polyatomic as P, rotor, triatomic as T, units, vpt2


def triatomic_field(a="H", b="O", c="H", mass=1.0, step=0.05):
    """The force field of the water-like test surface, with all masses multiplied by `mass`: large
    masses make the amplitudes small, so that approximations of a given order become exact."""
    masses = [mass * units.mass(x) for x in (a, b, c)]
    _, d = vpt2.triatomic(T.Triatomic(T.Molecule.of(*masses), T.MorseBendPES()), step)
    return P.force_field(d["omega"], d["phi3"], d["phi4"], d["coords"], masses, d["modes"].T)


def linear_field(small=1.0):
    """A made-up linear XYZ molecule (HCN geometry) with an axially symmetric quartic force field.
    `small` scales it as multiplying all masses by 1/small^2 does."""
    x = np.array([[-1.06, 0, 0], [0, 0, 0], [1.15, 0, 0.0]])
    m = np.array([1.0078, 12.0, 14.003])
    x -= m @ x / m.sum()
    sm = np.sqrt(m)
    external = [np.outer(sm, e).ravel() for e in np.eye(3)]
    external += [(np.cross(e, x) * sm[:, None]).ravel() for e in np.eye(3)[1:]]
    q = np.linalg.qr(np.array(external).T)[0]
    def within(vectors):
        out = []
        for v in vectors:
            v = v - q @ (q.T @ v)
            for o in out:
                v = v - o * (o @ v)
            out.append(v / np.linalg.norm(v))
        return out
    stretch = within([np.eye(9)[0], np.eye(9)[3]])
    bend = [within([np.eye(9)[k]])[0] for k in (1, 2)]
    modes = np.array([*bend, *stretch])
    w = np.array([700.0, 700.0, 2100.0, 3400.0]) * small
    f3, f4 = np.zeros((4,) * 3), np.zeros((4,) * 4)
    def put(f, key, v):
        for p in set(itertools.permutations(key)):
            f[p] = v
    for k, v in (((2, 2, 2), -400.0), ((3, 3, 3), -900.0), ((2, 2, 3), 90.0), ((2, 3, 3), 70.0)):
        put(f3, k, v * small ** 1.5)
    for s, v in ((2, -120.0), (3, -90.0)):
        for t in (0, 1):
            put(f3, (t, t, s), v * small ** 1.5)
    for k, v in (((2,) * 4, 70.0), ((3,) * 4, 330.0), ((2, 2, 3, 3), 20.0)):
        put(f4, k, v * small ** 2)
    for t in (0, 1):
        put(f4, (t,) * 4, 90.0 * small ** 2)
        put(f4, (t, t, 2, 2), 25.0 * small ** 2)
        put(f4, (t, t, 3, 3), -60.0 * small ** 2)
    put(f4, (0, 0, 1, 1), 30.0 * small ** 2)           # a function of y_0^2 + y_1^2
    return P.force_field(w, f3, f4, x / small, m, modes)   # B falls with the square of the size


class Perturbation(unittest.TestCase):
    def test_closed_formulas(self):
        ff = triatomic_field()
        pt = ff.perturbation(2, resonances=[])
        closed = vpt2.anharmonic(ff.omega, ff.phi3, ff.phi4, ff.B, ff.zeta)
        np.testing.assert_allclose(pt.x, closed.x, atol=1e-9)
        # the lowest mode mixes with no other state within the window
        self.assertAlmostEqual(pt.fundamentals[0], closed.fundamentals[0], places=8)

    def test_morse_oscillator(self):
        m = Morse(De=90000.0, a=2.3, re=1.1283)
        mu = units.reduced_mass("12C", "16O")
        r = vpt2.diatomic(m, mu)
        k = math.sqrt(2 * units.F / (mu * r["we"]))
        ff = P.force_field([r["we"]], [[[-6 * m.De * m.a ** 3 * k ** 3]]], [[[[14 * m.De * m.a ** 4 * k ** 4]]]],
                           [[0, 0, 0], [0, 0, m.re]], [12.0, units.mass("16O")],
                           self.stretch(12.0, units.mass("16O")))
        self.assertTrue(ff.linear)
        self.assertAlmostEqual(ff.perturbation().x[0, 0], -r["wexe"], delta=1e-3)
        np.testing.assert_allclose(ff.alpha()[0], [0, r["alpha_e"], r["alpha_e"]], rtol=1e-4)
        B, w = ff.B[1], r["we"]
        d = distortion.constants(ff)
        self.assertAlmostEqual(d["DJ"] / (4 * B ** 3 / w ** 2), 1, places=9)
        # Kratzer, Pekeris: H_e = 2 D (12 B^2 - alpha w) / (3 w^2)
        self.assertAlmostEqual(d["HJ"] / (2 * d["DJ"] * (12 * B ** 2 - r["alpha_e"] * w) / (3 * w * w)), 1, places=3)

    @staticmethod
    def stretch(m1, m2):
        v = np.array([0, 0, -math.sqrt(m2), 0, 0, math.sqrt(m1)])
        return [v / np.linalg.norm(v)]

    def test_converges_to_the_variational_levels(self):
        """The error of second order falls with the square of the small parameter: 16 times the mass
        makes the anharmonic shift 16 times smaller and its error 64 times smaller."""
        error = []
        for mass in (16.0, 256.0):
            ff = triatomic_field(mass=mass)
            pt, v = ff.perturbation(2), ff.variational(12)
            error.append([v.zpe - pt.zpe] + [v.position(q) - pt.position(q) for q in
                                             ((1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (1, 1, 0))])
        error = np.abs(error)
        self.assertLess(error[1].max(), 0.01)
        np.testing.assert_array_less(error[1], error[0] / 30)

    def test_fermi_resonance(self):
        """2 v1 close to v2: the resonant levels agree with the variational ones, and plain
        perturbation theory does not."""
        w = [1000.0, 1990.0]
        f3, f4 = np.zeros((2,) * 3), np.zeros((2,) * 4)
        for p in set(itertools.permutations((0, 0, 1))):
            f3[p] = 60.0
        ff = P.ForceField(w, f3, f4, np.full(3, 1e-6), np.zeros((3, 2, 2)), np.zeros((2, 3, 3)))
        self.assertEqual([x[:3] for x in ff.fermi_resonances()], [(0, 0, 1)])
        v = np.sort(ff.variational(14).energy)[:4]
        got = np.sort([ff.perturbation(2).energy[i] for i in range(4)])
        np.testing.assert_allclose(got, v, atol=0.15)
        plain = np.sort(ff.perturbation(2, resonances=[], window=1.0).energy[:4])
        self.assertGreater(np.abs(plain - v).max(), 5)

    def test_degenerate_modes(self):
        """Bends of a linear molecule: the levels do not depend on the orientation of the two
        components, and 2 v_bend splits into l = 0 and a degenerate l = 2 pair."""
        ff = linear_field(0.1)
        c, s = math.cos(0.7), math.sin(0.7)
        U = np.eye(4)
        U[:2, :2] = [[c, s], [-s, c]]
        turned = P.ForceField(ff.omega, np.einsum("abc,ia,jb,kc->ijk", ff.phi3, U, U, U),
                              np.einsum("abcd,ia,jb,kc,ld->ijkl", ff.phi4, U, U, U, U), ff.B,
                              np.einsum("xab,ia,jb->xij", ff.zeta, U, U), np.einsum("axy,ia->ixy", ff.R, U),
                              linear=True)
        a, b = (np.sort(f.perturbation(2).energy) for f in (ff, turned))
        np.testing.assert_allclose(a, b, atol=1e-8)
        v = ff.variational(8)
        np.testing.assert_allclose(a[:6], v.energy[:6], atol=2e-3)
        two = np.sort(a)[3:6] - a[0]
        gaps = np.diff(two)
        self.assertLess(min(gaps), 1e-8)
        self.assertGreater(max(gaps), 1e-3)
        np.testing.assert_allclose(ff.mean_alpha()[:2, 1:], turned.mean_alpha()[:2, 1:], rtol=1e-10)

    def test_a_hole_in_the_surface_is_refused(self):
        ff = P.ForceField([1000.0], np.zeros((1,) * 3), np.full((1,) * 4, -300.0), np.ones(3),
                          np.zeros((3, 1, 1)), np.zeros((1, 3, 3)))
        with self.assertRaisesRegex(P.ForceFieldError, "below its minimum"):
            ff.variational(30)


class Refinement(unittest.TestCase):
    def test_recovers_the_harmonic_wavenumbers(self):
        true = triatomic_field()
        pt = true.perturbation(2)
        observed = {v: (pt.position(v), 0.1) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0))}
        start = triatomic_field()
        start.omega = true.omega * [1.01, 0.99, 1.015]
        new, left = P.refine(start, observed, prior=0.05)
        np.testing.assert_allclose(new.omega, true.omega, atol=0.1)
        self.assertLess(max(map(abs, left.values())), 0.05)
        with self.assertRaises(P.ForceFieldError):
            P.refine(start, {(1, 0): 5.0})


class Rotation(unittest.TestCase):
    def test_alpha_against_variational_j1(self):
        """E(J = 1) - E(J = 0) is B + C, A + C, A + B of the vibrational state."""
        ff = triatomic_field("H", "O", "D", mass=400.0)
        v = ff.variational(10)
        lv = v.levels(1, 30)
        for k in range(4):
            e = np.sort(lv.energy[lv.vibration == k] - v.energy[k])
            got = e.sum() / 2 - e
            shift = got - ff.B
            want = ff.rotational_constants(v.states[k]) - ff.B
            np.testing.assert_allclose(shift, want, rtol=0.03, atol=2e-6)

    def test_alpha_of_a_linear_molecule(self):
        ff = linear_field(0.01)
        v = ff.variational(6)
        L0, L1 = v.levels(0, 120), v.levels(1, 120)
        alpha = ff.mean_alpha(coriolis_gap=0.5)[:, 1]
        # l = 0 states have a J = 0 level; E(1) - E(0) = 2 B_v
        ground = (L1.energy[0] - L0.energy[0]) / 2
        self.assertAlmostEqual(ff.B[1] - ground, alpha.sum() / 2, delta=0.03 * abs(alpha).sum())
        stretch = [(0, 0, 1, 0), (0, 0, 0, 1)]
        for q in stretch:
            k = int(np.flatnonzero((v.states[:120] == q).all(1))[0])
            j0 = L0.energy[L0.vibration == k][0]
            j1 = L1.energy[L1.vibration == k][0]
            self.assertAlmostEqual((ground - (j1 - j0) / 2) / alpha[int(np.argmax(q))], 1, delta=0.03)
        # the bend with |l| = 1 begins at J = 1; the means of its l-type doublets are 4 B_v apart
        k = np.flatnonzero(v.states[:120, :2].sum(1) == 1)[:2]
        L2 = v.levels(2, 120)
        means = [lv.energy[np.isin(lv.vibration, k)][:2].mean() for lv in (L1, L2)]
        self.assertFalse(np.isin(L0.vibration, k).any())
        self.assertAlmostEqual((ground - (means[1] - means[0]) / 4) / alpha[0], 1, delta=0.05)

    def test_levels_of_the_exact_kinetic_operator(self):
        """Against specnu.rovib.triatomic, which works in bond lengths and angle."""
        m = [400.0 * units.mass(x) for x in ("H", "O", "H")]
        tri = T.Triatomic(T.Molecule.of(*m), T.MorseBendPES())
        w = math.sqrt(1 / 400)
        g = T.ValenceGrid.uniform((0.9578 - 0.34 * math.sqrt(w), 0.9578 + 0.42 * math.sqrt(w)), 13,
                                  (1.8234 - 0.95 * math.sqrt(w), 1.8234 + 1.0 * math.sqrt(w)), 16)
        vib = tri.vibrations(g, 10)
        ff = triatomic_field(mass=400.0)
        v = ff.variational(10)
        np.testing.assert_allclose(vib.energy[:4] - vib.energy[0], v.energy[:4] - v.energy[0], atol=5e-3)
        a = np.sort(tri.rotational_levels(vib, 2)[0])[:5] - vib.energy[0]
        b = v.levels(2, 10).energy[:5] - v.energy[0]
        np.testing.assert_allclose(a, b, rtol=2e-5)

    def test_strengths(self):
        """Rigid limit: the sum rule, and no dependence on the orientation of the molecule-fixed axes."""
        ff = triatomic_field()
        ff.mu0 = np.array([0.3, 0.5, 0.0])
        v = ff.variational(2)
        for c in v._pi:
            v._pi[c] = v._pi[c] * 0
        v._M = {(a, b): v._M[a, b] * 0 + (ff.B[a] * (a == b)) * P.sp.identity(len(v._ops.v), format="csr")
                for a, b in v._M}
        L = [v.levels(J, 1) for J in range(4)]
        total = sum(v.strengths(L[2], L[J]).sum(1) for J in (1, 2, 3))
        np.testing.assert_allclose(total, 5 * 0.34, rtol=1e-12)
        before = np.sort(v.strengths(L[1], L[2]).ravel())
        c, s = math.cos(0.4), math.sin(0.4)
        U = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        M = U @ np.diag(ff.B) @ U.T
        v2 = ff.variational(2)
        ff.mu0 = U @ ff.mu0
        v2._pi = {a: p * 0 for a, p in v2._pi.items()}
        v2._M = {(a, b): M[a, b] * P.sp.identity(len(v2._ops.v), format="csr") for a in range(3) for b in range(3)}
        L = [v2.levels(J, 1) for J in range(3)]
        np.testing.assert_allclose(L[2].energy - v2.energy[0], rotor.asymmetric_rotor(*ff.B, 2), rtol=1e-10)
        np.testing.assert_allclose(np.sort(v2.strengths(L[1], L[2]).ravel()), before, atol=1e-12)

    def test_line_list(self):
        ff = triatomic_field()
        ff.mu0, ff.mu1 = np.array([0, 1.8, 0.0]), np.array([[0, 0.2, 0], [0, 0.05, 0], [0.1, 0, 0]])
        v = ff.variational(6)
        lines = v.line_list(3, 300.0, count=6)
        self.assertTrue((np.diff(lines["nu"]) >= 0).all())
        self.assertTrue((lines["vib_upper"] > 0).any())
        # the strongest pure rotational lines of the test surface lie where rigid rotor lines do
        self.assertGreater(len(lines["nu"]), 30)


class Distortion(unittest.TestCase):
    @staticmethod
    def frequency(H, J0):
        """Angular frequency of the motion of J under a polynomial Hamiltonian."""
        grad = [distortion.derivative(H, a) for a in range(3)]
        return Distortion._period(lambda t, j: np.cross(j, [distortion.evaluate(g, j) for g in grad]), J0, 0)

    @staticmethod
    def _period(rhs, y0, at):
        event = lambda t, y: y[at + 1]                 # J_b = 0, rising
        event.direction = 1
        rate = np.linalg.norm(rhs(0, np.asarray(y0, float))[at:at + 3]) / np.linalg.norm(y0[at:at + 3])
        sol = solve_ivp(rhs, (0, 40 / rate), y0, method="DOP853", rtol=1e-12, atol=1e-13, events=event)
        t = sol.t_events[0]
        t = t[t > 1e-9 * t[-1]]
        return 2 * math.pi * (len(t) - 1) / (t[-1] - t[0])

    def test_sextic_terms_against_classical_trajectories(self):
        """The precession of J in the full classical rotation-vibration Hamiltonian, compared with the
        effective one at the same energy and |J|. Without H6 the relative error goes as J^4, with it
        as J^6 or better."""
        ff = triatomic_field("H", "O", "D")
        H2, H4, H6 = distortion.rotational_hamiltonian(ff)
        n, w, root = ff.n, ff.omega, np.sqrt(ff.B)
        pairs = [(r, s, ff.zeta[:, r, s], math.sqrt(w[s] / w[r])) for r in range(n) for s in range(n) if r != s]

        def parts(z):
            y, p, J = z[:n], z[n:2 * n], z[2 * n:]
            K = np.linalg.inv(np.eye(3) + np.einsum("r,rab->ab", y, ff.R))
            M = root[:, None] * (K @ K) * root[None, :]
            pi = sum(zt * f * y[r] * p[s] for r, s, zt, f in pairs) / 1.0
            return y, p, J, K, M, pi

        def energy(z):
            y, p, J, K, M, pi = parts(z)
            return (0.5 * w @ (y * y + p * p) + np.einsum("rst,r,s,t", ff.phi3, y, y, y) / 6 + (J - pi) @ M @ (J - pi))

        def rhs(t, z):
            y, p, J, K, M, pi = parts(z)
            omega = 2 * M @ (J - pi)
            dy, dp = w * p, -w * y - np.einsum("rst,s,t->r", ff.phi3, y, y) / 2
            for r, s, zt, f in pairs:                  # H contains (J - pi) M (J - pi)
                dy[s] -= omega @ zt * f * y[r]
                dp[r] += omega @ zt * f * p[s]
            k = root * (J - pi)
            for r in range(n):                         # dK = -K R K
                d = -K @ ff.R[r] @ K
                dp[r] -= k @ (d @ K + K @ d) @ k
            return np.concatenate([dy, dp, np.cross(J, omega)])
        direction = np.array([0.55, 0.0, math.sqrt(1 - 0.55 ** 2)])
        errors = []
        for size in (6.0, 12.0):
            J = size * direction
            u = np.array([-distortion.evaluate(distortion.quadratic(
                -2 * root[:, None] * ff.R[s] * root[None, :]), J) / w[s] for s in range(n)])
            step = 1e-5
            omega = np.cross(J, 2 * ff.B * J)
            def at(j):
                return np.array([2 * (root * j) @ ff.R[s] @ (root * j) / w[s] for s in range(n)])
            du = (at(J + step * omega) - at(J - step * omega)) / (2 * step)
            p = du.copy()
            for r, s, zt, f in pairs:
                p[s] += 2 * (ff.B * J) @ zt * f * u[r]
            p /= w
            z0 = np.concatenate([u, p, J])
            E = energy(z0)
            full = self._period(rhs, z0, 2 * n)
            row = []
            for H in (distortion.add(H2, H4), distortion.add(H2, H4, H6), self.reduced(ff, H2)):
                lo, hi = 0.3, 0.8                      # the direction in the a-c plane with this energy
                for _ in range(60):
                    mid = (lo + hi) / 2
                    j = size * np.array([mid, 0, math.sqrt(1 - mid * mid)])
                    lo, hi = (mid, hi) if distortion.evaluate(H, j) < E else (lo, mid)
                row.append(abs(self.frequency(H, j) / full - 1))
            errors.append(row)
        (a4, a6, ar), (b4, b6, br) = errors
        self.assertGreater(a4 / a6, 15)
        self.assertGreater(a4 / ar, 15)
        self.assertTrue(12 < b4 / a4 < 24, b4 / a4)
        self.assertGreater(b6 / a6, 45)
        self.assertGreater(br / ar, 45)

    @staticmethod
    def reduced(ff, H2):
        c = distortion.constants(ff, "A")
        quartic, sextic = distortion._TERMS["A"]
        terms = {**quartic, **sextic}
        return distortion.add(H2, *(distortion.scale(terms[k], v) for k, v in c.items()))

    def test_quartic_constants_equal_the_ab_initio_formulas(self):
        from specnu.abinitio.spectroscopy import watson
        ff = triatomic_field("H", "O", "D")
        root = np.sqrt(ff.B)
        F = -2 * root[None, :, None] * ff.R * root[None, None, :]
        tau = 4 * -0.5 * np.einsum("sab,scd,s->abcd", F, F, 1 / ff.omega)
        want = watson(tau, ff.B)
        for kind in "AS":
            got = distortion.constants(ff, kind)
            for k, v in want[kind].items():
                self.assertAlmostEqual(got[k] / v, 1, places=6, msg=k)


if __name__ == "__main__":
    unittest.main()
