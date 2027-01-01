"""Asymmetric tops with interacting vibrational states (models/asymmetric_polyad.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.asymmetric_polyad import AsymmetricPolyad
from specnu.models.asymmetric_top import AsymmetricTop

m = AsymmetricPolyad()
NAMES = [c.name for c in m.constants]


def values(**kw):
    """All constants 0 but those given; `states` 1."""
    c = np.zeros(len(NAMES))
    c[0] = 1
    for k, v in kw.items():
        c[NAMES.index(k)] = v
    return c


def top(A, B, C, jmax, **kw):
    t = AsymmetricTop()
    names = [c.name for c in t.constants]
    c = np.zeros(len(names))
    c[:3] = A, B, C
    for k, v in kw.items():
        c[names.index(k)] = v
    return t, c, t.levels(c, jmax)


def total(lower, upper, mu, weights=False):
    """Strengths of all pairs of levels as one matrix."""
    S = np.zeros((len(lower), len(upper)))
    for a, b in m.block_pairs(lower, upper):
        S[lower.offset[a]:lower.offset[a + 1], upper.offset[b]:upper.offset[b + 1]] = m.strengths(lower, a, upper, b, mu)
    return S


ROTOR = dict(A1=2.0, B1=.5, C1=.4, A2=2.1, B2=.48, C2=.39, A3=1.9, B3=.51, C3=.41)
COUPLING = dict(W12=.4, WJ12=.01, WK12=-.02, Wbc12=.03, Ga13=.3, Fbc13=.02, Gb23=.2, Fac23=-.03, Gc12=.15,
                Fab12=.04, Gc23=-.1)


class Energies(unittest.TestCase):
    def test_without_interactions_it_is_the_asymmetric_top(self):
        q = dict(DJ=1e-5, DJK=-2e-5, DK=1e-4, dJ=3e-6, dK=2e-5)
        c = values(states=2, G2=7.0, A1=2.0, B1=.5, C1=.4, A2=2.1, B2=.48, C2=.39, **{k + "2": v for k, v in q.items()})
        L = m.levels(c, 9)
        for state, rotor, kw, g in ((1, (2.0, .5, .4), {}, 0.0), (2, (2.1, .48, .39), q, 7.0)):
            _, _, T = top(*rotor, 9, **kw)
            found = {tuple(k[1:4]): e for k, e in zip(L.qn.tolist(), L.energy) if k[0] == state}
            self.assertEqual(len(found), len(T))
            for k, e in zip(T.qn.tolist(), T.energy):
                self.assertAlmostEqual(found[tuple(k)], e + g, 9)

    def test_brute_force(self):
        """Every term written out with complex matrices in the basis |K>."""
        c = values(states=3, G2=1.5, G3=2.5, **ROTOR, **COUPLING)
        L = m.levels(c, 7)
        for J in range(8):
            K = np.arange(-J, J + 1)
            up = np.diag(np.sqrt(J * (J + 1.0) - K[:-1] * (K[:-1] + 1)), -1)      # <K+1| |K>
            # [Ja, Jb] = -i Jc: the operator that raises K is Jb - i Jc
            Ja, Jb, Jc = np.diag(K.astype(complex)), (up + up.T) / 2, (up - up.T) * .5j
            np.testing.assert_allclose(Ja @ Jb - Jb @ Ja, -1j * Jc, atol=1e-12)
            Jg = {"a": Ja, "b": Jb, "c": Jc}
            one, J2 = np.eye(2 * J + 1), J * (J + 1) * np.eye(2 * J + 1)
            op = {"W": one, "WJ": J2, "WK": Ja @ Ja, "Wbc": Jb @ Jb - Jc @ Jc}
            op |= {"G" + g: 1j * x for g, x in Jg.items()}
            op |= {"F" + g + h: Jg[g] @ Jg[h] + Jg[h] @ Jg[g] for g, h in ("bc", "ac", "ab")}
            n = 2 * J + 1
            H = np.zeros((3 * n, 3 * n), complex)
            for i, g in enumerate((0, 1.5, 2.5)):
                H[i * n:(i + 1) * n, i * n:(i + 1) * n] = g * one + sum(
                    ROTOR[x + str(i + 1)] * Jg[x.lower()] @ Jg[x.lower()] for x in "ABC")
            for name, v in COUPLING.items():
                i, j = int(name[-2]) - 1, int(name[-1]) - 1
                H[i * n:(i + 1) * n, j * n:(j + 1) * n] += v * op[name[:-2]]
                H[j * n:(j + 1) * n, i * n:(i + 1) * n] += v * op[name[:-2]].conj().T
            np.testing.assert_allclose(np.sort(L.energy[L.J == J]), np.linalg.eigvalsh(H), atol=1e-11)

    def test_second_order_terms_turn_the_axes(self):
        """Two equal states with F (Ja Jb + Jb Ja) between them are the sum and the difference of the
        states: each a rigid rotor whose inertial tensor has the off-diagonal element +F or -F."""
        A, B, C, F = 2.0, .5, .4, .17
        base = dict(states=2, A1=A, B1=B, C1=C, A2=A, B2=B, C2=C)
        for name, (i, j) in (("Fab12", (0, 1)), ("Fac12", (0, 2)), ("Fbc12", (1, 2))):
            T = np.diag([A, B, C])
            T[i, j] = T[j, i] = F
            want = top(*np.linalg.eigvalsh(T)[::-1], 6)[2].energy
            L = m.levels(values(**base, **{name: F}), 6)
            np.testing.assert_allclose(np.sort(L.energy), np.sort(np.tile(want, 2)), atol=1e-11, err_msg=name)
        L = m.levels(values(**base, Wbc12=.05), 6)
        want = np.concatenate([top(A, B + s, C - s, 6)[2].energy for s in (.05, -.05)])
        np.testing.assert_allclose(np.sort(L.energy), np.sort(want), atol=1e-11)

    def test_triply_degenerate_state_of_a_spherical_top(self):
        """B J^2 - 2 B zeta J.l with l = 1 is three states with Coriolis coupling about all three axes.
        With R = J + l, its levels are B J(J+1) + B zeta [R(R+1) - J(J+1) - 2], R = J - 1, J, J + 1."""
        B, z = .5, .3
        L = m.levels(self.spherical(B, z), 6)
        for J in range(7):
            want = [B * J * (J + 1) + B * z * (R * (R + 1) - J * (J + 1) - 2)
                    for R in range(abs(J - 1), J + 2) if J or R == 1 for _ in range(2 * R + 1)]
            np.testing.assert_allclose(np.sort(L.energy[L.J == J]), np.sort(want), atol=1e-12)

    @staticmethod
    def spherical(B, z):
        return values(states=3, **{f"{g}{i}": B for g in "ABC" for i in (1, 2, 3)}, Ga23=2 * B * z,
                      Gb13=-2 * B * z, Gc12=2 * B * z, m2b=1.0, m3c=1.0)

    def test_derivatives(self):
        c = values(states=3, G2=1.5, G3=2.5, **ROTOR, **COUPLING)
        L = m.levels(c, 5)
        d = m.derivatives(L, np.arange(len(L)))
        np.testing.assert_allclose(d @ c - d[:, 0] * c[0], L.energy, atol=1e-10)
        for name in ("A2", "G3", "Ga13", "Fab12", "WK12"):
            e = []
            for s in (1e-6, -1e-6):
                x = c.copy()
                x[NAMES.index(name)] += s
                e.append(m.levels(x, 5).energy)
            np.testing.assert_allclose((e[0] - e[1]) / 2e-6, d[:, NAMES.index(name)], atol=1e-5, err_msg=name)

    def test_symmetry_classes(self):
        """A Coriolis term about an axis connects states whose species differ by that axis, and then the
        classes of the levels are exact."""
        for k, g in ((1, "a"), (2, "b"), (3, "c")):
            other = "abc".replace(g, "")
            c = values(states=2, G2=.3, sym2=k, A1=2.0, B1=.5, C1=.4, A2=2.0, B2=.49, C2=.41,
                       **{f"G{g}12": .3, f"F{other}12": .05})
            free = values(states=2, sym2=k, A1=2.0, B1=.5, C1=.4, A2=2.0, B2=.49, C2=.41, G2=.3)
            # the levels of one class span the same space with and without the interaction
            spaces = []
            for L in (m.levels(c, 6), m.levels(free, 6)):
                cls = m.spin_class(L)
                spaces.append([[v[:, cls[o:o + len(v)] == s] for s in range(4)] for v, o in zip(L.vectors, L.offset)])
            for J in range(7):
                for v, w in zip(spaces[0][J], spaces[1][J]):
                    np.testing.assert_allclose(v @ v.T, w @ w.T, atol=1e-10)


class Intensities(unittest.TestCase):
    kw = dict(origin=1000.0, temperature=30.0, units="cm-1", cutoff=0.0)

    def test_single_band(self):
        """One state on each side, all dipole components: the asymmetric top."""
        g, x = values(A1=2.0, B1=.5, C1=.4), values(A1=2.1, B1=.48, C1=.39)
        mu = (.3, .7, .5)
        a = simulate.line_list(m, m.levels(g, 8), m.levels(x, 8), dipole=m.dipole(mu, g, x), **self.kw)
        t, _, L = top(2.0, .5, .4, 8)
        b = simulate.line_list(t, L, top(2.1, .48, .39, 8)[2], dipole=mu, **self.kw)
        a, b = ((l.freq[l.intensity > 1e-12 * l.intensity.max()], l.intensity[l.intensity > 1e-12 * l.intensity.max()])
                for l in (a, b))
        np.testing.assert_allclose(a[0], b[0], atol=1e-9)
        np.testing.assert_allclose(a[1].sum(), b[1].sum(), rtol=1e-12)
        np.testing.assert_allclose(np.sort(a[1]), np.sort(b[1]), rtol=1e-7)

    def test_sum_rule(self):
        g = values(A1=2.0, B1=.5, C1=.4)
        x = values(states=3, G2=1.5, G3=2.5, **ROTOR, **COUPLING, m2a=.2, m2c=-.4, m3b=.9)
        L, U = m.levels(g, 5), m.levels(x, 6)
        S = total(L, U, m.dipole((.3, .5, 0.0), g, x)).sum(1)
        np.testing.assert_allclose(S, (2 * L.J + 1) * (.09 + .25 + .04 + .16 + .81), rtol=1e-12)
        # and the other way round
        np.testing.assert_allclose(total(U, L, m.dipole((.3, .5, 0.0), x, g)), total(L, U, m.dipole(
            (.3, .5, 0.0), g, x)).T, atol=1e-12)

    def test_borrowed_intensity(self):
        g = values(A1=2.0, B1=.5, C1=.4)
        x = values(states=2, G2=4.0, W12=1.5, A1=2.0, B1=.5, C1=.4, A2=2.0, B2=.5, C2=.4)
        L, U = m.levels(g, 5), m.levels(x, 5)
        S = total(L, U, m.dipole((1.0, 0.0, 0.0), g, x))
        theta = .5 * np.arctan2(3.0, 4.0)
        for s, share in ((1, np.cos(theta) ** 2), (2, np.sin(theta) ** 2)):
            pure = m.levels(values(A1=2.0, B1=.5, C1=.4), 5)
            want = total(L, pure, (1.0, 0.0, 0.0)).sum(1) * share
            np.testing.assert_allclose(S[:, U.qn[:, 0] == s].sum(1), want, rtol=1e-10)

    def test_f2_selection_rule(self):
        """The dipole from a spherical top to its F2 state (one component along each axis) does not touch
        the rotation of the frame: R does not change. This fixes all signs between the dipole components
        and the Coriolis terms."""
        B, z = .5, .3
        g, x = values(A1=B, B1=B, C1=B), Energies.spherical(B, z)
        L, U = m.levels(g, 5), m.levels(x, 5)
        S = total(L, U, m.dipole((1.0, 0.0, 0.0), g, x))
        J, R = U.J, (-1 + np.sqrt(1 + 4 * ((U.energy - B * U.J * (U.J + 1)) / (B * z) + U.J * (U.J + 1) + 2))) / 2
        R = np.round(R, 6)
        allowed = np.equal.outer(L.J, R)
        self.assertLess(S[~allowed].max(), 1e-12)
        for a in range(1, 5):
            for b in (a - 1, a, a + 1):
                self.assertAlmostEqual(S[np.ix_(L.J == a, (J == b) & (R == a))].sum(), (2 * a + 1) * (2 * b + 1), 9)

    def test_pure_rotation_in_two_states(self):
        c = values(states=2, G2=5.0, A1=2.0, B1=.5, C1=.4, A2=2.1, B2=.48, C2=.39)
        L = m.levels(c, 4)
        S = total(L, L, m.dipole((1.0, 0.0, 0.0), c, c))
        self.assertEqual(S[np.not_equal.outer(L.qn[:, 0], L.qn[:, 0])].max(), 0.0)
        for s in (1, 2):
            at = (L.qn[:, 0] == s) & (L.J > 0) & (L.J < 4)
            np.testing.assert_allclose(S[at].sum(1), 2 * L.J[at] + 1, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
