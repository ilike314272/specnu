"""Interacting electronic states of linear molecules (models/linear_coupled.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.core.simulate import SimulationError
from specnu.models.linear_coupled import LinearCoupled
from specnu.models.multiplet import LinearMultiplet

from . import uncoupled
from .uncoupled import dot

m = LinearCoupled()
NAMES = [c.name for c in m.constants]
B, A, E, G = 1.3, -2.1, 3.7, .11


def values(states=1, **kw):
    """All constants 0 (multiplicities 1) but those given."""
    c = np.zeros(len(NAMES))
    for i in (1, 2, 3):
        c[NAMES.index(f"mult{i}")] = 1
    c[0] = states
    for k, v in kw.items():
        c[NAMES.index(k)] = v
    return c


def compare(test, c, want, label):
    L = m.levels(c, 8)
    for (J2, sign), e in want.items():
        got = np.sort(L.energy[(2 * L.J == J2) & (m.spin_class(L) == (sign < 0))])
        np.testing.assert_allclose(got, e, atol=1e-11, err_msg=f"{label} 2J={J2} {sign}")
    test.assertGreater(len(want), 5)


def total(model, lower, upper, mu):
    S = np.zeros((len(lower), len(upper)))
    for a, b in model.block_pairs(lower, upper):
        S[lower.offset[a]:lower.offset[a + 1], upper.offset[b]:upper.offset[b + 1]] = \
            model.strengths(lower, a, upper, b, mu)
    return S


class Energies(unittest.TestCase):
    def test_sigma_pi_pair_of_a_p_shell(self):
        """B R^2 + A l.s + E |Lambda = 0><Lambda = 0| + gamma N.S in the uncoupled basis: a Sigma+ and a Pi
        state with LU = sqrt(2) B and a spin-orbit coupling of A <l+ S-> / 2."""
        for S2 in (0, 1, 2, 3):
            M = uncoupled.Molecule(5, [2, S2], S2 % 2)
            l, S = M.j
            one, ln = np.eye(len(M.parity)), dot(l, M.n)
            N = [x + y for x, y in zip(M.R, l)]
            J = [x + y for x, y in zip(N, S)]
            H = B * dot(M.R, M.R) + A * dot(l, S) + E * (one - ln @ ln) + G * dot(N, S)
            want = uncoupled.levels(M.cut(H), M.cut(dot(J, J)), M.cut(-M.parity), np.eye(len(M.keep)), 8 - S2)
            s = S2 / 2
            so = A * np.sqrt(.5) * max([np.sqrt(s * (s + 1) - x * (x - 1)) for x in np.arange(1 - s, s + 1)], default=0)
            for p, q in ((1, 2), (2, 1)):       # in either order
                kw = {f"mult{i}": S2 + 1 for i in (1, 2)} | {f"B{i}": B for i in (1, 2)} | {
                    f"gamma{i}": G for i in (1, 2)}
                # B R^2 = B N^2 + B (l^2 - 2 Lambda^2) - B (N+ l- + N- l+)
                c = values(2, **kw, **{f"Lambda{p}": 1, f"Aso{p}": A, f"T{q}": E + 2 * B}, SO12=so, LU12=np.sqrt(2) * B)
                compare(self, c, want, f"2S={S2} Pi={p}")
                self.assertEqual(m._key_of(m.levels(c, 3))[0][p - 1], (S2, 1, 0))

    def test_singlets_and_triplets(self):
        """Two electrons, of which only one has l = 1, with the spin-orbit coupling A l.s1. It mixes singlets
        and triplets; three of the four states 1-Sigma, 1-Pi, 3-Sigma, 3-Pi are kept at a time."""
        M = uncoupled.Molecule(5, [2, 1, 1], 0)
        l, s1, s2 = M.j
        one, ln = np.eye(len(M.parity)), dot(l, M.n)
        S = [x + y for x, y in zip(s1, s2)]
        N = [x + y for x, y in zip(M.R, l)]
        J = [x + y for x, y in zip(N, S)]
        pi, triplet = ln @ ln, dot(S, S) / 2
        term = {"1S": (one - pi) @ (one - triplet), "1P": pi @ (one - triplet), "3S": (one - pi) @ triplet,
                "3P": pi @ triplet}
        T = {"1S": .4, "1P": 2.2, "3S": -1.3, "3P": 1.1}
        H = B * dot(M.R, M.R) + A * dot(l, s1) + sum(T[k] * P for k, P in term.items())
        # <3, Sigma'|s1|1> is fixed by the phase <1 0|s1z|0 0> = 1/2
        pair = {("3P", "3S"): dict(SO=A / 2, LU=np.sqrt(2) * B), ("3P", "1P"): dict(SO=A / 2), ("3P", "1S"): dict(SO=A / 2),
                ("1P", "3S"): dict(SO=-A / 2), ("1P", "1S"): dict(LU=np.sqrt(2) * B)}
        for states in (("3P", "3S", "1P"), ("3S", "1S", "3P"), ("1P", "3S", "1S")):
            P = sum(term[k] for k in states)
            want = uncoupled.levels(M.cut(P @ H @ P), M.cut(dot(J, J)), M.cut(-M.parity), M.cut(P), 7)
            kw = {}
            for i, k in enumerate(states, 1):
                kw |= {f"mult{i}": int(k[0]), f"Lambda{i}": int(k[1] == "P"), f"B{i}": B,
                       f"T{i}": T[k] + 2 * B * (k[1] == "S"), f"Aso{i}": A / 2 * (k == "3P")}
                for j, h in enumerate(states[:i - 1], 1):
                    for name, v in (pair.get((h, k)) or pair.get((k, h)) or {}).items():
                        kw[f"{name}{j}{i}"] = v
            compare(self, values(3, **kw), want, states)

    def test_reflection_symmetry(self):
        """Spin-orbit coupling connects Sigma+ with Sigma- of equal spin, and equal signs if S differs by 1."""
        for mult, minus, allowed in ((2, 0, False), (2, 1, True), (4, 0, False), (4, 1, True)):
            kw = dict(mult1=2, mult2=mult, minus2=minus, B1=1.0, B2=1.0, T2=5.0)
            a, b = m.levels(values(2, **kw), 6), m.levels(values(2, SO12=1.0, **kw), 6)
            self.assertEqual(abs(a.energy - b.energy).max() > .01, allowed, (mult, minus))

    def test_without_interactions(self):
        kw = [dict(mult=3, Lambda=0, minus=1, B=1.3, D=1e-4, gamma=.02, lam=.7, lambdaD=1e-3),
              dict(mult=1, Lambda=2, minus=0, B=1.1), dict(mult=3, Lambda=1, minus=0, B=1.2, Aso=4.0, o=.1, p=.02, q=.03)]
        c = values(3, T2=7.0, T3=20.0, **{f"{'lambda' if k == 'lam' else k}{i}": v
                                         for i, x in enumerate(kw, 1) for k, v in x.items()})
        L = m.levels(c, 6)
        for i, x in enumerate(kw, 1):
            names = [k.name for k in LinearMultiplet.constants]
            own = np.zeros(len(names))
            for k, v in x.items():
                own[names.index("lambda" if k == "lam" else k)] = v
            T = LinearMultiplet().levels(own, 6)
            at = L.qn[:, 0] == i
            found = {tuple(q[1:]): e for q, e in zip(L.qn[at].tolist(), L.energy[at])}
            self.assertEqual(len(found), len(T))
            np.testing.assert_allclose([found[tuple(q)] for q in T.qn.tolist()], T.energy + {2: 7, 3: 20}.get(i, 0),
                                       atol=1e-11)

    def test_homogeneous(self):
        """Two equal Pi states with W + WN N^2 are their sum and difference, with B +- WN."""
        kw = dict(mult1=2, mult2=2, Lambda1=1, Lambda2=1, Aso1=3.0, Aso2=3.0)
        L = m.levels(values(2, B1=1.3, B2=1.3, W12=.4, WN12=.05, **kw), 6)
        parts = [LinearMultiplet().levels(np.array([2, 1, 0, 1.3 + s * .05, 0, 0, 0, 0, 0, 3.0, 0, 0, 0]), 6).energy
                 + s * .4 for s in (1, -1)]
        np.testing.assert_allclose(np.sort(L.energy), np.sort(np.concatenate(parts)), atol=1e-11)

    def test_derivatives(self):
        c = values(3, mult1=2, mult2=2, mult3=4, Lambda1=1, Lambda3=1, B1=1.3, B2=1.2, B3=1.1, T2=5.0, T3=8.0, Aso1=3.0,
                   Aso3=2.0, SO12=.7, LU12=1.5, SO13=.5, SO23=-.4, gamma2=.01, p1=.02)
        L = m.levels(c, 5)
        d = m.derivatives(L, np.arange(len(L)))
        at = [i for i, k in enumerate(m.constants) if k.kind == "energy"]
        np.testing.assert_allclose(d[:, at] @ c[at], L.energy, atol=1e-10)
        for name in ("SO12", "LU12", "SO23", "B3"):
            i, e = NAMES.index(name), []
            for s in (1e-6, -1e-6):
                x = c.copy()
                x[i] += s
                e.append(m.levels(x, 5).energy)
            np.testing.assert_allclose((e[0] - e[1]) / 2e-6, d[:, i], atol=1e-5, err_msg=name)

    def test_bad_input(self):
        with self.assertRaises(SimulationError):
            m.levels(values(2, mult1=2, mult2=3), 5)


class Intensities(unittest.TestCase):
    def test_single_band(self):
        g, x = values(mult1=2, B1=1.3, gamma1=.02), values(mult1=2, Lambda1=1, B1=1.2, Aso1=5.0, p1=.1)
        plain = LinearMultiplet()
        a = np.array([2, 0, 0, 1.3, 0, 0, .02, 0, 0, 0, 0, 0, 0]), np.array([2, 1, 0, 1.2, 0, 0, 0, 0, 0, 5.0, 0, .1, 0])
        kw = dict(origin=900.0, temperature=20.0, units="cm-1", cutoff=1e-9)
        new = simulate.line_list(m, m.levels(g, 8), m.levels(x, 8), dipole=m.dipole((.2, .7, 0), g, x), **kw)
        old = simulate.line_list(plain, *(plain.levels(c, 8) for c in a), dipole=plain.dipole((.2, .7, 0), *a), **kw)
        np.testing.assert_allclose(new.freq, old.freq, atol=1e-10)
        np.testing.assert_allclose(new.intensity, old.intensity, rtol=1e-8)

    def test_s_to_p_transition(self):
        """With a dipole that acts on the electron alone, an s -> p transition of an atom that rides on a rotor,
        the rotor keeps its state: R' = N''. All signs between dipoles and couplings matter for that."""
        for S2 in (0, 1, 2):
            g = values(1, mult1=S2 + 1, B1=B)
            x = values(2, mult1=S2 + 1, mult2=S2 + 1, Lambda1=0, Lambda2=1, B1=B, B2=B, T1=2 * B, LU12=np.sqrt(2) * B,
                       m2=1.0)
            L, U = m.levels(g, 6), m.levels(x, 7)
            S = total(m, L, U, m.dipole((1.0, 0.0, 0.0), g, x))
            R = (np.sqrt(1 + 4 * np.abs(U.energy) / B) - 1) / 2
            np.testing.assert_allclose(R, np.round(R), atol=1e-7)
            allowed = np.equal.outer(L.qn[:, 1], np.round(R))
            self.assertLess(S[~allowed].max(), 1e-12)
            np.testing.assert_allclose(S.sum(1), 3 * (2 * L.J + 1), rtol=1e-10)
            # the other way round
            np.testing.assert_allclose(total(m, U, L, m.dipole((1.0, 0.0, 0.0), x, g)).sum(), S.sum(), rtol=1e-10)

    def test_borrowed_intensity(self):
        """A dark quartet level next to a doublet one takes its share of the strength."""
        g = values(1, mult1=2, B1=1.0)
        x = values(2, mult1=2, mult2=4, Lambda1=1, Lambda2=0, B1=1.0, B2=.9, T2=.5, Aso1=2.0, SO12=.6)
        L, U = m.levels(g, 6), m.levels(x, 7)
        S = total(m, L, U, m.dipole((0.0, 1.0, 0.0), g, x))
        np.testing.assert_allclose(S.sum(1), 2 * (2 * L.J + 1), rtol=1e-10)
        self.assertGreater(S[:, U.qn[:, 0] == 2].sum(), .01 * S.sum())


if __name__ == "__main__":
    unittest.main()
