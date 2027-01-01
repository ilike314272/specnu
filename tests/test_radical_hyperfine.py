"""Asymmetric-top radicals with hyperfine structure (models/radical_hyperfine.py)."""
import unittest

import numpy as np

from specnu.models.hyperfine import HyperfineTop
from specnu.models.linear_open import LinearOpenHyperfine
from specnu.models.multiplet import AsymmetricMultiplet
from specnu.models.radical_hyperfine import RadicalHyperfine

from . import uncoupled
from .uncoupled import dot

m = RadicalHyperfine()
NAMES = [c.name for c in m.constants]
ROTOR = dict(A=2.1, B=.7, C=.5)
SPIN = dict(eaa=-.2, ebb=.05, ecc=.01, eab=.04, ebc=.02, eac=-.03)
HYPERFINE = {"aF": .11, "Taa": -.07, "Tbb-cc": .05, "Tab": .04, "chi_aa": .09, "chi_bb-cc": -.06, "chi_ab": .03,
             "C_aa": .02, "C_bb": -.01, "C_cc": .015}


def values(**kw):
    """All constants 0 but those given; mult 2. I2 is 2I."""
    c = np.zeros(len(NAMES))
    c[0] = 2
    for k, v in kw.items():
        c[NAMES.index({"I2": "2I"}.get(k, k))] = v
    return c


def total(model, lower, upper, mu):
    S = np.zeros((len(lower), len(upper)))
    for a, b in model.block_pairs(lower, upper):
        S[lower.offset[a]:lower.offset[a + 1], upper.offset[b]:upper.offset[b + 1]] = \
            model.strengths(lower, a, upper, b, mu)
    return S


class Energies(unittest.TestCase):
    def test_uncoupled_basis(self):
        """All terms, with S and I in laboratory components and direction cosines between |N K M>."""
        for S2, I2, nmax, kinds in ((1, 2, 4, 2), (1, 1, 4, 3), (2, 1, 4, 2)):
            T = uncoupled.Top(nmax, [S2, I2], (S2 + I2) % 2)
            N, (S, I) = T.N, T.j
            c = values(mult=S2 + 1, I2=I2, **ROTOR, **SPIN, **HYPERFINE, **({"Dss": .3, "Ess": -.1} if S2 > 1 else {}))
            v = dict(zip(NAMES, c))

            def tensor(aa, bc, ab):
                return np.array([[aa, ab, 0], [ab, (bc - aa) / 2, 0], [0, 0, (-bc - aa) / 2]])
            H = sum(v[x] * n @ n for x, n in zip("ABC", N)) + v["aF"] * dot(T.lab[0], T.lab[1])
            eps = np.array([[v["eaa"], v["eab"], v["eac"]], [v["eab"], v["ebb"], v["ebc"]], [v["eac"], v["ebc"], v["ecc"]]])
            dip = tensor(v["Taa"], v["Tbb-cc"], v["Tab"])
            chi = tensor(v["chi_aa"], v["chi_bb-cc"], v["chi_ab"]) / (I2 * (I2 - 1)) if I2 > 1 else np.zeros((3, 3))
            for i in range(3):
                H = H + v["C_" + "abc"[i] * 2] * (I[i] @ N[i] + N[i] @ I[i]) / 2
                for k in range(3):
                    H = H + eps[i, k] * (N[i] @ S[k] + S[k] @ N[i]) / 2 + dip[i, k] * I[i] @ S[k] \
                        + chi[i, k] * (I[i] @ I[k] + I[k] @ I[i]) / 2
            H = H + v["Dss"] * (S[0] @ S[0] - dot(T.lab[0], T.lab[0]) / 3) + v["Ess"] * (S[1] @ S[1] - S[2] @ S[2])
            F = [sum(x) for x in zip(T.L, *T.lab)]
            one = np.eye(len(T.keep))
            # complete for every N up to nmax - 1
            want = uncoupled.levels(T.cut(H), T.cut(dot(F, F)), one, one, 2 * nmax - 2 - S2 - I2)
            self.assertEqual(len(want), kinds)
            L = m.levels(c, 6)
            for (F2, _), e in want.items():
                np.testing.assert_allclose(np.sort(L.energy[2 * L.J == F2]), e, atol=1e-11, err_msg=f"{S2} {I2} {F2}")

    def test_without_the_nucleus(self):
        for mult, I2 in ((2, 1), (3, 2), (2, 0)):
            c = values(mult=mult, I2=I2, DJ=1e-4, dK=2e-4, HK=1e-6, **ROTOR, **SPIN)
            T = AsymmetricMultiplet().levels(c[:m._plain], 5)
            L = m.levels(c, 5)
            energy = {tuple(q): e for q, e in zip(T.qn.tolist(), T.energy)}
            np.testing.assert_allclose(L.energy, [energy[tuple(q[:4])] for q in L.qn.tolist()], atol=1e-10)
            self.assertEqual(sum(2 * L.J + 1), (I2 + 1) * sum(2 * T.J + 1))
            self.assertEqual(m._key_of(L), ((mult - 1, I2), 5))

    def test_closed_shell(self):
        """The quadrupole coupling of asymmetric-top-hyperfine."""
        h = HyperfineTop()
        names = [k.name for k in h.constants]
        c = np.zeros(len(names))
        for k, v in {**ROTOR, "2I_1": 3, "chi_aa_1": .09, "chi_bb-cc_1": -.06, "chi_ab_1": .03}.items():
            c[names.index(k)] = v
        L = m.levels(values(mult=1, I2=3, **ROTOR, **{"chi_aa": .09, "chi_bb-cc": -.06, "chi_ab": .03}), 5)
        np.testing.assert_allclose(np.sort(L.energy), np.sort(h.levels(c, 5).energy), atol=1e-11)

    def test_linear_limit(self):
        """A very large A leaves the Ka = 0 levels of a 2-Sigma molecule with c = 3/2 Taa and eQq = chi_aa."""
        L = m.levels(values(A=1e7, B=.7, C=.7, I2=2, aF=.11, Taa=.07, chi_aa=-.05, ebb=.02, ecc=.02), 5)
        p = LinearOpenHyperfine()
        names = [k.name for k in p.constants]
        c = np.zeros(len(names))
        for k, v in {"mult": 2, "B": .7, "gamma": .02, "2I": 2, "bF": .11, "c": .105, "eQq0": -.05}.items():
            c[names.index(k)] = v
        T = p.levels(c, 5)
        low = L.qn[:, 1] == 0
        np.testing.assert_allclose(np.sort(L.energy[low]), np.sort(T.energy), atol=1e-6)

    def test_derivatives(self):
        c = values(I2=2, **ROTOR, **SPIN, **HYPERFINE)
        L = m.levels(c, 4)
        d = m.derivatives(L, np.arange(len(L)))
        at = [i for i, k in enumerate(m.constants) if k.kind == "energy"]
        np.testing.assert_allclose(d[:, at] @ c[at], L.energy, atol=1e-10)
        for name in ("Tab", "aF", "chi_bb-cc", "C_bb"):
            i, e = NAMES.index(name), []
            for s in (1e-6, -1e-6):
                x = c.copy()
                x[i] += s
                e.append(m.levels(x, 4).energy)
            np.testing.assert_allclose((e[0] - e[1]) / 2e-6, d[:, i], atol=1e-5, err_msg=name)


class Intensities(unittest.TestCase):
    mu = (.3, .5, .4)

    def test_sum_rule(self):
        c = values(I2=2, **ROTOR, **SPIN, **HYPERFINE)
        L = m.levels(c, 7)
        S, low = total(m, L, L, self.mu), L.J <= 4
        np.testing.assert_allclose(S.sum(1)[low], .5 * (2 * L.J[low] + 1), rtol=1e-10)
        np.testing.assert_allclose(S, S.T, atol=1e-10)

    def test_unresolved_lines(self):
        """The hyperfine components of one line add up to (2I+1) times its strength."""
        c, x = values(I2=2, **ROTOR, **SPIN), values(I2=2, A=2.0, B=.72, C=.48, eaa=-.1)
        L, U = m.levels(c, 4), m.levels(x, 4)
        plain = AsymmetricMultiplet()
        P, Q = plain.levels(c[:m._plain], 4), plain.levels(x[:m._plain], 4)
        want = total(plain, P, Q, self.mu)

        def member(levels, parents):
            at = {tuple(q): i for i, q in enumerate(parents.qn.tolist())}
            out = np.zeros((len(parents), len(levels)))
            for i, q in enumerate(levels.qn.tolist()):
                out[at[tuple(q[:4])], i] = 1
            return out
        got = member(L, P) @ total(m, L, U, self.mu) @ member(U, Q).T
        np.testing.assert_allclose(got, 3 * want, atol=1e-10)

    def test_mixing_of_j(self):
        """Interference between J components: with a tiny spin-rotation coupling, N.S and I.S compete, and the
        strengths of N'' -> N' are those of a molecule without spin times the number of spin states."""
        c = values(I2=1, aF=.5, eaa=1e-7, **ROTOR)
        L = m.levels(c, 6)
        S = total(m, L, L, self.mu)
        plain = AsymmetricMultiplet().levels(np.concatenate([[1], c[1:m._plain]]), 5)
        want = total(AsymmetricMultiplet(), plain, plain, self.mu)
        rows = {tuple(q[:3]): i for i, q in enumerate(plain.qn.tolist())}
        for a in ((1, 0, 1), (2, 1, 1), (3, 2, 2)):
            for b in ((1, 1, 0), (2, 0, 2), (3, 1, 3), (3, 2, 1)):
                at = (L.qn[:, :3] == a).all(1), (L.qn[:, :3] == b).all(1)
                self.assertAlmostEqual(S[np.ix_(*at)].sum(), 4 * want[rows[a], rows[b]], 8)
        # the total electron and nuclear spin is conserved: no lines from G = 0 to G = 1
        e = np.round(4 * (L.energy - [plain.energy[rows[tuple(q[:3])]] if tuple(q[:3]) in rows else np.nan
                                      for q in L.qn.tolist()]) / .5)
        triplet, singlet, low = e == 1, e == -3, L.qn[:, 0] <= 4
        self.assertTrue((triplet | singlet)[low].all())
        self.assertLess(S[np.ix_(singlet & low, triplet & low)].max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
