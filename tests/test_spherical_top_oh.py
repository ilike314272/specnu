"""Octahedral spherical tops: spin weights from the 48 operations of Oh(M), species, selection rules
and strengths against brute-force sums over every degenerate component."""
import itertools
import unittest

import numpy as np

from specnu.models import get_model, tensorial as tn
from specnu.models.spherical_top import _amplitude, _full_ops, _state

GROUND, BAND = get_model("spherical-top-oh"), get_model("spherical-top-oh-f1u")


def constants(model, **values):
    c = np.array([k.default for k in model.constants], float)
    for name, v in values.items():
        c[[k.name for k in model.constants].index(name)] = v
    return c


def cycles(p):
    seen, n = set(), 0
    for i in range(len(p)):
        if i not in seen:
            n += 1
            while i not in seen:
                seen.add(i)
                i = p[i]
    return n


class Statistics(unittest.TestCase):
    def test_weights_from_the_full_group(self):
        """Characters of the nuclear-spin functions for all 48 operations of Oh. The ligands sit at
        +-x, +-y, +-z; an improper operation is a permutation times E*, which leaves the spins alone.
        The complete function has the sign of the permutation (fermions) and either parity."""
        places = [s * np.eye(3)[a] for a in range(3) for s in (1, -1)]
        _, M = tn.group()
        chars = tn.characters()
        for two_i in (0, 1, 2, 3):
            got = {}
            for g_u, c in itertools.product((1, -1), range(5)):
                total = 0.0
                for g, m in enumerate(M):
                    for i in (1, -1):               # proper, and multiplied by the inversion
                        p = [next(k for k, q in enumerate(places) if np.allclose(i * m @ v, q))
                             for v in places]
                        spins = (two_i + 1) ** cycles(p)
                        sign = (-1) ** ((6 - cycles(p)) * two_i)
                        rovib = chars[c][g] * (g_u if i < 0 else 1)
                        for parity in (1, -1):      # of the complete function
                            total += rovib * spins * sign * (parity if i < 0 else 1) / 48
                got[g_u, c] = round(total, 9)
            want = tn.spin_weights_oh(two_i)
            self.assertEqual([got[1, c] for c in range(5)], list(want))
            self.assertEqual([got[-1, c] for c in range(5)], list(want))
            # the sum over the ligand-spin functions: every one is used once in each parity
            self.assertEqual(want[3], want[4])
        self.assertEqual(tn.spin_weights_oh(1), (2, 10, 8, 6, 6))
        np.testing.assert_array_equal(BAND.spin_weights_for(constants(BAND)), BAND.default_spin_weights)

    def test_high_J_average_is_64_over_24(self):
        g, J = tn.spin_weights_oh(1), 200
        ratio = sum(a * b for a, b in zip(g, tn.content(J))) / (2 * J + 1)
        self.assertAlmostEqual(ratio, 64 / 24, delta=0.03)


class Band(unittest.TestCase):
    lo = constants(GROUND, B=0.0911, Dt=2e-5, H4t=1e-7, H6t=2e-8)
    up = {"B": 0.0909, "Bzeta": 0.063, "Dt": 1e-5, "T_E": 2e-3, "T_F": -1e-3, "etaJ": 1e-5}

    def levels(self, jmax=7):
        lo = np.append(self.lo[:6], np.zeros(5))
        lo = np.append(lo, 1.0)
        return BAND.levels(lo, jmax), BAND.levels(constants(BAND, **self.up, **{"F1u state": 1}), jmax)

    def test_species_of_the_upper_levels(self):
        """R = J-1, J, J+1 hold the species of D(R) itself, unlike Td."""
        c = constants(BAND, Bzeta=0.063, Dt=0.0, **{"F1u state": 1})
        lv = BAND.levels(c, 8)
        R = BAND.sublevel(lv)
        for J in range(2, 9):
            for r in (J - 1, J, J + 1):
                got = tuple(int(((lv.qn[:, 1] == C) & (lv.J == J) & (R == r)).sum()) for C in range(5))
                self.assertEqual(got, tn.content(r), (J, r))
        X = lv.J * (lv.J + 1.0)
        np.testing.assert_allclose(lv.energy, c[0] * X - 0.063 * (X + 2 - R * (R + 1)), atol=1e-10)

    def test_blocks_transform_as_their_label(self):
        """The kept component of every upper block under the F1 representation of O (no reflection
        character), from projectors made here."""
        words, _ = tn.group()
        U = np.array(tn._word_product(words, tn._generators(tn.spin_matrices(1))))
        for J in (2, 5):
            D = tn.rotation_matrices(J)
            T = np.array([np.kron(u, d) for u, d in zip(U, D)])
            for C, (B, _, _) in _state(J, 1).items():
                label = int(BAND._swap(C, 1))
                P = sum(tn.projector(T, label, k, k)
                        for k in {1: (0,), 2: (0, 1), 3: (2,)}[tn.DIM[label]])
                np.testing.assert_allclose(P @ B, B, atol=1e-10)

    def test_levels_and_strengths_against_the_full_matrices(self):
        """Diagonalise the whole (3)(2J+1) matrices without symmetry and sum the strengths of all
        degenerate components."""
        lo, up = self.levels()
        c = constants(BAND, **self.up, **{"F1u state": 1})
        solved = {}
        for J in range(8):
            for v, k in ((0, self.lo[:6]), (1, c[:10])):
                f = (1, -1, 1, 1, 1, 1, -2, 1, 1, 1)
                H = sum(a * b * o for a, b, o in zip(k, f, _full_ops(J, v)))
                solved[J, v] = np.linalg.eigh(H)
                lv = (lo, up)[v]
                mine = np.repeat(lv.energy[lv.J == J], np.array(tn.DIM)[lv.qn[lv.J == J, 1]])
                np.testing.assert_allclose(np.sort(mine), solved[J, v][0], atol=1e-11)
        checked = 0
        for a, b in BAND.block_pairs(lo, up):
            Jl, Cl, _ = (int(x[a]) for x in BAND._blocks(lo))
            Ju = int(up.J[up.offset[b]])
            self.assertEqual(lo.qn[lo.offset[a], 1], up.qn[up.offset[b], 1])        # C <-> C
            S = BAND.strengths(lo, a, up, b, (0.0, 1.0, 0.0)) * tn.DIM[Cl]
            (e0, v0), (e1, v1) = solved[Jl, 0], solved[Ju, 1]
            full = np.abs(v1.T @ _amplitude(Jl, 0, Ju, 1) @ v0) ** 2
            for i, j in np.ndindex(S.shape):
                near = np.ix_(np.abs(e1 - up.energy[up.offset[b] + j]) < 1e-9,
                              np.abs(e0 - lo.energy[lo.offset[a] + i]) < 1e-9)
                if near[0].size * near[1].size <= 9:        # no accidental degeneracy
                    self.assertAlmostEqual(S[i, j], full[near].sum(), places=9)
                    checked += 1
        self.assertGreater(checked, 100)

    def test_strength_sum_and_no_pure_rotation(self):
        lo, up = self.levels()
        total = np.zeros(len(lo))
        for a, b in BAND.block_pairs(lo, up):
            total[lo.offset[a]:lo.offset[a + 1]] += BAND.strengths(lo, a, up, b, (0, 1.0, 0)).sum(1)
        at = lo.J < 7
        np.testing.assert_allclose(total[at], 3 * (2 * lo.J[at] + 1), atol=1e-9)
        for a, b in BAND.block_pairs(lo, lo):       # only the isotropic Raman Q branch
            self.assertEqual(a, b)
            S = BAND.strengths(lo, a, lo, b, (2.0, 1.0, 0))
            np.testing.assert_allclose(S, 4 * (2 * lo.J[lo.offset[a]] + 1) * np.eye(len(S)), atol=1e-9)

    def test_derivatives(self):
        c = constants(BAND, **self.up, **{"F1u state": 1})
        lv = BAND.levels(c, 5)
        d = BAND.derivatives(lv, np.arange(len(lv)))
        for k, q in enumerate(BAND.constants):
            if q.kind == "energy":
                h = 1e-6 / max(1, np.abs(d[:, k]).max())
                step = h * (np.arange(len(c)) == k)
                fd = (BAND.levels(c + step, 5).energy - BAND.levels(c - step, 5).energy) / (2 * h)
                np.testing.assert_allclose(d[:, k], fd, rtol=1e-5, atol=1e-5, err_msg=q.name)


class InSession(unittest.TestCase):
    def test_band_and_fit(self):
        from specnu import Session
        s = Session("spherical-top-oh-f1u")
        self.assertEqual([s.state["params"][f"spin_{i}"] for i in (1, 2, 3, 4)], [2, 10, 8, 6])
        truth = {"B": 0.09095, "Bzeta": 0.0631, "T_E": 1e-4}
        s.update({"te": 948.1, "constants": {"ground": {"B": 0.0911}, "excited": truth},
                  "params": {"jmax": 10, "temperature": 20.0, "cutoff": 1e-5}})
        r = s.simulate()
        for i in range(0, len(r.lines), 3):
            q = s.line(i)
            s.assign(q["lower"], q["upper"], q["freq"])
        s.update({"te": 948.101, "constants": {"excited": {"B": 0.0909, "Bzeta": 0.063, "T_E": 0.0}},
                  "vary": {"excited": list(truth), "te": True}})
        fit = s.fit()
        self.assertLess(fit.rms, 1e-7)
        got = {p["name"]: p["value"] for p in fit.params}
        for k, v in truth.items():
            self.assertAlmostEqual(got[k], v, 7)

    def test_raman_q_branch(self):
        from specnu import Session
        s = Session("spherical-top-oh")
        s.update({"te": 774.5, "constants": {"ground": {"B": 0.0911, "Dt": 0.0}, "excited": {"B": 0.0910, "Dt": 0.0}},
                  "params": {"jmax": 12, "temperature": 20.0, "cutoff": 0.0, "mu_a": 1.0, "mu_b": 0.0}})
        r = s.simulate()
        J = r.lower.J[r.lines.lower]
        np.testing.assert_allclose(r.lines.freq, 774.5 - 1e-4 * J * (J + 1), atol=1e-9)
        s.update({"mode": "rotational"})
        self.assertEqual(len(s.simulate().lines), 0)


if __name__ == "__main__":
    unittest.main()
