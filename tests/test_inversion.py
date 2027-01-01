"""Inversion doubling of symmetric tops: the microwave spectrum of ammonia, missing levels and spin
weights, limits, a brute-force matrix, and fits."""
import itertools
import unittest

import numpy as np

from specnu import Session
from specnu.models import get_model
from specnu.models.inversion import _raw, split_constants

M = get_model("symmetric-top-inversion")
MHZ = 29979.2458
#: measured inversion lines of 14NH3 (J, K): MHz, without hyperfine structure
LINES = {(1, 1): 23694.50, (2, 2): 23722.63, (3, 3): 23870.13, (4, 4): 24139.42, (5, 5): 24532.99,
         (2, 1): 23098.82, (3, 2): 22834.19}


def constants(**values):
    c = np.array([k.default for k in M.constants], float)
    for name, v in values.items():
        c[M._names.index(name)] = v
    return c


RICH = {"HJ": 1e-6, "HJK": 2e-6, "HKJ": -1e-6, "HK": 3e-6, "invJJJ": 1e-6, "invJJK": 2e-6, "invJKK": -2e-6,
        "invKKK": 1e-6, "h3": 2e-4, "Czeta": 1.5, "etaJ": 1e-3, "etaK": -2e-3, "q": .1, "E state": 1}


class Ammonia(unittest.TestCase):
    def test_inversion_spectrum(self):
        """The lines J, K, a <- J, K, s, with the strength mu^2 (2J+1) K^2/(J(J+1)) per component."""
        lv = M.levels(constants(), 5)
        found = {}
        for a, b in M.block_pairs(lv, lv):
            S = M.strengths(lv, a, lv, b, (1.47, 0, 0))
            for i, j in zip(*np.nonzero(S > 1e-10)):
                lo, up = lv.qn[lv.offset[a] + i], lv.qn[lv.offset[b] + j]
                if lo[4] == 0 and lo[0] == up[0]:
                    self.assertEqual((up[1], up[4]), (lo[1], 1))
                    J, K = lo[0], lo[1]
                    self.assertAlmostEqual(S[i, j], 1.47 ** 2 * (2 * J + 1) * K * K / (J * (J + 1)), places=9)
                    found[J, K] = (lv.energy[lv.offset[b] + j] - lv.energy[lv.offset[a] + i]) * MHZ
        self.assertNotIn((1, 0), found)             # K = 0 has no Q line
        for q, f in LINES.items():
            self.assertAlmostEqual(found[q], f, delta=1.0)

    def test_rotation_inversion_and_missing_levels(self):
        """The line 1(0) s <- 0(0) a at 572.5 GHz is the only one between J = 0 and J = 1, K = 0."""
        s = Session("symmetric-top-inversion")
        self.assertEqual([s.state["params"][f"spin_{i}"] for i in (1, 2, 3)], [0, 4, 1])
        s.update({"mode": "rotational", "params": {"mu_a": 1.47, "mu_b": 0.0, "jmax": 8, "temperature": 100.0,
                                                   "cutoff": 0.0}})
        r = s.simulate()
        lo, up = r.lower.qn[r.lines.lower], r.upper.qn[r.lines.upper]
        first = (lo[:, 0] == 0) & (up[:, 0] == 1) & (r.lines.intensity > 0)
        self.assertEqual(first.sum(), 1)
        self.assertEqual(lo[first][0, 4], 1)
        self.assertAlmostEqual(r.lines.freq[first][0] * MHZ / 1e3, 572.5, delta=.3)
        self.assertEqual([M.format_qn(x[first][0]) for x in (lo, up)], ["0(0) a", "1(0) s"])
        zero = r.lower.qn[(r.lower.qn[:, 1] == 0) & (M.spin_class(r.lower) == 1)]
        self.assertTrue(((zero[:, 0] + zero[:, 4]) % 2 == 1).all())
        # both levels of a line are of one species
        cl = M.spin_class(r.lower)
        np.testing.assert_array_equal(cl[r.lines.lower], cl[r.lines.upper])

    def test_spin_weights_by_counting(self):
        """Nuclear-spin functions of three nuclei, sorted by brute force into species of S3."""
        for two_i in (0, 1, 2, 3):
            n = two_i + 1
            states = list(itertools.product(range(n), repeat=3))
            where = {s: i for i, s in enumerate(states)}

            def trace(p):
                return sum(where[tuple(s[k] for k in p)] == i for i, s in enumerate(states))
            e, r, t = trace((0, 1, 2)), trace((1, 2, 0)), trace((1, 0, 2))
            spin = {"A1": (e + 2 * r + 3 * t) / 6, "A2": (e + 2 * r - 3 * t) / 6, "E": (2 * e - 2 * r) / 6}
            want = ((spin["A2"], spin["A1"]) if two_i % 2 else (spin["A1"], spin["A2"])) + (spin["E"] / 2,)
            np.testing.assert_allclose(M.spin_weights_for(constants(**{"2I": two_i})), want)
        # K = 3n levels together have twice the weight of the others; all spins together 2^3
        g = np.array([0, 4, 1.0])
        lv = M.levels(constants(), 30)
        at = lv.J == 30
        self.assertAlmostEqual(g[M.spin_class(lv)][at].sum() / (2 * 61 * 8 / 6), 1, delta=.02)


class Limits(unittest.TestCase):
    def test_without_splitting_it_is_the_symmetric_top(self):
        top = get_model("symmetric-top")
        names = [k.name for k in top.constants]
        zero = {n: 0.0 for n in M._names if n.startswith("inv")}
        both = dict(DJ=1e-3, DJK=-1e-3, DK=2e-3, HJ=1e-6, HJK=1e-6, HKJ=2e-6, HK=-1e-6, etaJ=1e-3, etaK=2e-3)

        def other(e, **kw):
            c = np.zeros(len(names))
            for n, v in (both | {"B": 9.9, "A": 6.2, "Azeta": 1.5 * e, "E state": e} | kw).items():
                c[names.index(n)] = v
            return top.levels(c, 7)

        def mine(e):
            return M.levels(constants(**zero, **both, B=9.9, C=6.2, Czeta=1.5 * e, **{"E state": e}), 7)
        for e in (0, 1):
            np.testing.assert_allclose(np.sort(mine(e).energy), np.sort(np.repeat(other(e).energy, 2)), atol=1e-10)
        for upper in (0, 1):
            sums = []
            for model, lo, up in ((M, mine(0), mine(upper)), (top, other(0), other(upper))):
                S = np.zeros(8)
                for a, b in model.block_pairs(lo, up):
                    S[lo.J[lo.offset[a]]] += model.strengths(lo, a, up, b, (1.0, .7, 0)).sum()
                sums.append(S)
            np.testing.assert_allclose(sums[0], 2 * sums[1], rtol=1e-10)

    def test_full_matrix(self):
        """Blocks against the matrix in |k l>, with h3 and q."""
        for e in (0, 1):
            c = constants(**RICH | {"E state": e})
            lv = M.levels(c, 8)
            for J in range(9):
                for a in (0, 1):
                    H = sum(m * v * ((a - .5) if n.startswith("inv") else 1) for (n, m), v in
                            ((x, c[M._names.index(x[0])]) for x in _raw(J, bool(e)).items()))
                    at = (lv.J == J) & (lv.qn[:, 4] == a)
                    np.testing.assert_allclose(np.sort(lv.energy[at]), np.linalg.eigvalsh(H), atol=1e-9)

    def test_k3_splitting(self):
        """To first order A1 and A2 of K = 3 split by 2 h3 (J+3)!/(J-3)!; K = 1, 2, 4 do not split."""
        lv = M.levels(constants(h3=1e-9), 6)
        for J in range(3, 7):
            e = {(q[1], q[3]): x for q, x in zip(lv.qn.tolist(), lv.energy) if q[0] == J and q[4] == 0}
            want = 2e-9 * np.prod(np.arange(J - 2, J + 4.0))
            self.assertAlmostEqual((e[3, 1] - e[3, -1]) / want, 1, places=4)
            self.assertEqual(e[2, 1], e[2, -1])

    def test_separate_constants(self):
        s = {"B": 9.94, "C": 6.22, "DJ": 8e-4, "DJK": -1.5e-3, "DK": 1e-3, "HK": 2e-6}
        a = {"G": .79, "B": 9.935, "C": 6.224, "DJ": 7.8e-4, "DJK": -1.45e-3, "DK": 9.7e-4, "HJK": 1e-6}
        k = split_constants(s, a)
        mean = k.pop("G")
        lv = M.levels(constants(**k), 5)
        for q, e in zip(lv.qn.tolist(), lv.energy):
            J, K, c = q[0], q[1], a if q[4] else s
            X = J * (J + 1)
            want = (c.get("G", 0) + c["B"] * X + (c["C"] - c["B"]) * K ** 2 - c["DJ"] * X * X - c["DJK"] * X * K ** 2
                    - c["DK"] * K ** 4 + c.get("HJK", 0) * X * X * K * K + c.get("HK", 0) * K ** 6)
            self.assertAlmostEqual(e + mean, want, places=10)


class Bands(unittest.TestCase):
    def test_selection_rules_and_sums(self):
        lo = M.levels(constants(h3=1e-5), 6)
        for e, mu, flips in ((0, (1.0, 0, 0), True), (1, (0, 1.0, 0), False)):
            up = M.levels(constants(**RICH | {"E state": e}), 7)
            total = np.zeros(len(lo))
            for a, b in M.block_pairs(lo, up):
                S = M.strengths(lo, a, up, b, mu)
                total[lo.offset[a]:lo.offset[a + 1]] += S.sum(1)
                i, j = np.nonzero(S > 1e-10)
                i, j = lo.offset[a] + i, up.offset[b] + j
                np.testing.assert_array_equal(lo.qn[i, 4] != up.qn[j, 4], flips)
                np.testing.assert_array_equal(M.spin_class(lo)[i], M.spin_class(up)[j])
            np.testing.assert_allclose(total, (1 + e) * (2 * lo.J + 1), atol=1e-9)

    def test_umbrella_band_from_a_potential(self):
        """0+ -> 1- and 0- -> 1+ : the two halves of nu2, 2.4 cm-1 + splitting apart, from the
        constants of a double-minimum potential."""
        from specnu.rovib.large_amplitude import Umbrella, double_minimum, inversion_constants
        V = double_minimum(1950.7, np.radians(23.13))
        sides = [inversion_constants(Umbrella(1.0156), V, pair=i) for i in (0, 1)]
        te = sides[1].pop("G") - sides[0].pop("G")
        sides[1]["E state"] = 0
        s = Session("symmetric-top-inversion")
        s.update({"te": te, "constants": dict(zip(("ground", "excited"), sides)),
                  "params": {"mu_a": .2, "mu_b": 0.0, "jmax": 6, "temperature": 50.0, "cutoff": 1e-9}})
        r = s.simulate()
        lo, up = r.lower.qn[r.lines.lower], r.upper.qn[r.lines.upper]
        q = {int(a[4]): f for a, b, f in zip(lo, up, r.lines.freq) if (a[:2] == 1).all() and (b[:2] == 1).all()}
        gap = sides[0]["inv0"] + sides[1]["inv0"]
        self.assertAlmostEqual(q[0] - q[1], gap, delta=.2)

    def test_derivatives(self):
        c = constants(**RICH)
        lv = M.levels(c, 5)
        d = M.derivatives(lv, np.arange(len(lv)))
        for k, q in enumerate(M.constants):
            if q.kind == "energy":
                h = 1e-5 / max(1, np.abs(d[:, k]).max()) * (np.arange(len(c)) == k)
                fd = (M.levels(c + h, 5).energy - M.levels(c - h, 5).energy) / (2 * h[k])
                np.testing.assert_allclose(d[:, k], fd, atol=2e-5 * max(1, np.abs(d[:, k]).max()), err_msg=q.name)

    def test_fit_of_the_microwave_lines(self):
        s = Session("symmetric-top-inversion")
        s.update({"mode": "rotational", "params": {"mu_a": 1.47, "jmax": 5},
                  "constants": {"ground": {"inv0": .79, "invJ": -.005, "invK": .007, "invJJ": 0.0, "invJK": 0.0,
                                           "invKK": 0.0}}})
        for (J, K), f in LINES.items():
            p = (-1) ** J if K == 3 else 1
            s.assign([J, K, 0, -p, 0], [J, K, 0, p, 1], f / MHZ)
        s.update({"vary": {"ground": ["inv0", "invJ", "invK", "invJJ", "invJK", "invKK"]}})
        fit = s.fit()
        self.assertLess(fit.rms * MHZ, .5)
        got = {p["name"]: p["value"] for p in fit.params}
        self.assertAlmostEqual(got["inv0"], .7934, delta=2e-4)


if __name__ == "__main__":
    unittest.main()
