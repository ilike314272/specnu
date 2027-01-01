"""Statistics of groups of residuals, constants of parts of the data and fits from many starts."""
import math
import threading
import unittest

import numpy as np

from specnu import linelists, stats
from specnu.fit import FitCancelled, constants_by_group, fit_lines, multi_start, residual_groups
from specnu.models import get_model
from specnu.session import InputError, Session

LIN, SR = get_model("linear-singlet"), get_model("spin-rotation")
S = 1e-3


def lin(b, d=0.0):
    return np.array([0, 0, b, d, 0, 0, 0.0])


def lines(seed=1, jmax=25, d1=6e-6, bad=1.0, noise=1.0):
    """P and R lines of a band in two data sets; the errors of set "two" are `bad` times too large."""
    rng, out = np.random.default_rng(seed), []
    for j in range(jmax + 1):
        for dj in (-1, 1):
            k = j + dj
            if k >= 0:
                x, y = k * (k + 1), j * (j + 1)
                data = "two" if j % 2 else "one"
                e = noise * S * rng.normal() * (bad if data == "two" else 1)
                out.append({"id": f"{'P R'[dj + 1]}{j}", "lower": [j, 1], "upper": [k, 1], "uncertainty": S,
                            "data": data, "observed": 2000 + 1.9 * x - d1 * x * x - 1.92 * y + 6e-6 * y * y + e})
    return out


ARGS = {"mode": "electronic", "te": 2000.01, "constants": {"ground": lin(1.92, 6e-6), "excited": lin(1.899, 6e-6)},
        "vary": [("ground", "B"), ("excited", "B"), ("te", "te")], "scale_errors": False}


class Groups(unittest.TestCase):
    def test_by_hand(self):
        got = stats.group_residuals(["b", "a", "b"], [1, 2, -3], [0.5, 1, -1.5], [0.2, 0.4, 0.3], 2.0)
        self.assertEqual([g["group"] for g in got], ["a", "b"])
        b = got[1]
        self.assertAlmostEqual(b["rms"], math.sqrt(5))
        self.assertAlmostEqual(b["sigma"], math.sqrt(2.5 / 1.5))
        self.assertAlmostEqual(b["ratio"], b["sigma"] / 2)
        self.assertAlmostEqual(b["bias"], -0.5 * math.sqrt(2) / 2)
        self.assertEqual((b["n"], b["mean"], b["max"]), (2, -1, 3))
        self.assertIsNone(stats.group_residuals(["a"], [0.0], [0.0], [1.0])[0]["sigma"])

    def test_parts_add_up_to_the_whole(self):
        res = fit_lines(LIN, assignments=lines(), **ARGS)
        for by in ("branch", "data", "J", "J''", lambda d: d["lower"][0] // 5):
            groups = residual_groups(res, by)
            self.assertEqual(sum(g["n"] for g in groups), res.n_lines)
        branch = residual_groups(res, "branch")
        self.assertEqual([(g["group"], g["n"]) for g in branch], [("P", 25), ("R", 26)])
        rows = res.statistics["residuals"]
        left = [g["n"] - sum(r["leverage"] for r in rows if r["ids"][0][0] == g["group"]) for g in branch]
        self.assertAlmostEqual(sum(g["sigma"] ** 2 * n for g, n in zip(branch, left)), res.chisq, 8)
        self.assertAlmostEqual(sum(left), res.n_lines - 3, 8)
        self.assertEqual(set(res.statistics["groups"]), {"data", "branch"})
        with self.assertRaisesRegex(InputError, "no quantum number"):
            residual_groups(res, "Ka")

    def test_expected_value_and_a_bad_data_set(self):
        square = {"one": [], "two": []}
        bias = []
        for seed in range(100):
            for g in residual_groups(fit_lines(LIN, assignments=lines(seed, 12), **ARGS), "data"):
                square[g["group"]].append(g["sigma"] ** 2)
                bias.append(g["bias"])
        for name, v in square.items():                      # the leverage correction makes this unbiased
            self.assertLess(abs(np.mean(v) - 1), 4 * np.std(v) / math.sqrt(len(v)), name)
        self.assertLess(np.std(bias), 1.15)
        one, two = residual_groups(fit_lines(LIN, assignments=lines(bad=5), **ARGS), "data")
        self.assertGreater(two["sigma"], 3 * one["sigma"])

    def test_branches_with_spin_and_blends(self):
        c = np.zeros(len(SR.constants))
        c[:3] = 10, 1, 0.9
        a = [{"id": i, "lower": lo, "upper": up, "observed": x, "blend": b} for i, lo, up, x, b in (
            (1, [1, 0, 1, 3], [2, 0, 2, 5], 3.8, "x"), (2, [1, 0, 1, 1], [2, 0, 2, 3], 3.8, "x"),
            (3, [2, 0, 2, 5], [2, 1, 1, 5], 9.5, None), (4, [3, 0, 3, 7], [4, 0, 4, 9], 7.6, None))]
        res = fit_lines(SR, mode="rotational", te=0, constants={"ground": c, "excited": c}, assignments=a,
                        vary=[("ground", "A"), ("ground", "B")])
        self.assertEqual([(g["group"], g["n"]) for g in residual_groups(res, "branch")], [("Q", 1), ("R", 2)])
        self.assertEqual([g["group"] for g in residual_groups(res, "subband")], ["0 <- 0", "1 <- 0"])
        row = next(r for r in res.statistics["residuals"] if len(r["ids"]) > 1)
        v = [x["calculated"] for x in row["components"]]
        self.assertAlmostEqual(row["spread"], max(v) - min(v), 12)


class Parts(unittest.TestCase):
    def test_right_model_is_constant(self):
        p, pulls = [], []
        for seed in range(40):
            out = constants_by_group(LIN, by=lambda a: a["upper"][0] // 9, fit=[("excited", "B")],
                                     assignments=lines(seed, 25), workers=2, **ARGS)
            p.append(out["constancy"][0]["p_value"])
            pulls += [g["params"][0]["pull"] for g in out["groups"]]
        self.assertGreater(np.mean(p), 0.3)
        self.assertLess(np.std(pulls), 1.2)

    def test_missing_distortion_shows_as_a_drift(self):
        """With D' too small by d, lines near J' give B_eff = B' - d J'(J' + 1) relative to the same origin."""
        d, data = 2e-5, lines(d1=2.6e-5, noise=0)
        out = constants_by_group(LIN, by=("excited", "J"), fit=[("excited", "B")], assignments=data, **ARGS)
        te = next(p["value"] for p in out["whole"].params if p["name"] == "te")
        ground = next(p["value"] for p in out["whole"].params if p["state"] == "ground")
        for g in out["groups"]:
            if g["group"] < 2 or "params" not in g:
                continue
            x = g["group"] * (g["group"] + 1)
            # the ground-state error is the mean over the lower levels J' - 1 and J' + 1
            low = np.mean([a["lower"][0] * (a["lower"][0] + 1) for a in data if a["upper"][0] == g["group"]])
            want = 1.9 - d * x + (2000 - te) / x + (ground - 1.92) * low / x
            self.assertAlmostEqual(g["params"][0]["value"], want, 7)
        self.assertLess(out["constancy"][0]["p_value"], 1e-6)

    def test_groups_without_enough_lines(self):
        out = constants_by_group(LIN, by=("ground", "J"), assignments=lines(), **ARGS)
        self.assertTrue(all("error" in g or g["n_lines"] >= 3 for g in out["groups"]))
        with self.assertRaisesRegex(InputError, "no quantum number"):
            constants_by_group(LIN, by=("ground", "Ka"), assignments=lines(), **ARGS)


class Starts(unittest.TestCase):
    def test_one_minimum(self):
        direct = fit_lines(LIN, assignments=lines(), **ARGS)
        seen = []
        one, two = (multi_start(LIN, starts=12, assignments=lines(), workers=w, seed=4, **ARGS,
                                bounds={("excited", "B"): (1.0, 3.0), ("te", "te"): (1900, 2100)},
                                progress=lambda a, b: seen.append((a, b))) for w in (1, 4))
        self.assertEqual(len(one["minima"]), 1)
        self.assertEqual(one["minima"][0]["count"], 12)
        self.assertEqual(one["minima"][0]["params"], two["minima"][0]["params"])
        self.assertEqual(seen[11], (12, 12))
        for p, q in zip(one["best"].params, direct.params):
            self.assertAlmostEqual(p["value"], q["value"], 8)

    def test_two_signs_of_an_off_diagonal_constant(self):
        """eab enters the energies squared, so both signs fit equally well."""
        names = [c.name for c in SR.constants]
        c = np.zeros(len(names))
        for k, v in dict(A=10, B=1.2, C=1.0, eaa=-0.3, ebb=-0.05, eab=0.2).items():
            c[names.index(k)] = v
        up = SR.levels(c, 6)
        at = {tuple(q): e for q, e in zip(up.qn.tolist(), up.energy)}
        a = [{"id": i, "lower": list(p), "upper": list(q), "observed": at[q] - at[p], "uncertainty": 1e-5}
             for i, (p, q) in enumerate((p, q) for p in at for q in at
                                        if q[0] == p[0] + 1 and q[3] == p[3] + 2 and abs(q[1] - p[1]) <= 1 and at[q] > at[p])]
        start = c.copy()
        start[names.index("eab")] = 0.1
        out = multi_start(SR, starts=16, bounds={("ground", "eab"): (-0.4, 0.4)}, spread=0, mode="rotational", te=0,
                          constants={"ground": start, "excited": start}, assignments=a,
                          vary=[("ground", "A"), ("ground", "eab")])
        good = [m for m in out["minima"] if m["sigma"] < 1e-2]
        np.testing.assert_allclose(sorted(m["params"][1] for m in good), [-0.2, 0.2], atol=1e-6)
        self.assertEqual(sum(m["count"] for m in out["minima"]) + out["failed"] + out["not_converged"], 16)

    def test_errors_and_cancel(self):
        for kw, message in (({"bounds": {("ground", "D"): (0, 1)}}, "not fitted"), ({"starts": 0}, "number of starts"),
                            ({"bounds": {("te", "te"): (2, 1)}}, "wrong order")):
            with self.subTest(message), self.assertRaisesRegex(InputError, message):
                multi_start(LIN, assignments=lines(), **ARGS, **kw)
        stop = threading.Event()
        with self.assertRaises(FitCancelled):
            multi_start(LIN, starts=50, assignments=lines(), cancel=stop, progress=lambda a, b: stop.set(), **ARGS)

    def test_in_the_session(self):
        s = Session("linear-singlet")
        s.update({"mode": "electronic", "te": 2000, "constants": {"ground": {"B": 1.92}, "excited": {"B": 1.9}},
                  "vary": {"ground": ["B"], "excited": ["B"], "te": True}})
        text = linelists.write_lin([a | {"frequency": a["observed"], "weight": 1.0} for a in lines(d1=0)])
        s.import_lin(text)
        for option in ("none", "ground"):
            s.update({"fit_options": {"differences": option}})
            out = s.multi_start(4)
            self.assertEqual((len(out["minima"]), out["minima"][0]["count"]), (1, 4))
            self.assertAlmostEqual(out["best"].params[0]["value"], 1.92, 2)


if __name__ == "__main__":
    unittest.main()
