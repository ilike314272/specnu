"""Observations other than single lines: combination differences and energies of levels.

The reference for combination differences is the fit to the lines with one free energy per shared
level, solved here as an ordinary linear least-squares problem."""
import math
import unittest

import numpy as np

from specnu import stats
from specnu.fit import (check_derivatives, combination_differences, evaluate_lines, fit_lines,
                        parameter_tests, round_and_refit)
from specnu.models import get_model
from specnu.server import _fit_document
from specnu.session import Band, InputError, Session

LIN, TOP = get_model("linear-singlet"), get_model("asymmetric-top")
B, D = 1.92253, 6.12e-6
TE, SIGMA = 2143.27, 2e-4


def lin(b=B, d=D):
    return np.array([0, 0, b, d, 0, 0, 0.0])


def energy(j, b=B, d=D):
    return b * j * (j + 1) - d * (j * (j + 1)) ** 2


def perturbed(j):
    """An upper state that no expansion in J(J+1) describes."""
    return TE + energy(j, 1.905) + 0.4 * math.exp(-((j - 9) / 2.0) ** 2) * (-1) ** j


def band(jmax=20, noise=1.0, seed=3, upper=perturbed, q_branch=False):
    """P and R (and Q) lines, each with its own uncertainty and Gaussian error."""
    rng, out = np.random.default_rng(seed), []
    for j in range(jmax + 1):
        for dj in (-1, 0, 1) if q_branch else (-1, 1):
            if j + dj >= 0 and (dj or j):
                s = SIGMA * (1 + (j + dj) % 3)
                out.append({"id": f"{'PQR'[dj + 1]}{j}", "lower": [j, 1], "upper": [j + dj, 1],
                            "observed": upper(j + dj) - energy(j) + noise * s * rng.normal(),
                            "uncertainty": s})
    return out


def fit(lines, vary=(("ground", "B"), ("ground", "D")), model=LIN, lower=None, upper=None, **kw):
    return fit_lines(model, mode="electronic", te=kw.pop("te", TE), vary=vary, assignments=lines,
                     constants={"ground": lin(1.92, 6e-6) if lower is None else lower,
                                "excited": lin(1.9) if upper is None else upper}, **kw)


def free_levels(lines):
    """B and D from the lines with a free energy for every upper level: linear in all of them."""
    j1 = [a["upper"][0] for a in lines]
    used = sorted(set(j1))
    a = np.zeros((len(lines), 2 + len(used)))
    for i, line in enumerate(lines):
        x = line["lower"][0] * (line["lower"][0] + 1.0)
        a[i, :2] = -x, x * x
        a[i, 2 + used.index(j1[i])] = 1
    return stats.linear_fit(a, [x["observed"] for x in lines], [x["uncertainty"] for x in lines])


class Differences(unittest.TestCase):
    def test_groups_signs_and_correlations(self):
        lines = band(4, q_branch=True) + [
            {"id": "x", "lower": [2, 1], "upper": [9, 1], "observed": 1.0},
            {"id": "y", "lower": [2, 1], "upper": [2, 1], "observed": 1.0, "blend": "b"}]
        obs, rho, skipped = combination_differences(lines)
        # upper levels J' = 1, 2, 3 have three lines, J' = 0 one, J' = 4 two, J' = 5 one
        self.assertEqual(len(obs), 7)
        self.assertEqual(len(rho), 3)
        self.assertEqual(set(skipped), {"P1", "R4", "x", "y"})
        self.assertTrue(all(o["observed"] > 0 for o in obs))
        by = {a["id"]: a for a in lines}
        for o in obs:
            a, b = (by[i] for i in o["lines"])
            self.assertEqual(a["upper"], b["upper"])
            self.assertEqual((o["lower"], o["upper"]), (a["lower"], b["lower"]))
            self.assertAlmostEqual(o["uncertainty"], math.hypot(a["uncertainty"], b["uncertainty"]))
        up, _, _ = combination_differences(lines, "excited")
        for o in up:
            a, b = (by[i] for i in o["lines"])
            self.assertEqual(a["lower"], b["lower"])
            self.assertAlmostEqual(o["observed"], b["observed"] - a["observed"])
            self.assertEqual((o["lower"], o["upper"]), (a["upper"], b["upper"]))
        equal = [{"id": i, "lower": [i, 1], "upper": [3, 1], "observed": float(-i)} for i in range(3)]
        self.assertAlmostEqual(combination_differences(equal)[1][0][2], 0.5)

    def test_same_as_free_upper_levels(self):
        for q in (False, True):
            lines = band(q_branch=q)
            res, ref = fit(lines, differences="ground"), free_levels(lines)
            self.assertTrue(res.converged)
            np.testing.assert_allclose([p["value"] for p in res.params], ref["values"][:2], rtol=1e-9)
            np.testing.assert_allclose([p["error"] for p in res.params], ref["errors"][:2], rtol=1e-6)
            self.assertAlmostEqual(res.chisq / ref["chisq"], 1, 7)
            self.assertEqual(res.statistics["dof"], ref["dof"])
            self.assertLess(abs(res.params[0]["value"] - B), 4 * res.params[0]["error"])

    def test_direct_fit_fails_where_differences_work(self):
        lines = band()
        direct = fit(lines, vary=[("ground", "B"), ("ground", "D"), ("te", "te"),
                                  ("excited", "B"), ("excited", "D")])
        self.assertGreater(direct.sigma, 50)
        self.assertLess(fit(lines, differences="ground").sigma, 1.6)

    def test_unperturbed_agrees_with_direct_fit(self):
        lines = band(upper=lambda j: TE + energy(j, 1.905))
        keys = [("ground", "B"), ("ground", "D"), ("te", "te"), ("excited", "B"), ("excited", "D")]
        direct, cd = (fit(lines, vary=keys, scale_errors=False, differences=d) for d in (None, "ground"))
        self.assertEqual([p["name"] for p in cd.params], ["B", "D"])
        self.assertTrue(any("Te" in w and "excited B" in w for w in cd.warnings))
        for p, q in zip(direct.params, cd.params):
            self.assertLess(abs(p["value"] - q["value"]), 4 * q["error"])
            self.assertGreater(q["error"], p["error"])       # differences know less
        up = fit(lines, vary=keys, differences="excited")
        self.assertEqual([p["state"] for p in up.params], ["excited", "excited"])
        self.assertLess(abs(up.params[0]["value"] - 1.905), 4 * up.params[0]["error"])

    def test_pulls_and_coverage(self):
        pulls, chisq = [], []
        for seed in range(150):
            res = fit(band(12, seed=seed), differences="ground", scale_errors=False)
            pulls.append([(p["value"] - t) / p["error"] for p, t in zip(res.params, (B, D))])
            chisq.append(res.chisq / res.statistics["dof"])
        pulls = np.array(pulls)
        self.assertLess(np.abs(pulls.mean(0)).max(), 4 / math.sqrt(150))
        self.assertLess(np.abs(pulls.std(0) - 1).max(), 4 / math.sqrt(300))
        self.assertLess(abs((np.abs(pulls) < 1).mean() - 0.683), 0.12)
        self.assertLess(abs(np.mean(chisq) - 1), 4 * math.sqrt(2 / res.statistics["dof"] / 150))

    def test_ignoring_the_correlations_gives_wrong_errors(self):
        """The reason for the correlations: three lines per level, the same difference fit without."""
        lines = band(q_branch=True)
        obs, rho, _ = combination_differences(lines)
        right, wrong = fit(obs, correlations=rho), fit(obs)
        option = fit(lines, differences="ground")
        self.assertEqual([p["value"] for p in right.params], [p["value"] for p in option.params])
        self.assertGreater(abs(wrong.params[0]["error"] / right.params[0]["error"] - 1), 0.02)

    def test_asymmetric_top_and_tools(self):
        g = np.array([5.6, 1.45, 1.157, 1e-6, 2e-5, 1e-4, 2e-7, 1e-5] + [0] * 7)
        x = g * np.r_[0.97, 0.99, 0.985, np.ones(12)]
        lo, up = TOP.levels(g, 8), TOP.levels(x, 9)
        rng, lines = np.random.default_rng(5), []
        for i, q in enumerate(lo.qn.tolist()):
            for k, r in enumerate(up.qn.tolist()):
                if abs(q[0] - r[0]) <= 1 and q[0] + r[0] and abs(q[1] - r[1]) == 1 and q[1] < 4 \
                        and (q[2] - r[2]) % 2 and abs(q[2] - r[2]) < 2:
                    lines.append({"id": f"{i}-{k}", "lower": q, "upper": r, "uncertainty": 1e-4,
                                  "observed": 100 + up.energy[k] - lo.energy[i] + 1e-4 * rng.normal()})
        names = ["A", "B", "C", "DJ", "DJK", "DK"]
        kw = dict(mode="electronic", te=100.0, constants={"ground": g * 1.001, "excited": x * 1.2},
                  vary=[("ground", n) for n in names], assignments=lines, differences="ground")
        res = fit_lines(TOP, **kw)
        self.assertAlmostEqual(res.sigma, 1, delta=0.2)
        for p, t in zip(res.params, g):
            self.assertLess(abs(p["value"] - t), 4 * p["error"])
        self.assertLess(max(r["max_relative_difference"] for r in check_derivatives(TOP, **kw)), 1e-5)
        out = round_and_refit(TOP, **kw)
        self.assertLess(out["sigma_after"], 1.1 * out["sigma_before"])
        tests = parameter_tests(TOP, candidates=[("ground", "HK")], **kw)["tests"]
        self.assertTrue(all("error" not in t for t in tests))
        row = res.statistics["residuals"][0]
        self.assertEqual(len(row["lines"]), 2)

    def test_bands_with_a_common_lower_state(self):
        """Two bands, each with its own unknown upper state, one lower state."""
        a = band(15, seed=1)
        b = band(15, seed=2, upper=lambda j: perturbed(j) * 1.5)
        share = {"ground": "s1"}
        bands = [Band("b1", "one", LIN, TE, {}, {}, {}, [], share=share),
                 Band("b2", "two", LIN, 3000.0, {"ground": lin(1.92, 6e-6), "excited": lin(1.0)}, {}, {},
                      b, share=share)]
        res = fit(a, bands=bands, differences="ground")
        one, two = fit(a, differences="ground"), fit(b, differences="ground")
        self.assertEqual(res.n_lines, one.n_lines + two.n_lines)
        w = [1 / (r.params[0]["error"] / r.sigma) ** 2 for r in (res, one, two)]
        self.assertAlmostEqual(w[0] / (w[1] + w[2]), 1, 1)
        self.assertLess(abs(res.params[0]["value"] - B), 4 * res.params[0]["error"])

    def test_rotational(self):
        lines = [{"id": f"{j}{d}", "lower": [j, 1], "upper": [j + d, 1],
                  "observed": energy(j + d) - energy(j)} for j in range(8) for d in (1, 2)]
        res = fit_lines(LIN, mode="rotational", te=0, constants={"ground": lin(1.9), "excited": lin()},
                        vary=[("ground", "B")], assignments=lines, differences="ground")
        self.assertAlmostEqual(res.params[0]["value"], B, 8)

    def test_errors(self):
        lines = band(5)
        for bad, kw in (("No two", dict(lines=lines[:1])), ("correlations", dict(correlations=[("P1", "P2", .1)])),
                        ("calibration", dict(calibrate={"d": "offset"})), ("ground or", dict(differences="x")),
                        ("same position", dict(merge_blends=True))):
            kw = {"differences": "ground", "lines": lines} | kw
            with self.assertRaisesRegex(InputError, bad):
                fit(kw.pop("lines"), **kw)


class InTheApp(unittest.TestCase):
    def test_option(self):
        s = Session("linear-singlet")
        s.update({"te": TE, "constants": {"ground": {"B": B}, "excited": {"B": 1.9, "Lambda": 0}},
                  "vary": {"ground": ["B"], "excited": ["B"], "te": True},
                  "params": {"temperature": 300.0, "jmax": 25}})
        for i, a in enumerate(band(8)):
            s.assign(a["lower"], a["upper"], a["observed"], uncertainty=a["uncertainty"])
        s.update({"fit_options": {"differences": "ground"}})
        res = s.fit()
        self.assertEqual([p["name"] for p in res.params], ["B"])
        doc = _fit_document(s, res)
        for row in doc["fit"]["statistics"]["residuals"]:
            self.assertIn(" − ", doc["labels"][row["ids"][0]]["label"])
        with self.assertRaisesRegex(InputError, "which of its two lines"):
            s.reject_outliers()
        self.assertNotIn("excited B", [t["param"] for t in s.parameter_tests()["tests"]])
        s.accept()
        self.assertAlmostEqual(s.state["constants"]["ground"]["B"], B, 3)
        self.assertEqual(s.state["constants"]["excited"]["B"], 1.9)


class Levels(unittest.TestCase):
    def levels(self, state="excited", reference=None, noise=1e-3, n=25, seed=0):
        rng = np.random.default_rng(seed)
        e0 = 0 if reference is None else energy(reference[0])
        f = (lambda j: TE + energy(j, 1.905)) if state == "excited" else energy
        return [{"id": f"E{state}{j}", "kind": "level", "state": state, "level": [j, 1],
                 "observed": f(j) - e0 + noise * rng.normal(), "uncertainty": noise}
                | ({} if reference is None else {"reference": reference}) for j in range(n)]

    def test_against_linear_fit(self):
        for ref in (None, [3, 1]):
            obs = self.levels(reference=ref)
            res = fit(obs, vary=[("te", "te"), ("excited", "B"), ("excited", "D")], lower=lin())
            x = np.arange(25.0) * np.arange(1, 26)
            e0 = 0 if ref is None else energy(3)
            lit = stats.linear_fit(np.c_[np.ones(25), x, -x * x], [o["observed"] + e0 for o in obs],
                                   1e-3)
            np.testing.assert_allclose([p["value"] for p in res.params], lit["values"], rtol=1e-9)
            np.testing.assert_allclose([p["error"] for p in res.params], lit["errors"], rtol=1e-6)

    def test_lines_levels_and_differences_together(self):
        """The information of independent kinds of data adds up."""
        lines = band(10, upper=lambda j: TE + energy(j, 1.905), seed=8)
        microwave = [{"id": f"mw{j}", "kind": "difference", "state": "ground", "lower": [j, 1],
                      "upper": [j + 1, 1], "observed": energy(j + 1) - energy(j), "uncertainty": 1e-6}
                     for j in range(4)]
        keys = [("te", "te"), ("excited", "B"), ("excited", "D"), ("ground", "B"), ("ground", "D")]
        levels = self.levels()
        both = fit(lines + levels + microwave, vary=keys, scale_errors=False)
        self.assertEqual(both.n_lines, len(lines) + len(levels) + 4)
        info = sum(np.linalg.inv(fit(o, vary=k, scale_errors=False).covariance) if k is keys else 0
                   for o, k in ((lines, keys),))
        x = np.arange(25.0) * np.arange(1, 26)
        a = np.c_[np.ones(25), x, -x * x, 0 * x, 0 * x] / 1e-3
        j = np.arange(4.0)
        m = np.c_[0 * j, 0 * j, 0 * j, 2 * (j + 1), -4 * (j + 1) ** 3] / 1e-6
        cov = np.linalg.inv(info + a.T @ a + m.T @ m)
        np.testing.assert_allclose([p["error"] for p in both.params], np.sqrt(np.diag(cov)), rtol=1e-4)
        self.assertLess(both.sigma, 1.4)
        self.assertLess(evaluate_lines(LIN, mode="electronic", te=both.params[0]["value"], vary=(),
                                       constants={"ground": lin(), "excited": lin(1.905)},
                                       assignments=lines + levels)["sigma"], 2)

    def test_only_ground_levels_leave_excited_alone(self):
        res = fit(self.levels("ground"), vary=[("ground", "B"), ("excited", "B")])
        self.assertIsNotNone(res.params[0]["error"])
        self.assertIsNone(res.params[1]["error"])
        self.assertEqual(res.params[1]["value"], 1.9)

    def test_errors(self):
        for a, text in (({"kind": "level", "state": "excited"}, "needs 'level'"),
                        ({"kind": "level", "state": "up", "level": [1, 1]}, "ground or excited"),
                        ({"kind": "wave"}, "line, a level")):
            with self.assertRaisesRegex(InputError, text):
                fit([a | {"id": "1", "observed": 1.0}])


if __name__ == "__main__":
    unittest.main()
