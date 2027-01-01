"""Statistics, weighting, constraints, priors, robust fits and the tools of specnu.fit.

Most checks use a linear molecule, whose lines are linear in the constants
(nu = 2B(J+1) - 4D(J+1)^3 for R(J) in a rotational spectrum), so every number of the nonlinear
fit can be compared with an exact weighted linear least-squares solution."""
import json
import math
import unittest

import numpy as np

from specnu import stats
from specnu.fit import (check_derivatives, compare_fits, evaluate_lines, fit_lines,
                        parameter_tests, predict_errors, predict_level_errors, reject_outliers,
                        round_and_refit)
from specnu.models import get_model
from specnu.session import Band, InputError

LIN = get_model("linear-singlet")
B, D, H = 57.635968, 1.8e-4, 2e-9           # a CO-like molecule in cm-1 of made-up size
JS = np.arange(0, 30)
VARY = [("ground", "B"), ("ground", "D")]


def consts(b=B, d=D, h=0.0):
    return np.array([0, 0, b, d, h, 0, 0.0])


def r_lines(noise=0.0, sigma=None, seed=2, h=0.0, js=JS):
    """R(J) lines of the rotational spectrum with Gaussian noise of standard deviation `noise`."""
    rng = np.random.default_rng(seed)
    out = []
    for i, j in enumerate(js):
        m = j + 1.0
        nu = 2 * B * m - 4 * D * m ** 3 + H * 0 + h * (6 * m ** 5 + 2 * m ** 3)
        s = 1.0 if sigma is None else sigma[i]
        a = {"id": f"R{j}", "lower": [int(j), 1], "upper": [int(j) + 1, 1],
             "observed": float(nu + noise * s * rng.normal())}
        if sigma is not None:
            a["uncertainty"] = float(s)
        out.append(a)
    return out


def design(js=JS):
    m = js + 1.0
    return np.c_[2 * m, -4 * m ** 3]


def fit(a, vary=VARY, c=None, **kw):
    return fit_lines(LIN, mode="rotational", te=0.0,
                     constants={"ground": consts() * 1.0 if c is None else c,
                                "excited": consts()}, vary=vary, assignments=a, **kw)


def y(a):
    return np.array([x["observed"] for x in a])


class AgainstLinear(unittest.TestCase):
    """A1, A10, A11, A13: the statistics of the line fit equal those of a linear fit."""

    def setUp(self):
        self.sigma = 1e-4 * (1 + (JS % 4))
        self.a = r_lines(1.0, self.sigma)
        self.res = fit(self.a, c=consts(B * 1.001, D * 0.9))
        self.ref = stats.linear_fit(design(), y(self.a), self.sigma)

    def test_values_errors_correlation(self):
        res, ref = self.res, self.ref
        self.assertTrue(res.converged)
        np.testing.assert_allclose([p["value"] for p in res.params], ref["values"], rtol=1e-10)
        np.testing.assert_allclose([p["error"] for p in res.params], ref["errors"], rtol=1e-7)
        np.testing.assert_allclose(res.covariance, ref["covariance"], rtol=1e-7)
        np.testing.assert_allclose(res.correlation, ref["correlation"], atol=1e-9)
        self.assertAlmostEqual(res.sigma / ref["sigma"], 1, 8)
        self.assertAlmostEqual(res.chisq / ref["chisq"], 1, 8)

    def test_residual_table(self):
        st, ref = self.res.statistics, self.ref
        rows = st["residuals"]
        self.assertEqual([r["ids"] for r in rows], [[x["id"]] for x in self.a])
        np.testing.assert_allclose([r["residual"] for r in rows], ref["residuals"], atol=1e-10)
        np.testing.assert_allclose([r["weighted"] for r in rows], ref["weighted_residuals"],
                                   atol=1e-6)
        np.testing.assert_allclose([r["leverage"] for r in rows], ref["leverage"], atol=1e-10)
        np.testing.assert_allclose([r["studentised"] for r in rows], ref["studentised"], atol=1e-6)
        np.testing.assert_allclose([r["uncertainty"] for r in rows], self.sigma, rtol=1e-12)
        self.assertAlmostEqual(sum(r["leverage"] for r in rows), 2, 9)
        w = 1 / self.sigma ** 2
        self.assertAlmostEqual(st["weighted_rms"],
                               math.sqrt((w * ref["residuals"] ** 2).sum() / w.sum()), 9)
        self.assertAlmostEqual(st["mean_residual"], ref["residuals"].mean(), 10)
        self.assertEqual((st["n_lines"], st["n_params"], st["dof"]), (30, 2, 28))

    def test_parameter_table(self):
        st, ref = self.res.statistics, self.ref
        table = st["parameters"]
        np.testing.assert_allclose([p["sensitivity"] for p in table], ref["sensitivity"], rtol=1e-7)
        for p in table:
            self.assertAlmostEqual(p["t"], p["value"] / p["error"], 12)
            self.assertEqual(p["text"], stats.format_value_error(p["value"], p["error"],
                                                                 p["digits"]))
            self.assertGreaterEqual(p["digits"], 2)
        self.assertEqual(table[0]["largest_correlation"]["with"], "ground D")
        self.assertAlmostEqual(table[0]["largest_correlation"]["value"], self.res.correlation[0, 1])
        self.assertAlmostEqual(st["condition_number"], ref["condition_number"], 6)
        self.assertLess(st["condition_number"], 1e4)
        self.assertEqual(st["rank"], 2)
        json.dumps(self.res.to_dict(), allow_nan=False)
        json.dumps(self.res.report(), allow_nan=False)

    def test_unscaled_errors(self):
        res = fit(self.a, scale_errors=False)
        ref = stats.linear_fit(design(), y(self.a), self.sigma, scale_errors=False)
        np.testing.assert_allclose([p["error"] for p in res.params], ref["errors"], rtol=1e-7)
        self.assertFalse(res.statistics["errors_scaled"])

    def test_noise_gives_unit_sigma(self):
        sig = []
        for seed in range(40):
            sig.append(fit(r_lines(1.0, self.sigma, seed=seed)).sigma)
        self.assertAlmostEqual(np.mean(np.square(sig)), 1, delta=4 * math.sqrt(2 / 28 / 40))


class Weighting(unittest.TestCase):
    """A3: uncertainties, default uncertainty, duplicated observations."""

    def test_uncertainty_is_inverse_square_weight(self):
        sigma = 1e-4 * (1 + JS % 3)
        a = r_lines(1.0, sigma)
        w = [{k: v for k, v in x.items() if k != "uncertainty"} | {"weight": 1 / s ** 2}
             for x, s in zip(a, sigma)]
        one, two = fit(a), fit(w)
        self.assertAlmostEqual(one.chisq / two.chisq, 1, 10)
        for p, q in zip(one.params, two.params):
            self.assertAlmostEqual(p["value"], q["value"], 10)
            self.assertAlmostEqual(p["error"] / q["error"], 1, 8)

    def test_default_uncertainty(self):
        a = r_lines(1e-4)
        plain, scaled = fit(a), fit(a, default_uncertainty=1e-4)
        self.assertAlmostEqual(plain.sigma / scaled.sigma, 1e-4, 10)
        for p, q in zip(plain.params, scaled.params):
            self.assertAlmostEqual(p["error"] / q["error"], 1, 8)
        self.assertAlmostEqual(scaled.statistics["residuals"][0]["uncertainty"], 1e-4)

    def test_duplicates_with_half_weight(self):
        a = r_lines(1e-4)
        twice = [x | {"weight": 0.5} for x in a] + [x | {"id": x["id"] + "b", "weight": 0.5}
                                                     for x in a]
        one, two = fit(a), fit(twice)
        n, m = len(a), 2
        self.assertAlmostEqual(two.chisq / one.chisq, 1, 9)
        self.assertAlmostEqual(two.sigma / one.sigma, math.sqrt((n - m) / (2 * n - m)), 9)
        for p, q in zip(one.params, two.params):
            self.assertAlmostEqual(p["value"], q["value"], 10)

    def test_invalid_uncertainty(self):
        a = r_lines()
        for bad in (0, -1, "x", float("nan"), 1e20):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                fit([a[0] | {"uncertainty": bad}] + a[1:])


class Blends(unittest.TestCase):
    """A5: a blend is one observation at the weighted mean of its components."""

    def exact(self, wa, wb):
        a = r_lines()
        nu = y(a)
        mean = (wa * nu[3] + wb * nu[7]) / (wa + wb)
        a[3] |= {"observed": mean, "blend": "x", "blend_weight": wa}
        a[7] |= {"observed": mean, "blend": "x", "blend_weight": wb}
        return a, nu

    def test_equal_and_unequal_weights(self):
        for wa, wb in ((1, 1), (3, 1)):
            a, nu = self.exact(wa, wb)
            res = fit(a, c=consts(B * 1.0001, D))
            self.assertEqual(res.n_lines, len(a) - 1)
            self.assertEqual(res.statistics["n_blends"], 1)
            self.assertAlmostEqual(res.params[0]["value"], B, 10)
            row = next(r for r in res.statistics["residuals"] if r["blend"] == "x")
            self.assertAlmostEqual(row["residual"], 0, 9)
            self.assertEqual(row["ids"], ["R3", "R7"])
            comps = row["components"]
            np.testing.assert_allclose([c["calculated"] for c in comps], [nu[3], nu[7]], atol=1e-8)
            self.assertAlmostEqual(comps[0]["blend_weight"], wa / (wa + wb))
            # A blend residual does not depend on the individual components' offsets.
            self.assertNotAlmostEqual(res.residuals["R3"], 0, 3)

    def test_merge_equal_observed(self):
        a, _ = self.exact(1, 1)
        for x in a:
            x.pop("blend", None)
            x.pop("blend_weight", None)
        self.assertEqual(fit(a, merge_blends=True).n_lines, len(a) - 1)
        self.assertEqual(fit(a).n_lines, len(a))

    def test_invalid(self):
        a, _ = self.exact(1, 1)
        for bad in ([a[0] | {"blend": "lonely"}] + a[1:],
                    a[:3] + [a[3] | {"observed": a[3]["observed"] + 1}] + a[4:],
                    a[:3] + [a[3] | {"uncertainty": 2.0}] + a[4:],
                    a[:3] + [a[3] | {"blend_weight": 0}] + a[4:]):
            with self.assertRaises(InputError):
                fit(bad)


class Correlated(unittest.TestCase):
    """A4: generalised least squares with a Cholesky factor."""

    def test_same_quantity_twice(self):
        # Two measurements of R(0) = 2B with correlation c: var(B) = sigma^2 (1 + c) / 2 / 4.
        s, c = 1e-3, 0.4
        a = [{"id": i, "lower": [0, 1], "upper": [1, 1], "observed": 2 * B - 4 * D + d, "uncertainty": s}
             for i, d in (("p", 1e-3), ("q", -5e-4))]
        res = fit(a, [("ground", "B")], correlations=[("p", "q", c)], scale_errors=False)
        self.assertAlmostEqual(res.params[0]["value"], B + 2.5e-4 / 2, 10)
        self.assertAlmostEqual(res.params[0]["error"], math.sqrt(s * s * (1 + c) / 2) / 2, 12)

    def test_against_explicit_gls(self):
        sigma = 1e-4 * (1 + JS % 3)
        a = r_lines(1.0, sigma)
        pairs = [("R1", "R2", 0.5), ("R2", "R3", 0.3), ("R10", "R20", -0.4)]
        res = fit(a, correlations=pairs, scale_errors=False)
        V = np.diag(sigma ** 2)
        idx = {x["id"]: i for i, x in enumerate(a)}
        for p, q, c in pairs:
            V[idx[p], idx[q]] = V[idx[q], idx[p]] = c * sigma[idx[p]] * sigma[idx[q]]
        X, Vi = design(), np.linalg.inv(V)
        cov = np.linalg.inv(X.T @ Vi @ X)
        p = cov @ X.T @ Vi @ y(a)
        np.testing.assert_allclose([q["value"] for q in res.params], p, rtol=1e-10)
        np.testing.assert_allclose(res.covariance, cov, rtol=1e-6)
        r = y(a) - X @ p
        self.assertAlmostEqual(res.chisq / (r @ Vi @ r), 1, 7)

    def test_invalid(self):
        a = r_lines()
        for bad in ([("R1", "R2", 1.0)], [("R1", "nope", 0.1)], [("R1", "R1", 0.1)],
                    [("R1", "R2", 0.9), ("R2", "R3", 0.9), ("R1", "R3", -0.9)]):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                fit(a, correlations=bad)


class ConstraintsAndPriors(unittest.TestCase):
    """A7, A8: a constraint is an exact reparametrisation; a prior is one more observation."""

    def electronic(self, noise=1e-4, seed=4):
        rng = np.random.default_rng(seed)
        g, e, te = consts(1.93, 6.1e-6), consts(1.75, 6.1e-6), 20000.0
        out = []
        for j in range(1, 25):
            for d in (-1, 1):
                x0, x1 = j * (j + 1.0), (j + d) * (j + d + 1.0)
                nu = te + 1.75 * x1 - 6.1e-6 * x1 ** 2 - (1.93 * x0 - 6.1e-6 * x0 ** 2)
                out.append({"id": f"{j}{d}", "lower": [j, 1], "upper": [j + d, 1],
                            "observed": nu + noise * rng.normal()})
        return out, g, e, te

    def efit(self, a, g, e, te, vary, **kw):
        return fit_lines(LIN, mode="electronic", te=te, constants={"ground": g, "excited": e},
                         vary=vary, assignments=a, **kw)

    def test_equal_distortion_is_one_shared_constant(self):
        a, g, e, te = self.electronic()
        vary = [("te", "te"), ("excited", "B"), ("ground", "B"), ("ground", "D")]
        res = self.efit(a, g, e * 1.001, te, vary,
                        constraints=[{"param": ("excited", "D"), "source": ("ground", "D")}])
        x0 = np.array([x["lower"][0] * (x["lower"][0] + 1.0) for x in a])
        x1 = np.array([x["upper"][0] * (x["upper"][0] + 1.0) for x in a])
        ref = stats.linear_fit(np.c_[np.ones_like(x0), x1, -x0, x0 ** 2 - x1 ** 2], y(a))
        np.testing.assert_allclose([p["value"] for p in res.params], ref["values"], rtol=1e-9)
        np.testing.assert_allclose([p["error"] for p in res.params], ref["errors"], rtol=1e-6)
        (dep,) = res.derived
        self.assertEqual((dep["state"], dep["name"], dep["source"]), ("excited", "D", "ground D"))
        self.assertAlmostEqual(dep["value"], res.params[3]["value"], 15)
        self.assertAlmostEqual(dep["error"], res.params[3]["error"], 15)
        self.assertIn("(derived)", res.summary())

    def test_ratio_and_offset(self):
        a, g, e, te = self.electronic(0.0)
        res = self.efit(a, g, e, te, [("te", "te"), ("ground", "B"), ("ground", "D")],
                        constraints=[{"param": ("excited", "B"), "source": ("ground", "B"),
                                      "factor": 1.75 / 1.93},
                                     {"param": ("excited", "D"), "source": ("ground", "D")}])
        self.assertAlmostEqual(res.params[1]["value"], 1.93, 10)
        self.assertAlmostEqual(res.derived[0]["value"], 1.75, 10)
        self.assertAlmostEqual(res.derived[0]["error"], res.params[1]["error"] * 1.75 / 1.93, 15)

    def test_constraint_errors(self):
        a, g, e, te = self.electronic()
        base = [("te", "te"), ("ground", "B")]
        for bad in ([{"param": ("ground", "D"), "source": ("excited", "D")},
                     {"param": ("excited", "D"), "source": ("ground", "D")}],
                    [{"param": ("ground", "D"), "source": ("ground", "D")}],
                    [{"param": ("ground", "Q"), "source": ("ground", "D")}],
                    [{"param": ("ground", "D")}]):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                self.efit(a, g, e, te, base, constraints=bad)
        res = self.efit(a, g, e, te, base + [("excited", "B")],
                        constraints=[{"param": ("excited", "B"), "source": ("ground", "B")}])
        self.assertRegex(res.warnings[0], "Set by a constraint.*excited B")
        self.assertEqual(res.n_params, 2)

    def test_prior_is_an_observation(self):
        a = r_lines(1e-4)
        res = fit(a, priors=[{"param": ("ground", "D"), "value": 1.7e-4, "uncertainty": 2e-7}],
                  default_uncertainty=1e-4)
        X = np.vstack([design() / 1e-4, [0, 1 / 2e-7]])
        ref = stats.linear_fit(X, np.r_[y(a) / 1e-4, 1.7e-4 / 2e-7])
        np.testing.assert_allclose([p["value"] for p in res.params], ref["values"], rtol=1e-9)
        np.testing.assert_allclose([p["error"] for p in res.params], ref["errors"], rtol=1e-6)
        self.assertEqual(res.statistics["n_priors"], 1)
        self.assertEqual(res.statistics["dof"], len(a) + 1 - 2)
        (prior,) = res.statistics["priors"]
        self.assertAlmostEqual(prior["residual"], 1.7e-4 - res.params[1]["value"], 15)

    def test_prior_alone_determines(self):
        # Only R(0), R(1): B and D from two lines exactly, plus H from its prior alone.
        a = r_lines(js=np.arange(3))
        res = fit(a, [("ground", "B"), ("ground", "D"), ("ground", "H")], scale_errors=False,
                  priors=[{"param": ("ground", "H"), "value": 1e-9, "uncertainty": 1e-10}])
        self.assertAlmostEqual(res.params[2]["value"], 1e-9, 20)
        self.assertAlmostEqual(res.params[2]["error"], 1e-10, 18)

    def test_prior_on_a_fixed_constant(self):
        with self.assertRaises(InputError):
            fit(r_lines(), priors=[{"param": ("ground", "H"), "value": 0, "uncertainty": 1}])


class Robust(unittest.TestCase):
    """A12: one gross outlier moves a robust fit much less than an ordinary one."""

    def test_outlier(self):
        a = r_lines(1.0, np.full(len(JS), 1e-4), seed=7)
        clean = fit(a)
        a[12] = a[12] | {"observed": a[12]["observed"] + 100e-4}
        plain = fit(a)
        moved = abs(plain.params[0]["value"] - clean.params[0]["value"])
        for method in ("huber", "bisquare", "watson"):
            with self.subTest(method=method):
                res = fit(a, robust=method)
                self.assertTrue(res.converged)
                self.assertLess(abs(res.params[0]["value"] - clean.params[0]["value"]), moved / 5)
                row = res.statistics["residuals"][12]
                self.assertLess(row["robust_weight"], 0.1)
                if row["effective_uncertainty"] is not None:        # None: weight 0
                    self.assertGreater(row["effective_uncertainty"], 3e-4)
                self.assertEqual(res.statistics["robust"]["method"], method)
                self.assertIn("Robust weights", res.summary())
        self.assertIn(["R12"], plain.statistics["outliers"])

    def test_clean_data_unchanged(self):
        a = r_lines(1.0, np.full(len(JS), 1e-4), seed=8)
        plain, huber = fit(a), fit(a, robust="huber")
        for p, q in zip(plain.params, huber.params):
            self.assertLess(abs(p["value"] - q["value"]), 0.5 * p["error"])

    def test_reject_outliers(self):
        a = r_lines(1.0, np.full(len(JS), 1e-4), seed=9)
        for k in (5, 17):
            a[k] = a[k] | {"observed": a[k]["observed"] + (-1) ** k * 20e-4}
        res, dropped = reject_outliers(LIN, threshold=3.0, mode="rotational", te=0.0,
                                       constants={"ground": consts(), "excited": consts()},
                                       vary=VARY, assignments=a)
        self.assertEqual(sorted(dropped), ["R17", "R5"])
        self.assertEqual(res.n_lines, len(a) - 2)
        self.assertLess(res.sigma, 1.5)

    def test_invalid(self):
        with self.assertRaises(InputError):
            fit(r_lines(), robust="median")


class Predictions(unittest.TestCase):
    """A14: propagated uncertainties of lines and levels."""

    def test_linear_rotor_formula(self):
        res = fit(r_lines(1e-4, seed=3))
        sb, sd = (p["error"] for p in res.params)
        rho = res.correlation[0, 1]
        js = np.arange(0, 60)
        got = predict_errors(res, LIN, constants={"ground": consts()},
                             transitions=[([j, 1], [j + 1, 1]) for j in js])
        m = js + 1.0
        want = np.sqrt((2 * m) ** 2 * sb ** 2 + (4 * m ** 3) ** 2 * sd ** 2
                       - 2 * 2 * m * 4 * m ** 3 * rho * sb * sd)
        np.testing.assert_allclose(got, want, rtol=1e-9)
        x = js * (js + 1.0)
        lv = predict_level_errors(res, LIN, state="ground", constants={"ground": consts()},
                                  levels=[[j, 1] for j in js])
        np.testing.assert_allclose(lv, np.sqrt(x ** 2 * sb ** 2 + x ** 4 * sd ** 2
                                               - 2 * x ** 3 * rho * sb * sd), rtol=1e-9, atol=1e-15)

    def test_undetermined_and_errors(self):
        res = fit(r_lines(1e-4))
        with self.assertRaises(InputError):
            predict_errors(res, LIN, constants={"ground": consts()}, transitions=[([3, 2], [4, 1])])
        with self.assertRaises(InputError):
            predict_level_errors(res, LIN, state="middle", constants={"ground": consts()},
                                 levels=[[0, 1]])


class Tools(unittest.TestCase):
    KW = dict(mode="rotational", te=0.0, constants={"ground": consts(), "excited": consts()})

    def test_rounding_and_refit(self):
        a = r_lines(1.0, np.full(len(JS), 1e-4), seed=5)
        out = round_and_refit(LIN, vary=VARY, assignments=a, **self.KW)
        self.assertEqual([v["name"] for v in out["values"]], ["D", "B"])
        self.assertLess(out["sigma_after"], 1.1 * out["sigma_before"])
        for v in out["values"]:
            self.assertEqual(float(v["text"]), v["value"])
            self.assertLessEqual(len(v["text"].replace("-", "").replace(".", "").lstrip("0")), 9)

    def test_parameter_tests(self):
        a = r_lines(1.0, np.full(len(JS), 1e-5), seed=6, h=2e-9)
        out = parameter_tests(LIN, vary=VARY, assignments=a, candidates=[("ground", "H")],
                              **self.KW)
        by = {(t["param"], t["action"]): t for t in out["tests"]}
        self.assertTrue(by["ground H", "add"]["significant"])
        self.assertTrue(by["ground D", "remove"]["significant"])
        self.assertLess(by["ground H", "add"]["delta_aic"], 0)
        a = r_lines(1.0, np.full(len(JS), 1e-5), seed=6)
        out = parameter_tests(LIN, vary=VARY, assignments=a, candidates=[("ground", "H"),
                                                                           ("ground", "B")],
                              **self.KW)
        by = {(t["param"], t["action"]): t for t in out["tests"]}
        self.assertFalse(by["ground H", "add"]["significant"])
        self.assertIn("error", out["tests"][-1])

    def test_compare_fits(self):
        a = r_lines(1.0, np.full(len(JS), 1e-5), seed=6, h=2e-9)
        small, big = fit(a), fit(a, VARY + [("ground", "H")])
        t = compare_fits(small, big)
        self.assertEqual(t, t | stats.f_test(small.chisq, 2, big.chisq, 3, len(a)))
        with self.assertRaises(InputError):
            compare_fits(small, fit(a[1:]))

    def test_evaluate_lines(self):
        a = r_lines()
        out = evaluate_lines(LIN, vary=VARY, assignments=a, **self.KW)
        self.assertLess(max(abs(v) for v in out["residuals"].values()), 1e-9)
        out = evaluate_lines(LIN, vary=(), assignments=a,
                             **(self.KW | {"constants": {"ground": consts(B + 1e-3),
                                                         "excited": consts()}}))
        self.assertAlmostEqual(out["residuals"]["R0"], -2e-3, 9)

    def test_check_derivatives(self):
        out = check_derivatives(LIN, vary=VARY, assignments=r_lines(), **self.KW)
        self.assertEqual([d["param"] for d in out], ["ground B", "ground D"])
        self.assertLess(max(d["max_relative_difference"] for d in out), 1e-6)
        m = get_model("asymmetric-top")
        g = np.array([5.65586966, 1.45190753, 1.15664490, 1.2e-6, 1.1e-5, 1.5e-4, 2.5e-7, 5e-6]
                     + [0] * 7)
        a = [{"id": i, "lower": lo, "upper": up, "observed": 0.0} for i, (lo, up) in enumerate(
            [([0, 0, 0], [1, 0, 1]), ([1, 0, 1], [2, 0, 2]), ([1, 1, 1], [2, 1, 2]),
             ([2, 1, 2], [3, 1, 3]), ([2, 2, 1], [3, 2, 2]), ([3, 1, 3], [4, 1, 4]),
             ([4, 2, 3], [5, 2, 4]), ([5, 3, 3], [6, 3, 4])])]
        out = check_derivatives(m, mode="rotational", te=0.0, constants={"ground": g, "excited": g},
                                vary=[("ground", n) for n in ("A", "B", "C", "DJ", "DJK", "DK")],
                                assignments=a)
        self.assertLess(max(d["max_relative_difference"] for d in out), 1e-5)

    def test_calibration(self):
        a = r_lines()
        for x in a[:15]:
            x |= {"data": "scan1"}
        for x in a[15:]:
            x |= {"data": "scan2", "observed": x["observed"] + 0.01}
        res = fit(a, c=consts(B * 1.00001, D), calibrate={"scan2": "offset"})
        self.assertEqual(res.params[2] | {"value": 0, "error": 0},
                         {"state": "calibration", "name": "offset", "data": "scan2", "start": 0.0,
                          "value": 0, "error": 0})
        self.assertAlmostEqual(res.params[2]["value"], -0.01, 9)
        self.assertAlmostEqual(res.params[0]["value"], B, 9)
        self.assertAlmostEqual(res.params[1]["value"], D, 12)
        row = res.statistics["residuals"][20]
        self.assertAlmostEqual(row["corrected"], row["observed"] - 0.01, 9)
        # A scale: observed frequencies 1.00002 times too small.
        b = [x | {"observed": x["observed"] / 1.00002} if x["data"] == "scan2" else x
             for x in r_lines()
             for x in [x | {"data": "scan2" if int(x["id"][1:]) >= 15 else "scan1"}]]
        res = fit(b, calibrate={"scan2": "scale"})
        self.assertAlmostEqual(res.params[2]["value"], 1.00002, 10)
        with self.assertRaises(InputError):
            fit(a, calibrate={"scan3": "offset"})
        with self.assertRaises(InputError):
            fit(a, calibrate={"scan2": "tilt"})

    def test_iteration_control(self):
        a = r_lines(1e-4)
        lm = fit(a, c=consts(B * 1.01, D * 2))
        gn = fit(a, c=consts(B * 1.01, D * 2), method="gauss-newton")
        half = fit(a, c=consts(B * 1.01, D * 2), step_scale=0.5)
        for res, close in ((gn, 1e-6), (half, 1e-2)):
            self.assertTrue(res.converged)
            for p, q in zip(lm.params, res.params):
                self.assertLess(abs(p["value"] - q["value"]), close * p["error"])
        self.assertGreater(len(half.statistics["iterations"]), len(lm.statistics["iterations"]))
        log = lm.statistics["iterations"]
        self.assertEqual([x["iteration"] for x in log], list(range(1, len(log) + 1)))
        self.assertGreater(log[0]["max_change_over_error"], 1)              # a linear problem: one step
        self.assertLess(half.statistics["iterations"][-1]["max_change_over_error"], 1e-2)
        self.assertFalse(fit(a, c=consts(B * 1.01, D * 2), max_iterations=2,
                             step_scale=0.5).converged)
        for bad in ({"method": "newton"}, {"step_scale": 0}, {"step_scale": 2}):
            with self.assertRaises(InputError):
                fit(a, **bad)


class Diagnostics(unittest.TestCase):
    """A9: the undetermined combination is listed with its parameters."""

    def test_undetermined_combination(self):
        m = get_model("asymmetric-top")
        g = np.array([5.65586966, 1.45190753, 1.15664490] + [0] * 12)
        e = np.array([5.31, 1.42, 1.12] + [0] * 12)
        up = m.levels(e, 2)
        lo = m.levels(g, 2)
        at = lambda lv, q: lv.energy[(lv.qn == q).all(1)][0]
        a = [{"id": i, "lower": q, "upper": [1, 1, 1], "observed": 22500 + at(up, [1, 1, 1])
              - at(lo, q)} for i, q in enumerate([[0, 0, 0], [1, 0, 1], [2, 0, 2], [2, 2, 0],
                                                   [2, 1, 1]])]
        res = fit_lines(m, mode="electronic", te=22500.1, constants={"ground": g, "excited": e},
                        vary=[("excited", "A"), ("te", "te")], assignments=a)
        st = res.statistics
        self.assertEqual(st["rank"], 1)
        (combo,) = [c for c in st["combinations"] if c["discarded"]]
        self.assertEqual(sorted(p["param"] for p in combo["parameters"]), ["Te", "excited A"])
        self.assertAlmostEqual(abs(combo["parameters"][0]["coefficient"]), 2 ** -.5, 6)
        json.dumps(res.to_dict(), allow_nan=False)


class SeveralBands(unittest.TestCase):
    def test_two_bands_with_constraint_and_statistics(self):
        a = r_lines()
        other = [x | {"observed": x["observed"] * 0.97} for x in r_lines(js=np.arange(5, 20))]
        band2 = Band("iso", "13C", LIN, 0.0, {"ground": consts(B * 0.97, D * 0.97),
                                              "excited": consts()}, {}, {}, other)
        main = Band("main", "12C", LIN, 0.0, {}, {}, {}, [])
        res = fit_lines(LIN, mode="rotational", te=0.0, bands=[main, band2],
                        constants={"ground": consts(B * 1.0001), "excited": consts()},
                        vary=VARY + [("ground", "B", "iso")], assignments=a,
                        constraints=[{"param": ("ground", "D", "iso"), "source": ("ground", "D"),
                                      "factor": 0.97}])
        self.assertAlmostEqual(res.params[2]["value"], B * 0.97, 9)
        self.assertEqual(res.derived[0]["band"], "iso")
        self.assertEqual(res.statistics["n_lines"], len(a) + len(other))
        self.assertIn(["iso", "R5"], stats.json_safe([r["ids"][0] for r in
                                                      res.statistics["residuals"]]))
        json.dumps(res.to_dict(), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
