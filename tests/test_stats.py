"""specnu.stats against closed formulas and numpy.polyfit."""
import math
import unittest

import numpy as np

from specnu import stats


def line_data(n=100, noise=0.5, seed=3):
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=float)
    return x, 2.0 + 0.3 * x + noise * rng.normal(size=n)


class LinearFit(unittest.TestCase):
    def test_straight_line_closed_form(self):
        x, y = line_data()
        res = stats.linear_fit(np.c_[np.ones_like(x), x], y)
        n = len(x)
        sxx = ((x - x.mean()) ** 2).sum()
        b = ((x - x.mean()) * (y - y.mean())).sum() / sxx
        a = y.mean() - b * x.mean()
        s2 = ((y - a - b * x) ** 2).sum() / (n - 2)
        np.testing.assert_allclose(res["values"], [a, b], rtol=1e-12)
        self.assertAlmostEqual(res["sigma"] ** 2 / s2, 1, 12)
        self.assertAlmostEqual(res["errors"][1] / math.sqrt(s2 / sxx), 1, 12)
        self.assertAlmostEqual(res["errors"][0] / math.sqrt(s2 * (x * x).sum() / n / sxx), 1, 12)
        rho = -x.mean() / math.sqrt((x * x).mean())
        self.assertAlmostEqual(res["correlation"][0, 1], rho, 12)

    def test_against_polyfit_with_weights(self):
        x, y = line_data(40)
        sigma = 0.2 + 0.01 * x
        res = stats.linear_fit(np.c_[x ** 2, x, np.ones_like(x)], y, sigma)
        p, cov = np.polyfit(x, y, 2, w=1 / sigma, cov=True)
        np.testing.assert_allclose(res["values"], p, rtol=1e-9)
        np.testing.assert_allclose(res["covariance"], cov, rtol=1e-8)
        unscaled = stats.linear_fit(np.c_[x ** 2, x, np.ones_like(x)], y, sigma, scale_errors=False)
        np.testing.assert_allclose(unscaled["covariance"] * unscaled["sigma"] ** 2, cov, rtol=1e-8)

    def test_leverage_and_studentised(self):
        x, y = line_data(30)
        sigma = 1 + (x % 3)
        X = np.c_[np.ones_like(x), x, x * x]
        res = stats.linear_fit(X, y, sigma)
        Xw = X / sigma[:, None]
        hat = Xw @ np.linalg.inv(Xw.T @ Xw) @ Xw.T
        np.testing.assert_allclose(res["leverage"], np.diag(hat), atol=1e-12)
        self.assertAlmostEqual(res["leverage"].sum(), 3, 10)
        rw = (y - X @ res["values"]) / sigma
        np.testing.assert_allclose(res["studentised"],
                                   rw / (res["sigma"] * np.sqrt(1 - np.diag(hat))), rtol=1e-9)

    def test_undetermined_column(self):
        x, y = line_data(20)
        res = stats.linear_fit(np.c_[np.ones_like(x), x, 2 * x], y)
        self.assertEqual(res["rank"], 2)
        self.assertTrue(np.isnan(res["errors"][1:]).all())
        self.assertFalse(np.isnan(res["errors"][0]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            stats.linear_fit(np.ones((2, 2)), [1, 2])
        with self.assertRaises(ValueError):
            stats.linear_fit(np.ones((3, 1)), [1, 2, 3], [1, 0, 1])


class Rounding(unittest.TestCase):
    def test_value_error_notation(self):
        cases = [((1.2345678, 0.0000123), "1.234568(12)"),
                 ((22500.1234567, 0.00996), "22500.123(10)"),
                 ((1.23456e-6, 2.1e-9), "1.2346(21)e-06"),
                 ((12345.6, 123.0), "12350(120)"),
                 ((-0.123456, 0.0034), "-0.1235(34)"),
                 ((5.65586966, 1.234e-5, 3), "5.6558697(123)"),
                 ((1.5, None), "1.5"), ((2.0, 0.0), "2"),
                 ((3.0e12, 4.5e9), "3.0000(45)e+12")]
        for args, want in cases:
            self.assertEqual(stats.format_value_error(*args), want, args)

    def test_sensitivity_by_hand(self):
        # y = a + b x, N = 100, x = 0..99, unit uncertainties: mean of J~^2 is 1 and 3283.5.
        x, y = line_data()
        res = stats.linear_fit(np.c_[np.ones_like(x), x], y)
        s = res["sigma"]
        np.testing.assert_allclose(res["sensitivity"],
                                   [0.1 * s / 2, 0.1 * s / 2 / math.sqrt(3283.5)], rtol=1e-12)

    def test_rounding_to_sensitivity_keeps_the_fit(self):
        x, y = line_data()
        X = np.c_[np.ones_like(x), x]
        res = stats.linear_fit(X, y)
        rounded = np.array([stats.round_to_sensitivity(v, s)[0]
                            for v, s in zip(res["values"], res["sensitivity"])])
        self.assertTrue((np.abs(rounded - res["values"]) <= res["sensitivity"]).all())
        sigma = math.sqrt(((y - X @ rounded) ** 2).sum() / (len(x) - 2))
        self.assertLess(sigma / res["sigma"], 1.1)
        self.assertEqual(stats.round_to_sensitivity(1.23456789, 0.0004), (1.2346, "1.2346"))
        self.assertEqual(stats.round_to_sensitivity(123456.7, 40), (123460.0, "123460"))

    def test_error_digits(self):
        self.assertEqual(stats.error_digits(1e-5, 1e-5), 2)
        self.assertEqual(stats.error_digits(1e-3, 1e-7), 5)
        self.assertEqual(stats.error_digits(None, 1.0), 2)


class ModelSelection(unittest.TestCase):
    def test_f_test_and_criteria(self):
        x, y = line_data(50)
        y = y + 0.01 * x * x
        one = stats.linear_fit(np.c_[np.ones_like(x), x], y)
        two = stats.linear_fit(np.c_[np.ones_like(x), x, x * x], y)
        t = stats.f_test(one["chisq"], 2, two["chisq"], 3, 50)
        self.assertAlmostEqual(t["f"], (one["chisq"] - two["chisq"]) / (two["chisq"] / 47), 9)
        self.assertLess(t["p_value"], 1e-6)
        a, b = (stats.information_criteria(f["chisq"], 50, m) for f, m in ((one, 2), (two, 3)))
        self.assertLess(b["aic"], a["aic"])
        self.assertLess(b["bic"], a["bic"])
        self.assertAlmostEqual(a["aic"], 50 * math.log(one["chisq"] / 50) + 6, 12)
        self.assertAlmostEqual(a["aicc"], a["aic"] + 2 * 3 * 4 / (50 - 4), 12)
        self.assertAlmostEqual(a["bic_known"], one["chisq"] + 2 * math.log(50), 12)
        with self.assertRaises(ValueError):
            stats.f_test(1, 3, 1, 3, 10)

    def test_no_real_term(self):
        x, y = line_data(60, seed=11)
        one = stats.linear_fit(np.c_[np.ones_like(x), x], y)
        two = stats.linear_fit(np.c_[np.ones_like(x), x, x * x], y)
        self.assertGreater(stats.f_test(one["chisq"], 2, two["chisq"], 3, 60)["p_value"], 0.01)


class Robust(unittest.TestCase):
    def test_weight_functions(self):
        u = np.array([0.0, 1.0, 2.0, 10.0])
        np.testing.assert_allclose(stats.robust_weights("huber", u, 1.5), [1, 1, .75, .15])
        np.testing.assert_allclose(stats.robust_weights("bisquare", u, 4.0),
                                   [1, (1 - 1 / 16) ** 2, (1 - .25) ** 2, 0])
        np.testing.assert_allclose(stats.robust_weights("watson", u, 1.0), [1, .5, .2, 1 / 101])
        with self.assertRaises(ValueError):
            stats.robust_weights("median", u)
        self.assertAlmostEqual(stats.robust_scale([1, -1, 1, -1, 100]), 1.4826)

    def test_json_safe(self):
        self.assertEqual(stats.json_safe({"a": [np.float64(np.nan), np.int64(2), (1.0, np.inf)]}),
                         {"a": [None, 2, [1.0, None]]})


if __name__ == "__main__":
    unittest.main()
