import json
import pathlib
import tempfile
import threading
import unittest

import numpy as np

import specnu
from specnu.core import units as U
from specnu.core.profile import synthesize
from specnu.core.simulate import line_list
from specnu.fit import FitCancelled, fit_lines
from specnu.models import get_model
from specnu.session import InputError

m = get_model("asymmetric-top")
NAMES = [c.name for c in m.constants]
G = np.array([5.65586966, 1.45190753, 1.15664490, 1.2e-6, 1.1e-5, 1.5e-4, 2.5e-7, 5e-6] + [0] * 7)
E = np.array([5.31, 1.42, 1.12, 1.4e-6, 1.3e-5, 1.4e-4, 3e-7, 6e-6] + [0] * 7)
TE = 22500.0
ABC = NAMES[:3]
BOTH = [("ground", n) for n in ABC] + [("excited", n) for n in ABC] + [("te", "te")]


def lines(mode="electronic", jmax=8, dipole=(0, 1, 0), keep=None, g=G, e=E, te=TE):
    """Error-free assignments for transitions whose quantum numbers satisfy `keep`."""
    rot = mode == "rotational"
    lo = m.levels(g, jmax)
    up = lo if rot else m.levels(e, jmax)
    L = line_list(m, lo, up, origin=0 if rot else te, temperature=20, dipole=dipole,
                  units="cm-1", cutoff=1e-3)
    out = [{"id": f"a{i}", "lower": lo.qn[a].tolist(), "upper": up.qn[b].tolist(),
            "observed": float(f), "weight": 1.0}
           for i, (f, a, b) in enumerate(zip(L.freq, L.lower, L.upper))]
    return [a for a in out if keep is None or keep(a["lower"], a["upper"])]


def noisy(assignments, noise, seed=1):
    rng = np.random.default_rng(seed)
    return [a | {"observed": a["observed"] + noise * rng.normal() / a["weight"] ** .5}
            for a in assignments]


def fit(assignments, vary=BOTH, mode="electronic", g=G, e=E, te=TE, **kw):
    return fit_lines(m, mode=mode, te=te, constants={"ground": g, "excited": e}, vary=vary,
                     assignments=assignments, **kw)


def truth(p, g=G, e=E, te=TE):
    return te if p["state"] == "te" else {"ground": g, "excited": e}[p["state"]][
        NAMES.index(p["name"])]


def off(c, rel=1e-3):
    """Constants moved away from the truth."""
    return c * (1 + rel * np.array([1, -1, 1] + [0] * 12))


class Fit(unittest.TestCase):
    def recovered(self, res, limit=4):
        self.assertTrue(res.converged, res.message)
        for p in res.params:
            self.assertGreater(p["error"], 0)
            self.assertLess(abs(p["value"] - truth(p)) / p["error"], limit, p)

    def test_electronic(self):
        a = noisy(lines(), 2e-3)
        res = fit(a, g=off(G), e=off(E), te=TE + .3)
        self.recovered(res)
        self.assertEqual((res.n_lines, res.n_params, res.warnings), (len(a), 7, []))
        self.assertAlmostEqual(res.sigma / 2e-3, 1, delta=4 / (2 * len(a)) ** .5)

    def test_rotational(self):
        a = noisy(lines("rotational", 12), 1e-6)
        res = fit(a, [("ground", n) for n in NAMES], "rotational", g=off(G, 1e-4), te=99)
        self.recovered(res)
        self.assertAlmostEqual(res.sigma / 1e-6, 1, delta=4 / (2 * len(a)) ** .5)

    def test_far_start_and_exact_data(self):
        res = fit(lines(), g=off(G, .1), e=off(E, .1), te=TE - 40)
        self.assertTrue(res.converged)
        for p in res.params:
            self.assertAlmostEqual(p["value"], truth(p), delta=1e-9)
        res = fit(lines())                          # starting at the solution
        self.assertTrue(res.converged)
        self.assertLess(res.rms, 1e-10)
        json.dumps(res.to_dict(), allow_nan=False)
        res.summary()

    def test_statistics_and_residuals(self):
        a = noisy(lines(), 2e-3)
        for i, d in enumerate(a):
            d["weight"] = 1 + i % 3
        res = fit(a, g=off(G))
        g, e = G.copy(), E.copy()
        for p in res.params[:3]:
            g[NAMES.index(p["name"])] = p["value"]
        for p in res.params[3:6]:
            e[NAMES.index(p["name"])] = p["value"]
        lo, up = m.levels(g, 9), m.levels(e, 9)
        at = lambda lv, q: lv.energy[(lv.qn == q).all(1)][0]
        r = np.array([d["observed"] - (res.params[6]["value"] + at(up, d["upper"])
                                       - at(lo, d["lower"])) for d in a])
        np.testing.assert_allclose([res.residuals[d["id"]] for d in a], r, atol=1e-10)
        w = np.array([d["weight"] for d in a])
        self.assertAlmostEqual(res.chisq, (w * r * r).sum(), 12)
        self.assertAlmostEqual(res.rms, np.sqrt((r * r).mean()), 12)
        self.assertAlmostEqual(res.sigma, np.sqrt(res.chisq / (len(a) - 7)), 12)
        sd = [p["error"] for p in res.params]
        np.testing.assert_allclose(np.sqrt(np.diag(res.covariance)), sd)
        np.testing.assert_allclose(res.correlation * np.outer(sd, sd), res.covariance, atol=1e-18)

    def test_errors_match_scatter(self):
        """Over many noise draws, (value - truth) / error has zero mean and unit spread."""
        a = lines(jmax=4)
        n, pulls = 400, []
        for seed in range(n):
            res = fit(noisy(a, 1e-3, seed), g=off(G, 1e-4), e=off(E, 1e-4))
            self.assertTrue(res.converged)
            pulls.append([(p["value"] - truth(p)) / p["error"] for p in res.params])
        pulls = np.array(pulls)
        dof = len(a) - 7
        self.assertLess(abs(pulls.mean(0)).max(), 4 / n ** .5)
        self.assertLess(abs(pulls.std(0) / np.sqrt(dof / (dof - 2)) - 1).max(), 4 / (2 * n) ** .5)

    def test_weights(self):
        a = lines()
        a[3] = a[3] | {"observed": a[3]["observed"] + 1}
        bad = max(abs(p["value"] - truth(p)) for p in fit(a).params)
        a[3] = a[3] | {"weight": 1e-12}
        self.assertGreater(bad, 1e-3)
        self.assertLess(max(abs(p["value"] - truth(p)) for p in fit(a).params), 1e-9)
        # Multiplying all weights by a constant changes sigma but not values or errors.
        a = noisy(lines(), 1e-3)
        one, ten = fit(a), fit([d | {"weight": 100.} for d in a])
        self.assertAlmostEqual(ten.sigma / one.sigma, 10, 6)
        for p, q in zip(one.params, ten.params):
            self.assertAlmostEqual((p["value"] - q["value"]) / p["error"], 0, 4)
            self.assertAlmostEqual(p["error"] / q["error"], 1, 5)
        # Correct weights give a unit variance in these units.
        a = [d | {"weight": 1e6 if i % 2 else 1e4} for i, d in enumerate(lines())]
        res = fit(noisy(a, 1))
        self.assertAlmostEqual(res.sigma, 1, delta=4 / (2 * len(a)) ** .5)

    def test_units(self):
        f, a = U.PER_WAVENUMBER["MHz"], noisy(lines(), 1e-3)
        cm = fit(a, g=off(G), e=off(E))
        mhz = fit([d | {"observed": d["observed"] * f} for d in a], g=off(G) * f, e=off(E) * f,
                  te=TE * f)
        for p, q in zip(cm.params, mhz.params):
            self.assertLess(abs(p["value"] - q["value"] / f), 1e-4 * p["error"])
            self.assertAlmostEqual(q["error"] / f / p["error"], 1, 6)
        self.assertAlmostEqual(mhz.sigma / f / cm.sigma, 1, 6)
        self.assertEqual(cm.warnings, mhz.warnings)


class Undetermined(unittest.TestCase):
    def names(self, res, *want):
        """Constants without an error are exactly `want`; they are named, the rest is finite."""
        lost = [p["name"] for p in res.params if p["error"] is None]
        self.assertEqual(sorted(lost), sorted(want))
        for n in want:
            self.assertRegex(" ".join(res.warnings), rf"Not determined[^.]*\b{n}\b")
        self.assertTrue(np.isfinite([p["value"] for p in res.params]).all())
        self.assertIn("not determined", res.summary())
        json.dumps(res.to_dict(), allow_nan=False)

    def test_te_with_nothing_to_separate_it(self):
        # All lines end in 1(1,1), whose energy is A + C: only te + A' + C' is measured.
        a = noisy(lines(dipole=(1, 1, 1), keep=lambda lo, up: up == [1, 1, 1]), 1e-3)
        self.assertGreater(len(a), 3)
        res = fit(a, [("excited", "A"), ("te", "te")], te=TE + .1)
        self.assertTrue(res.converged)
        self.assertEqual([p["error"] for p in res.params], [None, None])
        self.assertRegex(res.warnings[0], "Not determined separately: excited A, Te")
        # Neither value ran away, and the measured sum is right.
        self.assertLess(abs(res.params[0]["value"] - E[0]), .2)
        self.assertAlmostEqual(res.params[0]["value"] + res.params[1]["value"], E[0] + TE,
                               delta=4e-3)

    def test_constant_without_effect(self):
        a = noisy(lines(keep=lambda lo, up: up == [1, 1, 1]), 1e-3)
        res = fit(a, [("excited", "B"), ("te", "te")])
        self.names(res, "B")
        self.assertEqual(res.params[0]["value"], E[1])
        self.assertIsNotNone(res.params[1]["error"])            # Te alone is fine

    def test_dk_symmetric_top_ka_zero(self):
        g = np.array([5, 1.2, 1.2, 1e-6, 1e-5, 1e-4] + [0] * 9)
        a = noisy(lines("rotational", 10, (1, 0, 0), lambda lo, up: lo[1] == 0, g=g), 1e-6)
        res = fit(a, [("ground", n) for n in ("B", "DJ", "DK")], "rotational", g=g)
        self.names(res, "DK")
        self.assertEqual(res.params[2]["value"], 1e-4)

    def test_dk_asymmetric_top_ka_zero(self):
        # Asymmetry mixes in a little K = 2, so DK has a small effect and a huge error.
        a = noisy(lines(keep=lambda lo, up: lo[1] == 0), 1e-3)
        res = fit(a, [("ground", n) for n in ("B", "C", "DK")])
        self.assertRegex(" ".join(res.warnings), "Weakly determined: ground DK")
        self.assertGreater(res.params[2]["error"], 10 * G[5])

    def test_nearly_degenerate(self):
        # The sum B + C is measured well; B - C only through a tiny contribution at low J.
        g = np.array([50, 1.2, 1.1999] + [0] * 12)
        a = noisy(lines("rotational", 8, (1, 0, 0), lambda lo, up: lo[1] == 0, g=g), 1e-5)
        res = fit(a, [("ground", "B"), ("ground", "C")], "rotational", g=g)
        self.assertRegex(" ".join(res.warnings), "ground B(,| and) ground C")
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.params[0]["value"] + res.params[1]["value"], 2.3999, 5)

    def test_not_significant(self):
        res = fit(noisy(lines(jmax=3), 1e-2), [("ground", "A"), ("ground", "dK"), ("te", "te")])
        self.assertRegex(" ".join(res.warnings), "Not significant: ground dK")


class Control(unittest.TestCase):
    def test_invalid(self):
        a = lines()
        bad = [lambda: fit(a[:7]), lambda: fit([]), lambda: fit(a, []),
               lambda: fit(a, [("ground", "Q")]), lambda: fit(a, [("te", "A")]),
               lambda: fit(a, mode="rotational"), lambda: fit(a, mode="x"),
               lambda: fit(a, te=np.nan), lambda: fit(a, g=G[:3]), lambda: fit(a, g=G * np.inf),
               lambda: fit(a + a[:1]), lambda: fit(a, g=np.full(8, 1e308))]
        bad += [lambda k=k, v=v: fit([a[0] | {k: v}] + a[1:]) for k, v in (
            ("lower", [2, 2, 2]), ("lower", [1, 1]), ("upper", [10 ** 9, 0, 10 ** 9]),
            ("upper", [1, -1, 1]), ("upper", [1.5, 0, 1]), ("observed", np.nan),
            ("observed", None), ("weight", 0), ("weight", -1), ("weight", np.inf))]
        for i, f in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(InputError):
                f()

    def test_inputs_are_not_modified(self):
        a, g, e = noisy(lines(), 1e-3), off(G), off(E)
        before = json.dumps([a, g.tolist(), e.tolist()])
        fit(a, g=g, e=e)
        self.assertEqual(before, json.dumps([a, g.tolist(), e.tolist()]))

    def test_progress_and_cancel(self):
        a, seen = noisy(lines(), 1e-3), []
        res = fit(a, g=off(G, .05), e=off(E, .05), progress=lambda i, c: seen.append((i, c)))
        self.assertEqual([i for i, _ in seen], list(range(len(seen))))
        self.assertGreater(len(seen), 2)
        self.assertEqual(seen[-1][1], res.chisq)
        event = threading.Event()
        steps = []

        def progress(i, c):
            steps.append(i)
            if i == 1:
                event.set()
        with self.assertRaises(FitCancelled):
            fit(a, g=off(G, .05), e=off(E, .05), progress=progress, cancel=event)
        self.assertEqual(steps, [0, 1])
        with self.assertRaises(FitCancelled):
            fit(a, cancel=lambda: True)
        fit(a, cancel=lambda: False)

    def test_converged_is_truthful(self):
        from unittest import mock
        with mock.patch("specnu.fit.MAX_ITERATIONS", 1):
            res = fit(noisy(lines(), 1e-3), g=off(G, .05), e=off(E, .05))
        self.assertFalse(res.converged)
        self.assertIn("Not converged", res.summary())

    def test_json_and_summary(self):
        res = fit(noisy(lines(), 1e-3))
        d = json.loads(json.dumps(res.to_dict(), allow_nan=False))
        self.assertEqual(d["params"], res.params)
        self.assertEqual(np.array(d["covariance"]).tolist(), res.covariance.tolist())
        self.assertEqual(d["residuals"], res.residuals)
        text = res.summary()
        self.assertTrue(text.isascii())
        for part in ("ground A", "excited C", "Te", "Sigma", "RMS", "Degrees of freedom"):
            self.assertIn(part, text)

    def test_rounding(self):
        from specnu.fit import _rounded
        for args, want in (((5.655869661, 1.234e-5), ("5.655870", "0.000012")),
                           ((22500.1234567, .00996), ("22500.123", "0.010")),
                           ((1.23456e-6, 2.1e-9), ("1.2346e-06", "2.1e-09")),
                           ((1e-7, 3.2e-5), ("1.0e-07", "3.2e-05")),
                           ((0., 0.), ("0", "0")), ((1.5, None), ("1.5", "not determined"))):
            self.assertEqual(_rounded(*args), want)


class WholeSession(unittest.TestCase):
    def test_workflow(self):
        # A measured spectrum from the true constants, with noise.
        a = lines(jmax=5, dipole=(0, 1, 0))
        f = np.sort([d["observed"] for d in a])
        x = np.arange(f[0] - 1, f[-1] + 1, .001)
        y = synthesize(x[0], .001, len(x), f, np.ones(len(f)), .004, .002)
        y += np.random.default_rng(5).normal(size=len(x)) * .002 * y.max()
        s = specnu.Session()
        s.update({"te": TE + .01, "params": {"jmax": 8}, "constants": {
            "ground": dict(zip(NAMES, G)), "excited": dict(zip(NAMES, off(E, 2e-4)))},
            "vary": {"excited": ABC, "te": True}})
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            np.savetxt(path / "scan.txt", np.c_[x, y], header="made up", fmt="%.4f %.6e")
            s.load_data(path / "scan.txt")
            alone = [d for d in a if np.sum(abs(f - d["observed"]) < .05) == 1]
            for d in alone:
                s.assign(d["lower"], d["upper"], d["observed"] + .004, snap=.01)
            before = s.state
            res = s.fit()
            self.assertEqual(s.state, before)                   # only a proposal
            self.assertTrue(res.converged)
            self.assertGreater(len(alone), 10)
            for p in res.params:
                self.assertLess(abs(p["value"] - truth(p)) / p["error"], 4)
            s.accept()
            for d in s.assignments():
                self.assertAlmostEqual(d["residual"], res.residuals[d["id"]], 9)
            after = s.state
            s.undo()
            self.assertEqual(s.state, before)
            s.redo()
            s.save(path / "p.json")
            t = specnu.Session.load(path / "p.json")
            self.assertEqual(t.state, after)
            np.testing.assert_array_equal(t.datasets[0].x, s.datasets[0].x)
            np.testing.assert_array_equal(t.datasets[0].y, s.datasets[0].y)
            self.assertTrue(t.fit().converged)


if __name__ == "__main__":
    unittest.main()
