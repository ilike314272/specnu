"""Transport losses, batches of spectra, profile fits, automatic assignment and tables."""
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import specnu
from specnu import native, profilefit, tables
from specnu.core import transport
from specnu.core.batch import Batch
from specnu.core.profile import synthesize
from specnu.fit import FitCancelled
from specnu.session import InputError, spin_weights

TRUE = {"A": 1.82, "B": 0.33, "C": 0.285}
TE = 20000.0


def measured(*, noise=0.01, foreign=0, off=3e-4, seed=0, span=12.0, n=20001):
    """A session with a synthetic spectrum, its excited constants moved by a relative `off`."""
    rng = np.random.default_rng(seed)
    s = specnu.Session("asymmetric-top")
    s.update({"te": TE, "params": {"jmax": 14, "temperature": 12.0, "doppler": 0.01, "lorentz": 0.005},
              "constants": {"ground": {"A": 1.9, "B": 0.34, "C": 0.29}, "excited": TRUE}})
    r, x = s.simulate(), np.linspace(TE - span, TE + span, n)

    def spectrum(f, i):
        return synthesize(x[0], x[1] - x[0], n, f, i, 0.01, 0.005)
    y = spectrum(r.lines.freq, r.lines.intensity)
    y /= y.max()
    if foreign:
        y += spectrum(np.sort(rng.uniform(x[0], x[-1], foreign)), rng.exponential(0.01, foreign))
    s.load_data((x, y + noise * rng.normal(size=n)))
    s.update({"te": TE + 5 * off, "vary": {"excited": list(TRUE), "te": True},
              "constants": {"excited": {k: v * (1 + off * rng.normal()) for k, v in TRUE.items()}}})
    return s


ROOT = Path(__file__).parents[1]


class Transport(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.a, self.b = rng.random((3, 400)), rng.random(400)

    def test_wasserstein_is_the_distance_moved(self):
        a, b = np.zeros((1, 300)), np.zeros(300)
        a[0, 50] = b[90] = 1
        np.testing.assert_allclose(transport.wasserstein(a, b, 0.1), 4.0, rtol=1e-12)

    def test_sinkhorn(self):
        same = transport.sinkhorn(self.b[None], self.b, 0.1, blur=0.5)
        np.testing.assert_allclose(same, 0, atol=1e-6)
        x = np.arange(400)
        peak = np.exp(-0.5 * ((x - 100) / 4) ** 2)
        moved = np.array([np.exp(-0.5 * ((x - 100 - d) / 4) ** 2) for d in (2, 5, 10)])
        loss = transport.sinkhorn(moved, peak, 0.1, blur=0.5)
        assert 0 < loss[0] < loss[1] < loss[2]

    @unittest.skipUnless(native.available(), "needs the native library")
    def test_native_is_the_same(self):
        fast = transport.sinkhorn(self.a, self.b, 0.1, blur=0.5, iterations=400, tol=1e-9)
        with mock.patch.object(native, "available", lambda: False):
            slow = transport.sinkhorn(self.a, self.b, 0.1, blur=0.5, iterations=400, tol=1e-9)
        np.testing.assert_allclose(fast, slow, rtol=1e-5)


class BatchSpectra(unittest.TestCase):
    def test_equals_the_session(self):
        s = measured(noise=0)
        s.update({"params": {"spin_1": 3.0}})
        c = [s.constants(k) for k in ("ground", "excited")]
        p, x = s.state["params"], s.datasets[0].x
        dx, n = x[1] - x[0], len(x)
        b = Batch(s.model, *c, rotational=False, jmax=p["jmax"], units="cm-1", cutoff=p["cutoff"],
                  x0=x[0], dx=dx, n=n, spin=spin_weights(s.model, p))
        row = np.concatenate([*c, [s.state["te"], p["temperature"], p["doppler"], p["lorentz"],
                                   p["mu_a"], p["mu_b"], p["mu_c"]]])
        y, ok = b.spectra(np.repeat(row[None], 3, 0))
        L = s.simulate().lines
        want = synthesize(x[0], dx, n, L.freq, L.intensity, p["doppler"], p["lorentz"])
        assert ok.all()
        for k in range(3):
            np.testing.assert_allclose(y[k], want, rtol=1e-9, atol=1e-9 * want.max())


class ProfileFit(unittest.TestCase):
    @unittest.skipUnless(native.available(), "takes very long without the compiled code")
    def test_recovers_the_constants(self):
        s = measured(off=0.01)
        bounds = {("excited", k): (v * 0.95, v * 1.05) for k, v in TRUE.items()} | {("te", "te"): (TE - 1, TE + 1)}
        seen = []
        r = s.fit_profile(bounds, seed=3, progress=lambda *a: seen.append(a[0]))
        assert {"search", "polish", "sample"} <= set(seen)
        for p in r.params:
            truth = TE if p["state"] == "te" else TRUE[p["name"]]
            assert p["lo"] < truth < p["hi"] and 0 < p["error"] < 1e-3
            assert abs(p["value"] - truth) < 5 * p["error"], p
        before = s.state
        s.accept()
        assert abs(s.state["constants"]["excited"]["A"] - TRUE["A"]) < 1e-3
        s.undo()
        assert s.state == before

    def test_default_bounds_contain_the_values(self):
        s = measured()
        for (state, name), (lo, hi) in s.profile_bounds().items():
            v = s.state["te"] if state == "te" else s.state["constants"][state][name]
            assert lo < v < hi
        assert s.profile_bounds([("params", "doppler")])["params", "doppler"][0] >= 0

    def test_wrong_input(self):
        s = measured()
        for bounds in ({}, {("excited", "A"): (2, 1)}, {("excited", "nothing"): (1, 2)},
                       {("excited", "A"): (1, float("nan"))}):
            with self.assertRaises(InputError):
                s.fit_profile(bounds)
        with self.assertRaises(InputError):
            s.fit_profile(loss="other")
        with self.assertRaises(InputError):
            specnu.Session("asymmetric-top").fit_profile()

    @unittest.skipUnless(native.available(), "takes very long without the compiled code")
    def test_solution_in_a_corner_of_the_bounds(self):
        s = measured()
        bounds = {("excited", k): (v * 1.002, v * 1.01) for k, v in TRUE.items()} | {("te", "te"): (TE + 0.01, TE + 0.3)}
        r = s.fit_profile(bounds, trials=2000, live=50)
        assert any("ends at one of its bounds" in w for w in r.warnings)
        assert all(np.isfinite(p["value"]) for p in r.params) and "Profile fit" in r.summary()
        r.to_dict()

    def test_cancel(self):
        stop = threading.Event()
        with self.assertRaises(FitCancelled):
            measured().fit_profile(cancel=stop, progress=lambda *a: stop.set())

    def test_nested_sampling_finds_a_known_evidence(self):
        # a Gaussian of width 0.1 over [-1, 1]^3: the mean likelihood is (sqrt(2 pi) 0.05)^3
        log_z, error = profilefit.nested(lambda t: -0.5 * ((t - 0.2) ** 2).sum(1) / 0.01, 3,
                                         np.random.default_rng(5))[2:4]
        assert 0 < error < 0.3
        assert abs(log_z - 3 * np.log(np.sqrt(2 * np.pi) * 0.05)) < 4 * error


class Automatic(unittest.TestCase):
    def test_reversed_change(self):
        """From equal states, the mirror image (the constants of the states exchanged) fits most lines."""
        s = specnu.Session("asymmetric-top")
        s.load_data(ROOT / "examples" / "asymmetric-top.dat")
        keys = [("te", "te")] + [(state, n) for state in ("ground", "excited") for n in "ABC"]
        r = s.auto_assign(vary=keys)
        got = {(p["state"], p["name"]): p["value"] for p in r.params}
        for key, want in {("ground", "A"): 5.65586966, ("excited", "A"): 5.585, ("excited", "B"): 1.4425,
                          ("excited", "C"): 1.1515}.items():
            self.assertAlmostEqual(got[key], want, delta=.001)
        self.assertEqual((r.found, r.warnings), (r.expected, []))
        with mock.patch.object(profilefit.Local, "_others", lambda self, u: ()):
            r = s.auto_assign(vary=keys)
        self.assertIn("strong calculated line", " ".join(r.warnings))       # the wrong solution is noticed

    def test_assigns_and_fits(self):
        s = measured(foreign=60, seed=2)
        r = s.auto_assign()
        assert len(r.assignments) > 40 and r.found > 0.8 * r.expected and r.found > 5 * r.chance
        s.accept()
        assert len(s.state["assignments"]) == len(r.assignments)
        s.update({"te": TE, "constants": {"excited": TRUE}})
        assert sum(abs(a["residual"]) > 0.01 for a in s.assignments()) <= 1
        s.undo(), s.undo()
        assert not s.state["assignments"]

    def test_keeps_lines_assigned_by_hand(self):
        s = measured()
        strong = max(s.near(TE, 12), key=lambda l: l["intensity"])
        s.assign(strong["lower"], strong["upper"], strong["freq"], snap=0.02)
        r = s.auto_assign()
        new = {(*a["lower"], *a["upper"]) for a in r.assignments}
        assert (*strong["lower"], *strong["upper"]) not in new
        s.accept()
        assert len(s.state["assignments"]) == len(r.assignments) + 1

    def test_crowded_spectrum(self):
        """Broad lines, so that nearly every peak is a blend: the constants must not get worse."""
        s = measured(noise=0.005)
        x, _ = s.datasets[0].x, s.datasets[0].y
        wide = {"doppler": 0.12, "lorentz": 0.06}
        s.update({"params": wide, "te": TE, "constants": {"excited": TRUE}})
        y = s.profile(x[0], x[-1], len(x))[1]
        s.remove_data(s.datasets[0].id)
        s.load_data((x, y / y.max() + 0.005 * np.random.default_rng(1).normal(size=len(x))))
        s.update({"te": TE + 0.02, "constants": {"excited": {k: v * 1.001 for k, v in TRUE.items()}}})
        r = s.auto_assign()
        s.accept()
        for k, v in TRUE.items():
            assert abs(s.state["constants"]["excited"][k] / v - 1) < 5e-4, (k, r.summary())
        assert r.params and all(a["weight"] > 0 for a in r.assignments)

    def test_baseline_between_many_lines(self):
        """Four of five points belong to lines: the noise must not be taken from them."""
        rng = np.random.default_rng(0)
        y = np.where(rng.random(20000) < 0.2, 0.0, rng.exponential(1.0, 20000)) + 3 + 0.02 * rng.normal(size=20000)
        base, noise = profilefit._background(y)
        assert abs(base - 3) < 0.01 and 0.018 < noise < 0.025

    def test_says_when_it_cannot(self):
        s = measured()
        x = s.datasets[0].x
        s.remove_data(s.datasets[0].id)
        s.load_data((x, np.random.default_rng(0).normal(size=len(x))))
        with self.assertRaises(InputError):
            s.auto_assign()


class Tables(unittest.TestCase):
    def setUp(self):
        self.s = measured()

    def test_levels(self):
        t = tables.levels(self.s, filter="J<=3, Ka=0..1", sort="E", descending=True)
        assert t["total"] == 1 + 3 * 3 and all(r["qn"][0] <= 3 and r["qn"][1] < 2 for r in t["rows"])
        e = [r["E"] for r in t["rows"]]
        assert e == sorted(e, reverse=True)
        assert abs(sum(r["pop"] for r in tables.levels(self.s, limit=None)["rows"]) - 1) < 1e-12

    def test_lines(self):
        t = tables.lines(self.s, filter="J''=2 dJ=1 int>0.01")
        assert t["rows"] and all(r["lower"][0] == 2 and r["upper"][0] == 3 for r in t["rows"])
        everything = tables.lines(self.s, limit=None)
        assert len(everything["rows"]) == everything["total"] == len(self.s.simulate().lines)
        assert tables.lines(self.s, offset=5, limit=2)["rows"] == everything["rows"][5:7]
        assert len(tables.to_tsv(t).splitlines()) == len(t["rows"]) + 1

    def test_half_integers_and_words(self):
        s = specnu.Session("linear-doublet")
        rows = tables.levels(s, filter="J=3/2 e/f=e")["rows"]
        assert rows and all(r["qn"][2] == 3 and r["qn"][1] == 1 for r in rows)

    def test_filters_that_are_wrong(self):
        for text in ("J", "J<", "what=3", "J<1..3", "J=1; drop", "J=x"):
            with self.assertRaises(InputError):
                tables.levels(self.s, filter=text)


if __name__ == "__main__":
    unittest.main()
