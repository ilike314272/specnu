"""Several bands in one spectrum, and widths and intensities that differ from line to line."""
import json
import unittest
from unittest import mock

import numpy as np
from scipy.special import voigt_profile

from specnu import native
from specnu.core import limits, simulate
from specnu.core import units as U
from specnu.core.batch import Batch
from specnu.core.profile import synthesize
from specnu.models import get_model, list_models
from specnu.session import InputError, Session

G, E = dict(A=1.9, B=.34, C=.29), dict(A=1.82, B=.33, C=.285)


def one(te=20000.0, ground=G, excited=E, model="asymmetric-top", **params):
    s = Session(model)
    zero = {c.name: 0.0 for c in s.model.constants if c.kind == "energy"}
    s.update({"units": "cm-1"})
    s.update({"te": te, "constants": {"ground": zero | ground, "excited": zero | excited},
              "params": {"jmax": 12, "temperature": 12.0, "doppler": .01, "lorentz": .005} | params})
    return s


def noisy(s, lo, hi, n=20001, noise=.003, seed=1):
    x, y = s.profile(lo, hi, n)
    y = y / y.max() + noise * np.random.default_rng(seed).normal(size=n)
    s.load_data((x, y))
    return s


class Bands(unittest.TestCase):
    def two(self, **settings):
        s = one()
        s.add_band("other")
        s.update({"te": 20005.0, "constants": {"ground": {"A": 1.85}}, "band": {"species": 2} | settings})
        return s

    def test_sum_of_two_molecules(self):
        s = self.two(weight=.25)
        x = np.linspace(19990, 20015, 4001)
        want = one().profile(x[0], x[-1], 4001)[1] + .25 * one(
            20005.0, G | {"A": 1.85}).profile(x[0], x[-1], 4001)[1]
        np.testing.assert_allclose(s.profile(x[0], x[-1], 4001)[1], want, rtol=1e-9, atol=1e-12 * want.max())
        s.switch_band("b1", False)
        self.assertEqual({b for b, _ in s.spectrum().results}, {"b2"})
        s.undo()
        self.assertEqual(len(s.spectrum().results), 2)

    def test_population_of_a_hot_band(self):
        s = one()
        s.add_band("hot", share_ground=False)
        s.update({"te": 20005.0, "band": {"energy": 8.0}})
        kt = U.kt(12.0, "cm-1")
        q = {b: r.lines.intensity.sum() for b, r in s.spectrum().results}
        alone = one().simulate().lines.intensity.sum()
        z = 1 + np.exp(-8 / kt)         # the rotational partition functions are the same
        np.testing.assert_allclose([q["b1"], q["b2"]], [alone / z, one(20005.0).simulate().lines.intensity.sum()
                                                        * np.exp(-8 / kt) / z], rtol=1e-9)
        s.update({"band": {"energy": 0.0, "share": {"ground": "b1"}}})      # the same levels, counted once
        np.testing.assert_allclose(dict(s.spectrum().results)["b1"].lines.intensity.sum(), alone, rtol=1e-9)

    def test_shared_state(self):
        s = one()
        s.add_band("second", share_ground=True)
        s.update({"constants": {"ground": {"B": .35}}, "band": {"energy": 3.0}, "params": {"lorentz": .02}})
        s.select_band("b1")
        c = s.state
        self.assertEqual((c["constants"]["ground"]["B"], c["band"]["energy"], c["params"]["lorentz"]),
                         (.35, 3.0, .005))
        s.update({"band": {"share": {"ground": ""}}, "constants": {"ground": {"B": .36}}})
        s.select_band("b2")
        self.assertEqual(s.state["constants"]["ground"]["B"], .35)
        s.add_band(model="spin-rotation")
        with self.assertRaises(InputError):
            s.update({"band": {"share": {"ground": "b1"}}})

    def test_edit_undo_save(self):
        s = self.two()
        s.add_band("third", model="linear-singlet")
        s.remove_band("b2")
        self.assertEqual([b["id"] for b in s.state["bands"]], ["b1", "b3"])
        s.undo()
        doc = json.loads(json.dumps(s.to_dict()))
        t = Session()
        t.restore(doc)
        self.assertEqual(t.state, s.state)
        before = s.state
        s.update({"units": "GHz"})
        self.assertAlmostEqual(next(b for b in s.state["bands"] if b["id"] == "b2")["te"] / 20005.0,
                               29.9792458, 9)
        s.update({"units": "cm-1"})
        s.select_band("b2")
        self.assertAlmostEqual(s.state["te"], before["bands"][1]["te"], 8)
        old = {k: v for k, v in one().to_dict().items() if k not in ("band", "bands")}
        t.restore(json.loads(json.dumps(old)))          # a file from before there were bands
        self.assertEqual(len(t.state["bands"]), 1)
        s = one()
        with self.assertRaises(InputError):
            s.remove_band("b1")
        for bad in (doc | {"band": {"id": "x"}}, doc | {"bands": [{"id": "b3"}, {"id": "b3"}]},
                    doc | {"bands": [{"id": "b3"}, {"id": "q"}]}):
            with self.assertRaises(InputError):
                s.restore(bad)

    def test_line_names_its_band(self):
        s = self.two()
        q = s.spectrum()
        self.assertTrue((np.diff(q.freq) >= 0).all())
        for i in (0, len(q) // 2, len(q) - 1):
            line = s.line(i)
            r = dict(q.results)[line["band"]]
            k = int(q.index[i])
            self.assertEqual(line["freq"], r.lines.freq[k])
            self.assertEqual(line["lower"], r.lower.qn[r.lines.lower[k]].tolist())
        self.assertEqual({s.line(i)["band_name"] for i in range(len(q))}, {"Band 1", "other"})


class Fits(unittest.TestCase):
    def test_lines_of_two_bands_with_one_ground_state(self):
        s = one()
        s.add_band("b", share_ground=True)
        s.update({"te": 20006.0, "constants": {"excited": {"A": 1.7, "B": .31}}})
        rng = np.random.default_rng(0)
        for b in ("b1", "b2"):
            s.select_band(b)
            r = s.simulate()
            for k in np.argsort(-r.lines.intensity)[:40]:
                s.assign(r.lower.qn[r.lines.lower[k]], r.upper.qn[r.lines.upper[k]],
                         r.lines.freq[k] + 1e-4 * rng.normal())
            s.update({"constants": {"excited": {"A": s.state["constants"]["excited"]["A"] * 1.002}},
                      "vary": {"excited": ["A", "B"], "te": True}})
        s.update({"constants": {"ground": {"A": 1.903}}, "vary": {"ground": ["A", "B", "C"]}})
        self.assertEqual(len(s.varied()), 9)
        fit = s.fit()
        self.assertEqual((fit.n_lines, fit.n_params, fit.converged), (80, 9, True))
        self.assertLess(fit.rms, 1.5e-4)
        json.dumps(fit.to_dict(), allow_nan=False)
        self.assertIn("of Band 1", fit.summary())
        s.select_band("b1")                     # looking at another band does not matter
        s.accept()
        for b, A in (("b1", 1.82), ("b2", 1.7)):
            s.select_band(b)
            self.assertAlmostEqual(s.state["constants"]["excited"]["A"], A, 3)
            self.assertAlmostEqual(s.state["constants"]["ground"]["A"], 1.9, 3)

    def test_automatic_assignment_of_two_bands(self):
        s = one()
        s.add_band("b")
        s.update({"te": 20002.3, "constants": {"ground": {"A": 1.6}, "excited": {"A": 1.5}},
                  "band": {"species": 2, "weight": .6}})
        noisy(s, 19990, 20013)
        for b, A in (("b1", 1.82), ("b2", 1.5)):
            s.select_band(b)
            s.update({"constants": {"excited": {"A": A * 1.0004}}, "vary": {"excited": ["A", "B", "C"], "te": True}})
        r = s.auto_assign()
        s.accept()
        for b, A in (("b1", 1.82), ("b2", 1.5)):
            s.select_band(b)
            self.assertGreater(len(s.state["assignments"]), 15)
            self.assertAlmostEqual(s.state["constants"]["excited"]["A"], A, 4)
            self.assertLess(max(abs(a["residual"]) for a in s.assignments()), .01)
        self.assertFalse(any("chance" in w for w in r.warnings))

    def fitted(self, s, truth, **bounds):
        r = s.fit_profile(bounds.pop("bounds"), seed=2, trials=4000, solutions=8, live=100)
        for p, t in zip(r.params, truth):
            self.assertLess(abs(p["value"] - t), 5 * p["error"] + 1e-9, p)
            self.assertLess(p["error"], .2 * (p["hi"] - p["lo"]), p)
        return r

    @unittest.skipUnless(native.available(), "takes very long without the compiled code")
    def test_profile_of_two_bands(self):
        s = one()
        s.add_band("b")
        s.update({"te": 20002.3, "constants": {"excited": {"A": 1.5}}, "band": {"species": 2, "weight": .4}})
        noisy(s, 19990, 20013, 8001)
        self.fitted(s, (.4, 1.82, 12.0), bounds={("band", "weight"): (.1, 1.0),
                                                 ("excited", "A", "b1"): (1.81, 1.83),
                                                 ("params", "temperature"): (8.0, 16.0)})
        s.accept()
        s.select_band("b1")
        self.assertAlmostEqual(s.state["constants"]["excited"]["A"], 1.82, 3)
        with self.assertRaises(InputError):
            s.fit_profile({("band", "weight"): (.1, 1.), ("band", "weight", "b2"): (.1, 1.)})
        with self.assertRaises(InputError):
            s.fit_profile({("params", "doppler"): (.001, 1.), ("params", "doppler", "b2"): (.001, 1.)})

    @unittest.skipUnless(native.available(), "takes very long without the compiled code")
    def test_spin_weights(self):
        s = noisy(one(spin_1=3.0), 19990, 20010, 8001)
        self.fitted(s, (3.0,), bounds={("params", "spin_1"): (.2, 10.0)})
        n = len(s.model.spin_classes)
        with self.assertRaises(InputError):
            s.fit_profile({("params", f"spin_{k + 1}"): (.2, 10.0) for k in range(n)})

    @unittest.skipUnless(native.available(), "takes very long without the compiled code")
    def test_saturation_and_widths(self):
        s = one(saturation=3.0, lorentz_j=.001, jmax=10)
        noisy(s, 19992, 20008, 12001, noise=.001)
        self.fitted(s, (3.0, .001), bounds={("params", "saturation"): (.0, 10.0),
                                            ("params", "lorentz_j"): (.0, .004)})

    @unittest.skipUnless(native.available(), "takes very long without the compiled code")
    def test_dipole_of_the_second_state(self):
        s = one(model="coupled-states", mu_a=1.0)
        s.update({"constants": {"ground": {"states": 1}, "excited": {"states": 2, "dE": 4.0, "m2a": .5}}})
        noisy(s, 19985, 20015, 12001, noise=.001)
        self.fitted(s, (.5,), bounds={("excited", "m2a"): (.1, 1.5)})


class LineShapes(unittest.TestCase):
    def test_every_line_its_own_width(self):
        rng = np.random.default_rng(1)
        f, w, s = np.sort(rng.uniform(0, 20, 60)), rng.uniform(.01, .5, 60), rng.random(60)
        x = np.linspace(0, 20, 3001)
        sigma = .05 / np.sqrt(2 * np.log(2))
        want = (s[:, None] * voigt_profile(x - f[:, None], sigma, w[:, None])).sum(0)
        for usable in (True, False):
            with mock.patch.object(native, "available", (native.available if usable else lambda: False)):
                got = synthesize(0, x[1], len(x), f, s, .05, w)
            np.testing.assert_allclose(got, want, atol=3e-6 * want.max())

    def test_saturation(self):
        s = one()
        weak = s.simulate()
        s.update({"params": {"saturation": 2.0}})
        r = s.simulate()
        strength = weak.lines.intensity / r.lines.intensity
        G = strength ** 2 - 1
        # G is proportional to the line strength per M component of the lower level
        lv = weak.lower
        g = 2 * lv.J[weak.lines.lower] + 1
        kt = U.kt(12.0, "cm-1")
        f, e = weak.lines.freq, lv.energy[weak.lines.lower]
        per_line = weak.lines.intensity / (f * np.exp(-e / kt) * g)
        np.testing.assert_allclose(G / per_line, (G / per_line)[0], rtol=1e-8)
        np.testing.assert_allclose(s.spectrum().lorentz, .005 * strength, rtol=1e-9)
        # the height at the centre of a Lorentzian line drops by 1 + G
        np.testing.assert_allclose(r.lines.intensity / s.spectrum().lorentz * (1 + G),
                                   weak.lines.intensity / .005, rtol=1e-9)

    def test_batch_for_every_model(self):
        for name in list_models():
            m = get_model(name)
            g = np.array([c.default for c in m.constants], float)
            x = np.array([c.default if c.excited is None else c.excited for c in m.constants], float)
            for k, c in enumerate(m.constants):
                if c.kind == "dipole":
                    x[k] = .4
                if c.name == "states":
                    g[k], x[k] = 1, 2
            b = Batch(m, g, x, rotational=False, jmax=6, units="cm-1", cutoff=1e-4, x0=14900., dx=.05, n=4000,
                      spin_free=bool(getattr(m, "spin_classes", ())))
            row = np.concatenate([g, x, [15000., 20., .05, .02, .6, .9, 0 if name[0] == "l" else .3,
                                         .004, .0005, 2., 1., 2., .5, 3.]])[None]
            fast, ok, q = b.partitioned(row)
            b.native = None
            slow, ok2, q2 = b.partitioned(row)
            self.assertTrue(ok.all() and ok2.all() and fast.any(), name)
            np.testing.assert_allclose(fast, slow, atol=1e-9 * slow.max(), err_msg=name)
            np.testing.assert_allclose(q, q2, atol=1e-10)


class HighJ(unittest.TestCase):
    def test_beyond_150(self):
        s = one(model="linear-singlet", ground={"B": .05}, excited={"B": .049}, jmax=400, temperature=900.0)
        r = s.simulate()
        self.assertEqual(r.lower.J.max(), 400)
        self.assertFalse(r.warnings)

    def test_refused_if_it_does_not_fit(self):
        s = one()
        with mock.patch("specnu.sparse.policy.usable_ram", lambda: 50 << 20):
            s.update({"params": {"jmax": 300}})
            with self.assertRaisesRegex(simulate.SimulationError, r"J max \d+ would fit"):
                s.simulate()
        m = s.model
        levels = m.levels(s.constants("ground"), 60)
        size = sum(v.nbytes for v in levels.vectors)
        self.assertAlmostEqual(limits.needed(m, [s.constants("ground")], 60) / limits._PEAK / size, 1, 1)


if __name__ == "__main__":
    unittest.main()
