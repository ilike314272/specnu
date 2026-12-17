"""Following levels through crossings, and nuclear-spin weights."""
import unittest

import numpy as np

import specnu
from specnu.core.tracking import follow
from specnu.fit import fit_lines
from specnu.models import get_model, list_models
from specnu.session import InputError

m = get_model("coupled-states")
NAMES = [c.name for c in m.constants]


def constants(**kw):
    c = dict(states=2, A=5.2, B=1.1, C=.9, dE=10.0, aa=-30.0, Ga=.6, eaa=-.2)
    c |= kw
    return np.array([c.get(n, 0.0) for n in NAMES])


class Tracking(unittest.TestCase):
    def test_follow_through_a_crossing(self):
        """Tracked levels move with the slope of their energy; labels jump."""
        path = [m.levels(constants(aa=a), 8) for a in np.linspace(-30, -55, 251)]
        index = np.arange(len(path[0]))
        worst, at = 0.0, index
        for old, new in zip(path, path[1:]):
            slope = m.derivatives(old, at)[:, NAMES.index("aa")]
            now, share = follow(old, new, at)
            self.assertEqual(len(set(now.tolist())), len(now))
            error = np.abs(new.energy[now] - old.energy[at] + .1 * slope)
            worst = max(worst, error[share > .95].max())
            self.assertLess((share < .95).mean(), .1)
            self.assertGreater(share.min(), .4)     # 1/2 right at a crossing
            at = now
        self.assertLess(worst, 2e-2)
        moved = (path[0].qn != path[-1].qn[at]).any(1)
        self.assertGreater(moved.sum(), 5)
        self.assertLess(moved.mean(), .7)

    def test_same_levels(self):
        for name in list_models():
            k = get_model(name)
            c = np.array([x.default for x in k.constants])
            a, b = k.levels(c, 5), k.levels(c * (1 + 1e-9 * (np.arange(len(c)) > 2)), 5)
            i, share = follow(a, b, np.arange(len(a)))
            np.testing.assert_array_equal(i, np.arange(len(a)), name)
            self.assertGreater(share.min(), 1 - 1e-6)
        with self.assertRaises(ValueError):
            follow(k.levels(c, 4), k.levels(c, 5), [0])

    def test_fit_keeps_the_states(self):
        truth, start = constants(aa=-33.), constants()
        upper = constants(states=1, A=5.0, aa=0, Ga=0, dE=0)
        path = [m.levels(constants(aa=a), 5) for a in np.linspace(-30, -33, 61)]
        at = np.arange(len(path[0]))
        for old, new in zip(path, path[1:]):
            at = follow(old, new, at)[0]
        up = m.levels(upper, 5)
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(at))[:60]
        lines = [{"id": str(i), "lower": path[0].qn[i].tolist(), "upper": up.qn[k].tolist(),
                  "observed": 15000 + up.energy[k] - path[-1].energy[at[i]]}
                 for i in pick for k in [int(rng.integers(len(up)))]]
        kw = dict(mode="electronic", te=15000., constants={"ground": start, "excited": upper},
                  vary=[("ground", "aa"), ("ground", "dE"), ("te", "te")], assignments=lines)
        self.assertTrue(any((path[0].qn[i] != path[-1].qn[at[i]]).any() for i in pick))
        fit = fit_lines(m, **kw)
        self.assertLess(fit.rms, 1e-7)
        self.assertAlmostEqual(fit.params[0]["value"], truth[NAMES.index("aa")], 5)
        for i in pick:
            new = fit.relabel.get(str(i), {"lower": path[0].qn[i].tolist()})["lower"]
            self.assertEqual(new, path[-1].qn[at[i]].tolist())
        self.assertGreater(fit_lines(m, **kw, tracking="label").rms, 1e-3)
        with self.assertRaises(InputError):
            fit_lines(m, **kw, tracking="guess")

    def test_accept_renames_the_levels(self):
        s = specnu.Session("coupled-states")
        s.update({"params": {"jmax": 5}, "te": 15000.0, "constants": {
            "ground": dict(zip(NAMES, map(float, constants()))),
            "excited": dict(zip(NAMES, map(float, constants(states=1, A=5.0, aa=0, Ga=0, dE=0))))}})
        r = s.simulate()
        rng = np.random.default_rng(1)
        for i in rng.permutation(len(r.lines))[:25]:
            q = s.line(int(i))
            s.assign(q["lower"], q["upper"], q["freq"])
        s.update({"vary": {"ground": ["aa"], "te": True}})
        fit = s.fit()
        a = s.assignments()[0]
        other = next(q for q in r.lower.qn.tolist() if q != a["lower"])
        fit.relabel[a["id"]] = {"lower": other, "upper": a["upper"]}
        s.accept()
        self.assertEqual(s.assignments()[0]["lower"], other)


class SpinWeights(unittest.TestCase):
    def test_intensities(self):
        s = specnu.Session()
        s.update({"params": {"mu_b": 1.0, "cutoff": 0.0, "jmax": 6, "temperature": 5}})
        r = s.simulate()
        s.update({"params": {"spin_1": 3.0, "spin_2": 1.0, "spin_3": 1.0, "spin_4": 3.0}})
        w = s.simulate()
        odd = r.lower.qn[r.lines.lower][:, 1:].sum(1) % 2       # Ka + Kc, kept by the b axis
        ratio = w.lines.intensity / r.lines.intensity
        np.testing.assert_array_equal(w.lines.freq, r.lines.freq)
        self.assertAlmostEqual(ratio[odd == 0][0] / ratio[odd == 1][0], 3, 10)
        self.assertLess(np.ptp(ratio[odd == 0]), 1e-9)
        # for a b-type spectrum both levels of a line belong to one class
        up = r.upper.qn[r.lines.upper][:, 1:].sum(1) % 2
        np.testing.assert_array_equal(odd, up)

    def test_missing_lines_and_checks(self):
        s = specnu.Session()
        s.update({"params": {"spin_3": 0.0, "spin_4": 0.0}})
        r = s.simulate()
        self.assertTrue((r.lower.qn[r.lines.lower][:, 1] % 2 == 0).all())
        with self.assertRaises(InputError):
            s.update({"params": {"spin_1": 0.0, "spin_2": 0.0}})
        s.update({"model": "spin-rotation"})
        self.assertEqual(s.state["params"]["spin_3"], 0)
        s.update({"model": "linear-doublet"})
        self.assertEqual(s.state["params"]["spin_3"], 1)

    def test_parity_of_linear_levels(self):
        """Electric dipole lines join levels of opposite parity."""
        s = specnu.Session("linear-doublet")
        s.update({"params": {"mu_a": 1.0, "mu_b": 1.0, "jmax": 6, "cutoff": 0.0}})
        r, k = s.simulate(), s.model
        lo, up = k.spin_class(r.lower)[r.lines.lower], k.spin_class(r.upper)[r.lines.upper]
        self.assertGreater(len(lo), 20)
        self.assertTrue((lo != up).all())


if __name__ == "__main__":
    unittest.main()
