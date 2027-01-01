"""Fits to line intensities. The data come from specnu.core.simulate.line_list, which shares only the
models with the code under test, and for a linear molecule from the closed Hoenl-London expression."""
import math
import unittest

import numpy as np

from specnu.core import units as U
from specnu.core.simulate import line_list
from specnu.fit import FitCancelled, fit_lines
from specnu.intensityfit import fit_intensities
from specnu.models import get_model
from specnu.session import InputError

TOP = get_model("asymmetric-top")


def constants(model, **kw):
    return np.array([kw.get(c.name, c.default) for c in model.constants], float)


G = constants(TOP, A=1.2, B=0.25, C=0.21)
X = constants(TOP, A=1.17, B=0.247, C=0.206)
TE, T, MU = 950.0, 40.0, (0.6, 1.1, -0.4)


def simulate(model, ground, excited, mu, *, te=TE, temperature=T, jmax=30, cutoff=2e-2, spin=None,
             rot=False, units="cm-1"):
    """(quantum numbers of lower and upper, position, intensity) of every line."""
    lower = model.levels(ground, jmax)
    upper = lower if rot else model.levels(excited, jmax)
    d = model.dipole(mu, ground, ground if rot else excited) if hasattr(model, "dipole") else mu
    w = None if spin is None else np.asarray(spin)[model.spin_class(lower)]
    q = line_list(model, lower, upper, origin=0 if rot else te, temperature=temperature, dipole=d,
                  units=units, cutoff=cutoff, spin=w)
    return [(lower.qn[i].tolist(), upper.qn[k].tolist(), float(f), float(s))
            for i, k, f, s in zip(q.lower, q.upper, q.freq, q.intensity)]


def measured(lines, error=0.0, seed=0, step=1):
    rng = np.random.default_rng(seed)
    return [{"id": str(i), "lower": a, "upper": b, "observed": s * (1 + error * rng.normal()),
             "uncertainty": s * (error or 0.01)} for i, (a, b, _, s) in enumerate(lines[::step])]


def fit(data, vary, model=TOP, ground=G, excited=X, **kw):
    kw = dict(mode="electronic", te=TE, dipole=MU, temperature=T, jmax=30) | kw     # as simulate()
    return fit_intensities(model, constants={"ground": ground, "excited": excited},
                           intensities=data, vary=vary, **kw)


MOMENTS = [("params", "mu_a"), ("params", "mu_b"), ("params", "mu_c")]
TEMPERATURE, SCALE = ("params", "temperature"), ("band", "weight")


class Calculated(unittest.TestCase):
    def test_same_as_the_line_list(self):
        """Without a fit the calculated intensities are those of the simulation, for many models."""
        cases = {"asymmetric-top": {}, "asymmetric-top-s": {}, "linear-singlet": {}, "spin-rotation": {},
                 "symmetric-top": {}, "asymmetric-multiplet": {}, "asymmetric-top-quadrupole": {},
                 "coupled-states": {"m2a": 0.4}, "linear-polyad": {"w2": 0.3, "HW1": 1e-3, "HWQ": 1e-4},
                 "diatomic-morse": {}}
        for name, change in cases.items():
            m = get_model(name)
            ground = constants(m)
            excited = np.array([change.get(c.name, c.default if c.excited is None else c.excited)
                                for c in m.constants], float)
            lines = simulate(m, ground, excited, (0.5, 1.0, 0.3), jmax=8, temperature=5.0, cutoff=1e-3)
            self.assertGreater(len(lines), 5, name)
            res = fit(measured(lines, step=max(1, len(lines) // 40)), [SCALE], m, ground, excited,
                      dipole=(0.5, 1.0, 0.3), temperature=5.0, jmax=8)
            self.assertLess(max(abs(r["ratio"] - 1) for r in res.intensities), 1e-9, name)
            self.assertAlmostEqual(res.value("weight"), 1, 9, name)

    def test_units_spin_weights_and_rotational_spectra(self):
        spin = (1, 3, 3, 1)
        f = U.PER_WAVENUMBER["MHz"]
        lines = simulate(TOP, G * f, X, MU, rot=True, units="MHz", spin=spin)
        res = fit(measured(lines), [SCALE], ground=G * f, mode="rotational", units="MHz", spin=spin, jmax=30)
        self.assertLess(max(abs(r["ratio"] - 1) for r in res.intensities), 1e-9)

    def test_jmax_is_found(self):
        lines = simulate(TOP, G, X, MU, jmax=45)[:40]
        res = fit(measured(lines), [SCALE], jmax=None)
        self.assertGreater(res.jmax, 20)
        self.assertAlmostEqual(res.value("weight"), 1, 5)

    def test_linear_molecule_by_hand(self):
        """P and R lines of a Sigma-Sigma band: S = (8 pi^3/3hc) nu mu^2 |m| (e'' - e')/Q * F."""
        m = get_model("linear-singlet")
        c = constants(m, Lambda=0, B=1.9, D=0)
        kt, J = U.kt(200.0, "cm-1"), np.arange(80)
        Q = ((2 * J + 1) * np.exp(-1.9 * J * (J + 1) / kt)).sum()
        data = []
        for j in range(20):
            for k in (j - 1, j + 1):
                if k < 0:
                    continue
                mm = j + 1 if k > j else -j
                e0, nu = 1.9 * j * (j + 1), 2000 + 1.9 * (k * (k + 1) - j * (j + 1))
                s = U.LINE_STRENGTH * nu * 0.1 ** 2 * abs(mm) * (math.exp(-e0 / kt) - math.exp(-(e0 + nu) / kt)) / Q
                data.append({"id": f"{j}{k}", "lower": [j, 1], "upper": [k, 1], "uncertainty": 0.01 * s,
                             "observed": s * (1 + 0.004 * mm + 1e-4 * mm ** 2) ** 2})
        res = fit(data, [("params", "mu_a"), ("hw", "HW1"), ("hw", "HW2")], m, c, c, te=2000.0,
                  dipole=(0.2, 0, 0), temperature=200.0, jmax=79)
        for name, v in (("mu_a", 0.1), ("HW1", 0.004), ("HW2", 1e-4)):
            self.assertAlmostEqual(res.value(name) / v, 1, 7)


class Recovered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = simulate(TOP, G, X, MU)

    def test_dipoles_and_temperature(self):
        data = measured(self.lines, 0.03, step=3)
        res = fit(data, [*MOMENTS, TEMPERATURE], dipole=(1.0, 0.5, -1.0), temperature=70.0)
        self.assertTrue(res.converged, res.message)
        self.assertAlmostEqual(res.sigma, 1, delta=0.15)
        for p, true in zip(res.params, (*MU, T)):
            self.assertLess(abs(p["value"] - true), 4 * p["error"], p)
            self.assertLess(p["error"], 0.03 * abs(true))

    def test_relative_sign(self):
        """a- and b-type amplitudes never meet in an asymmetric top, so their relative sign has no effect."""
        data = measured(self.lines)
        res = fit(data, MOMENTS, dipole=(-0.5, 1.0, 0.5))
        self.assertAlmostEqual(res.value("mu_a"), -0.6, 6)
        self.assertAlmostEqual(res.value("mu_c"), 0.4, 6)

    def test_scale_and_dipoles_are_not_separable(self):
        res = fit(measured(self.lines), [*MOMENTS, SCALE], dipole=(0.5, 1, 0.5))
        self.assertTrue(any("Not determined" in w for w in res.warnings))
        self.assertTrue(all(p["error"] is None for p in res.params))
        ratio = fit(measured(self.lines), [MOMENTS[0], MOMENTS[2], SCALE], dipole=(0.5, 1, -0.5))
        self.assertAlmostEqual(ratio.value("mu_a"), MU[0] / MU[1], 6)
        self.assertAlmostEqual(ratio.value("weight"), MU[1] ** 2, 6)
        zero = fit(measured(self.lines), MOMENTS, dipole=(0.5, 1, 0))
        self.assertTrue(any("starts at 0" in w for w in zero.warnings))

    def test_pulls(self):
        keys, pulls, chisq = [*MOMENTS, TEMPERATURE], [], []
        for seed in range(60):
            res = fit(measured(self.lines, 0.03, seed + 1, step=12), keys, scale_errors=False)
            pulls.append([(p["value"] - t) / p["error"] for p, t in zip(res.params, (*MU, T))])
            chisq.append(res.chisq / res.dof)
        pulls = np.array(pulls)
        self.assertLess(np.abs(pulls.mean(0)).max(), 4 / math.sqrt(60))
        self.assertLess(np.abs(pulls.std(0) - 1).max(), 4 / math.sqrt(120))
        self.assertLess(abs(np.mean(chisq) - 1), 4 * math.sqrt(2 / res.dof / 60))

    def test_blends_add(self):
        data = measured(self.lines)
        total = data[3]["observed"] + data[8]["observed"]
        for i in (3, 8):
            data[i] |= {"observed": total, "blend": "x", "uncertainty": 0.01 * total}
        res = fit(data, MOMENTS, dipole=(0.5, 1, -0.5))
        self.assertEqual(len(res.intensities), len(data) - 1)
        self.assertLess(res.sigma, 1e-6)

    def test_moments_of_the_model(self):
        m = get_model("linear-polyad")
        ground = constants(m)
        x = constants(m) * 1.0
        names = [c.name for c in m.constants]
        for k, v in (("w2", 0.3), ("HW1", 2e-3), ("HWQ", 1e-4)):
            x[names.index(k)] = v
        x0 = x.copy()
        x0[[names.index(k) for k in ("w2", "HW1", "HWQ")]] = 0.1, 0, 0
        lines = simulate(m, ground, x, (0.3, 0.2, 0), jmax=25, cutoff=1e-3)
        res = fit(measured(lines), [("excited", "w2"), ("excited", "HW1"), ("excited", "HWQ"), MOMENTS[0]],
                  m, ground, x0, dipole=(0.25, 0.2, 0), jmax=25)
        fitted = {p["name"]: p for p in res.params}
        self.assertLess(res.sigma, 1e-5)
        self.assertAlmostEqual(fitted["HW1"]["value"], 2e-3, 7)
        self.assertAlmostEqual(fitted["mu_a"]["value"], 0.3, 7)


class Joint(unittest.TestCase):
    """Line positions and intensities in one fit."""

    def test_positions_and_intensities(self):
        lines = simulate(TOP, G, X, MU, cutoff=0.05)[::4]
        rng = np.random.default_rng(4)
        positions = [{"id": str(i), "lower": a, "upper": b, "uncertainty": 1e-4,
                      "observed": f + 1e-4 * rng.normal()} for i, (a, b, f, _) in enumerate(lines)]
        keys = [("te", "te")] + [("excited", n) for n in "ABC"]
        start = X * 1.0002
        res = fit(measured(lines, 0.03), [*keys, *MOMENTS, TEMPERATURE], excited=start,
                  assignments=positions, dipole=(0.5, 1, -0.5), temperature=50.0)
        alone = fit_lines(TOP, mode="electronic", te=TE, constants={"ground": G, "excited": start},
                          vary=keys, assignments=positions)
        self.assertTrue(res.converged)
        self.assertAlmostEqual(res.sigma, 1, delta=0.2)
        self.assertEqual((len(res.positions), len(res.intensities)), (len(lines), len(lines)))
        for p, q, t in zip(res.params, alone.params, (TE, *X[:3])):
            self.assertLess(abs(p["value"] - t), 4 * p["error"])
            self.assertLess(abs(p["value"] - q["value"]), q["error"])   # intensities add little here
        for p, t in zip(res.params[4:], (*MU, T)):
            self.assertLess(abs(p["value"] - t), 4 * p["error"])

    def test_intensities_determine_a_mixing_constant(self):
        """Precise intensities with poor positions: B' follows from the derivatives of the intensities."""
        lines = simulate(TOP, G, X, MU, cutoff=0.05)[::5]
        positions = [{"id": str(i), "lower": a, "upper": b, "uncertainty": 1.0, "observed": f}
                     for i, (a, b, f, _) in enumerate(lines)]
        res = fit(measured(lines, 1e-4), [("excited", "B")], excited=X + 0.001 * np.eye(15)[1],
                  assignments=positions)
        alone = fit_lines(TOP, mode="electronic", te=TE, constants={"ground": G, "excited": X},
                          vary=[("excited", "B")], assignments=positions, scale_errors=False)
        self.assertLess(abs(res.params[0]["value"] - X[1]), 4 * res.params[0]["error"])
        self.assertLess(res.params[0]["error"], 0.1 * alone.params[0]["error"])


class Errors(unittest.TestCase):
    def test_messages(self):
        data = measured(simulate(TOP, G, X, MU, cutoff=0.2))
        for text, kw in (("moves the lines", dict(vary=[("excited", "A")])),
                         ("cannot be fitted", dict(vary=[("params", "jmax")])),
                         ("at least one parameter", dict(vary=[])),
                         ("greater than 0 K", dict(vary=[SCALE], temperature=0)),
                         ("no calculated intensity", dict(vary=[SCALE], dipole=(0, 0, 1))),
                         ("Unknown option", dict(vary=[SCALE], robust="huber"))):
            with self.subTest(text), self.assertRaisesRegex(InputError, text):
                fit(data, **kw)
        with self.assertRaisesRegex(InputError, "same observed"):
            fit([data[0] | {"blend": 1}, data[1] | {"blend": 1}], [SCALE])
        with self.assertRaises(FitCancelled):
            fit(data, [SCALE], cancel=lambda: True)


if __name__ == "__main__":
    unittest.main()
