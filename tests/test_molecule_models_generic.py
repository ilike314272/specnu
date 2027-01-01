"""The checks that test_bands, test_native_physics and test_tracking run on every model with its default
constants, for the models with several states or an open shell with their interactions switched on."""
import unittest
from unittest import mock

import numpy as np

from specnu import native
from specnu.core import simulate
from specnu.core.batch import Batch
from specnu.models import get_model
from specnu.session import Session

#: model: (lower state, upper state, dipole, upper constants to fit); constants that are not given are 0
CASES = {
    "asymmetric-top-polyad": (
        {"states": 1, "A1": 2.0, "B1": .5, "C1": .4},
        {"states": 2, "A1": 2.1, "B1": .48, "C1": .39, "A2": 1.9, "B2": .49, "C2": .41, "G2": 3.0, "sym2": 3, "Gc12": .2,
         "Fab12": .01, "m2a": .4}, (.1, .6, .2), ("G2", "Gc12")),
    "linear-hyperfine-open": (
        {"mult": 2, "2I": 2, "B": 1.3, "gamma": .05, "bF": .02, "c": .03, "eQq0": -.01},
        {"mult": 2, "2I": 2, "Lambda": 1, "B": 1.2, "Aso": 8.0, "p": .1, "q": .02, "a": .03, "d": .04, "eQq2": .02},
        (.3, .7, 0.0), ("a", "d")),
    "asymmetric-top-radical-hyperfine": (
        {"mult": 2, "2I": 1, "A": 2.0, "B": .5, "C": .4, "eaa": -.1, "ebb": .02, "aF": .03, "Tbb-cc": .02},
        {"mult": 2, "2I": 1, "A": 2.1, "B": .48, "C": .39, "eaa": .05, "ecc": .01, "aF": -.02, "Taa": .05, "Tbb-cc": .02},
        (.1, .6, .2), ("aF", "Taa")),
    "linear-multiplet-m1": (
        {"mult": 3, "minus": 1, "B": 1.44, "lambda": 2.0, "gamma": -.01},
        {"mult": 3, "minus": 1, "B": 1.3, "lambda": 1.8, "gamma": -.02}, (1.0, 0.0, 0.0), ("B", "lambda")),
    "atom": (
        {"terms": 2, "2I": 3, "L1": 1, "mult1": 3, "A1": 3.0, "L2": 2, "mult2": 3, "E2": 30.0, "A2": 2.0, "a1_2": .1},
        {"terms": 2, "2I": 3, "L1": 1, "mult1": 3, "odd1": 1, "A1": 5.0, "L2": 2, "mult2": 3, "odd2": 1, "E2": 60.0, "A2": 4.0,
         "a1_2": .2, "b1_3": .1, "a2_2": .15, "m2": .5}, (0.0, .7, 0.0), ("A1", "E2", "a1_2")),
    "atom-field": (
        {"2I": 1, "mult1": 3, "L1": 1, "A1": 3.0, "gB_L": .9, "gB_S": 1.8, "polarisation": 2},
        {"2I": 1, "mult1": 3, "L1": 1, "odd1": 1, "A1": 5.0, "a1_2": .2, "gB_L": .9, "gB_S": 1.8}, (0.0, .7, 0.0),
        ("A1", "gB_L")),
    "linear-coupled": (
        {"states": 1, "mult1": 2, "B1": 1.3, "gamma1": .02},
        {"states": 2, "mult1": 2, "mult2": 2, "Lambda1": 1, "B1": 1.2, "B2": 1.25, "Aso1": -8.0, "T2": 15.0, "SO12": 3.0,
         "LU12": 1.5, "m2": .5}, (.2, .7, 0.0), ("T2", "SO12")),
}


def constants(m, kw):
    names = [c.name for c in m.constants]
    c = np.array([k.default if k.kind == "count" else 0.0 for k in m.constants], float)
    for k, v in kw.items():
        c[names.index(k)] = v
    return c


class Contract(unittest.TestCase):
    def test_compiled_and_numpy_code(self):
        for name, (lo, up, mu, _) in CASES.items():
            m = get_model(name)
            g, x = constants(m, lo), constants(m, up)
            L, U = m.levels(g, 7), m.levels(x, 7)
            d = m.dipole(mu, g, x) if hasattr(m, "dipole") else mu
            out = []
            for use in (False, native.available()):
                with mock.patch.object(native, "available", lambda use=use: use):
                    V = m.levels(x, 7)
                    np.testing.assert_allclose(V.energy, U.energy, atol=1e-10)
                    np.testing.assert_array_equal(V.qn, U.qn)
                    out.append(simulate.line_list(m, L, U, origin=500.0, dipole=d, temperature=15.0, units="cm-1",
                                                  cutoff=1e-5))
            self.assertGreater(len(out[0]), 50, name)
            np.testing.assert_array_equal(out[0].freq, out[1].freq)
            np.testing.assert_allclose(out[0].intensity, out[1].intensity, rtol=1e-9)

    def test_batch(self):
        """The compiled batch of the whole-spectrum fit gives the spectra of the ordinary way."""
        for name, (lo, up, mu, _) in CASES.items():
            m = get_model(name)
            g, x = constants(m, lo), constants(m, up)
            b = Batch(m, g, x, rotational=False, jmax=5, units="cm-1", cutoff=1e-4, x0=14960., dx=.04, n=2000,
                      spin_free=bool(getattr(m, "spin_classes", ())))
            if native.available() and not getattr(m, "m_resolved", False):
                self.assertIsNotNone(b.native, name)
            rows = []
            for s in (1.0, 1.02):
                energy = np.array([s if c.kind != "count" else 1.0 for c in m.constants])
                rows.append(np.concatenate([g * energy, x * energy, [15000., 20., .05, .02, *mu, .004, .0005, 2., 1., 2.,
                                                                     .5, 3.]]))
            fast, ok, q = b.partitioned(np.array(rows))
            b.native = None
            slow, ok2, q2 = b.partitioned(np.array(rows))
            self.assertTrue(ok.all() and ok2.all() and fast.any(), name)
            np.testing.assert_allclose(fast, slow, atol=1e-8 * slow.max(), err_msg=name)
            np.testing.assert_allclose(q, q2, atol=1e-10)

    def test_fit_in_a_session(self):
        """A line-position fit finds the constants from which the lines were made."""
        for name, (lo, up, mu, fitted) in CASES.items():
            m = get_model(name)
            s = Session(name)
            sides = {"ground": constants(m, lo), "excited": constants(m, up)}
            names = [c.name for c in m.constants]
            s.update({"units": "cm-1", "mode": "electronic", "te": 15000.0,
                      "constants": {k: dict(zip(names, map(float, v))) for k, v in sides.items()},
                      "params": {"jmax": 6, "temperature": 20.0, "mu_a": mu[0], "mu_b": mu[1], "mu_c": mu[2],
                                 "cutoff": 1e-3}})
            r = s.simulate()
            strongest = np.argsort(-r.lines.intensity)
            for i in strongest[:: max(1, len(strongest) // 60)][:60]:
                q = s.line(int(i))
                s.assign(q["lower"], q["upper"], q["freq"])
            wrong = {n: float(sides["excited"][names.index(n)]) * 1.01 for n in fitted}
            s.update({"constants": {"excited": wrong}, "vary": {"excited": list(wrong), "te": True}})
            fit = s.fit()
            self.assertLess(fit.rms, 1e-7, name)
            for p in fit.params:
                want = 15000.0 if p["name"] == "te" else sides["excited"][names.index(p["name"])]
                self.assertAlmostEqual(p["value"], want, 5, f"{name} {p['name']}")


if __name__ == "__main__":
    unittest.main()
