"""Energies of levels as free parameters, against a dense linear least-squares solution."""
import math
import unittest

import numpy as np

from specnu import stats
from specnu.fit import fit_lines
from specnu.models import get_model
from specnu.session import InputError, Session
from specnu.termvalues import fit_term_values
from tests.test_fit_observables import B, D, LIN, TE, TOP, band, energy, lin, perturbed

C = {"ground": lin(1.92, 6e-6), "excited": lin(1.905)}
VARY = [("ground", "B"), ("ground", "D")]


def dense(lines, constants=False, reference=("ground", (0, 1))):
    """(keys, linear_fit) with a column for every level; `constants` replaces the ground levels by B, D."""
    keys = list(dict.fromkeys([("excited", tuple(a["upper"])) for a in lines]))
    if not constants:
        keys += [k for k in dict.fromkeys(("ground", tuple(a["lower"])) for a in lines) if k != reference]
    A = np.zeros((len(lines), len(keys) + 2 * constants))
    for i, a in enumerate(lines):
        A[i, keys.index(("excited", tuple(a["upper"])))] = 1
        x = a["lower"][0] * (a["lower"][0] + 1.0)
        if constants:
            A[i, -2:] = -x, x * x
        elif ("ground", tuple(a["lower"])) != reference:
            A[i, keys.index(("ground", tuple(a["lower"])))] = -1
    return keys, stats.linear_fit(A, [a["observed"] for a in lines], [a["uncertainty"] for a in lines])


class OneState(unittest.TestCase):
    def test_joint_with_constants(self):
        lines = band(15, q_branch=True)
        out = fit_term_values(LIN, te=TE, constants=C, assignments=lines, vary=VARY)
        keys, ref = dense(lines, constants=True)
        at = {k: i for i, k in enumerate(keys)}
        order = [at[r["state"], tuple(r["qn"])] for r in out.levels]
        np.testing.assert_allclose([r["energy"] for r in out.levels], ref["values"][order], rtol=1e-11)
        np.testing.assert_allclose(out.covariance, ref["covariance"][np.ix_(order, order)], rtol=1e-5,
                                   atol=1e-14)
        np.testing.assert_allclose([p["value"] for p in out.fit.params], ref["values"][-2:], rtol=1e-8)
        np.testing.assert_allclose([p["error"] for p in out.fit.params], ref["errors"][-2:], rtol=1e-6)
        np.testing.assert_allclose([r["leverage"] for r in out.lines], ref["leverage"], atol=1e-7)
        np.testing.assert_allclose([r["residual"] for r in out.lines], ref["residuals"], atol=1e-9)
        self.assertEqual(out.dof, ref["dof"])
        self.assertAlmostEqual(out.chisq / ref["chisq"], 1, 6)
        self.assertAlmostEqual(out.sigma / out.fit.sigma, 1, 6)

    def test_perturbation_is_seen(self):
        lines = band(20)
        out = fit_term_values(LIN, te=TE, constants={"ground": lin(), "excited": lin(1.905)}, assignments=lines)
        for r in out.levels:
            J = r["qn"][0]
            self.assertLess(abs(r["energy"] - perturbed(J)), 5 * r["error"] + 1e-12)
            self.assertAlmostEqual(r["difference"], perturbed(J) - TE - energy(J, 1.905, D), delta=2e-3)
        self.assertAlmostEqual(max(abs(r["difference"]) for r in out.levels), 0.4, delta=2e-3)

    def test_lower_levels(self):
        lines = band(12, upper=lambda j: TE + energy(j, 1.905, D))
        out = fit_term_values(LIN, te=TE, constants=C, assignments=lines, state="ground", vary=[("excited", "B")])
        for r in out.levels:
            self.assertLess(abs(r["energy"] - energy(r["qn"][0])), 5 * r["error"])

    def test_pulls(self):
        pulls = []
        for seed in range(80):
            out = fit_term_values(LIN, te=TE, constants=C, assignments=band(10, seed=seed), vary=VARY,
                                  scale_errors=False)
            pulls += [(r["energy"] - perturbed(r["qn"][0])) / r["error"] for r in out.levels]
        self.assertLess(abs(np.std(pulls) - 1), 0.1)
        self.assertLess(abs((np.abs(pulls) < 1).mean() - 0.683), 0.06)

    def test_levels_feed_a_line_fit(self):
        """Fitting the term values gives the constants of the direct fit."""
        lines = band(20, upper=lambda j: TE + energy(j, 1.905))
        ground = {"ground": lin(), "excited": lin(1.9)}
        out = fit_term_values(LIN, te=TE, constants=ground, assignments=lines)
        keys = [("te", "te"), ("excited", "B"), ("excited", "D")]
        kw = dict(mode="electronic", te=TE, constants=ground, vary=keys, scale_errors=False)
        two, one = fit_lines(LIN, assignments=fit_term_values(
            LIN, te=TE, constants=ground, assignments=lines, scale_errors=False).observations(), **kw), \
            fit_lines(LIN, assignments=lines, **kw)
        for p, q in zip(two.params, one.params):
            self.assertAlmostEqual((p["value"] - q["value"]) / q["error"], 0, 4)
            self.assertAlmostEqual(p["error"] / q["error"], 1, 6)
        self.assertEqual(len(out.observations(min_lines=2)), 19)     # not J = 0, 20, 21


class BothStates(unittest.TestCase):
    def test_against_dense_solution(self):
        lines = band(14, q_branch=True)
        out = fit_term_values(LIN, te=TE, constants=C, assignments=lines, state="both")
        keys, ref = dense(lines)
        self.assertEqual(out.components, 1)
        for r in out.levels:
            k = (r["state"], tuple(r["qn"]))
            if r["reference"]:
                self.assertEqual((k, r["energy"], r["error"]), (("ground", (0, 1)), 0.0, 0.0))
                continue
            i = keys.index(k)
            self.assertAlmostEqual(r["energy"], ref["values"][i], 8)
            self.assertAlmostEqual(r["error"] / ref["errors"][i], 1, 6)
        self.assertAlmostEqual(out.chisq / ref["chisq"], 1, 6)
        self.assertEqual(out.dof, ref["dof"])
        np.testing.assert_allclose([r["leverage"] for r in out.lines], ref["leverage"], atol=1e-8)

    def test_separate_parts_and_references(self):
        """P and R lines alone join levels of even J'' with odd J' and the reverse: two parts."""
        lines = band(8)
        out = fit_term_values(LIN, te=TE, constants=C, assignments=lines, state="both",
                              references=[("ground", (2, 1))])
        self.assertEqual(out.components, 2)
        held = {tuple(r["qn"]) for r in out.levels if r["reference"]}
        self.assertEqual(held, {(2, 1), (1, 1)})
        self.assertAlmostEqual(out.energy((2, 1), "ground"), energy(2, 1.92, 6e-6), 12)

    def test_rotational(self):
        g = np.array([5.6, 1.45, 1.157] + [0] * 12)
        lv = TOP.levels(g, 6)
        rng, lines = np.random.default_rng(0), []
        q = lv.qn.tolist()
        for i in range(len(lv)):
            for k in range(len(lv)):
                if lv.energy[k] > lv.energy[i] and abs(q[i][0] - q[k][0]) <= 1 and (q[i][1] - q[k][1]) % 2 \
                        and (q[i][2] - q[k][2]) % 2 and abs(q[i][1] - q[k][1]) == 1:
                    lines.append({"id": f"{i}-{k}", "lower": q[i], "upper": q[k], "uncertainty": 1e-4,
                                  "observed": lv.energy[k] - lv.energy[i] + 1e-4 * rng.normal()})
        out = fit_term_values(TOP, mode="rotational", constants={"ground": g}, assignments=lines, state="both")
        self.assertEqual(out.components, 2)             # two nuclear-spin species
        pull = [r["difference"] / r["error"] for r in out.levels if not r["reference"]]
        self.assertLess(np.abs(pull).max(), 4.5)
        self.assertAlmostEqual(out.sigma, 1, delta=0.2)


class InTheApp(unittest.TestCase):
    def test_session(self):
        s = Session("linear-singlet")
        s.update({"te": TE, "constants": {"ground": {"B": B, "D": D}, "excited": {"B": 1.905, "Lambda": 0}},
                  "vary": {"ground": ["B"], "excited": ["B"], "te": True}, "params": {"temperature": 300.0, "jmax": 25}})
        for a in band(20):
            s.assign(a["lower"], a["upper"], a["observed"], uncertainty=a["uncertainty"])
        out = s.term_values()
        self.assertEqual([p["name"] for p in out.fit.params], ["B"])
        for r in out.levels:
            self.assertLess(abs(r["energy"] - perturbed(r["qn"][0])), 0.01)
        self.assertEqual(s.term_values("both").components, 2)


class Messages(unittest.TestCase):
    def test_errors_and_edge_cases(self):
        lines = band(5)
        for text, kw in (("Only constants of the ground", dict(vary=[("excited", "B")])),
                         ("Te is not", dict(state="ground", vary=[("te", "te")])),
                         ("no constants", dict(state="both", vary=VARY)),
                         ("Use both", dict(mode="rotational")),
                         ("reference", dict(state="both", references=[("ground", (40, 1))]))):
            with self.subTest(text), self.assertRaisesRegex(InputError, text):
                fit_term_values(LIN, te=TE, constants=C, assignments=lines, **kw)
        blend = [dict(a) for a in lines]
        blend[0]["blend"] = blend[1]["blend"] = "x"
        out = fit_term_values(LIN, te=TE, constants=C, assignments=blend)
        self.assertEqual(out.skipped, [lines[0]["id"], lines[1]["id"]])
        single = fit_term_values(LIN, te=TE, constants=C, assignments=lines[:1])
        self.assertEqual((single.dof, single.sigma, single.levels[0]["n_lines"]), (0, None, 1))
        self.assertAlmostEqual(single.levels[0]["error"], lines[0]["uncertainty"])
        self.assertTrue(math.isnan(single.lines[0]["studentised"]))
        single.to_dict(True)


if __name__ == "__main__":
    unittest.main()
