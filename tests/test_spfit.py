"""Parameter files of SPFIT and SPCAT, and observations as CSV."""
import unittest

import numpy as np

from specnu import linelists, spfit
from specnu.fit import fit_lines
from specnu.models import get_model
from specnu.server import _export_catalogue
from specnu.session import InputError, Session

# The published ground-state constants of cyclopentadiene as used in the SPFIT tutorial of the
# University of Cologne, in the III^l representation (z = c, x = b, y = a).
CYCLOPENTADIENE = """c-C5H6
    8 3510   10    0     0.0000E+00     1.0000E+01    -1.0000E+00 1.0000000000
s     1  -1   0   80    0    2    7    9       0   -1 0
        10000   8.426108830069525E+03 1.00000000E+37 /A
        20000   8.225640353653858E+03 1.00000000E+37 /B
        30000   4.271437289845152E+03 1.00000000E+37 /C
          200  -2.692727318837336E-03 1.00000000E+37 /-DJ
         1100   4.059604568020397E-03 1.00000000E+37 /-DJK
         2000  -1.682728070664547E-03 1.00000000E+37 /-DK
        40100  -4.221893683527950E-05 1.00000000E+37 /d1
        50000  -6.011886308978298E-07 1.00000000E+37 /d2
"""
# A few low-J lines of the entry 066520 of the Cologne Database for Molecular Spectroscopy, in MHz.
CDMS = [((1, 1, 0), (1, 0, 1), 4154.6653), ((5, 5, 0), (5, 4, 1), 5759.8044), ((9, 8, 1), (9, 7, 2), 10154.7634),
        ((1, 1, 1), (0, 0, 0), 12697.5420), ((5, 3, 2), (5, 2, 3), 20085.1031),
        ((10, 7, 3), (10, 6, 4), 28010.2602), ((8, 2, 7), (7, 1, 6), 80501.5394)]

CASES = {
    "asymmetric-top": dict(A=5200.1, B=1450.3, C=1160.2, DJ=1e-3, DJK=-2e-2, DK=0.3, dJ=2e-4, dK=1e-2, HJ=1e-9,
                           HJK=2e-8, HKJ=-3e-7, HK=1e-6, hJ=4e-10, hJK=5e-9, hK=6e-7),
    "asymmetric-top-s": dict(A=5200.1, B=1450.3, C=1160.2, DJ=1e-3, DJK=-2e-2, DK=0.3, d1=-2e-4, d2=-1e-5,
                             HJ=1e-9, HJK=2e-8, HKJ=-3e-7, HK=1e-6, h1=4e-10, h2=5e-11, h3=6e-12),
    "asymmetric-top-quadrupole": {"A": 5200.1, "B": 1450.3, "C": 1160.2, "DJ": 1e-3, "chi_aa": -4.2,
                                  "chi_bb-cc": 0.7, "2I": 3},
    "spin-rotation": dict(A=52000.1, B=14500.3, C=11600.2, DJ=1e-3, eaa=-300, ebb=-20, ecc=4, eab=11),
    "symmetric-top": dict(A=5200.1, B=1450.3, DJ=1e-3, DJK=-2e-2, DK=0.3, HJ=1e-9, HJK=2e-8, HKJ=-3e-7, HK=1e-6),
    "linear-singlet": dict(B=6081.49, D=1.3e-3, H=1e-9),
    "linear-doublet": dict(B=6081.49, D=1.3e-3, H=1e-9, gamma=-12.0),
}


def constants(model, **values):
    return np.array([values.get(c.name, 0.0) for c in get_model(model).constants], float)


class RoundTrip(unittest.TestCase):
    def test_every_model(self):
        for model, values in CASES.items():
            with self.subTest(model):
                c = constants(model, **values)
                vary = [("ground", n) for n in values if n != "2I"]
                text = spfit.write_par(spfit.from_constants(model, c, vary=vary[:3], title="test"))
                out = spfit.to_constants(spfit.read_par(text))
                self.assertEqual(out.model, model)
                np.testing.assert_allclose(out.constants, c, rtol=1e-14)
                self.assertEqual(set(out.vary) - {"B", "A"}, {n for _, n in vary[:3]} - {"B", "A"})
                self.assertEqual(spfit.write_par(spfit.read_par(text)), text)

    def test_two_states_units_and_energy(self):
        g, x = constants("asymmetric-top", A=5.6, B=1.45, C=1.15, DK=1e-4), constants("asymmetric-top", A=5.5, B=1.4, C=1.1)
        text = spfit.write_par(spfit.from_constants("asymmetric-top", g, x, te=2100.5, units="cm-1",
                                                    vary=[("excited", "A"), ("te", "te")]))
        self.assertIn(f"{2100.5 * 29979.2458:.11E}"[:10], text)
        for state, c, e, vary in ((0, g, 0, []), (1, x, 2100.5, ["A"])):
            out = spfit.to_constants(spfit.read_par(text), state=state, units="cm-1")
            np.testing.assert_allclose(out.constants, c, rtol=1e-14)
            self.assertAlmostEqual(out.energy, e, 9)
            self.assertEqual(out.vary, vary)

    def test_var_file_from_a_fit(self):
        """The errors of a fit arrive in the .var file and come back from it."""
        m, c = get_model("linear-singlet"), constants("linear-singlet", B=5000, D=1e-3)
        rng = np.random.default_rng(0)
        lines = [{"id": j, "lower": [j, 1], "upper": [j + 1, 1], "uncertainty": 0.01,
                  "observed": 2 * 5000 * (j + 1) - 4e-3 * (j + 1) ** 3 + 0.01 * rng.normal()} for j in range(20)]
        res = fit_lines(m, mode="rotational", te=0, constants={"ground": c, "excited": c}, assignments=lines,
                        vary=[("ground", "B"), ("ground", "D")])
        errors = {(p["state"], p["name"]): p["error"] for p in res.params}
        out = spfit.to_constants(spfit.read_par(spfit.write_par(
            spfit.from_constants("linear-singlet", c, errors=errors))))
        for p in res.params:
            self.assertAlmostEqual(out.errors[p["name"]] / p["error"], 1, 7)
        text = spfit.write_par({"options": [{}], "parameters": [{"id": 100, "value": 1.0}], "cholesky": [1.0] * 10})
        self.assertEqual(spfit.read_par(text)["cholesky"], [1.0] * 10)

    def test_int(self):
        data = {"title": "t", "tag": 66520, "qrot": 50808.4397, "fend": 80, "str0": -8.0, "str1": -8.5, "fqlim": 510.0,
                "dipoles": spfit.from_dipole((0, 0.419, -1.2)) + spfit.from_dipole((0.3, 0, 0), lower=0, upper=1)}
        out = spfit.read_int(spfit.write_int(data))
        self.assertEqual({k: out[k] for k in data}, data)
        self.assertEqual([d["id"] for d in out["dipoles"]], [2, 3, 11])
        self.assertEqual(spfit.to_dipole(out), (0, 0.419, -1.2))
        self.assertEqual(spfit.to_dipole(out, upper=1), (0.3, 0, 0))
        for bad in (0, 1001):
            with self.assertRaisesRegex(InputError, "no counterpart"):
                spfit.to_dipole({"dipoles": [{"id": bad, "value": 1.0}]})
        self.assertEqual(spfit.read_int("x\n0000 1 2.5,,80 /rest\n")["fend"], 80)


class Meaning(unittest.TestCase):
    def test_published_constants_give_the_catalogue(self):
        """Constants of an SPFIT file against lines of the CDMS, which SPCAT calculated. specnu uses I^r, so
        the axes are renamed (z = c, x = b, y = a); levels of one J are then in the order Ka - Kc."""
        text = CYCLOPENTADIENE.replace("1  -1 ", "1   1 ")
        for old, new in (("        10000", "        3xxxx"), ("        30000", "        10000"), ("3xxxx", "30000")):
            text = text.replace(old, new)
        out = spfit.to_constants(spfit.read_par(text))
        self.assertEqual(out.model, "asymmetric-top-s")
        self.assertEqual(len(out.vary), 8)
        levels = get_model(out.model).levels(out.constants, 10)
        energy = {}
        for J in range(11):
            for i, e in enumerate(sorted(levels.energy[levels.J == J])):
                energy[J, (i + 1) // 2, (2 * J - i + 1) // 2] = e
        for up, lo, f in CDMS:
            self.assertAlmostEqual(energy[up] - energy[lo], f, delta=3e-4)

    def test_alternative_parameters(self):
        """(B + C)/2, A - (B + C)/2 and (B - C)/4 mean the same as A, B and C."""
        out = spfit.to_constants({"options": [spfit.read_par(CYCLOPENTADIENE)["options"][0] | {"nvib": 1}],
                                  "parameters": [{"id": i, "value": v, "uncertainty": 1e37} for i, v in
                                                 ((100, 1305.0), (1000, 3895.0), (40000, 72.5))]})
        np.testing.assert_allclose(out.constants[:3], [5200, 1450, 1160])
        chi = spfit.to_constants({"options": [{"chr": "a", "spind": 3, "nvib": 1, "knmin": 0, "knmax": 9}], "parameters": [
            {"id": i, "value": v, "uncertainty": 0} for i, v in
            ((10000, 9.0), (110010000, -4.0), (110020000, 1.0), (110030000, 3.0))]})
        names = [c.name for c in get_model(chi.model).constants]
        self.assertAlmostEqual(chi.constants[names.index("chi_aa")], -4)
        self.assertAlmostEqual(chi.constants[names.index("chi_bb-cc")], -2)
        self.assertEqual(chi.constants[names.index("2I")], 2)

    def test_identifiers(self):
        d = spfit.decode(220040099)
        self.assertEqual((d["i1"], d["i2"], d["typ"], d["v1"], d["v2"], d["code"]), (2, 2, 4, 9, 9, "220040000"))
        d = spfit.decode(201113, 12)
        self.assertEqual((d["nsq"], d["typ"], d["v1"], d["v2"]), (0, 0, 13, 11))
        self.assertEqual([spfit.degeneracies(n) for n in (1, 3, 42, 100, -2)], [[], [3], [2, 4], [10], [2]])

    def test_refusals(self):
        par = spfit.read_par(CYCLOPENTADIENE)
        with self.assertRaisesRegex(InputError, "III"):
            spfit.to_constants(par)
        ok = par["options"][0] | {"nvib": 2}
        for p, text in (((610000, 1.0), "no counterpart"), ((100001, 1.0), "couples two states"),
                        ((41000, 1.0), "no counterpart"), ((110010000, 1.0), "no counterpart")):
            with self.subTest(p), self.assertRaisesRegex(InputError, text):
                spfit.to_constants({"options": [ok], "parameters": [
                    {"id": 10000, "value": 1.0, "uncertainty": 1e37}, {"id": p[0], "value": p[1], "uncertainty": 1e37}]})
        for spind, text in ((33, "more than one spin"), (3, "needs no spin")):
            with self.assertRaisesRegex(InputError, text):
                spfit.to_constants({"options": [ok | {"spind": spind}], "parameters": par["parameters"]})
        with self.assertRaisesRegex(InputError, "cannot be written"):
            spfit.from_constants("linear-singlet", constants("linear-singlet", Lambda=1, B=1))
        for text, message in (("a\nb", "needs a title"), ("t\n1 1\na 1 1 0 9\nhello\n", "not a parameter"),
                              ("t\n1.5\na 1 1\n100 1\n", "whole number"), ("t\n1 1\na 1 1 0 9\n", "no parameters")):
            with self.subTest(text), self.assertRaisesRegex(InputError, message):
                spfit.read_par(text)
        linked = spfit.to_constants({"options": [ok], "parameters": [
            {"id": 10000, "value": 5.0, "uncertainty": 1e37, "label": "A"}, {"id": -20000, "value": 2.0, "uncertainty": 1e37}]})
        self.assertIn("-20000", linked.notes[0])
        self.assertEqual(linked.vary, ["A"])

    def test_quantum_numbers(self):
        for model, two_i, mine, theirs in (("asymmetric-top-quadrupole", 2, [3, 1, 2, 8], [3, 1, 2, 4]),
                                           ("asymmetric-top-quadrupole", 3, [3, 1, 2, 7], [3, 1, 2, 4]),
                                           ("spin-rotation", 2, [3, 1, 2, 5], [3, 1, 2, 3]),
                                           ("asymmetric-top", 2, [3, 1, 2], [3, 1, 2])):
            self.assertEqual(spfit.to_pickett_qn(model, mine, two_i), theirs)
            self.assertEqual(spfit.from_pickett_qn(model, theirs, two_i), mine)


class InTheSession(unittest.TestCase):
    def test_export_and_import(self):
        s = Session("asymmetric-top")
        s.update({"mode": "electronic", "te": 950.5, "constants": {"ground": {"DK": 1e-5}, "excited": {"A": 5.5}},
                  "vary": {"ground": ["A"], "excited": ["B"]}, "params": {"mu_a": 0.5}})
        par, text = s.export_par()
        self.assertEqual(spfit.to_dipole(spfit.read_int(text), upper=1), (0.5, 1.0, 0.0))
        t = Session("linear-singlet")
        out = t.import_par(par)
        self.assertEqual((out["model"], out["states"]), ("asymmetric-top", 2))
        for st in ("ground", "excited"):
            for k, v in s.state["constants"][st].items():
                self.assertAlmostEqual(t.state["constants"][st][k], v, 12)
            self.assertEqual(t.state["vary"][st], s.state["vary"][st])
        self.assertAlmostEqual(t.state["te"], 950.5, 9)
        t.undo()
        self.assertEqual(t.state["model"], "linear-singlet")
        s.update({"mode": "rotational"})
        t.import_par(s.export_par()[0])
        self.assertEqual(t.state["mode"], "rotational")
        self.assertEqual(_export_catalogue(s, "par", "x").filename, "x.par")


class Observations(unittest.TestCase):
    ROWS = [{"id": "a", "lower": [1, 0, 1], "upper": [2, 0, 2], "observed": 1.25, "uncertainty": 1e-4, "blend": "x"},
            {"id": "b", "lower": [1], "upper": [2], "observed": 0.1 + 0.2, "weight": 2.0, "intensity": 1e-21},
            {"id": "c", "kind": "level", "state": "excited", "level": [3, 1], "observed": 7.0},
            {"id": "d", "kind": "difference", "state": "ground", "lower": [0, 1], "upper": [1, 1], "observed": 3.8}]

    def test_round_trip(self):
        text = linelists.write_observations(self.ROWS)
        self.assertNotIn("reference", text.splitlines()[0])
        self.assertEqual(linelists.read_observations(text), self.ROWS)
        self.assertEqual(linelists.read_observations("\ufeff" + text), self.ROWS)

    def test_other_headers_and_errors(self):
        got = linelists.read_observations("lo,up,Freq,note\n1 0 1,1 1 1,5.5,strong\n,,,\n",
                                          {"lo": "lower", "up": "upper", "Freq": "observed"})
        self.assertEqual(got, [{"id": "1", "lower": [1, 0, 1], "upper": [1, 1, 1], "observed": 5.5}])
        for text, message in (("x,y\n1,2\n", "named observed"), ("observed\n1\n", "Row 2 has no lower"),
                              ("observed,lower,upper\n1,a b,1\n", "whole quantum"),
                              ("id,observed,lower,upper\n1,1,1,1\n1,1,1,2\n", "twice"),
                              ("observed,kind\n1,wave\n", "unknown kind")):
            with self.subTest(text), self.assertRaisesRegex(InputError, message):
                linelists.read_observations(text)
        with self.assertRaisesRegex(InputError, "no field"):
            linelists.write_observations([{"id": 1, "freq": 2}])

    def test_hitran_and_spfit_files_are_told_apart(self):
        with self.assertRaisesRegex(InputError, "specnu.spfit"):
            linelists.read_hitran(CYCLOPENTADIENE)
        record = linelists.write_hitran([{"molecule": 2, "wavenumber": 667.5, "intensity": 1e-20, "g_upper": 3}] * 4)
        self.assertEqual(linelists.read_hitran(record)[3]["wavenumber"], 667.5)
        with self.assertRaises(InputError):
            spfit.read_par(record)


if __name__ == "__main__":
    unittest.main()
