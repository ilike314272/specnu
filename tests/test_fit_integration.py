"""The fit statistics, fit options, calibration and line-list formats in the session and the app."""
import json
import unittest

import numpy as np

from specnu import linelists, server
from specnu.session import FIT_OPTIONS, InputError, Session
from tests.test_server import ServerCase


def assign_lines(s, picks, shift=0.0):
    for i in picks:
        line = s.line(i)
        s.assign(line["lower"], line["upper"], line["freq"] + shift)


class FitOptions(unittest.TestCase):
    def test_defaults_round_trip_and_undo(self):
        s = Session()
        self.assertEqual(s.state["fit_options"], FIT_OPTIONS)
        s.update({"fit_options": {"default_uncertainty": 0.001, "robust": "bisquare", "method": "gauss-newton",
                                  "max_iterations": 20, "scale_errors": False, "merge_blends": True,
                                  "outlier_threshold": 4, "robust_tuning": 3.0,
                                  "constraints": [{"param": ["excited", "A"], "source": ["ground", "A"]}],
                                  "priors": [{"param": ["ground", "B"], "value": 1.5, "uncertainty": 0.01}]}})
        o = s.state["fit_options"]
        self.assertEqual(o["constraints"], [{"param": ["excited", "A", "b1"], "source": ["ground", "A", "b1"],
                                             "factor": 1.0, "offset": 0.0}])
        t = Session()
        t.restore(json.loads(json.dumps(s.to_dict())))
        self.assertEqual(t.state["fit_options"], o)
        s.undo()
        self.assertEqual(s.state["fit_options"], FIT_OPTIONS)
        s.redo()
        s.update({"units": "MHz"})            # energies follow the units
        o = s.state["fit_options"]
        self.assertAlmostEqual(o["default_uncertainty"], 29.9792458)
        self.assertAlmostEqual(o["priors"][0]["uncertainty"], 0.01 * 29979.2458, places=6)

    def test_old_files_and_bad_options(self):
        s = Session()
        doc = json.loads(json.dumps(s.to_dict()))
        old = {k: v for k, v in doc.items() if k != "fit_options"}
        t = Session()
        t.restore(old)
        self.assertEqual(t.state["fit_options"], FIT_OPTIONS)
        with self.assertRaises(InputError):
            t.restore(doc | {"fit_options": {"robust": "magic"}})
        for bad, field in [({"robust": "x"}, "fit_options.robust"), ({"max_iterations": 1.5}, "fit_options.max_iterations"),
                           ({"default_uncertainty": 0}, "fit_options.default_uncertainty"),
                           ({"constraints": [{"param": ["ground", "Z"], "source": ["ground", "A"]}]}, "fit_options.constraints"),
                           ({"constraints": [{"param": ["ground", "A"], "source": ["ground", "A"]}]}, "fit_options.constraints"),
                           ({"priors": [{"param": ["ground", "A"], "value": 1, "uncertainty": 0}]}, "fit_options.priors"),
                           ({"calibrate": {"d": "stretch"}}, "fit_options.calibrate"), ({"other": 1}, "fit_options.other")]:
            with self.subTest(bad=bad), self.assertRaises(InputError) as e:
                s.update({"fit_options": bad})
            self.assertEqual(e.exception.field, field)
        self.assertEqual(s.state["fit_options"], FIT_OPTIONS)

    def test_assignment_uncertainty_and_blend(self):
        s = Session()
        assign_lines(s, [0])
        (a,) = s.state["assignments"]
        self.assertEqual((a["uncertainty"], a["blend"], a["data"]), (None, False, None))
        s.update_assignment(a["id"], uncertainty=0.002, blend=True)
        self.assertEqual(s.state["assignments"][0]["uncertainty"], 0.002)
        s.update_assignment(a["id"], uncertainty=None)
        self.assertIsNone(s.state["assignments"][0]["uncertainty"])
        with self.assertRaises(InputError):
            s.update_assignment(a["id"], uncertainty=-1)
        doc = json.loads(json.dumps(s.to_dict()))
        for x in doc["assignments"]:            # a file from before these existed
            for k in ("uncertainty", "blend", "data"):
                del x[k]
        t = Session()
        t.restore(doc)
        self.assertEqual(t.state["assignments"][0]["blend"], False)

    def test_options_reach_the_fit(self):
        s = Session()
        s.update({"vary": {"ground": ["A"], "te": True}})
        assign_lines(s, [0, 4, 8, 12, 16, 20, 24], shift=0.01)
        ids = [a["id"] for a in s.state["assignments"]]
        s.update_assignment(ids[0], uncertainty=0.005)
        s.update({"fit_options": {"robust": "huber", "default_uncertainty": 0.01, "method": "gauss-newton"}})
        r = s.fit()
        st = r.statistics
        self.assertEqual(st["robust"]["method"], "huber")
        self.assertEqual(st["method"], "gauss-newton")
        self.assertAlmostEqual(next(x for x in st["residuals"] if x["ids"] == [ids[0]])["uncertainty"], 0.005)
        self.assertAlmostEqual(next(x for x in st["residuals"] if x["ids"] == [ids[1]])["uncertainty"], 0.01)

    def test_blends(self):
        s = Session()
        s.update({"vary": {"te": True}})
        assign_lines(s, [0, 5, 10])
        a, b, _ = s.state["assignments"]
        s.update_assignment(b["id"], observed=a["observed"])
        self.assertEqual(s.fit().statistics["n_blends"], 0)
        s.update_assignment(a["id"], blend=True)
        self.assertEqual(s.fit().statistics["n_blends"], 0)         # a blend of one is no blend
        s.update_assignment(b["id"], blend=True)
        st = s.fit().statistics
        self.assertEqual((st["n_blends"], st["n_lines"]), (1, 2))
        s.update_assignment(a["id"], blend=False)
        s.update({"fit_options": {"merge_blends": True}})
        self.assertEqual(s.fit().statistics["n_blends"], 1)


class ParameterConstants(unittest.TestCase):
    def test_parameter_constants_are_fitted_and_never_scaled(self):
        s = Session("diatomic-emo")
        s.update({"mode": "rotational", "vary": {"ground": ["Be", "b0"]}})
        n = len(s.spectrum())
        assign_lines(s, range(0, n, max(1, n // 10)))
        for a in s.state["assignments"]:
            s.update_assignment(a["id"], observed=a["observed"] * 1.00001)
        r = s.fit()
        self.assertTrue(r.converged)
        self.assertEqual([p["name"] for p in r.params], ["Be", "b0"])
        s.update({"fit_options": {"priors": [{"param": ["ground", "b0"], "value": 2.0, "uncertainty": 0.1}],
                                  "constraints": [{"param": ["excited", "Be"], "source": ["ground", "b0"], "factor": 2}]}})
        b0 = s.state["constants"]["ground"]["b0"]
        s.update({"units": "MHz"})
        o = s.state["fit_options"]
        self.assertEqual(s.state["constants"]["ground"]["b0"], b0)
        self.assertEqual(o["priors"][0]["value"], 2.0)                           # not scaled
        self.assertAlmostEqual(o["constraints"][0]["factor"], 2 * 29979.2458)    # energy = factor * parameter


class Accept(unittest.TestCase):
    def test_constrained_constants_are_applied(self):
        s = Session()
        s.update({"vary": {"ground": ["A"], "te": True},
                  "fit_options": {"constraints": [{"param": ["excited", "A"], "source": ["ground", "A"]}]}})
        assign_lines(s, [0, 3, 6, 9, 12, 15, 20, 25])
        s.update({"constants": {"ground": {"A": 5.66}}})
        r = s.fit()
        (d,) = r.derived
        self.assertEqual((d["state"], d["name"]), ("excited", "A"))
        before = s.state
        s.accept()
        c = s.state["constants"]
        self.assertAlmostEqual(c["excited"]["A"], c["ground"]["A"], places=5)
        self.assertNotEqual(c["excited"]["A"], before["constants"]["excited"]["A"])
        s.undo()
        self.assertEqual(s.state, before)

    def test_calibration_moves_the_data_and_its_assignments(self):
        s = Session()
        s.update({"mode": "rotational", "vary": {"ground": ["A"]}, "params": {"jmax": 10}})
        x = np.linspace(0, 60, 6001)
        data = s.load_data((x, np.zeros_like(x)), name="scan")
        scale, offset = 1.0002, 0.003                  # the true position is scale * (observed + offset)
        for i in range(0, 60, 4):
            line = s.line(i)
            s.assign(line["lower"], line["upper"], line["freq"] / scale - offset)
        self.assertEqual({a["data"] for a in s.state["assignments"]}, {data.id})
        s.edit_data(data.id, {"shift": 0.5, "x_scale": 2.0})      # the assignments were made before
        s.update({"fit_options": {"calibrate": {data.id: "both"}}})
        r = s.fit()
        got = {p["name"]: p["value"] for p in r.params if p["state"] == "calibration"}
        self.assertAlmostEqual(got["offset"], offset, places=7)
        self.assertAlmostEqual(got["scale"], scale, places=8)
        s.accept()
        e = s.data_list()[0]
        # shown x = x_scale (x + shift); after: scale * (shown + offset)
        self.assertAlmostEqual(e["x_scale"], 2.0 * scale, places=7)
        self.assertAlmostEqual(e["shift"], 0.5 + offset / 2.0, places=7)
        np.testing.assert_allclose(s.datasets[0].x, scale * (2.0 * (x + 0.5) + offset), rtol=1e-9)
        for a in s.assignments():
            self.assertAlmostEqual(a["residual"], 0.0, places=6)
        s.undo()
        self.assertEqual(s.data_list()[0]["x_scale"], 2.0)

    def test_outlier_rejection_switches_lines_off(self):
        s = Session()
        s.update({"vary": {"ground": ["A"], "te": True}})
        assign_lines(s, range(0, 40, 3))
        bad = s.state["assignments"][4]["id"]
        s.update_assignment(bad, observed=s.state["assignments"][4]["observed"] + 0.5)
        r = s.reject_outliers(threshold=3)
        self.assertEqual(r.rejected, [bad])
        s.accept()
        self.assertFalse(next(a for a in s.state["assignments"] if a["id"] == bad)["active"])

    def test_rounding_tests_and_predictions(self):
        s = Session()
        s.update({"vary": {"ground": ["A"], "te": True}})
        assign_lines(s, range(0, 40, 3), shift=0.002)
        s.update_assignment(s.state["assignments"][0]["id"], observed=s.state["assignments"][0]["observed"] + 0.001)
        out = s.round_constants()
        self.assertEqual(len(out["values"]), 2)
        s.apply_values([{k: v[k] for k in ("state", "name", "band", "value")} for v in out["values"]])
        self.assertEqual(s.state["te"], next(v["value"] for v in out["values"] if v["state"] == "te"))
        tests = s.parameter_tests()["tests"]
        self.assertIn(("remove", "ground A"), [(t["action"], t["param"]) for t in tests])
        self.assertTrue(any(t["action"] == "add" for t in tests))
        self.assertTrue(all(d["max_relative_difference"] < 1e-5 for d in s.check_derivatives()))
        with self.assertRaises(InputError):
            s.predicted_errors()
        s.fit()
        r, sigma = s.predicted_errors()
        self.assertEqual(len(sigma), len(r.lines))
        self.assertTrue((sigma > 0).all())
        with self.assertRaises(InputError):
            s.apply_values([{"state": "ground", "name": "Z", "value": 1}])


class LineLists(unittest.TestCase):
    def test_cat_export_has_predicted_uncertainties_after_a_fit(self):
        s = Session()
        s.update({"mode": "rotational", "units": "MHz", "vary": {"ground": ["A", "B", "C"]}})

        def exported():
            return linelists.read_cat(server._export_catalogue(s, "cat", "t").body.decode())
        before = exported()
        self.assertTrue(before and all(x["uncertainty"] == 0 for x in before))
        assign_lines(s, range(0, 40, 3), shift=0.02)
        s.fit()
        after = exported()
        r, sigma = s.predicted_errors()
        want = {(tuple(u), tuple(v)): min(round(e, 4), 999.9999) for u, v, e in zip(
            r.upper.qn[r.lines.upper].tolist(), r.lower.qn[r.lines.lower].tolist(), sigma)}
        self.assertEqual(len(after), len(before))
        self.assertTrue(any(x["uncertainty"] > 0 for x in after))
        for x in after:
            self.assertAlmostEqual(x["uncertainty"], want[(tuple(x["upper"]), tuple(x["lower"]))], places=4)
        # everything else in the file is as before
        strip = [{k: v for k, v in x.items() if k not in ("uncertainty", "line")} for x in after]
        self.assertEqual(strip, [{k: v for k, v in x.items() if k not in ("uncertainty", "line")} for x in before])

    def test_lin_import(self):
        s = Session()
        s.update({"units": "MHz"})
        lines = [s.line(i) for i in (0, 1, 2)]
        records = [{"upper": q["upper"], "lower": q["lower"], "frequency": q["freq"], "uncertainty": 0.05} for q in lines]
        records[1]["frequency"] = records[0]["frequency"]                   # a blend
        records.append({"upper": [40, 0, 40], "lower": [39, 0, 39], "frequency": 1.0, "uncertainty": 0.05})
        text = linelists.write_lin(records)
        r = s.import_lin(text)
        self.assertEqual((r["added"], r["replaced"], len(r["unmatched"])), (3, 0, 1))
        a = s.state["assignments"]
        self.assertEqual([x["blend"] for x in a], [True, True, False])
        self.assertAlmostEqual(a[0]["uncertainty"], 0.05)
        r = s.import_lin(text)                                              # the same again replaces
        self.assertEqual((r["added"], r["replaced"]), (0, 3))
        t = Session()
        r = t.import_lin(text, unit="MHz")                                  # converted to cm-1
        self.assertAlmostEqual(t.state["assignments"][0]["observed"], records[0]["frequency"] / 29979.2458, places=7)
        s.undo(), s.undo()
        self.assertEqual(s.state["assignments"], [])
        four = linelists.write_lin([{"upper": q["upper"] + [1], "lower": q["lower"] + [1], "frequency": q["freq"]} for q in lines])
        self.assertTrue(s.import_lin(four)["note"])
        with self.assertRaises(InputError):
            s.import_lin(linelists.write_lin([{"upper": [1, 0], "lower": [0, 0], "frequency": 1.0}]))
        with self.assertRaises(InputError):
            s.import_lin("")

    def test_line_records(self):
        s = Session()
        recs = s.line_records()
        self.assertEqual(len(recs), len(s.spectrum()))
        r = recs[0]
        self.assertGreater(r["einstein_a"], 0)
        self.assertAlmostEqual(r["eupper"] - r["elower"], r["freq"], places=6)
        self.assertEqual(r["g_upper"], 2 * r["J_upper"] + 1)


class Api(ServerCase):
    def setUp(self):
        super().setUp()
        s = self.app.session
        s.update({"vary": {"ground": ["A"], "te": True}})
        assign_lines(s, range(0, 40, 3), shift=0.002)
        a = s.state["assignments"][0]
        s.update_assignment(a["id"], observed=a["observed"] + 0.001)

    def test_fit_statistics_payload(self):
        r = self.c.call("POST", "/api/fit", {})
        st = r["fit"]["statistics"]
        for k in ("parameters", "residuals", "information", "condition_number", "combinations", "correlated_pairs"):
            self.assertIn(k, st)
        row = st["residuals"][0]
        for k in ("observed", "calculated", "residual", "uncertainty", "weighted", "leverage", "studentised", "outlier"):
            self.assertIn(k, row)
        self.assertIn(row["ids"][0], r["labels"])
        self.assertIn("J", r["labels"][row["ids"][0]])

    def test_options_and_assignment_fields(self):
        d = self.c.call("POST", "/api/update", {"fit_options": {"robust": "watson"}})
        self.assertEqual(d["state"]["fit_options"]["robust"], "watson")
        self.assertEqual(self.c.error("POST", "/api/update", {"fit_options": {"robust": 1}})["field"], "fit_options.robust")
        aid = d["assignments"][0]["id"]
        d = self.c.call("POST", "/api/assignment/" + aid, {"uncertainty": 0.01, "blend": True})
        self.assertEqual((d["assignments"][0]["uncertainty"], d["assignments"][0]["blend"]), (0.01, True))
        d = self.c.call("POST", "/api/assignment/" + aid, {"uncertainty": None})
        self.assertIsNone(d["assignments"][0]["uncertainty"])
        self.assertEqual(self.c.error("POST", "/api/assignment/" + aid, {"blend": 1})["field"], "blend")
        self.assertEqual(self.c.error("POST", "/api/assignment/" + aid, {"uncertainty": "a"})["field"], "uncertainty")

    def test_tools(self):
        c = self.c
        first = self.app.session.state["assignments"][0]["id"]      # the one line off by 0.001
        self.assertEqual(c.call("POST", "/api/fit/outliers", {})["rejected"], [first])
        out = c.call("POST", "/api/fit/round", {})
        self.assertEqual(len(out["values"]), 2)
        d = c.call("POST", "/api/fit/values", {"values": [{k: v[k] for k in ("state", "name", "band", "value")} for v in out["values"]]})
        self.assertTrue(d["can_undo"])
        self.assertEqual(c.error("POST", "/api/fit/values", {"values": "x"})["field"], "values")
        self.assertTrue(c.call("POST", "/api/fit/tests", {})["tests"])
        self.assertTrue(c.call("POST", "/api/fit/derivatives", {})["derivatives"])
        self.assertEqual(c.error("POST", "/api/fit/round", {"x": 1})["field"], "x")
        with self.app._server.fitting:
            c.error("POST", "/api/fit/tests", {}, status=409)

    def test_exports_and_lin_import(self):
        c = self.c
        for kind, start in [("hitran", None), ("exomol-states", None), ("exomol-trans", None), ("lin", None)]:
            r, body = c.raw("GET", "/api/export/" + kind)
            self.assertEqual(r.status, 200, (kind, body[:200]))
            self.assertIn("attachment", r.getheader("Content-Disposition"))
        r, body = c.raw("GET", "/api/export/hitran")
        self.assertEqual(len(body.splitlines()[0]), 160)
        states = linelists.read_exomol_states(c.raw("GET", "/api/export/exomol-states")[1].decode())
        trans = linelists.read_exomol_trans(c.raw("GET", "/api/export/exomol-trans")[1].decode())
        e = {q["id"]: q["energy"] for q in states}
        self.assertAlmostEqual(e[trans[0]["upper"]] - e[trans[0]["lower"]], trans[0]["wavenumber"], places=4)
        self.assertEqual(c.error("GET", "/api/export/cat")["field"], "kind")          # 22500 cm-1 is too far for MHz
        self.assertEqual(c.error("GET", "/api/export/predicted")["field"], "fit")
        c.call("POST", "/api/fit", {})
        r, body = c.raw("GET", "/api/export/predicted")
        self.assertTrue(body.startswith(b"frequency_cm-1,uncertainty_cm-1"))
        lin = c.raw("GET", "/api/export/lin")[1]
        c.call("POST", "/api/assignments/remove", {"ids": [a["id"] for a in c.call("GET", "/api/state")["assignments"]]})
        d = c.call("POST", "/api/import/lin?unit=cm-1", lin)
        self.assertEqual(d["imported"]["added"], 14)
        self.assertEqual(len(d["assignments"]), 14)
        self.assertEqual(c.error("POST", "/api/import/lin?unit=eV", lin)["field"], "unit")
        self.assertEqual(c.error("POST", "/api/import/lin", b"\xff\xfe")["field"], "file")
        self.app.session.update({"mode": "rotational"})
        r, body = c.raw("GET", "/api/export/cat")
        self.assertEqual(r.status, 200, body[:200])
        self.assertTrue(linelists.read_cat(body.decode()))

    def test_page_has_the_new_elements(self):
        page = self.c.raw("GET", "/", token=False)[1].decode()
        for element in ('id="fit-options"', 'id="opt-uncertainty"', 'id="opt-robust"', 'id="opt-method"',
                        'id="opt-iterations"', 'id="opt-outliers"', 'id="opt-scale"', 'id="opt-merge"',
                        'id="opt-calibrate"', 'id="add-constraint"', 'id="add-prior"', 'id="import-lin"',
                        'id="lin-file"', 'data-export="cat"', 'data-export="hitran"', 'data-export="exomol-states"',
                        'data-export="exomol-trans"', 'data-export="lin"', 'id="data-x-scale"'):
            with self.subTest(element=element):
                self.assertIn(element, page)
        self.assertNotIn(" style=", page)
        self.assertNotIn("<script>", page)
        script = self.c.raw("GET", "/app.js", token=False)[1].decode()
        for text in ("Reject outliers and refit", "Round constants", "Test parameters", "Check derivatives",
                     "Predicted uncertainties", "Correlation matrix", "Fit quality", "Diagnostics", "import/lin",
                     "fit/outliers", "fit/values"):
            with self.subTest(text=text):
                self.assertIn(text, script)


if __name__ == "__main__":
    unittest.main()
