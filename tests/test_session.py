import json
import random
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from specnu.session import InputError, Session


class SessionTests(unittest.TestCase):
    def test_undo_returns_to_the_exact_start(self):
        s, rng = Session(), random.Random(1)
        start = s.state
        for _ in range(60):
            s.update(rng.choice([
                {"constants": {"ground": {"A": rng.uniform(1, 9)}}}, {"te": rng.uniform(0, 1e5)},
                {"units": rng.choice(["MHz", "GHz", "cm-1"])}, {"params": {"jmax": rng.randint(0, 9)}},
                {"vary": {"excited": ["C", "A"]}}, {"mode": rng.choice(["rotational", "electronic"])}]))
        end = s.state
        while s.can_undo:
            s.undo()
        self.assertEqual(s.state, start)
        while s.can_redo:
            s.redo()
        self.assertEqual(s.state, end)

    def test_bad_input_changes_nothing(self):
        s = Session()
        before = s.state
        for patch, field in [
                ({"te": "x"}, "te"), ({"te": float("nan")}, "te"), ({"nope": 1}, "nope"),
                ({"constants": {"ground": {"A": 5, "Z": 1}}}, "constants.ground.Z"),
                ({"title": "new", "params": {"temperature": 0}}, "params.temperature"),
                ({"params": {"doppler": 0, "lorentz": 0}}, "params.doppler"),
                ({"params": {"jmax": 10 ** 9}}, "params.jmax"), ({"params": 3}, "params"),
                ({"vary": {"ground": ["Z"]}}, "vary.ground"), ({"units": "eV"}, "units"),
                ({"units": []}, "units"), ({"te": 10 ** 400}, "te"), ({"model": []}, "model"),
                ({"vary": {"ground": [[]]}}, "vary.ground"),
                ({"model": "none"}, "model"), ({"constants": {"ground": {"A": True}}},
                                               "constants.ground.A")]:
            with self.subTest(patch=patch), self.assertRaises(InputError) as e:
                s.update(patch)
            self.assertEqual(e.exception.field, field)
            self.assertEqual(s.state, before)
        self.assertFalse(s.can_undo)

    def test_changing_units_keeps_the_physics(self):
        s = Session()
        a = s.simulate()
        s.update({"units": "GHz"})
        b = s.simulate()
        np.testing.assert_allclose(b.lines.freq, a.lines.freq * 29.9792458, rtol=1e-12)
        np.testing.assert_allclose(b.lines.intensity, a.lines.intensity, rtol=1e-8)

    def test_changing_units_moves_measured_data_too(self):
        s = Session()
        x = np.linspace(22499, 22501, 101) + 1 / 3
        first = s.load_data((x, np.ones(101)), name="a")
        for u in ("GHz", "MHz", "cm-1", "GHz"):
            s.update({"units": u})
        np.testing.assert_allclose(s.datasets[0].x, x * 29.9792458, rtol=1e-15)
        np.testing.assert_array_equal(first.x, x)           # the old object is not changed
        s.load_data((x * 29.9792458, np.ones(101)), name="b")
        doc = s.to_dict()
        s.undo()
        np.testing.assert_array_equal(s.datasets[0].x, x)
        np.testing.assert_allclose(s.datasets[1].x, x, rtol=1e-15)
        s.redo()
        t = Session()
        t.restore(doc)                                      # GHz file into a cm-1 session
        np.testing.assert_array_equal(t.datasets[0].x, s.datasets[0].x)
        t.undo()                                            # back to cm-1, data stays loaded
        np.testing.assert_allclose(t.datasets[0].x, x, rtol=1e-15)

    def test_merged_updates_are_one_undo_step(self):
        s = Session()
        start = s.state
        for i in range(250):
            s.update({"te": 100.0 + i}, merge="a")
        s.update({"te": 1.0}, merge="b")
        s.undo()
        self.assertEqual(s.state["te"], 349.0)
        s.update({"te": 350.0}, merge="b")                  # undo ended the earlier run
        s.undo(), s.undo()
        self.assertEqual(s.state, start)
        self.assertFalse(s.can_undo)

    def test_unit_round_trip_gives_back_short_numbers(self):
        s = Session()
        s.update({"te": 22507.123, "constants": {"ground": {"A": 5.65586966, "B": 1.2e-7}}})
        before = s.state
        for u in ("MHz", "GHz", "cm-1"):
            s.update({"units": u})
        self.assertEqual(s.state, before)

    def test_switching_model_keeps_what_both_share(self):
        s = Session()
        s.update({"units": "GHz", "te": 5.5, "constants": {"ground": {"A": 170.0}},
                  "vary": {"ground": ["A"]}, "params": {"temperature": 33}})
        line = s.line(0)
        s.assign(line["lower"], line["upper"], 1.0)
        before = s.state
        s.update({"model": "spin-rotation"})
        self.assertEqual((s.state["units"], s.state["te"]), ("GHz", 5.5))
        self.assertEqual(s.state["constants"]["ground"]["A"], 170.0)
        self.assertEqual(s.state["params"]["temperature"], 33)
        self.assertEqual(s.state["vary"]["ground"], ["A"])
        self.assertEqual(s.state["assignments"], [])
        s.update({"constants": {"ground": {"ebb": -1.4}}})
        line = s.line(5)
        s.assign(line["lower"], line["upper"], line["freq"])
        self.assertAlmostEqual(s.assignments()[0]["residual"], 0, places=9)
        self.assertEqual(s.to_dict()["model"], "spin-rotation")
        s.undo(), s.undo(), s.undo()
        self.assertEqual(s.state, before)

    def test_widths_do_not_trigger_a_new_simulation(self):
        s = Session()
        a = s.simulate()
        s.update({"params": {"doppler": 1.0}})
        self.assertIs(s.simulate(), a)
        s.update({"params": {"temperature": 11}})
        b = s.simulate()
        self.assertIsNot(b, a)
        self.assertIs(b.lower, a.lower)             # nor does the temperature need new levels
        s.update({"constants": {"excited": {"A": 5.5}}})
        self.assertIs(s.simulate().lower, a.lower)
        self.assertIsNot(s.simulate().upper, a.upper)

    def test_low_jmax_and_empty_spectrum_warn(self):
        s = Session()
        s.update({"params": {"jmax": 2, "temperature": 300}})
        self.assertIn("J max is too low", s.simulate().warnings[0])
        s.update({"params": {"mu_b": 0}})
        self.assertEqual(len(s.simulate().lines), 0)
        self.assertEqual(s.trace(0, 1, 10)[1].tolist(), [0] * 10)

    def test_trace_keeps_lines_narrower_than_a_pixel(self):
        s = Session()
        r = s.simulate()
        i = int(r.lines.intensity.argmax())
        f = r.lines.freq[i]
        peak = s.profile(f - .05, f + .05, 1001)[1].max()
        hi = s.trace(f - 40, f + 41, 100)[1]
        self.assertGreater(hi.max(), 0.97 * peak)

    def test_trace_keeps_peaks_when_the_grid_limit_is_reached(self):
        s = Session()
        s.update({"params": {"doppler": 1e-5, "lorentz": 0}})
        r = s.simulate()
        true = r.lines.intensity.max() * np.sqrt(np.log(2) / np.pi) / 1e-5
        top = s.trace(20000, 25000, 1000)[1]
        self.assertGreater(top.max(), 0.999 * true)
        with self.assertRaises(InputError):
            s.update({"params": {"doppler": 1e-310}})

    def test_rotational_mode_has_only_ground_lines(self):
        s = Session()
        s.update({"mode": "rotational", "vary": {"excited": ["A"], "ground": ["B"]}})
        r = s.simulate()
        self.assertIs(r.lower, r.upper)
        self.assertTrue((r.lines.freq > 0).all())
        self.assertEqual(s.varied(), [("ground", "B")])

    def test_assignments(self):
        s = Session()
        line = s.line(5)
        s.assign(line["lower"], line["upper"], line["freq"] + .01)
        s.assign(line["lower"], line["upper"], line["freq"] + .02)     # replaces
        (a,) = s.assignments()
        self.assertAlmostEqual(a["residual"], .02, places=9)
        s.update_assignment(a["id"], active=False)
        self.assertEqual(s.fit_readiness()["n_active"], 0)
        self.assertIn("2 more lines", s.fit_readiness()["reason"])
        s.update({"params": {"jmax": 0}})
        self.assertIsNone(s.assignments()[0]["residual"])
        s.remove_assignments([a["id"]])
        self.assertEqual(s.assignments(), [])
        with self.assertRaises(InputError):
            s.assign([1, 5, 5], [1, 0, 1], 1.0)
        for bad in ([1], [1, 0, 1, 0], None, [1, float("inf"), 1]):
            with self.subTest(bad=bad), self.assertRaises(InputError):
                s.assign(bad, [1, 0, 1], 1.0)

    def test_project_round_trip_and_rejection(self):
        s = Session()
        line = s.line(3)
        s.update({"title": "Müller", "units": "MHz", "constants": {"ground": {"A": 1 / 3}}})
        s.assign(line["lower"], line["upper"], 1e6)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.json"
            s.save(path)
            t = Session.load(path)
            self.assertEqual([p.name for p in Path(d).iterdir()], ["a.json"])
        self.assertEqual(t.state, s.state)
        self.assertFalse(t.can_undo)
        u = Session()
        u.load_data(([1.0, 2.0, 3.0], [0.0, 1.0, 0.0]), name="d")
        data = u.to_dict()["datasets"][0]
        good = json.loads(json.dumps(s.to_dict()))
        for broken in ([], {}, good | {"version": 2}, good | {"units": "eV"}, good | {"units": []}, good | {"te": 10 ** 400},
                       good | {"datasets": [data, data]},
                       good | {"constants": {"ground": {"A": "1"}}}, good | {"assignments": [{}]},
                       good | {"assignments": 5}, good | {"datasets": [1]},
                       {k: v for k, v in good.items() if k != "te"}):
            with self.subTest(broken=str(broken)[:60]), self.assertRaises(InputError):
                t.restore(broken)
            self.assertEqual(t.state, s.state)

    def test_data_settings_rename_and_undo(self):
        s = Session()
        x = np.linspace(22490, 22510, 201)
        a = s.load_data((x, np.ones(201)), name="a.dat")
        self.assertEqual(s.current_data, a.id)
        s.update({"te": 22501.0})
        b = s.load_data((x, np.ones(201)), name="b.dat")
        self.assertEqual(s.current_data, b.id)
        s.select_data(a.id)
        s.edit_data(a.id, {"name": "scan", "shift": 0.5, "scale": 2.0, "offset": 1.0, "fit": False})
        d = s.datasets[0]
        self.assertEqual(d.name, "scan")
        np.testing.assert_array_equal(d.x, x + 0.5)
        np.testing.assert_array_equal(d.y, np.full(201, 3.0))
        np.testing.assert_array_equal(a.x, x)                   # the loaded object is not changed
        s.undo()
        self.assertEqual(s.datasets[0].name, "a.dat")
        s.undo()                                                # loading is not an undo step
        self.assertEqual((s.state["te"], len(s.datasets)), (22500.0, 2))
        s.redo(), s.redo()
        self.assertEqual(s.data_list()[0]["name"], "scan")
        s.update({"units": "MHz"})
        self.assertAlmostEqual(s.data_list()[0]["shift"], 0.5 * 29979.2458, places=6)
        s.remove_data(a.id)
        self.assertEqual([d.id for d in s.datasets], [b.id])
        self.assertEqual(s.current_data, b.id)
        s.undo()
        self.assertEqual([d.id for d in s.datasets], [a.id, b.id])
        for bad, field in [({"name": " "}, "data.name"), ({"name": "x" * 101}, "data.name"),
                           ({"scale": 0}, "data.scale"), ({"bands": ["nope"]}, "data.bands"),
                           ({"fit": "no"}, "data.fit"), ({"other": 1}, "data.other")]:
            with self.subTest(bad=bad), self.assertRaises(InputError) as e:
                s.edit_data(a.id, bad)
            self.assertEqual(e.exception.field, field)
        with self.assertRaises(InputError):
            s.select_data("nope")

    def test_data_settings_in_project_files(self):
        s = Session()
        x = np.linspace(22490, 22510, 201)
        a = s.load_data((x, np.linspace(0, 1, 201)), name="a.dat")
        s.load_data((x, np.ones(201)), name="b.dat")
        s.add_band("hot")
        s.edit_data(a.id, {"name": "scan 1", "shift": 0.25, "bands": ["b2"]})
        s.select_data(a.id)
        doc = json.loads(json.dumps(s.to_dict()))
        self.assertEqual(doc["datasets"][0]["name"], "scan 1")   # older versions see the name
        t = Session()
        t.restore(doc)
        self.assertEqual(t.data_list(), s.data_list())
        self.assertEqual(t.compared_bands(), {"b2"})
        np.testing.assert_array_equal(t.datasets[0].x, x + 0.25)
        # a file from before the settings existed
        old = {k: v for k, v in doc.items() if k not in ("data", "current_data")}
        u = Session()
        u.restore(old)
        first = u.data_list()[0]
        self.assertEqual((first["name"], first["file"], first["shift"], first["fit"], first["current"]),
                         ("scan 1", "scan 1", 0.0, True, True))
        for broken in (doc | {"data": 5}, doc | {"data": [{"id": "ffffffff"}]},
                       doc | {"data": [doc["data"][0] | {"scale": 0}]}):
            with self.subTest(broken=str(broken.get("data"))[:40]), self.assertRaises(InputError):
                Session().restore(broken)

    def test_fits_use_the_current_data_and_its_bands(self):
        s = Session()
        x = np.linspace(22490, 22510, 201)
        a = s.load_data((x, np.ones(201)), name="a")
        b = s.load_data((x + 100, np.ones(201)), name="b")
        self.assertEqual(s._measured(None, None, None)[0][0], x[0] + 100)
        s.select_data(a.id)
        self.assertEqual(s._measured(None, None, None)[0][0], x[0])
        s.edit_data(a.id, {"fit": False})
        self.assertEqual(s._measured(None, None, None)[0][0], x[0] + 100)   # the next one used in fits
        with self.assertRaises(InputError):
            s._measured(a.id, None, None)
        s.edit_data(b.id, {"fit": False})
        with self.assertRaises(InputError):
            s._measured(None, None, None)
        s.add_band("second")
        s.select_band("b1")
        s.edit_data(a.id, {"fit": True, "bands": ["b2"]})
        with self.assertRaises(InputError):
            s._compared(s.compared_bands(a.id))
        full, only = s.spectrum(), s.spectrum({"b2"})
        self.assertEqual(len(only), int((full.band == 1).sum()))
        near = s.near(float(only.freq[0]), 1e-9, bands={"b2"})
        self.assertEqual(near[0]["band"], "b2")

    def test_snap_uses_the_data_shown(self):
        s = Session()
        line = s.line(int(np.argmax(s.spectrum().intensity)))
        f = line["freq"]
        x = np.linspace(f - 1, f + 1, 2001)
        s.load_data((x, np.exp(-((x - f - 0.1) / 0.01) ** 2)), name="peak")
        s.load_data((x, np.exp(-((x - f + 0.1) / 0.01) ** 2) * 5), name="other")
        s.select_data(s.datasets[0].id)
        a = s.assign(line["lower"], line["upper"], f, snap=0.2)
        self.assertAlmostEqual(a["observed"], f + 0.1, places=3)

    def test_threads(self):
        s, errors = Session(), []

        def work(k):
            try:
                for i in range(15):
                    s.update({"constants": {"ground": {"A": 5 + k + i / 100}}})
                    s.trace(22490, 22510, 50), s.assignments()
            except Exception as e:      # noqa: BLE001
                errors.append(e)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        [t.start() for t in ts], [t.join() for t in ts]
        self.assertEqual(errors, [])
        self.assertEqual(s.revision, 90)


if __name__ == "__main__":
    unittest.main()
