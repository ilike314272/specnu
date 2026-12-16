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
