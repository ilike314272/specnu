"""The ab initio dialog of the web app: routes, a real run, applying the constants, cancel."""
import threading
import time
import unittest

from specnu.abinitio import Molecule, run
from specnu.abinitio.api import Cancelled
from specnu.session import Session

from tests.test_server import ServerCase

WATER = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"


class ProgressAndCancel(unittest.TestCase):
    def test_progress_reports_every_stage(self):
        seen = []
        res = run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, frequencies=True,
                  progress=seen.append)
        stages = [s["stage"] for s in seen]
        assert stages[0] == "optimize" and "scf" in stages and stages[-1] == "frequencies"
        assert max(s["step"] for s in seen) >= res.optimization.steps
        assert max(s["scf_iteration"] for s in seen) > 3
        assert seen[-1]["done"] == seen[-1]["total"] == 18
        assert abs(seen[-1]["energy"] - res.energy) < 1e-4      # a displaced geometry

    def test_cancel_stops_at_the_next_iteration(self):
        stop = threading.Event()

        def progress(info):
            if info["stage"] == "optimize" and info["step"] == 2:
                stop.set()
        with self.assertRaises(Cancelled):
            run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, progress=progress,
                cancel=stop)


class ApplyToSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = run(Molecule.from_xyz(WATER), "hf", "sto-3g", optimize=True, frequencies=True)

    def test_constants_are_plain_floats_and_exact_zeros(self):
        for units in ("cm-1", "MHz"):
            for reduction in ("A", "S"):
                c = self.res.constants(units, reduction=reduction)
                for k, v in c.items():
                    self.assertIs(type(v), float, f"{k} ({units}, {reduction})")
                assert c["mu_a"] == c["mu_c"] == 0.0                         # zero by symmetry
                assert abs(c["mu_b"]) > 1

    def test_one_undoable_step_in_session_units(self):
        s = Session()
        s.update({"units": "MHz"})
        before = s.state
        self.res.apply_to_session(s, "excited")
        st = s.state
        c = self.res.constants("MHz")
        for k in ("A", "B", "C", "DJ", "DJK", "DK", "dJ", "dK"):
            self.assertAlmostEqual(st["constants"]["excited"][k] / c[k], 1, places=9)
        assert st["constants"]["ground"] == before["constants"]["ground"]
        assert st["params"]["mu_a"] == st["params"]["mu_c"] == 0.0           # zero by symmetry
        self.assertAlmostEqual(st["params"]["mu_b"], c["mu_b"], places=9)
        s.undo()
        assert s.state == before

    def test_switches_the_model_and_uses_the_s_reduction_where_needed(self):
        s = Session("linear-singlet")
        self.res.apply_to_session(s, switch_model=True)
        assert s.state["model"] == "asymmetric-top"
        s.undo()
        assert s.state["model"] == "linear-singlet"
        s = Session("asymmetric-top-s")
        self.res.apply_to_session(s)
        c = self.res.constants("cm-1", reduction="S")
        for k in ("DJ", "DJK", "DK", "d1", "d2"):
            self.assertAlmostEqual(s.state["constants"]["ground"][k] / c[k], 1, places=9)


class AbInitioRoutes(ServerCase):
    def wait(self, limit=120):
        end = time.monotonic() + limit
        while (j := self.c.call("GET", "/api/abinitio/job"))["running"]:
            assert time.monotonic() < end, "the calculation did not end"
            time.sleep(0.05)
        return j

    def test_options(self):
        o = self.c.call("GET", "/api/abinitio/options")
        assert [m["title"] for m in o["methods"]] == ["HF", "MP2", "LDA", "BLYP", "B3LYP"]
        assert {"STO-3G", "6-31G*", "cc-pVDZ"} <= set(o["basis_sets"])
        assert self.c.call("GET", "/api/abinitio/job") == {"running": False, "result": None}

    def test_validation(self):
        check = "/api/abinitio/check"
        c = self.c.call("POST", check, {"xyz": WATER, "basis": "6-31G*"})
        assert (c["natom"], c["nbf"], c["warnings"]) == (3, 19, [])
        lin = self.c.call("POST", check, {"xyz": "C 0 0 0\nO 0 0 1.128"})
        assert "linear" in lin["warnings"][0]
        big = "\n".join(f"C {i * 1.5} 0 0" for i in range(40))
        for body, field, text in [
                ({}, "xyz", "Paste or load"),
                ({"xyz": "Xx 0 0 0\nH 0 0 1"}, "xyz", "Unknown element 'Xx'"),
                ({"xyz": "O 0 0"}, "xyz", "Cannot read atom line 1"),
                ({"xyz": "He 0 0 0"}, "xyz", "single atom"),
                ({"xyz": "/etc/passwd.xyz"}, "xyz", "Cannot read"),
                ({"xyz": WATER, "multiplicity": 2}, "multiplicity", "impossible"),
                ({"xyz": WATER, "charge": 11}, "charge", "leaves no electrons"),
                ({"xyz": WATER, "charge": "x"}, "charge", "number"),
                ({"xyz": WATER, "method": "ccsd"}, "method", "Choose"),
                ({"xyz": WATER, "basis": "def2-tzvp"}, "basis", "Unknown basis set"),
                ({"xyz": "Rb 0 0 0\nH 0 0 2"}, "xyz", "Unknown element"),
                ({"xyz": "Zn 0 0 0\nH 0 0 1.6", "basis": "aug-cc-pVDZ"}, "basis", "no functions for Zn"),
                ({"xyz": big, "basis": "cc-pVTZ"}, "basis", "Too many basis functions"),
                ({"xyz": WATER, "isotopes": "1=D"}, "isotopes", "Atom 1 is O, not D"),
                ({"xyz": WATER, "isotopes": "4=D"}, "isotopes", "no atom 4"),
                ({"xyz": WATER, "isotopes": "2=7"}, "isotopes", "No mass for H-7"),
                ({"xyz": WATER, "isotopes": "two=D"}, "isotopes", "Cannot read"),
                ({"xyz": WATER, "optimize": "yes"}, "optimize", "true or false"),
                ({"xyz": WATER, "state": "upper"}, "state", "ground or excited"),
                ({"xyz": WATER, "other": 1}, "other", "Unknown setting")]:
            with self.subTest(body=body):
                e = self.c.error("POST", check, body)
                assert e["field"] == field and text in e["message"], e
        # nothing was started by any of these
        assert self.c.call("GET", "/api/abinitio/job")["running"] is False
        assert self.c.error("POST", "/api/abinitio/run", {"xyz": "Xx 0 0 0"})["field"] == "xyz"
        assert self.c.error("POST", "/api/abinitio/apply", {}, status=409)["field"] == "abinitio"
        assert self.c.error("POST", "/api/abinitio/isotopes", {}, status=409)["field"] == "abinitio"

    def test_run_apply_undo(self):
        c = self.c
        c.call("POST", "/api/update", {"units": "MHz"})
        before = c.call("GET", "/api/state")["state"]
        j = c.call("POST", "/api/abinitio/run", {"xyz": WATER, "method": "hf", "basis": "STO-3G",
                                                 "optimize": True, "frequencies": True})
        assert j["running"] and j["request"]["nbf"] == 7
        assert c.error("POST", "/api/abinitio/run", {"xyz": WATER}, status=409)["field"] == "abinitio"
        j = self.wait()
        assert j["error"] is None and not j["cancelled"], j["error"]
        r = j["result"]
        assert r["point_group"] == "C2v" and r["rotor"] == "asymmetric top" and r["optimized"]
        self.assertAlmostEqual(r["energy"], -74.965901, places=5)        # NIST CCCBDB
        assert [round(f["cm-1"]) for f in r["frequencies"]] == [2170, 4140, 4391]
        assert all(f["ir"] > 0 for f in r["frequencies"])
        assert set(r["distortion"]["A"]) == {"DJ", "DJK", "DK", "dJ", "dK"}
        assert set(r["distortion"]["S"]) == {"DJ", "DJK", "DK", "d1", "d2"}
        assert r["dipole"]["mu_a"] == r["dipole"]["mu_c"] == 0.0 and abs(r["dipole"]["mu_b"]) > 1
        assert abs(r["inertial_defect"]) < 1e-6 and r["can_apply"]
        assert r["summary"].startswith("HF/STO-3G") and r["data"]["symbols"] == ["O", "H", "H"]
        self.assertAlmostEqual(r["rotational_MHz"]["A"] / r["rotational_cm-1"]["A"], 29979.2458, 3)

        s = c.call("POST", "/api/abinitio/apply", {"state": "ground"})
        g = s["state"]["constants"]["ground"]
        for k in "ABC":
            self.assertAlmostEqual(g[k] / r["rotational_MHz"][k], 1, places=9)
        self.assertAlmostEqual(g["DJ"] / r["distortion"]["A"]["DJ"], 1, places=6)
        assert s["state"]["params"]["mu_b"] == r["dipole"]["mu_b"] and s["can_undo"]
        after = c.call("POST", "/api/undo")["state"]
        assert after["constants"] == before["constants"] and after["params"] == before["params"]

        # other isotopes without a new calculation
        d = c.call("POST", "/api/abinitio/isotopes", {"isotopes": "2=D, 3=D"})["result"]
        assert d["isotopes"] == "2=D, 3=D" and d["masses"][1] > 2
        assert d["rotational_MHz"]["B"] < r["rotational_MHz"]["B"]
        assert d["frequencies"][0]["cm-1"] < r["frequencies"][0]["cm-1"] and d["frequencies"][0]["ir"] > 0
        assert "Isotopologue 2=D, 3=D" in d["summary"] and "isotopologue" in d["data"]
        assert c.error("POST", "/api/abinitio/isotopes", {"isotopes": "9=D"})["field"] == "isotopes"

        # a model without A, B, C: the page must ask first
        c.call("POST", "/api/update", {"model": "linear-singlet"})
        e = c.error("POST", "/api/abinitio/apply", {"state": "excited"}, status=409)
        assert e["field"] == "switch_model" and "asymmetric top" in e["message"]
        s = c.call("POST", "/api/abinitio/apply", {"state": "excited", "switch_model": True})
        assert s["state"]["model"] == "asymmetric-top"
        assert c.call("POST", "/api/undo")["state"]["model"] == "linear-singlet"
        assert c.error("POST", "/api/abinitio/apply", {"state": "middle"})["field"] == "state"

    def test_linear_molecule_is_refused_when_applied(self):
        self.c.call("POST", "/api/abinitio/run", {"xyz": "C 0 0 0\nO 0 0 1.128"})
        j = self.wait()
        assert j["result"]["rotor"] == "linear" and not j["result"]["can_apply"]
        assert any("linear" in w for w in j["warnings"] + j["result"]["warnings"])
        e = self.c.error("POST", "/api/abinitio/apply", {"state": "ground"})
        assert e["field"] == "abinitio" and "linear" in e["message"]

    def test_cancel(self):
        self.c.call("POST", "/api/abinitio/run", {"xyz": WATER, "method": "b3lyp",
                                                  "basis": "6-31G*", "optimize": True,
                                                  "frequencies": True})
        time.sleep(0.3)
        j = self.c.call("POST", "/api/abinitio/cancel", {})
        t = time.monotonic()
        j = self.wait(30)
        assert time.monotonic() - t < 15
        assert j["cancelled"] and j["result"] is None and j["error"] is None
        # the next one may start at once
        self.c.call("POST", "/api/abinitio/run", {"xyz": WATER})
        assert self.wait()["result"]["method"] == "HF"

    def test_close_cancels_a_calculation(self):
        self.c.call("POST", "/api/abinitio/run", {"xyz": WATER, "method": "b3lyp",
                                                  "basis": "6-31G*", "optimize": True,
                                                  "frequencies": True})
        job = self.app._server.ab_job
        self.app.close()
        job.thread.join(30)
        assert not job.thread.is_alive() and job.cancel.is_set() and job.result is None

    def test_page_has_the_dialog(self):
        page = self.c.raw("GET", "/", token=False)[1].decode()
        for element in ('id="abinitio-open"', '<dialog id="abinitio"', 'id="ab-xyz"', 'id="ab-load"',
                        'id="ab-units"', 'id="ab-charge"', 'id="ab-mult"', 'id="ab-method"',
                        'id="ab-basis"', 'id="ab-isotopes"', 'id="ab-state"', 'id="ab-optimize"',
                        'id="ab-frequencies"', 'id="ab-run"', 'id="ab-cancel"', 'id="ab-apply"',
                        'id="ab-copy"', 'id="ab-save"', 'id="ab-progress"', 'id="ab-result"',
                        '>Ab initio…<', '>Use these constants<', '>Copy summary<', '>Save .json<',
                        ' Optimize geometry</label>', ' Harmonic frequencies</label>'):
            with self.subTest(element=element):
                assert element in page
        for m in ("HF", "MP2", "LDA", "BLYP", "B3LYP"):
            assert f">{m}</option>" in page
        assert " style=" not in page and "<script>" not in page and "onclick=" not in page
        script = self.c.raw("GET", "/app.js", token=False)[1].decode()
        for text in ("abinitio/run", "abinitio/job", "abinitio/cancel", "abinitio/apply",
                     "abinitio/isotopes", "abinitio/check", "Switch to the asymmetric top?"):
            with self.subTest(text=text):
                assert text in script


if __name__ == "__main__":
    unittest.main()
