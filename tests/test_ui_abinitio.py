"""The Ab initio dialog with anharmonic constants: its options, results, and what it puts into a band."""
import time
import unittest
from unittest import mock

from specnu import server

from tests.test_abinitio_app import WATER
from tests.test_server import ServerCase


class Anharmonic(ServerCase):
    job = None                              # of water, kept between the tests

    def calculate(self, **options):
        d = self.c.call("POST", "/api/abinitio/run",
                        {"xyz": WATER, "method": "hf", "basis": "STO-3G", "optimize": True} | options)
        end = time.monotonic() + 60
        while d["running"]:
            assert time.monotonic() < end
            time.sleep(0.05)
            d = self.c.call("GET", "/api/abinitio/job")
        assert d["error"] is None, d["error"]
        return d

    def water(self):
        """The finished calculation, without doing it again for every test."""
        if Anharmonic.job is None:
            self.calculate(anharmonic=True)
            Anharmonic.job = self.app._server.ab_job
        else:
            self.app._server.ab_job = Anharmonic.job
        return self.c.call("GET", "/api/abinitio/job")

    def test_results_and_inputs(self):
        d = self.water()
        assert d["input"]["xyz"] == WATER and d["input"]["anharmonic"] is True
        x = d["result"]["anharmonic"]
        assert all(f < w for f, w in zip(x["fundamentals"], x["harmonic"]))
        be = d["result"]["rotational_cm-1"]
        for k in "ABC":
            assert abs(x["B0"][k] - (be[k] - sum(x["alpha"][k]) / 2)) < 1e-9 * be[k]

    def test_without_anharmonic_constants(self):
        d = self.calculate()
        assert d["result"]["anharmonic"] is None and not d["input"].get("anharmonic")
        assert self.c.error("POST", "/api/abinitio/apply", {"vibration": "ground"})["field"] == "vibration"
        assert self.c.error("POST", "/api/abinitio/band", {"mode": 1})["field"] == "mode"

    def test_which_rotational_constants_are_applied(self):
        x = self.water()["result"]["anharmonic"]
        be = self.c.call("GET", "/api/abinitio/job")["result"]["rotational_cm-1"]
        self.c.call("POST", "/api/update", {"units": "GHz"})
        f = 29.9792458
        for vibration, want in (("equilibrium", be), ("ground", x["B0"]),
                                (2, {k: x["B0"][k] - x["alpha"][k][1] for k in "ABC"})):
            c = self.c.call("POST", "/api/abinitio/apply", {"state": "excited", "vibration": vibration})
            c = c["state"]["constants"]["excited"]
            for k in "ABC":
                assert abs(c[k] / (want[k] * f) - 1) < 1e-9, (vibration, k)
            assert (c["HK"] != 0) == (vibration != "equilibrium")
        for bad in (0, 4, "v1", True, None):
            assert self.c.error("POST", "/api/abinitio/apply", {"vibration": bad})["field"] == "vibration"

    def test_set_up_a_band(self):
        x = self.water()["result"]["anharmonic"]
        before = self.c.call("GET", "/api/state")
        d = self.c.call("POST", "/api/abinitio/band", {"mode": 2})
        st = d["state"]
        assert abs(st["te"] - x["fundamentals"][1]) < 1e-6 and st["mode"] == "electronic"
        for k in "ABC":
            assert abs(st["constants"]["ground"][k] - x["B0"][k]) < 1e-8
            assert abs(st["constants"]["excited"][k] - x["B0"][k] + x["alpha"][k][1]) < 1e-8
        assert d["stats"]["n_lines"] > 0 and d["range"][0] < st["te"] < d["range"][1]
        d = self.c.call("POST", "/api/undo", {})                                    # one step
        assert d["state"] == before["state"] and not d["can_undo"]
        for bad in (0, 4, "1", True, None):
            assert self.c.error("POST", "/api/abinitio/band", {"mode": bad})["field"] == "mode"

    def test_set_up_a_band_asks_before_it_changes_the_model(self):
        self.water()
        self.c.call("POST", "/api/update", {"model": "linear-singlet"})
        e = self.c.error("POST", "/api/abinitio/band", {"mode": 1}, status=409)
        assert e["field"] == "switch_model"
        assert self.c.call("GET", "/api/state")["state"]["model"] == "linear-singlet"
        d = self.c.call("POST", "/api/abinitio/band", {"mode": 1, "switch_model": True})
        assert d["state"]["model"] == "asymmetric-top"
        self.c.call("POST", "/api/update", {"model": "asymmetric-top-s"})           # is kept
        assert self.c.call("POST", "/api/abinitio/band", {"mode": 1})["state"]["model"] == "asymmetric-top-s"

    def test_a_linear_molecule(self):
        d = self.calculate(xyz="H 0 0 0\nF 0 0 0.92", anharmonic=True)
        assert d["result"]["anharmonic"]["B0"]["A"] is None
        assert "linear" in self.c.error("POST", "/api/abinitio/band", {"mode": 1})["message"]

    def test_a_package_without_anharmonic_constants(self):
        with mock.patch.object(server, "_has_anharmonic", lambda: False):
            assert self.c.call("GET", "/api/abinitio/options")["anharmonic"] is False
            e = self.c.error("POST", "/api/abinitio/run", {"xyz": WATER, "anharmonic": True})
            assert e["field"] == "anharmonic"


if __name__ == "__main__":
    unittest.main()
