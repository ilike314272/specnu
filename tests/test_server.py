import contextlib
import http.client
import io
import json
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import specnu
from specnu import __main__ as cli
from specnu import server
from specnu.session import InputError, SimulationError

SRC = str(pathlib.Path(specnu.__file__).parents[1])


class Client:
    def __init__(self, app):
        self.token = app.url.partition("#token=")[2]
        self.conn = http.client.HTTPConnection("127.0.0.1", app.port, timeout=20)

    def raw(self, method, path, body=None, headers=None, token=True):
        h = {"X-Specnu-Token": self.token} if token else {}
        self.conn.request(method, path, body, h | (headers or {}))
        r = self.conn.getresponse()
        return r, r.read()

    def call(self, method, path, body=None, status=200, **kw):
        if isinstance(body, (dict, list)):
            body = json.dumps(body)
        r, data = self.raw(method, path, body, **kw)
        assert r.status == status, (r.status, data[:300])

        def no_constants(c):
            raise AssertionError(f"{c} in JSON")
        return json.loads(data, parse_constant=no_constants)

    def error(self, method, path, body=None, status=400, **kw):
        return self.call(method, path, body, status, **kw)["error"]


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.app = server.App()
        self.addCleanup(self.app.close)
        self.c = self.client()

    def client(self, app=None):
        c = Client(app or self.app)
        self.addCleanup(c.conn.close)
        return c

    def exchange(self, data, shut=False):
        """Send raw bytes; return everything until the server closes."""
        with socket.create_connection(("127.0.0.1", self.app.port), timeout=10) as s:
            s.sendall(data)
            if shut:
                s.shutdown(socket.SHUT_WR)
            out = b""
            while part := s.recv(65536):
                out += part
            return out

    def head(self, request, *lines):
        return "\r\n".join([request, f"Host: 127.0.0.1:{self.app.port}",
                            f"X-Specnu-Token: {self.c.token}", *lines, "", ""]).encode()

    def first_line(self):
        d = self.c.call("GET", "/api/state")["stats"]
        v = self.c.call("GET", f"/api/view?lo={d['full_lo']}&hi={d['full_hi']}&bins=500")
        f = v["lines"]["freq"][0]
        return self.c.call("GET", f"/api/near?freq={f}&tol=0.001")["lines"][0]


class Api(ServerCase):
    def test_state_document(self):
        d = self.c.call("GET", "/api/state")
        assert set(d) == {"revision", "can_undo", "can_redo", "state", "model", "models",
                          "param_limits", "bands", "datasets", "assignments", "stats", "fit"}
        assert "assignments" not in d["state"]
        assert d["model"]["qn_names"] == ["J", "Ka", "Kc"]
        assert {"name": "asymmetric-top", "title": d["model"]["title"],
                "family": "Asymmetric tops"} in d["models"]
        assert "spin-rotation" in [m["name"] for m in d["models"]]
        assert d["param_limits"]["temperature"] == [0.001, 100000.0]
        s = d["stats"]
        assert s["n_lines"] > 0 and s["rms"] is None
        assert s["full_lo"] < s["freq_min"] < s["freq_max"] < s["full_hi"]

    def test_bands(self):
        call, post = self.c.call, "POST"
        first = call("GET", "/api/state")
        d = call(post, "/api/bands", {"name": "hot"})
        assert [b["title"] for b in d["bands"]] == ["Band 1", "hot"] and d["state"]["band"]["id"] == "b2"
        assert d["stats"]["n_lines"] == 2 * first["stats"]["n_lines"]
        call(post, "/api/update", {"te": 22600.0, "band": {"share": {"ground": "b1"}}})
        mark = call("GET", "/api/state")["fit"]
        d = call(post, "/api/band/b1", {"select": True})
        assert d["fit"]["inputs"] == mark["inputs"]             # looking at another band changes no fit
        assert d["bands"][0]["share"]["ground"] == ["b2"]
        s = d["stats"]
        v = call("GET", f"/api/view?lo={s['full_lo']}&hi={s['full_hi']}")
        assert {x.rsplit(", ", 1)[1] for x in v["lines"]["label"]} == {"Band 1", "hot"}
        # a line of the other band: assigning it selects that band
        line = next(x for x in call("GET", "/api/near?freq=22600&tol=20")["lines"] if x["band"] == "b2")
        d = call(post, "/api/assign", {k: line[k] for k in ("lower", "upper", "band")} | {"observed": line["freq"]})
        assert d["state"]["band"]["id"] == "b2" and [b["assigned"] for b in d["bands"]] == [0, 1]
        assert d["fit"]["varied"] == [["te", "te", "b2"], ["te", "te", "b1"]]
        r = call(post, "/api/fit/bounds", {"keys": [["te", "te", "b1"], ["band", "weight", "b2"]]})["bounds"]
        assert r[0]["band"] == "b1" and r[0]["lo"] < 22500 < r[0]["hi"] and r[1]["lo"] < 1 < r[1]["hi"]
        text = self.c.raw("GET", "/api/export/lines")[1]
        rows = text.decode().splitlines()
        assert rows[0].endswith(",band") and len(rows) == d["stats"]["n_lines"] + 1
        text = self.c.raw("GET", "/api/export/assignments")[1]
        assert text.decode().splitlines()[1].endswith(",hot")
        d = call(post, "/api/band/b1", {"on": False})
        assert d["stats"]["n_lines"] == first["stats"]["n_lines"]
        assert len(call("DELETE", "/api/band/b1")["bands"]) == 1
        assert self.c.error("DELETE", "/api/band/b2")["message"] == "This is the only band."
        assert self.c.error(post, "/api/band/b9", {"select": True})["field"] == "band"

    def test_cache_endpoints(self):
        d = self.c.call("GET", "/api/cache")
        assert set(d) == {"enabled", "path", "entries", "file_bytes", "limit", "problem"}
        assert self.c.call("POST", "/api/cache/clear", {})["enabled"] == d["enabled"]
        assert self.c.call("GET", "/api/cache")

    def test_update_undo_redo(self):
        d = self.c.call("POST", "/api/update", {"constants": {"ground": {"A": 5.1}}})
        assert d["state"]["constants"]["ground"]["A"] == 5.1 and d["can_undo"]
        assert self.c.call("POST", "/api/undo")["can_redo"]
        d = self.c.call("POST", "/api/redo", {})
        assert d["state"]["constants"]["ground"]["A"] == 5.1 and d["revision"] == 3

    def test_input_errors(self):
        for patch, field in [({"constants": {"ground": {"A": "x"}}}, "constants.ground.A"),
                             ({"params": {"temperature": -1}}, "params.temperature"),
                             ({"nope": 1}, "nope"), ([], None)]:
            with self.subTest(patch=patch):
                e = self.c.error("POST", "/api/update", patch)
                assert e["message"] and e["field"] == field, e
        for body in ("", "{", '{"te": NaN}', '{"te": Infinity}', b"\xff\xfe\xfd", "[" * 100000,
                     {"te": 10 ** 400}, {"vary": {"ground": [[1]]}}, {"model": []},
                     {"units": []}):
            assert self.c.error("POST", "/api/update", body)["message"]
        assert self.c.call("GET", "/api/state")["revision"] == 0

    def test_no_lines_still_gives_a_range(self):
        for mode in ("electronic", "rotational"):
            d = self.c.call("POST", "/api/update", {"mode": mode, "params": {"mu_b": 0}})
            s = d["stats"]
            assert s["n_lines"] == 0 and s["freq_min"] is None and s["full_lo"] < s["full_hi"]
            v = self.c.call("GET", f"/api/view?lo={s['full_lo']}&hi={s['full_hi']}")
            assert v["lines"] == {"freq": [], "intensity": [], "label": [], "total": 0}
            assert max(v["max"]) == 0 and len(v["min"]) == v["bins"] == 1500

    def test_failed_simulation_does_not_lock_the_user_out(self):
        line = self.first_line()
        self.c.call("POST", "/api/assign", {"lower": line["lower"], "upper": line["upper"],
                                            "observed": line["freq"]})
        fail = mock.patch.object(self.app.session, "simulate", side_effect=ValueError("inf"))
        with fail:
            d = self.c.call("POST", "/api/update", {"te": 5.0})
            assert d["stats"]["n_lines"] == 0 and d["stats"]["warnings"]
            assert d["assignments"][0]["calc"] is None and d["assignments"][0]["label"]
            assert self.c.error("GET", "/api/view?lo=1&hi=2")["message"]
        assert self.c.call("POST", "/api/undo")["stats"]["n_lines"] > 0

    def test_simulation_and_unexpected_errors(self):
        with mock.patch.object(self.app.session, "simulate", side_effect=SimulationError("no")):
            assert self.c.error("GET", "/api/view?lo=1&hi=2") == {"message": "no", "field": None}
        err = io.StringIO()
        with (mock.patch.object(self.app.session, "undo", side_effect=RuntimeError("secret")),
              contextlib.redirect_stderr(err)):
            e = self.c.error("POST", "/api/undo", status=500)
        assert "secret" not in e["message"]
        assert "RuntimeError: secret" in err.getvalue() and self.c.token not in err.getvalue()
        self.c.call("GET", "/api/state")

    def test_view(self):
        d = self.c.call("POST", "/api/update", {"params": {"temperature": 100, "jmax": 30}})
        lo, hi = d["stats"]["full_lo"], d["stats"]["full_hi"]
        v = self.c.call("GET", f"/api/view?lo={lo}&hi={hi}&bins=700")
        assert (v["lo"], v["hi"], v["bins"], v["revision"]) == (lo, hi, 700, 1)
        low, high = self.app.session.trace(lo, hi, 700)
        np.testing.assert_allclose(v["max"], high, rtol=1e-9)
        np.testing.assert_allclose(v["min"], low, rtol=1e-9)
        lines, every = v["lines"], self.app.session.simulate().lines
        assert lines["total"] == len(every) > 400 == len(lines["freq"]) == len(lines["label"])
        np.testing.assert_array_equal(lines["intensity"], np.sort(every.intensity)[:-401:-1])
        for k in (0, 200, 399):
            want = self.app.session.near(lines["freq"][k], 1e-9)
            assert lines["label"][k] in [w["label"] for w in want]
        # a narrow window only holds its own lines
        f = lines["freq"][0]
        v = self.c.call("GET", f"/api/view?lo={f - .01}&hi={f + .01}&bins=10")
        assert f in v["lines"]["freq"] and all(abs(x - f) <= .011 for x in v["lines"]["freq"])

    def test_bad_queries(self):
        for q in ("", "lo=1", "lo=2&hi=1", "lo=nan&hi=1", "lo=0&hi=inf", "lo=-1e308&hi=1e308",
                  "lo=0&hi=1&bins=0", "lo=0&hi=1&bins=1e9", "lo=0&hi=1&bins=2.5", "lo=x&hi=1"):
            with self.subTest(q=q):
                assert self.c.error("GET", "/api/view?" + q)["field"]
        assert self.c.error("GET", "/api/near?freq=1")["field"] == "tol"
        assert self.c.error("GET", "/api/near?freq=1&tol=-1")["field"] == "tol"
        self.c.error("GET", "/api/near?" + "a=1&" * 100)

    def test_data(self):
        x = np.linspace(22490, 22510, 5001)
        body = "\n".join(f"{a:.6f} {np.sin(a) + 2:.6f}" for a in x).encode()
        d = self.c.call("POST", "/api/data?name=..%2Fa%0D%0Ab.dat&x_unit=native", body)
        (ds,) = d["datasets"]
        assert (ds["n"], ds["x_min"], ds["x_max"]) == (5001, 22490, 22510)
        assert ds["name"] == "ab.dat"
        v = self.c.call("GET", "/api/view?lo=22495&hi=22505&bins=100")["data"][0]
        assert v["id"] == ds["id"] and len(v["x"]) == len(v["min"]) == len(v["max"]) == 102
        assert v["x"][0] < 22495 and v["x"][-1] > 22505             # one neighbour each side
        v = self.c.call("GET", "/api/view?lo=22495.001&hi=22495.002&bins=100")["data"][0]
        np.testing.assert_allclose(v["x"], [22495, 22495.004], atol=1e-9)
        assert len(self.c.call("GET", "/api/view?lo=1&hi=2&bins=9")["data"][0]["x"]) == 1
        for te in (1, 2, 3):
            d = self.c.call("POST", "/api/update", {"te": te, "merge": "m"})
        assert d["state"]["te"] == 3 and "merge" not in d["state"]
        assert self.c.call("POST", "/api/undo")["state"]["te"] == 22500
        assert self.c.error("POST", "/api/update", {"te": 1, "merge": 5})["field"] == "merge"
        assert self.c.call("DELETE", "/api/data/" + ds["id"])["datasets"] == []
        assert self.c.error("DELETE", "/api/data/" + ds["id"])["field"] == "data"
        assert self.c.error("POST", "/api/data?name=x", b"")["field"] == "data"
        self.c.error("POST", "/api/data?name=x", b"not a spectrum")
        # the content is never taken as a path
        self.c.error("POST", "/api/data?name=x", __file__.encode())

    def test_assignments(self):
        line = self.first_line()
        body = {"lower": line["lower"], "upper": line["upper"], "observed": line["freq"] + .5}
        (a,) = self.c.call("POST", "/api/assign", body)["assignments"]
        assert a["label"] == line["label"] and abs(a["residual"] - .5) < 1e-8
        one = "/api/assignment/" + a["id"]
        d = self.c.call("POST", one, {"weight": 2, "active": False})
        assert d["assignments"][0]["weight"] == 2 and d["stats"]["rms"] is None
        d = self.c.call("POST", one, {"active": True})
        assert abs(d["stats"]["rms"] - .5) < 1e-8 and d["fit"]["n_active"] == 1
        for bad, field in [({"weight": -1}, "weight"), ({"active": 1}, "active"),
                           ({"x": 1}, "x")]:
            assert self.c.error("POST", one, bad)["field"] == field
        self.c.error("POST", "/api/assignment/nope", {"weight": 1})
        for bad, field in [({"lower": [0]}, "lower"), ({"upper": [1, 1, 1.5]}, "upper"),
                           ({"observed": None}, "observed"), ({"snap": "a"}, "snap"),
                           ({"upper": [99, 0, 99]}, None)]:
            assert self.c.error("POST", "/api/assign", body | bad)["field"] == field
        self.c.error("POST", "/api/assignments/remove", {"ids": "abc"})
        d = self.c.call("POST", "/api/assignments/remove", {"ids": [a["id"]]})
        assert d["assignments"] == []

    def test_fit(self):
        assert self.c.error("POST", "/api/fit", {})["field"] == "fit"
        assert self.c.error("POST", "/api/fit/accept")["field"] == "fit"
        s = self.app.session
        for i in (0, 5, 10, 15):
            line = s.line(i)
            s.assign(line["lower"], line["upper"], line["freq"] + .25)
        r = self.c.call("POST", "/api/fit", {})
        assert r["fit"]["converged"] and r["fit"]["n_lines"] == 4
        assert isinstance(r["summary"], str)
        assert abs(r["fit"]["params"][0]["value"] - 22500.25) < 1e-6
        d = self.c.call("POST", "/api/fit/accept")
        assert abs(d["state"]["te"] - 22500.25) < 1e-6 and d["stats"]["rms"] < 1e-6
        with self.app._server.fitting:
            assert self.c.error("POST", "/api/fit", {}, status=409)["message"]

    def test_jobs(self):
        from tests.test_spectrum_fits import measured
        c = self.c
        assert c.call("GET", "/api/fit/job") == {"kind": None, "running": False}
        assert c.error("POST", "/api/fit/assign", {"tolerance": "x"})["field"] == "tolerance"
        assert c.error("POST", "/api/fit/profile", {"bounds": []})["field"] == "bounds"
        self.app.session.open_bytes(json.dumps(measured().to_dict()).encode())

        def wait():
            while (j := c.call("GET", "/api/fit/job"))["running"]:
                time.sleep(.02)
            return j
        assert c.call("POST", "/api/fit/assign", {})["kind"] == "assign"
        j = wait()
        assert j["error"] is None and len(j["result"]["assignments"]) > 40 and j["summary"]
        assert len(c.call("POST", "/api/fit/accept")["assignments"]) > 40
        b = c.call("POST", "/api/fit/bounds", {})["bounds"]
        assert {r["name"] for r in b} == {"A", "B", "C", "te"}
        c.call("POST", "/api/fit/profile", {"bounds": b, "seed": 1})
        assert c.error("POST", "/api/fit", {}, status=409)["field"] == "fit"
        c.call("POST", "/api/fit/cancel", {})
        j = wait()
        assert j["cancelled"] and j["error"] and "result" not in j
        c.call("POST", "/api/fit/profile", {"bounds": [b[0] | {"lo": 5, "hi": 4}]})
        assert wait()["error"]["message"]

    def test_tables(self):
        t = self.c.call("GET", "/api/table/ground?filter=J%3C%3D2&limit=3")
        assert t["total"] >= 3 and len(t["rows"]) == 3 and "revision" in t
        assert self.c.call("GET", "/api/table/lines?sort=int&descending=1")["rows"][0]["intensity"] == 1
        assert self.c.error("GET", "/api/table/ground?filter=zz%3D1")["field"] == "filter"
        self.c.error("GET", "/api/table/other", status=404)
        r, body = self.c.raw("GET", "/api/table/ground?format=tsv")
        assert r.status == 200 and body.startswith(b"label\tE\tpop\n")

    def test_close_cancels_a_fit(self):
        seen, started = [], threading.Event()

        def fit(session, *, cancel):
            started.set()
            seen.append(cancel.wait(10))
            raise InputError("The fit was cancelled.", "fit")
        with mock.patch.object(specnu.Session, "fit", fit):
            t = threading.Thread(target=lambda: self.exchange(
                self.head("POST /api/fit HTTP/1.1", "Content-Length: 0")))
            t.start()
            assert started.wait(10)
            self.app.close()
            t.join(10)
        assert seen == [True] and not t.is_alive()

    def test_project_with_data(self):
        self.c.call("POST", "/api/data?name=a.csv", b"1,0\n1.5,2\n2,0\n2.5,-3\n")
        project = self.c.raw("GET", "/api/export/project")[1]
        (old,) = self.c.call("GET", "/api/state")["datasets"]
        self.c.call("DELETE", "/api/data/" + old["id"])
        assert self.c.call("POST", "/api/open", project)["datasets"] == [old]
        (d,) = self.c.call("GET", "/api/view?lo=1&hi=3&bins=2")["data"]
        assert (d["x"], d["min"], d["max"]) == ([1.5, 2.5], [0, -3], [2, 0])
        line = self.first_line()
        d = self.c.call("POST", "/api/assign", {"lower": line["lower"], "upper": line["upper"],
                                                "observed": 2.0, "snap": 0.6})
        assert d["assignments"][0]["observed"] == 1.5

    def test_data_tabs_and_settings(self):
        body = "\n".join(f"{x:.3f} {1 + (abs(x - 22500) < 0.02):.1f}" for x in np.arange(22490, 22510, 0.01)).encode()
        a = self.c.call("POST", "/api/data?name=a.dat", body)["datasets"][0]
        (a, b) = self.c.call("POST", "/api/data?name=b.dat", body)["datasets"]
        assert b["current"] and not a["current"] and b["file"] == "b.dat" and b["read_as"] == "cm-1"
        d = self.c.call("POST", f"/api/data/{a['id']}", {"select": True})
        assert [x["current"] for x in d["datasets"]] == [True, False]
        v = self.c.call("GET", "/api/view?lo=22495&hi=22505&bins=50")
        assert [x["id"] for x in v["data"]] == [a["id"]]            # only the selected data
        d = self.c.call("POST", f"/api/data/{a['id']}", {"name": "  Jet\nscan  ", "shift": 1.5, "scale": 2,
                                                         "offset": -1, "fit": False})
        x = d["datasets"][0]
        assert (x["name"], x["x_min"], x["fit"], x["file"]) == ("Jet scan", 22491.5, False, "a.dat")
        y = self.c.call("GET", "/api/view?lo=22499&hi=22503&bins=4000")["data"][0]
        assert max(y["max"]) == 3                                  # 2 * 2 - 1
        for bad, field in [({"name": ""}, "data.name"), ({"name": "x" * 101}, "data.name"),
                           ({"scale": 0}, "data.scale"), ({"shift": "1"}, "data.shift"),
                           ({"fit": 1}, "data.fit"), ({"bands": ["b9"]}, "data.bands"),
                           ({"colour": 1}, "data.colour"), ({"select": "yes"}, "select")]:
            with self.subTest(bad=bad):
                assert self.c.error("POST", f"/api/data/{a['id']}", bad)["field"] == field
        assert self.c.error("POST", "/api/data/nope", {"select": True})["field"] == "data"
        assert self.c.error("POST", "/api/data/nope", {})["field"] == "data"
        j = self.c.call("POST", "/api/fit/assign", {"data": a["id"]})
        while j["running"]:
            time.sleep(0.05)
            j = self.c.call("GET", "/api/fit/job")
        assert j["error"]["field"] == "data" and "not used in fits" in j["error"]["message"]
        assert self.c.call("POST", "/api/undo")["datasets"][0]["name"] == "a.dat"
        # export of the visible measured data follows the name and the settings
        self.c.call("POST", "/api/redo")
        r, text = self.c.raw("GET", f"/api/export/data?id={a['id']}&lo=22499.99&hi=22500.03")
        assert r.status == 200 and "Jet scan-cm-1.txt" in r.getheader("Content-Disposition")
        rows = [list(map(float, line.split("\t"))) for line in text.decode().splitlines()]
        assert rows[0][0] == 22499.99 and {row[1] for row in rows} <= {1.0, 3.0}
        self.c.error("GET", "/api/export/data?id=nope")

    def test_data_preview(self):
        body = "\n".join(f"{x:.4f} 1" for x in np.linspace(444, 445, 100)).encode()
        p = self.c.call("POST", "/api/data/preview?name=c%2Fscan.txt", body)
        assert (p["name"], p["n"], p["x_min"], p["x_max"], p["guess"]) == ("scan.txt", 100, 444, 445, "nm")
        assert self.c.call("GET", "/api/state")["datasets"] == []            # nothing added yet
        assert self.c.error("POST", "/api/data?preview=wrong&x_unit=nm")["field"] == "data"
        d = self.c.call("POST", f"/api/data?preview={p['key']}&x_unit=nm")["datasets"][0]
        assert d["read_as"] == "nm" and d["x_unit"] == "nm" and abs(d["x_max"] - 1e7 / 444) < 1e-6
        assert self.c.error("POST", f"/api/data?preview={p['key']}")["field"] == "data"   # used once
        p = self.c.call("POST", "/api/data/preview?name=m.txt", b"674000 1\n674100 2\n674200 1\n")
        d = self.c.call("POST", f"/api/data?preview={p['key']}&x_unit=MHz")["datasets"][1]
        assert d["read_as"] == "MHz" and abs(d["x_min"] - 674000 / 29979.2458) < 1e-9
        assert self.c.error("POST", "/api/data/preview", b"")["field"] == "data"
        assert self.c.error("POST", "/api/data?name=x&x_unit=eV", b"1 2\n2 3\n")["field"] == "x_unit"

    def test_export_and_open(self):
        line = self.first_line()
        self.c.call("POST", "/api/assign", {"lower": line["lower"], "upper": line["upper"],
                                            "observed": line["freq"]})
        r, body = self.c.raw("GET", "/api/export/spectrum?lo=22490&hi=22510&points=101")
        assert r.status == 200 and r.getheader("Content-Type").startswith("text/plain")
        table = np.loadtxt(io.BytesIO(body))
        np.testing.assert_allclose(table[:, 0], np.linspace(22490, 22510, 101))
        np.testing.assert_allclose(table[:, 1], self.app.session.profile(22490, 22510, 101)[1],
                                   rtol=1e-8)
        rows = self.c.raw("GET", "/api/export/lines")[1].decode().splitlines()
        assert rows[0].startswith("frequency_cm-1,intensity_cm_per_molecule,upper_J,upper_Ka")
        assert len(rows) == 1 + len(self.app.session.simulate().lines)
        assert len(rows[0].split(",")) == len(rows[1].split(",")) == 9
        rows = self.c.raw("GET", "/api/export/assignments")[1].decode().splitlines()
        assert len(rows) == 2 and float(rows[1].split(",")[6]) == line["freq"]
        self.c.error("GET", "/api/export/passwords", status=404)
        self.c.error("GET", "/api/export/spectrum?points=1")

        r, project = self.c.raw("GET", "/api/export/project")
        assert 'filename="specnu.specnu.json"' in r.getheader("Content-Disposition")
        self.c.call("POST", "/api/update", {"te": 1000.0})
        d = self.c.call("POST", "/api/open", project)
        assert d["state"]["te"] == 22500 and len(d["assignments"]) == 1
        doc = json.loads(project)
        for bad in (b"", b"{}", b"\x00\x01", project[:-5], "[" * 100000, "[]",
                    json.dumps(doc | {"te": 10 ** 400}), json.dumps(doc | {"vary": 3})):
            assert self.c.error("POST", "/api/open", bad)["message"]
        assert self.c.call("GET", "/api/state")["revision"] == d["revision"]

    def test_open_a_specview_file(self):
        from tests.test_legacy import made_up_lines, svw
        data = svw(lines=made_up_lines(), files=["C:\\old\\scan.txt"])
        d = self.c.call("POST", "/api/open?name=old.svw", data)
        assert d["state"]["model"] == "spin-rotation" and len(d["assignments"]) == 30
        assert "scan.txt" in d["notes"][0]
        assert "does not have" in self.c.error("POST", "/api/open?name=a.svw", svw("SOCJT"))["message"]

    def test_download_names(self):
        for title in ('a"; x=1\r\nSet-Cookie: a=b', "../../etc/passwd", "Spektrum \u00e4\u4e2d",
                      "\ud800", "..."):
            with self.subTest(title=ascii(title)):
                self.c.call("POST", "/api/update", {"title": title})
                r, _ = self.c.raw("GET", "/api/export/project")
                assert r.status == 200 and r.getheader("Set-Cookie") is None
                cd = r.getheader("Content-Disposition")
                assert cd.isascii() and cd.count('"') == 2 and "/" not in cd and "\\" not in cd
        assert "%C3%A4" in server.content_disposition("\u00e4.txt")


class Security(ServerCase):
    def test_token(self):
        for h in ({}, {"X-Specnu-Token": ""}, {"X-Specnu-Token": "x" * 43},
                  {"X-Specnu-Token": "\xe9"}, {"Cookie": "token=" + self.c.token}):
            for method, path in (("GET", "/api/state"), ("POST", "/api/undo"),
                                 ("GET", "/api/nope")):
                self.c.error(method, path, status=403, token=False, headers=h)
        self.c.error("GET", "/api/state?token=" + self.c.token, status=403, token=False)
        with server.App() as other:
            assert other.url.partition("#")[2] != self.app.url.partition("#")[2]
        assert self.c.token not in repr(self.app)

    def test_host_and_origin(self):
        own = f"127.0.0.1:{self.app.port}"
        for host in ("evil.example", "127.0.0.1", f"evil.example:{self.app.port}", "",
                     "127.0.0.1:1", f"localhost:{self.app.port}", own + ".evil.example"):
            for path in ("/", "/api/state"):
                self.c.error("GET", path, status=403, headers={"Host": host})
        for origin in ("null", "http://evil.example", "https://" + own, "http://127.0.0.1", ""):
            for path in ("/", "/api/state"):
                self.c.error("GET", path, status=403, headers={"Origin": origin})
        self.c.call("GET", "/api/state", headers={"Origin": "http://" + own})
        out = self.exchange(b"GET / HTTP/1.1\r\nConnection: close\r\n\r\n")
        assert b" 403 " in out.splitlines()[0]
        out = self.exchange(self.head("GET /api/state HTTP/1.1", "Host: x", "Connection: close"))
        assert b" 403 " in out.splitlines()[0]

    def test_preflight_gets_nothing(self):
        r, _ = self.c.raw("OPTIONS", "/api/update", token=False, headers={
            "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        assert r.status == 403
        assert not [k for k, _ in r.getheaders() if k.lower().startswith("access-control")]

    def test_static(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        web = pathlib.Path(tmp.name, "web")
        web.mkdir()
        for name in ("index.html", "app.js", "style.css", "icon.svg", "f.woff2", "notes.txt",
                     "old.html", "x.py"):
            (web / name).write_text(name)
        pathlib.Path(tmp.name, "secret.js").write_text("secret")
        with mock.patch.object(server, "WEB", web):
            app = server.App()
        self.addCleanup(app.close)
        c = self.client(app)
        for path, body, kind in [("/", "index.html", "text/html"),
                                 ("/?a=1", "index.html", "text/html"),
                                 ("/app.js", "app.js", "text/javascript"),
                                 ("/style.css", "style.css", "text/css"),
                                 ("/icon.svg", "icon.svg", "image/svg+xml"),
                                 ("/f.woff2", "f.woff2", "font/woff2")]:
            r, data = c.raw("GET", path, token=False)
            assert (r.status, data.decode()) == (200, body), path
            assert r.getheader("Content-Type").startswith(kind)
            csp = r.getheader("Content-Security-Policy")
            assert "default-src 'none'" in csp and "unsafe" not in csp
            assert r.getheader("X-Content-Type-Options") == "nosniff"
            assert r.getheader("Referrer-Policy") == "no-referrer"
            assert r.getheader("Cache-Control") == "no-store"
        for path in ("/notes.txt", "/old.html", "/x.py", "/../secret.js", "/web/app.js",
                     "/%2e%2e/secret.js", "/..%5csecret.js", "/..\\secret.js", "/app.js/",
                     "/app.js%00", "/app.js::$DATA", "/C:/Windows/win.ini", "/APP.JS"):
            with self.subTest(path=path):
                c.error("GET", path, status=404)
        c.error("POST", "/", "x", status=405)

    def test_page_has_tabs_data_section_and_menu(self):
        page = self.c.raw("GET", "/", token=False)[1].decode()
        for element in ('id="views" role="tablist"', 'id="plot" role="tabpanel"', 'id="tab-import"',
                        'id="menu" class="pop" role="menu"', 'id="data-props"', 'id="data-name"',
                        'id="data-shift"', 'id="data-scale"', 'id="data-offset"', 'id="data-fit"',
                        'id="data-bands"', 'id="no-data"', 'id="no-data-simulate"', 'id="fit-data"'):
            with self.subTest(element=element):
                assert element in page
        assert " style=" not in page and "<script>" not in page        # nothing the CSP would block
        script = self.c.raw("GET", "/app.js", token=False)[1].decode()
        for text in ("data/preview", "Import and set up simulation", "Rename this plot…",
                     "Export visible range…", "Remove assignment", "Lines near here", "'F10'"):
            with self.subTest(text=text):
                assert text in script

    def test_missing_page(self):
        with mock.patch.object(server, "WEB", pathlib.Path("no-such-folder")):
            app = server.App()
        self.addCleanup(app.close)
        r, body = self.client(app).raw("GET", "/", token=False)
        assert r.status == 200 and b"missing" in body

    def test_unknown_addresses(self):
        for path in ("/api/", "/api/nope", "/api/state/x", "/api/data/", "/api/export/"):
            self.c.error("GET", path, status=404)
        self.c.error("POST", "/api/state", status=405)
        for path in ("/api/undo", "/api/update", "/api/fit/accept", "/api/data/x"):
            self.c.error("GET", path, status=405)
        for method in ("PUT", "PATCH", "OPTIONS"):
            self.c.error(method, "/api/state", status=405)
        assert b" 501 " in self.exchange(self.head("BREW /api/state HTTP/1.1"))

    def test_size_limits(self):
        for path, size in (("/api/update", server.MAX_JSON + 1), ("/api/open", (256 << 20) + 1),
                           ("/api/data", 10 ** 14), ("/api/update", "9" * 30)):
            # only the headers are sent: the answer must not wait for the body
            start = time.perf_counter()
            with socket.create_connection(("127.0.0.1", self.app.port), timeout=10) as s:
                s.sendall(self.head(f"POST {path} HTTP/1.1", f"Content-Length: {size}"))
                out = s.recv(65536)
            assert out.split()[1] in (b"413", b"400"), out
            assert b"Connection: close" in out and time.perf_counter() - start < 1
        self.c.error("POST", "/api/update", b" " * (server.MAX_JSON + 1), status=413)
        self.c.error("GET", "/api/state", b"x", status=413)

    def test_chunked_and_smuggling(self):
        inner = self.head("POST /api/undo HTTP/1.1", "Content-Length: 0")
        n = len(inner)
        self.c.call("POST", "/api/update", {"te": 1.0})
        for lines in (["Transfer-Encoding: chunked"],
                      ["Transfer-Encoding: chunked", f"Content-Length: {n}"],
                      [f"Content-Length: {n}", "Content-Length: 0"], ["Content-Length: +5"],
                      ["Content-Length: -1"], [f"Content-Length : {n}"]):
            with self.subTest(lines=lines):
                out = self.exchange(self.head("POST /api/update HTTP/1.1", *lines) + inner, True)
                assert out.count(b"HTTP/1.1 ") == 1 and out.split()[1] in (b"411", b"400"), out
        wrong = self.head("POST /api/update HTTP/1.1", f"Content-Length: {n}")
        out = self.exchange(wrong.replace(self.c.token.encode(), b"wrong") + inner)
        assert out.count(b"HTTP/1.1 ") == 1 and b" 403 " in out.splitlines()[0]
        assert self.c.call("GET", "/api/state")["state"]["te"] == 1.0

    def test_garbage(self):
        for data in (b"hello\r\n\r\n", b"GET / HTTP/9.9\r\n\r\n", b"GET " + b"a" * 70000,
                     b"GET / HTTP/1.1\r\n" + b"A: b\r\n" * 200 + b"\r\n"):
            assert self.exchange(data, True).startswith(b"HTTP/1.1 4") or b"9.9" in data
        # a body that ends early is dropped, not used
        assert self.exchange(self.head("POST /api/update HTTP/1.1", "Content-Length: 9") + b"{",
                             True) == b""
        self.c.call("GET", "/api/state")

    def test_expect_continue(self):
        with socket.create_connection(("127.0.0.1", self.app.port), timeout=10) as s:
            s.sendall(self.head("POST /api/update HTTP/1.1", "Content-Length: 11",
                                "Expect: 100-continue", "Connection: close"))
            assert s.recv(1000) == b"HTTP/1.1 100 Continue\r\n\r\n"
            s.sendall(b'{"te": 2.5}')
            assert s.recv(1000).startswith(b"HTTP/1.1 200 ")
        out = self.exchange(self.head("POST /api/update HTTP/1.1", "Content-Length: 99999999",
                                      "Expect: 100-continue"), True)
        assert out.startswith(b"HTTP/1.1 413 ")

    def test_idle_timeout(self):
        with mock.patch.object(server.Handler, "timeout", 0.2):
            start = time.perf_counter()
            assert self.exchange(b"GET / HT") == b""
            assert self.exchange(self.head("POST /api/update HTTP/1.1",
                                           "Content-Length: 9")) == b""
            assert time.perf_counter() - start < 3


class Connections(ServerCase):
    def test_keep_alive(self):
        self.c.call("GET", "/api/state")
        sock = self.c.conn.sock
        self.c.error("POST", "/api/update", {"te": "x"})
        self.c.error("GET", "/api/nope", status=404)
        self.c.error("GET", "/api/state", status=403, token=False)
        self.c.call("POST", "/api/update", {"te": 5.0})
        assert self.c.conn.sock is sock
        (served,) = self.app._server._open
        assert served.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)

    def test_concurrent_clients(self):
        errors, stop = [], threading.Event()

        def write(c, k):
            for i in range(10):
                d = c.call("POST", "/api/update", {"te": 10000.0 * k + i + 1000,
                                                   "constants": {"ground": {"A": 5 + k / 10}}})
                # te and the line range come from one consistent state
                s = d["stats"]
                assert s["freq_min"] - 200 < d["state"]["te"] < s["freq_max"] + 200

        def read(c, _):
            while not stop.is_set():
                s = c.call("GET", "/api/state")["stats"]
                v = c.call("GET", f"/api/view?lo={s['full_lo']}&hi={s['full_hi']}&bins=200")
                assert len(v["min"]) == 200 and len(v["lines"]["freq"]) <= v["lines"]["total"]

        def guard(fn, *a):
            try:
                fn(*a)
            except BaseException as e:
                errors.append(repr(e))
        threads = [threading.Thread(target=guard, args=(fn, self.client(), k))
                   for fn in (write, read) for k in range(10)]
        for t in threads:
            t.start()
        for t in threads[:10]:
            t.join(60)
        stop.set()
        for t in threads[10:]:
            t.join(60)
        assert not errors, errors
        assert self.c.call("GET", "/api/state")["revision"] == 100

    def test_slow_plot_does_not_block_edits(self):
        started, release, got = threading.Event(), threading.Event(), []
        real, c = specnu.Session.trace, self.client()

        def slow(session, *a):
            started.set()
            release.wait(10)
            return real(session, *a)
        with mock.patch.object(specnu.Session, "trace", slow):
            t = threading.Thread(target=lambda: got.append(
                c.call("GET", "/api/view?lo=22490&hi=22510")))
            t.start()
            assert started.wait(10)
            self.c.call("POST", "/api/update", {"te": 1.0})
            release.set()
            t.join(10)
        assert got[0]["revision"] == 0 and max(got[0]["max"]) > 0      # one consistent state

    def test_close_frees_the_port(self):
        app = server.App()
        self.addCleanup(app.close)
        self.client(app).call("GET", "/api/state")      # leaves an idle keep-alive connection
        with self.assertRaises(OSError):
            server.App(port=app.port)
        start = time.perf_counter()
        app.close()
        app.close()
        assert time.perf_counter() - start < 1
        with server.App(port=app.port) as again:
            self.client(again).call("GET", "/api/state")
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", app.port), timeout=3).close()


class Decimate(unittest.TestCase):
    def test_matches_a_plain_loop(self):
        rng = np.random.default_rng(1)
        for n, bins in ((1, 5), (7, 50), (1000, 13), (3000, 1000)):
            x = np.unique(rng.uniform(0, 10, n) ** 2 / 10)
            y = rng.normal(size=len(x))
            lo, hi = 1.0, 8.0
            edges = np.linspace(lo, hi, bins + 1)
            want = []
            for b in range(bins):
                m = (x >= edges[b]) & (x < edges[b + 1])
                if m.any():
                    want.append(((edges[b] + edges[b + 1]) / 2, y[m].min(), y[m].max()))
            got = np.array(server.decimate_xy(x, y, lo, hi, bins)).T
            np.testing.assert_allclose(got, np.array(want).reshape(-1, 3))

    def test_edges(self):
        x, y = np.array([0., 1., 2.]), np.array([5., 6., 7.])
        c, lo, hi = server.decimate_xy(x, y, 0, 2, 2)
        assert (c.tolist(), lo.tolist(), hi.tolist()) == ([.5, 1.5], [5, 6], [5, 7])
        for a, b in ((-2, -1), (3, 4), (.2, .8)):
            assert len(server.decimate_xy(x, y, a, b, 4)[0]) == 0
        assert len(server.decimate_xy(x[:0], y[:0], 0, 1, 4)[0]) == 0

    def test_json_has_no_nan(self):
        d = {"a": float("nan"), "b": [1.0, float("inf")], "c": np.array([1, np.nan]),
             "d": np.float64("-inf"), "e": np.int64(3), "f": (True, "NaN")}
        assert json.loads(server.to_json(d)) == {"a": None, "b": [1.0, None], "c": [1.0, None],
                                                 "d": None, "e": 3, "f": [True, "NaN"]}


class Launch(unittest.TestCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main([str(a) for a in args])
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_launch(self):
        s, out = specnu.Session(), io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("webbrowser.open") as browser:
            with specnu.launch(s, block=False) as app:
                assert app.session is s and app.url in out.getvalue() and out.getvalue().isascii()
                browser.assert_called_once_with(app.url)
            with mock.patch.object(sys, "ps1", ">>> ", create=True):
                specnu.launch(open_browser=False).close()
            with mock.patch.object(server.App, "wait", side_effect=KeyboardInterrupt) as wait:
                app = specnu.launch(open_browser=False, block=True)
            assert wait.called and app._closed
        assert "Stopped." in out.getvalue()

    def test_other_interfaces_warn(self):
        # Nothing is opened to the network here: only the check is replaced.
        out, err = io.StringIO(), io.StringIO()
        with (contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
              mock.patch.object(server.App, "is_loopback", False)):
            specnu.launch(open_browser=False, block=False).close()
        assert "WARNING" in err.getvalue() and "token" not in err.getvalue()

    def test_version_and_usage(self):
        code, out, _ = self.run_cli("--version")
        assert (code, out.strip()) == (0, f"specnu {specnu.__version__}")
        for port in ("70000", "x", "-1", "0000000099999"):
            code, _, err = self.run_cli(f"--port={port}")
            assert code == 2 and "between 0 and 65535" in err

    def test_user_errors_are_one_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / "bad.json").write_text("{")
            (tmp / "deep.json").write_text("[" * 100000)
            (tmp / "other.json").write_text("{}")
            (tmp / "bin.json").write_bytes(b"\xff\x00")
            (tmp / "\u4e2d.dat").write_text("hello")
            for f in (*tmp.iterdir(), tmp / "missing.dat", tmp / "missing.json", tmp):
                with self.subTest(file=ascii(f)):
                    code, out, err = self.run_cli(f, "--no-browser")
                    assert code == 1 and not out and err.isascii(), (code, out, err)
                    assert err.startswith("specnu: ") and err.count("\n") == 1, err
        with server.App() as app:
            code, _, err = self.run_cli("--port", app.port, "--no-browser")
            assert code == 1 and err.count("\n") == 1, err
        code, _, err = self.run_cli("--host", "no such host", "--no-browser")
        assert code == 1 and err.count("\n") == 1, err

    def test_opens_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            s = specnu.Session()
            s.update({"te": 77.0})
            s.save(tmp / "p.specnu.json")
            (tmp / "d.dat").write_text("1 2\n3 4\n")
            with mock.patch.object(server, "launch") as launch:
                assert self.run_cli(tmp / "p.specnu.json")[0] == 0
                assert launch.call_args[0][0].state["te"] == 77
                assert self.run_cli(tmp / "d.dat", "--port", 5, "--no-browser")[0] == 0
                assert launch.call_args[0][0].datasets[0].x.tolist() == [1, 3]
                assert launch.call_args[1] == {"host": "127.0.0.1", "port": 5,
                                               "open_browser": False, "block": True}

    def test_real_process(self):
        p = subprocess.Popen([sys.executable, "-m", "specnu", "--no-browser"], cwd=SRC,
                             stdout=subprocess.PIPE, text=True)
        try:
            base, _, token = p.stdout.readline().split()[-1].partition("/#token=")
            c = http.client.HTTPConnection(base.removeprefix("http://"), timeout=20)
            c.request("GET", "/api/state", headers={"X-Specnu-Token": token})
            assert c.getresponse().status == 200
            c.close()
        finally:
            p.kill()
            p.wait()
            p.stdout.close()


if __name__ == "__main__":
    unittest.main()
