"""The views of the web page: energy levels, Fortrat diagram, Loomis-Wood plot and difference; the
families and groups in its menus; switching models; and the syntax of the scripts."""
import pathlib
import shutil
import subprocess
import unittest
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np

import specnu
from specnu import diagrams
from specnu.models import get_model, list_models
from specnu.models.families import OTHER, constant_group, family, order
from specnu.session import InputError, Session

from tests.test_server import ServerCase

WEB = pathlib.Path(specnu.__file__).parent / "web"


def with_data(scale=0.7, base=0.2, noise=0.0, **state):
    """A session whose data are its own simulation, scaled, on a baseline."""
    s = Session()
    if state:
        s.update(state)
    f = s.simulate().lines.freq
    x = np.arange(f[0] - 1, f[-1] + 1, 0.002)
    lo, hi = s.trace(x[0] - 0.001, x[-1] + 0.001, len(x))
    y = hi / hi.max() * scale + base + noise * np.random.default_rng(1).normal(size=len(x))
    s.load_data("\n".join(f"{a:.6f} {b:.9f}" for a, b in zip(x, y)).encode(), name="own.dat")
    return s


class Metadata(unittest.TestCase):
    def test_atoms_have_no_rotational_slope(self):
        for name in ("atom", "atom-field"):
            for state in diagrams.levels(Session(name))["states"]:
                assert not any(state["B"].values()), name
        assert all(s["B"]["J"] > 0 for s in diagrams.levels(Session("linear-singlet"))["states"])

    def test_every_registered_model_has_a_family_and_groups(self):
        pairs = order(map(get_model, list_models()))
        assert sorted(m.name for m, _ in pairs) == sorted(list_models())
        headings = [f for _, f in pairs]
        assert OTHER not in headings
        runs = 1 + sum(a != b for a, b in zip(headings, headings[1:]))
        assert runs == len(set(headings))                       # no family is listed twice
        for m, _ in pairs:
            for c in m.constants:
                assert constant_group(m, c), (m.name, c.name)
        m = get_model("asymmetric-top")
        by = {c.name: constant_group(m, c) for c in m.constants}
        assert by["A"] == by["C"] == "Rotation" and by["DJ"] == by["dK"] == "Quartic distortion"

    def test_an_unknown_model(self):
        c = SimpleNamespace(name="zz", help="", kind="energy")
        m = SimpleNamespace(name="strange", title="Something new", qn_names=("J",), constants=(c,))
        assert family(m) == OTHER and constant_group(m, c) == "Other constants"
        m.family, m.groups = "My models", {"zz": "My constants"}
        assert family(m) == "My models" and constant_group(m, c) == "My constants"
        assert [f for _, f in order([m, get_model("linear-singlet")])] == ["Linear molecules", "My models"]


class Diagrams(unittest.TestCase):
    def test_levels_of_a_linear_molecule(self):
        s = Session("linear-singlet")
        s.update({"constants": {"ground": {"B": 1.5, "D": 0.0}, "excited": {"B": 1.4, "D": 0.0}}})
        g, x = diagrams.levels(s)["states"]
        assert (g["state"], x["state"]) == ("ground", "excited")
        for doc, B in ((g, 1.5), (x, 1.4)):
            J = np.array(doc["axes"]["J"])
            e = np.array(doc["E"]) - B * J * (J + 1)
            assert np.ptp(e) < 1e-9 * max(doc["E"])
            assert abs(doc["B"]["J"] - B) < 1e-9
        assert doc["total"] == len(doc["E"]) == len(doc["label"])
        J, kT = np.array(g["axes"]["J"]), 0.6950348 * s.state["params"]["temperature"]
        p = (2 * J + 1) * np.exp(-1.5 * J * (J + 1) / kT)
        np.testing.assert_allclose(g["pop"], p / p.max(), rtol=1e-5, atol=1e-12)

    def test_fortrat_of_a_linear_molecule(self):
        s = Session("linear-singlet")
        s.update({"te": 2000.0, "constants": {"ground": {"B": 1.5, "D": 0.0}, "excited": {"B": 1.4, "D": 0.0}}})
        d = diagrams.fortrat(s)
        assert d["total"] == len(d["freq"]) == len(s.simulate().lines)
        for f, J, dJ in zip(d["freq"], d["x"], d["branch"]):
            K = J + dJ
            assert abs(f - (2000 + 1.4 * K * (K + 1) - 1.5 * J * (J + 1))) < 1e-8
        assert {e["branch"]: e["dJ"] for e in d["series"]}.items() >= {"P": -1, "R": 1}.items()

    def test_every_line_is_in_one_series_with_one_line_for_each_J(self):
        for name in ("asymmetric-top", "symmetric-top", "linear-doublet", "spin-rotation"):
            d = diagrams.fortrat(Session(name))
            pairs = list(zip(d["series_of"], d["x"]))
            assert len(set(pairs)) == len(pairs) == d["total"], name
            assert sum(e["n"] for e in d["series"]) == d["total"] or d["n_series"] > len(d["series"])

    def test_loomis_wood_rows(self):
        s = with_data()
        d = diagrams.loomis_wood(s, bins=300)
        assert d["data"] == s.current_data and d["chosen"] == d["series"][0]["key"]
        assert [r["J"] for r in d["rows"]] == sorted(r["J"] for r in d["rows"])
        strongest = max(d["rows"], key=lambda r: r["intensity"])
        t = strongest["trace"]
        peak = t["x"][int(np.argmax(t["max"]))]
        assert abs(peak) < 0.01                     # the data are the simulation itself
        assert min(abs(v) for v in strongest["lines"]["x"]) == 0
        assert max(map(abs, t["x"])) <= d["width"] * 1.05
        r = strongest
        s.assign(r["lower"], r["upper"], r["freq"] + 0.003)
        again = next(q for q in diagrams.loomis_wood(s)["rows"] if q["label"] == r["label"])
        assert again["assigned"]["observed"] == r["freq"] + 0.003 and again["assigned"]["active"]
        assert diagrams.loomis_wood(s, "gone")["chosen"] == d["chosen"]
        part = diagrams.loomis_wood(s, first=2, count=1)["rows"]
        assert [n for n, q in enumerate(part) if "trace" in q] == [2]
        with self.assertRaises(InputError):
            diagrams.loomis_wood(s, width=-1.0)

    def test_difference_finds_scale_and_baseline(self):
        s = with_data(noise=0.001)
        x, rest, info = diagrams.difference(s)
        top = s.trace(x[0], x[-1], 200000)[1].max()
        assert abs(info["scale"] * top / 0.7 - 1) < 0.01 and abs(info["baseline"] - 0.2) < 0.001
        assert info["rms"] < 0.004 and len(rest) == len(x) and not info["coarse"]
        assert diagrams.difference(s)[1] is rest                            # kept until something changes
        s.update({"te": s.state["te"] + 0.1})
        assert diagrams.difference(s)[2]["rms"] > 5 * info["rms"]
        assert diagrams.difference(Session()) is None


class Api(ServerCase):
    def test_diagram_routes(self):
        d = self.c.call("GET", "/api/diagram/levels")
        assert [s["state"] for s in d["states"]] == ["ground", "excited"] and d["revision"] == 0
        assert self.c.call("GET", "/api/diagram/fortrat")["total"] > 0
        d = self.c.call("GET", "/api/diagram/loomis-wood")
        key = d["series"][1]["key"]
        d = self.c.call("GET", f"/api/diagram/loomis-wood?series={quote(key)}&width=0.5&bins=100")
        assert d["chosen"] == key and d["width"] == 0.5 and len(d["rows"][0]["trace"]["x"]) == 100
        self.c.error("GET", "/api/diagram/nothing", status=404)
        assert self.c.error("GET", "/api/diagram/loomis-wood?width=0")["field"] == "width"

    def test_diagrams_follow_the_mode_and_the_model(self):
        for m in self.c.call("GET", "/api/state")["models"]:
            self.c.call("POST", "/api/update", {"model": m["name"]})
            for what in ("levels", "fortrat", "loomis-wood"):
                d = self.c.call("GET", f"/api/diagram/{what}")
                assert d.get("states") or d["series"], (m["name"], what)
        self.c.call("POST", "/api/update", {"model": "asymmetric-top"})
        self.c.call("POST", "/api/update", {"mode": "rotational"})
        assert len(self.c.call("GET", "/api/diagram/levels")["states"]) == 1

    def test_difference_comes_with_the_view(self):
        st = self.c.call("GET", "/api/state")["stats"]
        path = f"/api/view?lo={st['full_lo']}&hi={st['full_hi']}&bins=200"
        assert self.c.call("GET", path + "&difference=1")["difference"] is None       # no data yet
        self.app.session.load_data(WEB.parents[2] / "examples" / "asymmetric-top.dat")
        assert self.c.call("GET", path)["difference"] is None                         # not asked for
        d = self.c.call("GET", path + "&difference=1")["difference"]
        assert len(d["x"]) == len(d["min"]) == len(d["max"]) > 0 and d["rms"] > 0

    def test_model_switch_keeps_the_plot_filled_in_one_step(self):
        before = self.c.call("GET", "/api/state")["state"]
        d = self.c.call("POST", "/api/update", {"model": "spherical-top"})      # has a-type lines only
        assert d["adjusted"] == {"dipole": {"mu_a": 1.0, "mu_b": 0.0, "mu_c": 0.0}, "constants": False}
        assert d["stats"]["n_lines"] > 0
        d = self.c.call("POST", "/api/undo", {})
        assert d["state"]["model"] == before["model"] and d["state"]["params"] == before["params"]
        assert not d["can_undo"]
        assert "adjusted" not in self.c.call("POST", "/api/update", {"model": "symmetric-top"})

    def test_constants_that_do_not_go_with_a_potential(self):
        self.c.call("POST", "/api/update", {"units": "MHz"})
        self.c.call("POST", "/api/update", {"model": "diatomic-dunham"})
        d = self.c.call("POST", "/api/update", {"model": "diatomic-lj"})
        assert d["stats"]["n_lines"] > 0
        if d["adjusted"]["constants"]:
            be = next(c.default for c in get_model("diatomic-lj").constants if c.name == "Be")
            assert abs(d["state"]["constants"]["ground"]["Be"] / (be * 29979.2458) - 1) < 1e-9
        assert self.c.error("POST", "/api/update", {"model": "nothing"})["field"] == "model"


class Scripts(unittest.TestCase):
    def test_scripts_parse(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("needs a JavaScript engine (node)")
        for path in sorted(WEB.glob("*.js")):
            r = subprocess.run([node, "--check", "--input-type=module"], input=path.read_bytes(),
                               capture_output=True, timeout=30)
            assert r.returncode == 0, f"{path.name}: {r.stderr.decode(errors='replace')[:600]}"

    def test_every_id_in_the_script_is_in_the_page(self):
        import re
        page = (WEB / "index.html").read_text(encoding="utf-8")
        script = (WEB / "app.js").read_text(encoding="utf-8")
        ids = set(re.findall(r'\bid="([^"]+)"', page)) | set(re.findall(r"\bid: '([^']+)'", script))
        assert {i for i in re.findall(r"\$\('([\w-]+)'\)", script)} - ids == set()


if __name__ == "__main__":
    unittest.main()
