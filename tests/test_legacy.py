"""Opening old SpecView files. The synthetic ones are written here with made-up constants."""
import hashlib
import os
import struct
import unittest

from pathlib import Path

import numpy as np

from specnu import Session, legacy
from specnu.models import get_model
from specnu.session import InputError

ROOT = Path(os.environ.get("SPECNU_LEGACY_DIR", Path(__file__).parents[1] / "Specview"))
WATSON = "Asym.Rotor(&spin-rot.) case B Watson"
GROUND = [1.3, 4.3, .15, 0, 0, 0, 1e-5, 2e-5, 1e-5, 0, 0, -.3, .1, .05, .04]
EXCITED = [1.25, 4.1, .14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def text(s):
    b = s.encode("cp1252")
    n = len(b)
    return (bytes([n]) if n < 255 else b"\xff" + struct.pack("<H", n)) + b


def svw(model=WATSON, ground=GROUND, excited=EXCITED, types=(0, 0), params=None, te=20000.0,
        lines=(), files=(), title="made up", wide=False, microwave=0, vary=(), n_par=16):
    """A document as SpecView writes it. lines: (observed, qn, qn, E lower, E upper, active)."""
    p = [10.0, .004, .002, .001, 10, .0005, 0, 5, 5, 1, 4, 0, 0, 0, 0, 0] + [0.0] * 50
    for i, v in (params or {}).items():
        p[i] = v
    n = len(ground) + len(excited)
    out = [text(model), struct.pack("<2i", *types), struct.pack(f"<{n}d", *ground, *excited),
           struct.pack(f"<{n + 1}i", *(int(i in vary) for i in range(n + 1))),
           struct.pack(f"<{n_par}d", *p[:n_par]), struct.pack("<4i", 0, 0, 0, 1),
           struct.pack("<d", te), struct.pack("<2i", 5, 5), struct.pack("<q" if wide else "<i", 9),
           struct.pack("<2i", microwave, len(files)), *map(text, files),
           struct.pack("<2i", sum(l[5] for l in lines), sum(not l[5] for l in lines))]
    for obs, a, b, ea, eb, _ in sorted(lines, key=lambda l: not l[5]):
        out += [struct.pack("<i3d4i", 1, obs, eb - ea, 1.0, len(a), len(b), 2, 2), bytes(32),
                struct.pack(f"<{len(a) + len(b)}i", *a, *b),
                struct.pack("<d2id2i", ea, 0, 0, eb, 0, 0)]
    return b"".join(out + [text(title), struct.pack("<d", 0.0)])


def made_up_lines(count=30):
    """Lines of the constants above, with energies from the model of this package."""
    m = get_model("spin-rotation")

    def levels(c):
        p, q, r = c[:3]
        v = dict(A=p + q, B=p + r, C=p - r, DK=c[6], DJK=c[7], DJ=c[8], dK=c[9], dJ=c[10],
                 eaa=c[11], ebb=c[12], ecc=c[13], eab=2 * c[14])
        return m.levels(np.array([v.get(k.name, 0.0) for k in m.constants]), 5)
    lo, up = levels(GROUND), levels(EXCITED)
    lines = []
    for i, j in m.block_pairs(lo, up):
        S = m.strengths(lo, i, up, j, (1.0, 2.0, 0.0))
        for a, b in np.argwhere(S > .3):
            a, b = a + lo.offset[i], b + up.offset[j]
            obs = 20000 + up.energy[b] - lo.energy[a] + .001
            lines.append((obs, (int(lo.qn[a, 3]), 99, 0, 1), (int(up.qn[b, 3]), 99, 0, 1),
                          lo.energy[a], up.energy[b], len(lines) % 5 != 0))
    step = len(lines) // count
    return lines[::step][:count]


class SyntheticSvw(unittest.TestCase):
    def test_everything_arrives(self):
        lines = made_up_lines()
        for wide in (False, True):
            s, notes = legacy.open_legacy(svw(
                lines=lines, files=[r"C:\old\data.txt"], wide=wide, vary=(0, 11, 30),
                params={6: 2}))
            st = s.state
            g = st["constants"]["ground"]
            self.assertEqual((st["model"], st["units"], st["title"], st["te"]),
                             ("spin-rotation", "GHz", "made up", 20000.0))
            self.assertAlmostEqual(g["A"], 5.6)
            self.assertAlmostEqual(g["B"], 1.45)
            self.assertAlmostEqual(g["C"], 1.15)
            self.assertAlmostEqual(g["eab"], .08)
            self.assertEqual(st["params"]["mu_b"], 2.0)
            self.assertEqual(st["vary"], {"ground": ["A", "B", "C", "eaa"], "excited": [],
                                          "te": True})
            a = s.assignments()
            self.assertEqual(len(a), len(lines))
            self.assertEqual(sum(x["active"] for x in a), sum(l[5] for l in lines))
            for x in a:
                self.assertAlmostEqual(x["residual"], .001, places=9)
            self.assertEqual(len(notes), 1)
            self.assertIn("data.txt", notes[0])
            self.assertNotIn("old", notes[0])

    def test_levels_that_cannot_be_identified_are_left_out_and_reported(self):
        lines = made_up_lines()
        obs, a, b, ea, eb, on = lines[0]
        lines[0] = obs, a, b, ea + .4, eb, on
        lines[1] = lines[2]
        s, notes = legacy.open_legacy(svw(lines=lines))
        self.assertEqual(repr(s.state["constants"]["excited"]["C"]), "1.11")     # 1.25 - 0.14
        self.assertEqual(len(s.state["assignments"]), len(lines) - 2)
        self.assertTrue(any("left out, because" in n for n in notes))
        self.assertTrue(any("repeated" in n for n in notes))

    def test_rotational(self):
        s, _ = legacy.open_legacy(svw(microwave=1))
        self.assertEqual(s.state["mode"], "rotational")

    def test_constants_of_the_other_models(self):
        s, _ = legacy.open_legacy(svw("AsySRcomplex", [5, 2, 1] + [0] * 8 + [.1, .2, .3, .4, .5, .6],
                                      [5, 2, 1] + [0] * 14))
        g = s.state["constants"]["ground"]
        self.assertEqual([g[k] for k in ("A", "B", "C", "eaa", "eab", "ebc", "eac")],
                         [5, 2, 1, .1, .4, .5, .6])
        s, _ = legacy.open_legacy(svw("Linear Doublet", [2, .001, 0, .1], [1.8, 0, 0, 0, 50, 0, 0],
                                      (1, 0), n_par=8))
        st = s.state
        self.assertEqual((st["model"], st["constants"]["excited"]["Lambda"]), ("linear-doublet", 1))
        self.assertAlmostEqual(st["te"], 20000 - 1.8)       # the old R^2 is N^2 - Lambda^2
        two = [5, 2, 1] + [0] * 8 + [.1, .2, .3, 0, 0, 0, .2, -50, 20] + [0] * 30
        s, _ = legacy.open_legacy(svw("AsySRcomplex2stsMulti", two, [5, 2, 1] + [0] * 47, n_par=50))
        g = s.state["constants"]["ground"]
        self.assertEqual((g["states"], g["dE"], g["Ga"], g["aa"]), (2, -20, 1, -50))
        self.assertEqual(s.state["constants"]["excited"]["states"], 1)
        self.assertEqual(s.state["te"], 20000 - 10)
        self.assertTrue(len(s.simulate().lines))

    def test_methoxy_and_triplet(self):
        e = [5.2, .9, 0, 0, 0, 1.7, 0, 0, -60] + [0] * 19
        a = [5, .8] + [0] * 22
        s, _ = legacy.open_legacy(svw("Methoxy_Liu", a, e, (1, 0), n_par=51))
        st = s.state["constants"]
        self.assertEqual(s.model.name, "symmetric-top-e")
        self.assertEqual([st["excited"][k] for k in ("E", "A", "B", "Azt", "Aso")], [1, 5.2, .9, 1.7, -60])
        self.assertEqual(st["ground"]["E"], 0)
        e[22], e[23], e[13] = .05, 40, .01              # an isotopologue without the threefold axis
        s, _ = legacy.open_legacy(svw("Methoxy_Liu", a, e, (1, 0), n_par=51))
        st = s.state["constants"]["excited"]
        self.assertEqual([round(st[k], 9) for k in ("states", "B", "C", "dE", "e2a")],
                         [2, .95, .85, -40, .02])
        self.assertAlmostEqual(s.state["te"], 20020)
        s, _ = legacy.open_legacy(svw("Diatomic Triplet Sigma (heteronuclear)",
                                      [.7, 1e-6, 5.3, 2e-5, -.006], [.69, 0, 5.4, 0, 0], n_par=8))
        st = s.state["constants"]["ground"]
        self.assertEqual([st[k] for k in ("mult", "minus", "lambda", "lambdaD", "gamma")],
                         [3, 1, 5.3, -2e-5, -.006])
        self.assertTrue(len(s.simulate().lines))

    def test_bad_files(self):
        good = svw(lines=made_up_lines())
        for data in (b"", b"\x05abc", good[:-1], good + b"\0", good[:300], svw("SOCJT"),
                     svw(types=(7, 0)), svw(params={6: 9}), svw(ground=[float("nan")] + GROUND[1:]),
                     b"Model: " + WATSON.encode(), b"Model: no such thing\r\n"):
            with self.assertRaises(InputError):
                legacy.open_legacy(data)
        rng = np.random.default_rng(0)
        for _ in range(300):            # any damage gives a session or a clear message
            b = bytearray(good)
            for i in rng.integers(0, len(b), 3):
                b[i] = rng.integers(256)
            try:
                legacy.read(bytes(b))
            except InputError:
                pass

    def test_load_and_save(self):
        import tempfile
        data = svw(lines=made_up_lines())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "x.svw")
            p.write_bytes(data)
            s = Session.load(p)
            self.assertFalse(s.can_undo)
            s.save(Path(d, "x.json"))
            self.assertEqual(Session.load(Path(d, "x.json")).state, s.state)


class SyntheticAsn(unittest.TestCase):
    def test_list(self):
        lines = made_up_lines(20)
        names = ["(B+C)/2", "A-(B+C)/2", "(B-C)/2", "Dz", "Dx", "D3", "Dk", "Djk", "Dj", "SDk",
                 "SDj", "Eaa", "Ebb", "Ecc", "1/4(Eab+Eba)"]
        par = [10, .004, .002, .001, 10, .0005, "cm-1", 5, 5, 1, 4, 0, 0, 0, 0, 0]
        out = [f"Model: {WATSON}", "Tag: a tag", "Electronic transitions", "Constants:",
               "Origin Te = 20000.000000", "Excited State:AsyRot\t\t\tGround State:AsyRot"]
        out += [f"{n} = {x:.9e}\t\t\t{n} = {g:.9e}" for n, g, x in zip(names, GROUND, EXCITED)]
        out += ["", "Parameters:"] + [f"p{i} = {v}" for i, v in enumerate(par)]
        out += ["", "Assignment", "| J, N, K, P,> -> | J, N, K, P,>    Sim. frequency", "", "Active:"]
        m = get_model("spin-rotation")
        ref = legacy.open_legacy(svw(lines=lines))[0]
        for k, a in enumerate(ref.assignments()):
            q = [f"|{x[3]}/2,{x[0]},{x[1]},1,>" for x in (a["upper"], a["lower"])]
            if k == 15:
                out += ["", "Inactive:"]
            out.append(f"{k + 1}. %@{q[0]} -> {q[1]}      {a['calc']:.6f}      "
                       f"{a['observed']:.6f}      1.0e-003")
        for end in ("\r\n", "\r\r\n"):
            s, notes = legacy.open_legacy(end.join(out).encode())
            self.assertEqual(notes, [])
            self.assertEqual(s.state["title"], "a tag")
            a = s.assignments()
            self.assertEqual((len(a), sum(x["active"] for x in a)), (20, 15))
            for x in a:
                self.assertAlmostEqual(x["residual"], .001, places=5)
        self.assertEqual(m.name, s.state["model"])


class SingletStates(unittest.TestCase):
    CODES = {800: (0, 0), 801: (0, 1), 810: (0, 1), 811: (0, 0), 10: (1, 1), 11: (1, 1), 20: (2, 2)}

    def document(self, states, T=30.0, jmax=20):
        """`states`: (energy, code, B, D, Q) of the lower and upper level and the weight, per band."""
        g, x = ([v for s in states for v in s[k]] for k in (0, 1))
        p = {0: T, 1: .01, 2: 0.0, 3: 0.0, 7: jmax, 8: len(states) - 1, 29: 0.0}
        p |= {9 + k: s[2] for k, s in enumerate(states)}
        fill = [0.0, 800.0, 1.0, 0.0, 0.0] * (20 - len(states))
        return svw("Linear singlets bos NoLambda multistate", g + fill, x + fill, params=p, n_par=30)

    def old_lines(self, states, T=30.0, jmax=20):
        """What the old program calculates, by its own formulas: {(band, J", J'): (position, intensity)}."""
        from specnu.core import units as U
        from specnu.models.asymmetric_top import _cg
        parity = {800: 1, 801: 1, 810: -1, 811: -1, 10: 1, 11: -1, 20: 1, 21: -1, 30: 1, 31: -1}

        def levels(e, code, B, D, Q):
            code = int(code)
            lam, start = (0, {800: 0, 811: 0}.get(code, 1)) if code >= 800 else (code // 10, code // 10)
            for J in range(start, jmax + 1, 2 if code >= 800 else 1):
                x = J * (J + 1)
                P = parity[code] * (-1) ** J if lam else 0
                yield J, lam, e + B * x - D * x * x + Q * P * x
        out = {}
        for k, (lo, up, weight) in enumerate(states):
            if parity[int(lo[1])] == parity[int(up[1])]:
                continue
            for J, l, a in levels(*lo):
                for K, m, b in levels(*up):
                    if abs(J - K) < 2 and abs(l - m) < 2:
                        cg = _cg(float(J), np.array([float(l)]), m - l, float(K))[0] if K >= m else 0.0
                        s = weight * (2 * J + 1) * np.exp(-a / U.kt(T, "cm-1")) * cg ** 2
                        # (the old program has another factor 2K + 1, which is wrong)
                        if s > 0:
                            out[k, J, K] = 20000.0 + b - a, s
        return out

    def test_bands_like_the_old_program(self):
        states = [((0, 800, .43, 0, 0), (0, 11, .41, 1e-6, -.0004), 1.0),
                  ((62.8, 11, .442, 0, 2e-4), (100, 800, .415, 0, 0), .4),
                  ((30.0, 11, .46, 0, 1e-4), (80, 20, .42, 0, 3e-4), .3),
                  ((10.0, 20, .45, 0, 0), (300, 31, .43, 0, 0), .7),
                  ((10.0, 800, .45, 0, 0), (300, 10, .43, 0, 0), .7)]      # no allowed lines
        s, notes = legacy.open_legacy(self.document(states))
        self.assertTrue(any("without allowed lines" in n for n in notes))
        want = self.old_lines(states)
        q = s.spectrum()
        got = {}
        for i in range(len(q)):
            line = s.line(i)
            k = int(line["band_name"].split()[1])
            # the old program leaves out the factor of the frequency
            got[k, line["lower"][0], line["upper"][0]] = line["freq"], line["intensity"] / line["freq"]
        scale = max(v[1] for v in got.values()) / max(v[1] for v in want.values())
        for key, (f, i) in want.items():
            if i * scale > 2e-3 * max(v[1] for v in got.values()):
                self.assertAlmostEqual(got[key][0], f, 8)
                self.assertAlmostEqual(got[key][1] / scale / i, 1, 6, key)
        self.assertLessEqual(set(got), set(want))

    def test_one_band(self):
        data = svw("Linear singlets bos NoLambda", (5.0, 0.0, 1e-3), (10.0, 0.0), types=(2, 4), te=22500.0, n_par=8,
                   lines=[(22560.0, (3, -1), (3, 1), 60.0, 120.0, 1)])
        s, _ = legacy.open_legacy(data)
        self.assertEqual(len(s.state["bands"]), 1)
        self.assertEqual(s.state["constants"]["ground"]["Lambda"], 1)
        self.assertEqual(s.state["params"]["spin_2"], 0.0)


class OtherStateTypes(unittest.TestCase):
    def test_case_b(self):
        rotor = (2.0, .4, .3, 1e-3, 2e-3, 0.0, 1e-5, 2e-6, 1e-7, 1e-8, 1e-9)
        s, _ = legacy.open_legacy(svw("All Methoxy", rotor, rotor, types=(2, 2), params={12: 1.0}, n_par=51))
        c = s.state["constants"]["ground"]
        self.assertEqual([c[k] for k in ("states", "A", "Dz", "DK", "dJ", "eaa")], [1, 2.0, 1e-3, 1e-5, 1e-9, 0.0])

    def test_several_vibrational_levels(self):
        ground = (2.0, .4, .3) + (0.0,) * 47
        excited = (1.9, .39, .29, 50.0, 1.8, .38, .28, 90.0, 1.7, .37, .27) + (0.0,) * 39
        p = {9: 1.0, 28: 2.0, 41: 0.0, 29: .25, 35: .5}
        s, _ = legacy.open_legacy(svw("AsySRcomplex2stsMulti", ground, excited, types=(1, 0), params=p, n_par=50))
        rows = s._records(s.state)
        self.assertEqual([b["name"] for b in rows], ["v = 0", "v = 1", "v = 2"])
        self.assertEqual([b["te"] for b in rows], [20000.0, 20050.0, 20090.0])
        self.assertEqual([b["constants"]["excited"]["A"] for b in rows], [1.9, 1.8, 1.7])
        self.assertEqual([b["params"]["mu_a"] for b in rows], [1.0, .5, .5 ** .5])
        self.assertEqual(len({b["share"]["ground"] for b in rows}), 1)


@unittest.skipUnless(ROOT.is_dir(), "the old SpecView files are not on this computer")
class RealFiles(unittest.TestCase):
    """Every old file here either opens or is refused with a message, and where the old program
    was right its stored energies are reproduced."""

    def test_all(self):
        seen, exact = set(), 0
        for p in [*ROOT.rglob("*.svw"), *ROOT.rglob("*.asn")]:
            data = p.read_bytes()
            h = hashlib.md5(data).digest()
            if h in seen:
                continue
            seen.add(h)
            with self.subTest(p.name):
                try:
                    doc = legacy.read(data)
                    s, _ = legacy.convert(doc)
                except InputError as e:
                    self.assertRegex(str(e), "does not have|no model|Only the .svw")
                    continue
                if not (doc.model.endswith("sym") or doc.model in ("Asym.Rotor(&spin-rot.)",
                                                                   "Sandhya Watson")):
                    continue
                exact += 1
                by_freq = {}
                for l in doc.lines:
                    by_freq.setdefault(l.observed, []).append(l.simulated)
                a = s.assignments()
                self.assertEqual(len(a), len(doc.lines))
                for x in a:
                    self.assertLess(min(abs(x["calc"] - f) for f in by_freq[x["observed"]]), 1e-7)
        self.assertGreater(exact, 5)


if __name__ == "__main__":
    unittest.main()
