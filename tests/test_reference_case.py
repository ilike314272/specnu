"""The doublet model against a published-quality SpecView fit (t-butoxy, 70 lines).

The file is research data, so it is read from the ignored Specview folder (or
SPECNU_LEGACY_DIR) and never copied here. Without it these tests are skipped.

SpecView's own model leaves out <N-1, K=-N+2| H |N, K=-N> while keeping its mirror image at
K = +N, so its positions are off by up to 0.01 GHz and exact agreement is not the aim.
"""
import os
import re
import unittest
from pathlib import Path

import numpy as np

from specnu import Session
from specnu.fit import fit_lines

ROOT = Path(os.environ.get("SPECNU_LEGACY_DIR", Path(__file__).parents[1] / "Specview"))
FILE = ROOT / "specview_BAK/WORK/t-Buthoxy/bandA7-9-03ccccassignment.asn"
ROW = re.compile(r"\d+\.\s*\S*?\|(\d+)/2,\S+ -> \|(\d+)/2,\S+\s+(\S+)\s+(\S+)")


def constants(text, column):
    v = {k.strip(): float(x) for part in re.findall(r"^.* = .*$", text, re.M)
         for side in [part.split("\t\t\t")] if len(side) == 2
         for k, x in [side[column].split(" = ")]}
    mean, half = v["(B+C)/2"], v["(B-C)/2"]
    return {"A": v["A-(B+C)/2"] + mean, "B": mean + half, "C": mean - half,
            "eaa": v["Eaa"], "ebb": v["Ebb"], "ecc": v["Ecc"], "eab": 2 * v["1/4(Eab+Eba)"]}


@unittest.skipUnless(FILE.exists(), "the reference file is not on this computer")
class ReferenceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = FILE.read_text("cp1252")
        head, rest = text.split("Parameters:")
        cls.s = s = Session("spin-rotation")
        cls.te = float(re.search(r"Te = (\S+)", head)[1])
        s.update({"units": "GHz", "te": cls.te, "params": {"jmax": 7},
                  "constants": {"excited": constants(head, 0), "ground": constants(head, 1)}})
        r = s.simulate()
        lo, up = r.lower, r.upper
        cls.active, cls.inactive, cls.off = [], [], []
        for kind, part in zip((cls.active, cls.inactive), rest.split("Inactive:")):
            for m in filter(None, map(ROW.match, part.splitlines())):
                i, j = (np.flatnonzero(lv.qn[:, 3] == int(q)) for lv, q in ((lo, m[2]), (up, m[1])))
                d = cls.te + up.energy[j] - lo.energy[i][:, None] - float(m[3])
                a, b = np.unravel_index(abs(d).argmin(), d.shape)
                cls.off.append(d[a, b])
                kind.append((lo.qn[i[a]].tolist(), up.qn[j[b]].tolist(), float(m[4])))

    def test_positions(self):
        self.assertEqual((len(self.active), len(self.inactive)), (70, 23))
        self.assertLess(np.abs(self.off).max(), 0.011)
        self.assertLess(np.median(np.abs(self.off)), 5e-5)

    def test_fit(self):
        vary = [("ground", k) for k in ("A", "B", "C", "eaa", "ebb", "ecc")] \
            + [("excited", k) for k in "ABC"] + [("te", "te")]
        res = fit_lines(
            self.s.model, mode="electronic", te=self.te, vary=vary,
            constants={k: self.s.constants(k) for k in ("ground", "excited")},
            assignments=[{"id": str(n), "lower": a, "upper": b, "observed": f, "weight": 1.0,
                          "active": True} for n, (a, b, f) in enumerate(self.active)])
        self.summary = res.summary()
        self.assertTrue(res.converged)
        self.assertLess(abs(res.chisq / 0.9423766 - 1), 0.02)
        old = {("te", "te"): self.te} | {
            (st, c.name): v for st in ("ground", "excited")
            for c, v in zip(self.s.model.constants, self.s.constants(st))}
        for p in res.params:
            self.assertLess(abs(p["value"] - old[p["state"], p["name"]]), 0.25 * p["error"],
                            p["name"])
        if os.environ.get("SHOW"):
            print(self.summary, res.chisq)


if __name__ == "__main__":
    unittest.main()
