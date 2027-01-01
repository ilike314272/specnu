"""Regenerate the basis-set files in ``data/basis`` (not needed at run time).

    python -m specnu.abinitio.data.make_basis

The numbers are the published basis sets as distributed by the Basis Set Exchange
(Pritchard, Altarawy, Didier, Gibson, Windus, J. Chem. Inf. Model. 59 (2019) 4814;
https://www.basissetexchange.org). This script asks its public API for each set in its JSON
format once and rewrites it in the small format that ``specnu.abinitio.basis`` reads:

    {"name": ..., "cartesian": true|false, "source": ..., "references": {...},
     "elements": {"O": [["S", [[exponent, coefficient], ...]],
                        ["P", [[exponent, coefficient], ...]], ...]}}

A shell with shared exponents (the SP shells of the Pople sets) and a general contraction (one
list of exponents with several columns of coefficients, as in the cc-pVXZ sets) are written as
one shell per column.
"""
from __future__ import annotations

import json
import pathlib
import urllib.request

from ..elements import SYMBOLS

HERE = pathlib.Path(__file__).resolve().parent / "basis"
API = "https://www.basissetexchange.org/api/basis/{}/format/json/?elements={}"
SETS = {"sto-3g": "1-36", "3-21g": "1-36", "6-31g": "1-30", "6-31g*": "1-30", "6-31g**": "1-30",
        "cc-pvdz": "1-18,20-36", "cc-pvtz": "1-18,20-36", "aug-cc-pvdz": "1-18"}
LETTERS = "SPDFGHI"


def convert(name: str, elements: str) -> dict:
    with urllib.request.urlopen(API.format(name, elements), timeout=60) as r:
        d = json.load(r)
    types = set(d["function_types"])
    # Pople sets are used with Cartesian d (6D); correlation-consistent sets with pure d (5D).
    out = {"name": d["name"], "cartesian": "gto_cartesian" in types or d.get("family") == "pople",
           "source": "Basis Set Exchange, https://www.basissetexchange.org, revision "
                     f"{d.get('revision_date', '?')}: {d.get('revision_description', '')}",
           "references": {}, "elements": {}}
    for z, el in sorted(d["elements"].items(), key=lambda kv: int(kv[0])):
        sym = SYMBOLS[int(z)]
        shells = []
        for sh in el["electron_shells"]:
            am = sh["angular_momentum"]
            exps = [float(x) for x in sh["exponents"]]
            cols = [[float(x) for x in c] for c in sh["coefficients"]]
            if len(am) == 1:
                am = am * len(cols)
            elif len(am) != len(cols):
                raise ValueError(f"unexpected shell {am} in {name} for {sym}")
            for l, col in zip(am, cols):
                prims = [[e, c] for e, c in zip(exps, col) if c != 0.0]
                shells.append([LETTERS[l], prims])
        out["elements"][sym] = shells
        out["references"][sym] = "; ".join(r["reference_description"] + " [" +
                                           ", ".join(r["reference_keys"]) + "]"
                                           for r in el.get("references", []))
    return out


def main() -> None:
    HERE.mkdir(exist_ok=True)
    for name, elements in SETS.items():
        data = convert(name, elements)
        path = HERE / (name.replace("*", "s") + ".json")
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(data['elements'])} elements")


if __name__ == "__main__":
    main()
