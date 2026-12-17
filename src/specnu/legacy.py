"""Import of SpecView documents (.svw) and assignment lists (.asn).

    from specnu.legacy import open_legacy
    session, notes = open_legacy("old.svw")

A .svw file is a raw dump: no magic number, no version, and the numbers of constants and
parameters are those of the model that wrote it, so `LAYOUTS` has to know the model. A parse
counts only if it ends exactly at the end of the file.

Old results are not trusted. Constants are converted to the conventions of the models here,
levels are calculated anew, and the energies stored with the assigned lines serve two purposes:
they identify the levels, whatever the old labels meant, and they show whether the old program
and this one agree. The outcome is in `notes`. Nothing named in a file is ever opened.
"""
from __future__ import annotations

import dataclasses
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .session import PARAMETERS, InputError, Session, tidy

UNITS = {0: "cm-1", 1: "MHz", 2: "GHz"}


@dataclass
class OldLine:
    observed: float                     # includes Te
    simulated: float                    # includes Te
    lower_qn: tuple[int, ...]
    upper_qn: tuple[int, ...]
    lower_energy: float | None = None   # None in .asn files
    upper_energy: float | None = None
    active: bool = True


@dataclass
class Document:
    """The contents of an old file, unconverted."""
    model: str
    ground_type: int
    excited_type: int
    ground: tuple[float, ...]
    excited: tuple[float, ...]
    params: tuple[float, ...]
    te: float
    rotational: bool = False
    title: str = ""
    vary: tuple[tuple[int, ...], tuple[int, ...], bool] = ((), (), True)
    data_files: list[str] = field(default_factory=list)
    lines: list[OldLine] = field(default_factory=list)


@dataclass
class Part:
    """One band of a document that describes several."""
    doc: Document                       # with the constants and lines of this band only
    name: str
    weight: float = 1.0
    energy: float = 0.0                 # of the lower state, for the Boltzmann factor


# ---- layouts: model name -> (number of constants by state type, number of parameters) ------

_WATSON = "Asym.Rotor(&spin-rot.) case B Watson"
_C1 = "Asym.Rotor(&spin-rot. C1 symmetry) case B Watson"
_METHOXY_MODELS = ("Methoxy_Liu", "All Methoxy", "Asym.Rotor&JT sK w/o SEP")
#: How the .asn files of these models call the state types
_ASN_TYPES = {"^2a": 0, "^2e": 1, "caseb": 2, "a'/a''": 3}
_LINEAR = {0: 4, 1: 7, 2: 7, 3: 7, 4: 7}
LAYOUTS = {
    _WATSON: ({0: 15}, 16), _WATSON + " no Eab": ({0: 15}, 16),
    "Asym.Rotor(&spin-rot.)": ({0: 15}, 16),
    _C1: ({0: 17}, 16), _C1 + " sym": ({0: 17}, 16), _C1 + " ABC": ({0: 17}, 16),
    "Sandhya Watson": ({0: 17}, 16), "AsySRcomplex": ({0: 17}, 16),
    "AsySRcomplex2stsMulti": ({0: 50, 1: 50}, 50),
    "Linear Doublet": (_LINEAR, 8), "Linear(S=1/2)": ({0: 3, 1: 6, 2: 6, 3: 6, 4: 6}, 8),
    "Methoxy_Liu": ({0: 24, 1: 28, 2: 11, 3: 28}, 51), "All Methoxy": ({0: 24, 1: 27, 2: 11}, 51),
    "Asym.Rotor&JT sK w/o SEP": ({0: 24, 1: 24, 2: 11}, 33),
    "Linear singlets bos NoLambda": ({k: 2 if k < 4 else 3 for k in range(10)}, 8),
    "Linear singlets bos NoLambda multistate": ({0: 100}, 30),
    "Diatomic Triplet Sigma (heteronuclear)": ({0: 5}, 8),
}


# ---- .svw --------------------------------------------------------------------------------

class _Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, code, n=1):
        size = struct.calcsize(f"<{code}")
        if not 0 <= n <= (len(self.data) - self.at) // size:
            raise ValueError("unexpected end of file")
        v = struct.unpack_from(f"<{n}{code}", self.data, self.at)
        self.at += n * size
        return v

    def text(self):
        n = self.take("B")[0]
        if n == 0xFF:
            n = self.take("H")[0]
            if n == 0xFFFF:
                n = self.take("I")[0]
        if n > len(self.data) - self.at:
            raise ValueError("unexpected end of file")
        self.at += n
        return self.data[self.at - n:self.at].decode("cp1252", "replace")


def _parse(data, n_ground, n_excited, n_par, wide) -> Document:
    r = _Reader(data)
    model = r.text()
    excited_type, ground_type = r.take("i", 2)
    ground, excited = r.take("d", n_ground), r.take("d", n_excited)
    flags = r.take("i", n_ground + n_excited + 1)
    params = r.take("d", n_par)
    r.take("i", 4)
    te = r.take("d")[0]
    r.take("i", 2), r.take("q" if wide else "i")
    microwave, n_files = r.take("i", 2)
    if n_files < 0:
        raise ValueError("bad number of files")
    files = [r.text() for _ in range(n_files)]
    active, inactive = r.take("i", 2)
    if active < 0 or inactive < 0:
        raise ValueError("bad number of lines")
    lines = []
    for i in range(active + inactive):
        r.take("i")
        assigned, simulated, _ = r.take("d", 3)
        counts = r.take("i", 4)
        if min(counts) < 0:
            raise ValueError("bad assignment")
        r.take("d", counts[2] + counts[3])
        lower, upper = r.take("i", counts[0]), r.take("i", counts[1])
        e_lower = r.take("d")[0]
        r.take("i", 2)
        e_upper = r.take("d")[0]
        r.take("i", 2)
        lines.append(OldLine(assigned, simulated + te, lower, upper, e_lower, e_upper, i < active))
    title = r.text()
    r.take("d")
    if r.at != len(data):
        raise ValueError("data after the end")
    vary = (tuple(i for i in range(n_ground) if flags[i]),
            tuple(i for i in range(n_excited) if flags[n_ground + i]), bool(flags[-1]))
    return Document(model, ground_type, excited_type, ground, excited, params, te,
                    bool(microwave), title, vary, files, lines)


def _read_svw(data) -> Document:
    try:
        r = _Reader(data)
        name = r.text()
        excited_type, ground_type = r.take("i", 2)
    except (ValueError, struct.error):
        raise InputError("This is not a SpecView document.", "file") from None
    if not name or not name.isprintable() or not all(0 <= t < 100 for t in (excited_type,
                                                                            ground_type)):
        raise InputError("This is not a SpecView document.", "file")
    constants, n_par = LAYOUTS.get(name, ({}, 0))
    if ground_type not in constants or excited_type not in constants:
        raise InputError(f"This file was made with the SpecView model {name!r}, which specnu "
                         "does not have.", "file")
    for wide in (False, True):
        try:
            return _parse(data, constants[ground_type], constants[excited_type], n_par, wide)
        except (ValueError, struct.error):
            pass
    raise InputError("This SpecView document is damaged, or a different version of the model "
                     f"{name!r} wrote it.", "file")


# ---- .asn --------------------------------------------------------------------------------

_NUMBER = r"[-+]?\d+(?:\.\d*)?(?:e[-+]?\d+)?"
_LINE = re.compile(rf"\s*\d+\.\s*[%@]*\|([^>]*),>\s*->\s*\|([^>]*),>\s*({_NUMBER})\s+({_NUMBER})",
                   re.I)


def _read_asn(text) -> Document:
    rows = [r.strip() for r in re.split(r"[\r\n]+", text)]
    name = rows[0].removeprefix("Model:").strip() if rows else ""
    constants, n_par = LAYOUTS.get(name, ({}, 0))
    if not constants:
        raise InputError(f"This file was made with the SpecView model {name!r}, which specnu "
                         "does not have.", "file")
    types = [0, 0]                      # ground, excited
    if list(constants) != [0] and name not in _METHOXY_MODELS:
        raise InputError("Only the .svw files of this SpecView model can be opened. Its .asn "
                         "files do not say which kind of state they describe.", "file")
    te, title, section, ground, excited, params, lines, active = 0.0, "", "", [], [], [], [], True
    rotational = False
    try:
        for row in rows[1:]:
            if row.startswith("Tag:"):
                title = row[4:].strip()
            elif re.match(r"(microwave|rotational) transitions", row, re.I):
                rotational = True
            elif row.rstrip(":") in ("Constants", "Parameters", "Assignment"):
                section = row.rstrip(":")
            elif row.startswith(("Active", "Inactive")):
                active = row.startswith("Active")
            elif section == "Constants" and row.startswith("Origin Te"):
                te = float(row.rpartition("=")[2])
            elif section == "Constants" and (m := re.match(
                    r"Excited State:(.*?)\t+Ground State:(.*)", row)) and list(constants) != [0]:
                types = [_ASN_TYPES[m[k].replace(" ", "").lower()] for k in (2, 1)]
            elif section == "Constants" and "=" in row:
                cells = [c for c in re.split(r"\t+", row) if "=" in c]
                values = [float(c.rpartition("=")[2]) for c in cells]
                sides = [excited, ground] if len(values) == 2 else [
                    s for s, k in ((ground, types[0]), (excited, types[1])) if len(s) < constants[k]]
                if len(values) != len(sides):
                    raise ValueError("constants are not in pairs")
                for s, v in zip(sides, values):
                    s.append(v)
            elif section == "Parameters" and "=" in row:
                value = row.rpartition("=")[2].strip()
                params.append({"cm-1": 0.0, "MHz": 1.0, "GHz": 2.0}.get(value)
                              if len(params) == 6 and not re.fullmatch(_NUMBER, value, re.I)
                              else float(value))
            elif section == "Assignment" and (m := _LINE.match(row)):
                up, lo = (tuple(int(2 * float(q.split("/")[0]) / float((q + "/1").split("/")[1]))
                                if i == 0 or "/" in q else int(float(q)) for i, q in
                                enumerate(m[k].replace(" ", "").split(","))) for k in (1, 2))
                lines.append(OldLine(float(m[4]), float(m[3]), lo, up, active=active))
        if [len(ground), len(excited)] != [constants[k] for k in types] or len(params) < 9 or None in params:
            raise ValueError("constants or parameters are missing")
    except (ValueError, ZeroDivisionError, IndexError, KeyError) as e:
        raise InputError(f"This SpecView assignment list is damaged ({e}).", "file") from None
    params += [0.0] * (n_par - len(params))
    return Document(name, *types, tuple(ground), tuple(excited), tuple(params), te, rotational,
                    title, lines=lines)


def is_legacy(data: bytes, name: str = "") -> bool:
    return name.lower().endswith((".svw", ".asn")) or data[:6] == b"Model:"


def read(source) -> Document:
    """The contents of a .svw or .asn file (a path or bytes), unconverted."""
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if data[:6] == b"Model:":
        return _read_asn(data.decode("cp1252", "replace"))
    d = _read_svw(data)
    numbers = (*d.ground, *d.excited, *d.params, d.te)
    if not all(map(math.isfinite, numbers)):
        raise InputError("This SpecView document contains values that are not numbers.", "file")
    return d


# ---- conversion of constants ---------------------------------------------------------------
# Each function returns [(constants, {old index: new name}, energy offset), ...]: the old energy
# is the new one plus the offset. With several entries, the stored energies decide.

_TERMS = {3: "Dz", 4: "Dx", 5: "D3", 6: "DK", 7: "DJK", 8: "DJ", 9: "dK", 10: "dJ"}
_EPS = {11: "eaa", 12: "ebb", 13: "ecc", 14: "eab", 15: "ebc", 16: "eac"}


def _asym(c, direct, half):
    """`direct`: the first three are A, B, C, otherwise (B+C)/2, A-(B+C)/2, (B-C)/2. `half`: the
    off-diagonal spin-rotation constants are (eps_ij + eps_ji)/4, not /2."""
    names = {i: n for i, n in {**_TERMS, **_EPS}.items() if i < len(c)}
    new = {n: c[i] for i, n in names.items()}
    if direct:
        new |= {"A": c[0], "B": c[1], "C": c[2]}
        names |= {0: "A", 1: "B", 2: "C"}
    else:
        new |= {"A": c[0] + c[1], "B": c[0] + c[2], "C": c[0] - c[2]}
    if half:
        new |= {n: 2 * c[i] for i, n in _EPS.items() if 14 <= i < len(c)}
    return [(new, names, 0.0)]


def _sandhya(c, _type):
    """Constants a0 - a, a0 + a (in other versions a0 + a/2), b, d, c, e of Raynes."""
    out = []
    for per_a in (2.0, 1.5):
        a = (c[12] - c[11]) / per_a
        a0 = c[11] + a
        new, names, _ = _asym(c, False, False)[0]
        new |= {"eaa": -a0 - 2 * a, "ebb": -a0 + a - c[13], "ecc": -a0 + a + c[13],
                "eab": -c[14], "ebc": 0.0, "eac": 0.0}
        out.append((new, {i: n for i, n in names.items() if i < 11}, 0.0))
    return out


def _linear(c, type_):
    lam = (type_ + 1) // 2
    c = list(c)
    sextic = 1 if len(c) in (4, 7) else 0
    if not sextic:
        c.insert(2, 0.0)
    b, d, h, gamma, aso, p, q = c + [0.0] * (7 - len(c))
    if lam != 1:
        p = q = 0.0
    # the old B R^2 - D R^4 + H R^6 with R^2 = N^2 - Lambda^2; and the parts of the old Lambda
    # doubling that are the same for e and f
    l2 = lam * lam
    b += q / 2
    offset = -b * l2 - d * l2 ** 2 - h * l2 ** 3 + q / 2
    new = {"Lambda": lam, "B": b + 2 * d * l2 + 3 * h * l2 ** 2, "D": d + 3 * h * l2, "H": h,
           "gamma": gamma - p / 2, "Aso": aso, "p": p, "q": q}
    order = ["B", "D", "H", "gamma", "Aso", "p", "q"]
    if not sextic:
        order.remove("H")
    return [(new, dict(enumerate(order[:len(c) if sextic else len(c) - 1])), offset)]


def _two_state(c, type_):
    if type_ == 1:                      # one level v of 'AsyMulti', see _split
        return [({"states": 1, "A": c[0], "B": c[1], "C": c[2]}, {0: "A", 1: "B", 2: "C"}, 0.0)]
    new, names, _ = _asym(c[:17], True, False)[0]
    split = c[19] if c[22] == 0 else math.copysign(
        math.sqrt(max(c[22] ** 2 - c[18] ** 2, 0.0)), c[23])
    coriolis = abs(c[18] / c[17]) + c[48] if c[17] < 0 else c[17]
    if not (split or coriolis or c[18]):
        return [(new | {"states": 1}, names, 0.0)]

    def axes(theta, phi):
        t, f = math.radians(theta), math.radians(phi)
        return math.cos(t), math.sin(t) * math.cos(f), math.sin(t) * math.sin(f)
    n = axes(c[20], c[21])
    m = axes(c[45], c[46]) if c[47] else n
    new |= {"states": 2, "dE": -split}
    for g, rot, x, y in zip("abc", c[:3], n, m):
        new |= {"G" + g: rot * coriolis * x, "a" + g: c[18] * y}
    if c[24]:
        other = [c[25 + i] for i in (0, 1, 2, 11, 12, 13, 14, 15, 16)]
        same = [c[i] for i in (0, 1, 2, 11, 12, 13, 14, 15, 16)]
        if c[42]:
            other[:3] = same[:3]
        if c[43]:
            other[3:] = [c[44] * x for x in same[3:]]
        keys = ("A", "B", "C", "eaa", "ebb", "ecc", "eab", "ebc", "eac")
        new |= {f"{k}2-{k}": o - s for k, o, s in zip(keys, other, same)}
    return [(new, names | {17: None, 18: None, 19: "dE"}, split / 2)]


_METHOXY = {0: "A", 2: "DK", 3: "DJK", 4: "DJ", 5: "Ga", 6: "eta", 7: "etaK", 8: "aa", 9: "aD",
            10: "eaa", 12: "e1", 13: "e2a", 14: "e2b", 15: "h1", 16: "h2",
            17: "h1N", 18: "h2N", 19: "h1K", 20: "h2K", 21: "h4"}
_SYMMETRIC = {"DJ": "DN", "DJK": "DNK", "Ga": "Azt", "aa": "Aso"}


def _methoxy(c, type_, symmetric):
    if type_ == 2:                      # 'case B': an asymmetric top, whose spin has no effect
        new, names, _ = _asym(c, True, False)[0]
        return [(new | {"states": 1}, names, 0.0)]
    c = list(c) + [0.0] * (28 - len(c))
    one = type_ == 0 or not any(c[i] for i in (*range(5, 10), *range(12, 22), 23, 24, 27))
    names = {i: n for i, n in _METHOXY.items() if not one or i in (0, 2, 3, 4, 10)}
    new = {n: c[i] for i, n in names.items()}
    if not one:
        new |= {"e2a": 2 * c[13], "e2b": 2 * c[14]}
    if symmetric:
        new = {_SYMMETRIC.get(n, n): v for n, v in new.items()}
        names = {i: _SYMMETRIC.get(n, n) for i, n in names.items()} | {1: "B", 11: "ebc"}
        return [(new | {"E": int(not one), "B": c[1], "ebc": c[11]}, names, 0.0)]
    new |= {"states": 2 - one, "B": c[1] + c[22], "C": c[1] - c[22],
            "ebb": c[11] + 2 * c[25], "ecc": c[11] - 2 * c[25], "eab": c[26]}
    names |= {1: "B", 11: "ebb", 22: "C", 25: "ecc", 26: "eab"}
    if one:
        return [(new, names, 0.0)]
    new |= {"dE": -c[23], "Gb": c[27]}
    names |= {23: "dE", 24: "ab", 27: "Gb"}
    # two versions of the program tilted the spin-orbit axis in different ways
    tilt = (c[8] * math.tan(math.radians(c[24])), -c[8] * c[24] * 3.1415 / 180 - 2 * c[27])
    return [(new | {"ab": t}, names, c[23] / 2) for t in (tilt if c[24] or c[27] else tilt[:1])]


#: Nuclear-spin statistics leave one level for every J, of the same parity throughout. State code ->
#: (Lambda, 1 for Sigma-, parity).
_BOSONS = {800: (0, 0, 1), 801: (0, 1, 1), 810: (0, 0, -1), 811: (0, 1, -1), 10: (1, 0, 1), 11: (1, 0, -1),
           20: (2, 0, 1), 21: (2, 0, -1), 30: (3, 0, 1), 31: (3, 0, -1)}


def _singlet(c, _type):
    """Constants energy, state code, B, D, Q: energy + B x - D x^2 +- Q x for e/f, x = J(J + 1)."""
    lam, minus, _ = _BOSONS[int(c[1])]
    return [({"Lambda": lam, "minus": minus, "B": c[2], "D": c[3], "q": 2 * c[4] if lam else 0.0},
             {2: "B", 3: "D"} | ({4: "q"} if lam else {}), c[0])]


def _split(doc, notes):
    """The bands of a document, as documents with one band each."""
    if doc.model.startswith("Linear singlets"):
        if doc.model.endswith("multistate"):
            sides = [[doc.ground[i:i + 5] for i in range(0, 100, 5)],
                     [doc.excited[i:i + 5] for i in range(0, 100, 5)]]
            flags = [{k: tuple(i % 5 for i in f if i // 5 == k) for k in range(20)} for f in doc.vary[:2]]
            used = [k for k in range(20) if k <= doc.params[8] and doc.params[9 + k]]
            weights = {k: abs(doc.params[9 + k]) for k in used}
        else:
            codes = list(_BOSONS)
            sides = [[(0.0, codes[t], *c, *[0.0] * (3 - len(c)))] for t, c in
                     ((doc.ground_type, doc.ground), (doc.excited_type, doc.excited))]
            flags = [{0: tuple(i + 2 for i in f)} for f in doc.vary[:2]]
            used, weights = [0], {0: 1.0}
            for line in doc.lines:
                line.lower_qn, line.upper_qn = ((0, *q) for q in (line.lower_qn, line.upper_qn))
        out, dark = [], 0
        for k in used:
            g, x = sides[0][k], sides[1][k]
            if int(g[1]) not in _BOSONS or int(x[1]) not in _BOSONS:
                raise InputError(f"State {k} has an unknown symmetry ({g[1]:g}, {x[1]:g}).", "file")
            (l1, _, p1), (l2, _, p2) = _BOSONS[int(g[1])], _BOSONS[int(x[1])]
            if p1 == p2 or abs(l1 - l2) > 1:
                dark += 1
                continue
            lines = [dataclasses.replace(l, lower_qn=(2 * l.lower_qn[1],), upper_qn=(2 * l.upper_qn[1],))
                     for l in doc.lines if len(l.lower_qn) > 1 and l.lower_qn[0] == l.upper_qn[0] == k]
            params = list(doc.params[:8]) + [0.0] * 42
            params[9 if l1 == l2 else 10], params[48], params[49] = 1.0, float(p1 > 0), float(p1 < 0)
            one = dataclasses.replace(doc, ground_type=0, excited_type=0, ground=tuple(g), excited=tuple(x),
                                      params=tuple(params), lines=lines, data_files=[],
                                      vary=(flags[0][k], flags[1][k], doc.vary[2]))
            # between a Sigma and a Pi state, the amplitudes of +Lambda and -Lambda add up here
            out.append(Part(one, f"State {k}", weights[k] * (0.5 if l1 != l2 and not l1 * l2 else 1.0), g[0]))
        if dark:
            notes.append(f"{dark} band{'s' * (dark > 1)} without allowed lines left out.")
        notes.append("SpecView multiplied the intensities of this model by 2J' + 1 once too often. "
                     "They are correct here and therefore look different.")
        if not out:
            raise InputError("No band of this file has lines.", "file")
        return out
    if doc.model == "AsySRcomplex2stsMulti" and 1 in (doc.ground_type, doc.excited_type):
        levels = range(int(min(max(doc.params[41], 0), 2)), int(min(max(doc.params[28], 0), 2)) + 1)
        # columns of energy, constants and weights for v = 0, 1, 2
        places = {0: (None, 0, 9, 13), 1: (3, 4, 29, 32), 2: (7, 8, 35, 38)}
        if doc.ground_type == 1:
            doc = dataclasses.replace(doc, ground=doc.ground[:3] + (0.0,) * 47)
        if doc.excited_type != 1:
            return [Part(doc, "")]
        out = []
        for v in levels or range(1):
            at, first, w1, w2 = places[v]
            params = list(doc.params)
            params[9:12], params[13:16] = doc.params[w1:w1 + 3], doc.params[w2:w2 + 3]
            c = doc.excited[first:first + 3] + (0.0,) * 47
            flags = tuple(i - first for i in doc.vary[1] if first <= i < first + 3)
            lines = [dataclasses.replace(l, upper_qn=(l.upper_qn[1],)) for l in doc.lines
                     if len(l.upper_qn) > 1 and l.upper_qn[0] == v]
            shift = 0.0 if at is None else doc.excited[at]
            lines = [dataclasses.replace(l, upper_energy=None if l.upper_energy is None else
                                         l.upper_energy - shift) for l in lines]
            out.append(Part(dataclasses.replace(doc, excited=c, te=doc.te + shift, lines=lines,
                                                params=tuple(params), data_files=[],
                                                vary=(doc.vary[0], flags, doc.vary[2])), f"v = {v}"))
        return out
    return [Part(doc, "")]


def _triplet(c, _type):
    names = dict(enumerate(("B", "D", "lambda", "lambdaD", "gamma")))
    return [({n: c[i] for i, n in names.items()} | {"lambdaD": -c[3], "mult": 3, "Lambda": 0,
                                                    "minus": 1}, names, 0.0)]


_WRONG = ("The SpecView program for this model is known to calculate spin-rotation incorrectly, "
          "which explains such differences.")
_WRONG_LINEAR = ("The SpecView program calculated Lambda doubling and spin-rotation of Pi and "
                 "Delta states incorrectly. Lines of those states move compared with SpecView.")


def _converter(doc):
    """(model name, function(constants, state type))."""
    m = doc.model
    if m.startswith("Linear singlets"):
        return "linear-singlet", _singlet
    extra = any(c[i] for c in (doc.ground, doc.excited) for i in (3, 4, 5, 15, 16)
                if i < min(len(c), 17)) if not m.startswith("Linear") else False
    if m.startswith((_WATSON, "Asym.Rotor(&spin-rot.)")):
        return ("spin-rotation-c1" if extra else "spin-rotation",
                lambda c, t: _asym(c, False, True))
    if m == _C1 or m == _C1 + " ABC":
        return "spin-rotation-c1", lambda c, t: _asym(c, m != _C1, m == _C1)
    if m == "AsySRcomplex":
        return "spin-rotation-c1", lambda c, t: _asym(c, True, False)
    if m in ("Sandhya Watson", _C1 + " sym"):
        return "spin-rotation-c1", _sandhya
    if m == "AsySRcomplex2stsMulti":
        return "coupled-states", _two_state
    if m.startswith("Linear"):
        return "linear-doublet", _linear
    if m in _METHOXY_MODELS:
        symmetric = not any(any(c[22:]) or k == 2 for c, k in ((doc.ground, doc.ground_type),
                                                               (doc.excited, doc.excited_type)))
        return ("symmetric-top-e" if symmetric else "coupled-states",
                lambda c, t: _methoxy(c, t, symmetric))
    if m.startswith("Diatomic Triplet"):
        for line in doc.lines:              # J, not 2J
            line.lower_qn, line.upper_qn = ((2 * q[0], *q[1:]) if q else q
                                            for q in (line.lower_qn, line.upper_qn))
        return "linear-multiplet", _triplet
    raise InputError(f"specnu has no model for {m!r} files.", "file")


_TEXT = {"temperature": "The temperature", "doppler": "The Doppler width",
         "lorentz": "The Lorentz width", "jmax": "J max"}


# ---- levels of the old lines ---------------------------------------------------------------

def _distance(levels, J2, energy):
    """Distance of every level with 2J = J2 from `energy`: (indices, distances)."""
    at = np.flatnonzero(np.rint(2 * levels.J) == J2)
    return at, np.abs(levels.energy[at] - energy)


def _candidates(levels, J2, energy):
    """Levels that may be the old one, and how far off the best one is."""
    at, d = _distance(levels, J2, energy)
    if not len(at):
        return at, math.inf
    best = d.min()
    near = d <= max(3 * best, 1e-11 * (1 + abs(energy)))
    rest = d[~near].min(initial=math.inf)
    if best > 0.25 * rest or best > 1e-6 * (1 + abs(energy)) and near.sum() > 1:
        return at[:0], best             # could be either of two levels
    return at[near], best


def _strength(model, lower, i, upper, j, dipole):
    bl, bu = (int(np.searchsorted(x.offset, k, "right")) - 1 for x, k in ((lower, i), (upper, j)))
    if abs(bl - bu) > 1:
        return 0.0
    s = model.strengths(lower, bl, upper, bu, dipole)
    return float(s[i - lower.offset[bl], j - upper.offset[bu]])


def _match(doc, model, lower, upper, shift, dipole):
    """[(old line, lower index, upper index) or None], and the energy differences found."""
    out, diffs = [], []
    for line in doc.lines:
        if not line.lower_qn or not line.upper_qn:
            out.append(None)
            continue
        Jl, Ju = line.lower_qn[0], line.upper_qn[0]
        if line.lower_energy is not None:
            lo, dl = _candidates(lower, Jl, line.lower_energy - shift[0])
            up, du = _candidates(upper, Ju, line.upper_energy - shift[1])
            diffs += [dl, du]
            pairs = [(i, j) for i in lo for j in up]
        else:       # only the frequency and N are known
            f = line.simulated - (0.0 if doc.rotational else doc.te) + shift[0] - shift[1]
            lo, up = (np.flatnonzero(np.rint(2 * x.J) == J2) for x, J2 in ((lower, Jl), (upper, Ju)))
            if "N" in model.qn_names and doc.model not in _METHOXY_MODELS:
                at = model.qn_names.index("N")
                lo, up = (k[x.qn[k, at] == q[1]] for k, x, q in ((lo, lower, line.lower_qn),
                                                                 (up, upper, line.upper_qn)))
            d = np.abs(upper.energy[up] - lower.energy[lo][:, None] - f)
            pairs = []
            if d.size:
                tol = max(3 * d.min(), 2e-6)            # printed with 6 decimals
                pairs = [(lo[a], up[b]) for a, b in np.argwhere(d <= tol)]
                diffs.append(d.min())
                if d.min() > 1e-3 * max(1.0, np.ptp(d)):
                    pairs = []
        # levels that coincide: take the pair with the stronger line
        found = [(_strength(model, lower, i, upper, j, dipole), -k, int(i), int(j))
                 for k, (i, j) in enumerate(pairs)]
        out.append((line, *max(found)[2:]) if found else None)
    return out, diffs


def convert(doc: Document):
    """(session, notes) for an old document."""
    notes = []
    parts = _split(doc, notes)
    done = []
    for part in parts:
        s, more = _convert(part.doc)
        s.update({"band": {"name": part.name, "weight": part.weight, "energy": part.energy}})
        if len(parts) > 1:
            more = [f"{part.name}: {n}" for n in more]
        done.append(s)
        notes += more
    if len(done) == 1 and not parts[0].name:
        done[0].update({"band": {"weight": 1.0}})
    s = done[0]
    if len(done) > 1:
        rows = []
        for k, one in enumerate(done):
            b = one._records(one.state)[0] | {"id": f"b{k + 1}"}
            if doc.model == "AsySRcomplex2stsMulti":
                b["share"] = {"ground": "s1", "excited": ""}
            rows.append(b)
        jmax = max(one.state["params"]["jmax"] for one in done)
        new = s.state
        s._show(new, rows, "b1")
        new["params"]["jmax"] = jmax
        s._commit(new)
        s._undo.clear()
    if doc.data_files:
        names = ", ".join(re.split(r"[\\/]", f)[-1] for f in doc.data_files)
        notes.append(f"The measured data are not in a SpecView file. Import them yourself: {names}.")
    return s, list(dict.fromkeys(notes))


def _convert(doc: Document):
    """(session, notes) for a document with one band."""
    name, fn = _converter(doc)
    notes = []
    s = Session(name)
    model = s.model
    defaults = {c.name: 0.0 for c in model.constants}
    if "states" in defaults:
        defaults["states"] = 1
    p = doc.params
    units = UNITS.get(p[6])
    if units is None:
        raise InputError(f"The file uses an unknown unit (number {p[6]:g}).", "file")

    def limit(key, value):
        v = min(max(value, PARAMETERS[key][1]), PARAMETERS[key][2])
        if v != value:
            notes.append(f"{_TEXT[key]} was {value:g} and is now {v:g}.")
        return v
    params = {"temperature": limit("temperature", p[0]), "doppler": limit("doppler", abs(p[1])),
              "lorentz": limit("lorentz", abs(p[2])),
              "jmax": limit("jmax", max(0, math.ceil(p[7] - 0.5)))}
    if params["doppler"] + params["lorentz"] <= 1e-15:
        params["doppler"] = 0.005 * {"cm-1": 1, "GHz": 29.9792458, "MHz": 29979.2458}[units]
        notes.append("Both line widths were 0. The Doppler width is now "
                     f"{params['doppler']:g} {units}.")
    methoxy = doc.model in _METHOXY_MODELS
    if name == "linear-singlet":
        params |= {"spin_1": p[48], "spin_2": p[49]}
    weights = (p[9:12] if name == "linear-singlet" else
               (1.0, 1.0, 0.0) if model.name.startswith("linear") else
               (p[13], p[12], 0.0) if methoxy else p[9:12])
    if not any(weights):
        notes.append("All transition weights were 0. The a component is now 1 D.")
        weights = (1.0, 0.0, 0.0)
    params |= dict(zip(("mu_a", "mu_b", "mu_c"), (math.sqrt(abs(w)) for w in weights)))

    if model.name == "coupled-states":
        second = ((0.0, 0.0, p[12]) if methoxy else p[13:16] if p[12] else (p[9], p[11], p[10]))
        notes.append("Check the dipole components: how the two electronic states interfere in "
                     "the intensities is defined differently here.")
        if p[16] and not methoxy:
            notes.append("The transition dipole was given as an angle. Enter its components "
                         "yourself.")
    if methoxy:
        if any(t == 0 and any(c[5:10] + c[12:22] + c[23:])
               for c, t in ((doc.ground, doc.ground_type), (doc.excited, doc.excited_type))):
            notes.append("A 2-A state had constants that only a 2-E state has. They were left out.")
    top = max([q[0] for l in doc.lines for q in (l.lower_qn, l.upper_qn) if q], default=1)
    need = min(max(params["jmax"], (top - 1) // 2), PARAMETERS["jmax"][2])

    # pick the reading of the constants that reproduces the stored energies
    chosen = []
    for side, c, t, e in ((0, doc.ground, doc.ground_type, "lower"),
                          (1, doc.excited, doc.excited_type, "upper")):
        options = []
        for new, names, offset in fn(c, t):
            new = defaults | {k: tidy(v) for k, v in new.items() if k in defaults}
            levels = model.levels(np.array([new[k.name] for k in model.constants], float), need)
            chosen_lines = [] if side and doc.rotational else doc.lines
            d = [_distance(levels, getattr(l, e + "_qn")[0], getattr(l, e + "_energy") - offset)[1]
                 .min(initial=math.inf) for l in chosen_lines
                 if getattr(l, e + "_energy") is not None and getattr(l, e + "_qn")]
            options.append((float(np.median(d)) if d else 0.0, new, names, offset, levels))
        chosen.append(options if any(l.lower_energy is None for l in doc.lines)
                      else [min(options, key=lambda o: o[0])])
        if len(options) > 1 and not methoxy and any(c[11:15]) and options[0][0] == options[1][0]:
            notes.append("This model existed in two versions with different spin-rotation "
                         "constants, and the file has no energies to tell them apart. Check "
                         "eaa to eab.")

    def misses(pair):                   # without energies, the calculated positions have to tell
        (*_, g, lo), (*_, x, up) = pair
        found = []
        for l in doc.lines:
            a, b = (np.flatnonzero(np.rint(2 * lv.J) == q[0]) for lv, q in ((lo, l.lower_qn), (up, l.upper_qn)))
            f = l.simulated - (0.0 if doc.rotational else doc.te) + g - x
            found.append(np.abs(up.energy[b] - lo.energy[a][:, None] - f).min(initial=math.inf))
        return float(np.median(found))
    pairs = [(a, b) for a in chosen[0] for b in chosen[1]]
    chosen = min(pairs, key=misses) if len(pairs) > 1 else pairs[0]
    (_, ground, names_g, off_g, lower), (_, excited, names_x, off_x, upper) = chosen
    if doc.rotational:
        upper, off_x = lower, off_g
    if model.name == "coupled-states":
        for d in (ground, excited):
            d |= dict(zip(("m2a", "m2b", "m2c"), (math.sqrt(abs(w)) for w in second)))

    if name == "linear-doublet" and any(
            c["Lambda"] and (c["gamma"] or c["p"] or c["q"]) for c in (ground, excited)):
        notes.append(_WRONG_LINEAR)
    s.update({"units": units})
    s.update({"title": doc.title, "mode": "rotational" if doc.rotational else "electronic",
              "te": doc.te + off_x - off_g, "params": params,
              "constants": {"ground": ground, "excited": excited}})
    kinds = {c.name: c.kind for c in model.constants}
    fitted = {}
    for st, names, flags in (("ground", names_g, doc.vary[0]), ("excited", names_x, doc.vary[1])):
        fitted[st] = [names[i] for i in flags if kinds.get(names.get(i)) == "energy"]
        if any(names.get(i) not in fitted[st] for i in flags):
            rot = {0, 1, 2} & set(flags)
            if rot and not {0, 1, 2} & set(names):     # combinations of A, B and C
                fitted[st] += ["A", "B", "C"]
    s.update({"vary": fitted | {"te": doc.vary[2]}})

    if doc.lines:
        cg, cx = s.constants("ground"), s.constants("excited")
        dipole = tuple(params[k] for k in ("mu_a", "mu_b", "mu_c"))
        if hasattr(model, "dipole"):
            dipole = model.dipole(dipole, cg, cg if doc.rotational else cx)
        matched, diffs = _match(doc, model, lower, upper, (off_g, off_x), dipole)
        project, seen, lost, twice = s.to_dict(), set(), 0, 0
        for k, m in enumerate(matched):
            if m is None:
                lost += 1
                continue
            line, i, j = m
            a = {"id": f"old{k}", "lower": lower.qn[i].tolist(), "upper": upper.qn[j].tolist(),
                 "observed": line.observed, "weight": 1.0, "active": line.active}
            key = (*a["lower"], *a["upper"])
            if key in seen or not math.isfinite(line.observed):
                twice += 1
                continue
            seen.add(key)
            project["assignments"].append(a)
        used = [lv.J[k] for m in matched if m for lv, k in ((lower, m[1]), (upper, m[2]))]
        project["params"]["jmax"] = max(project["params"]["jmax"], int(max(used, default=0)))
        s.restore(project)
        worst = max((d for d in diffs if math.isfinite(d)), default=0.0)
        scale = max(1.0, max(ground.get("A", 0.0), ground.get("B", 0.0)))
        if worst > 1e-4 * scale:
            far = sum(d > 1e-4 * scale for d in diffs)
            notes.append(f"{far} of the {len(diffs)} stored level positions differ from the "
                         f"ones calculated here, by up to {worst:.3g} {units}."
                         + (f" {_WRONG}" if "case B" in doc.model or doc.model.startswith("Asy")
                            else ""))
        if lost:
            notes.append(f"{lost} of {len(doc.lines)} assignments were left out, because their "
                         "levels could not be identified with certainty.")
        if twice:
            notes.append(f"{twice} repeated assignment{'s' * (twice > 1)} left out.")
    s._undo.clear()
    return s, notes


def open_legacy(source):
    """Open a .svw or .asn file (a path or bytes): (session, notes for the user)."""
    return convert(read(source))


__all__ = ["Document", "OldLine", "convert", "is_legacy", "open_legacy", "read"]
