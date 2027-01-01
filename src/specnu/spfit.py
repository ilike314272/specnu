"""Parameter files of Pickett's programs SPFIT and SPCAT: ``.par``, ``.var`` and ``.int``.

Written from the public documentation of the programs (H. M. Pickett, J. Mol. Spectrosc. 148, 371
(1991), and "Documentation for SPFIT and SPCAT") and the lists of parameter names that come with it.
The line files ``.lin`` and ``.cat`` are in :mod:`specnu.linelists`.

A parameter of SPFIT is the coefficient of an operator, and its identifier has one decimal digit (two for
TYP) for each factor of the operator:

    FF I2 I1 NS TYP KSQ NSQ V2 V1        (V2, V1 and TYP have two digits if there are 10 or more states)

    (N^2)^NSQ (Nz^2)^KSQ (N.S)^NS * 1, Na^2, Nb^2, Nc^2, N+^2n + N-^2n       TYP = 0, 1, 2, 3, 3 + n

with half the anticommutator for factors that do not commute. Only what has an exact counterpart in a
model of specnu is converted; anything else raises an InputError that names the parameter. The
representation is I^r (z = a, x = b, y = c), in which N+^2 + N-^2 = 2 (Nb^2 - Nc^2).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .core import units as U
from .models import get_model
from .session import InputError

_QUARTIC = {"100": {"A": 1, "B": 1, "C": 1}, "1000": {"A": 1}, "10000": {"A": 1}, "20000": {"B": 1},
            "30000": {"C": 1}, "40000": {"B": 2, "C": -2}, "200": {"DJ": -1}, "1100": {"DJK": -1},
            "2000": {"DK": -1}}
_DIAGONAL = {"300": {"HJ": 1}, "1200": {"HJK": 1}, "2100": {"HKJ": 1}, "3000": {"HK": 1}}
_A = _QUARTIC | _DIAGONAL | {"40100": {"dJ": -1}, "41000": {"dK": -1}, "40200": {"hJ": 1},
                             "41100": {"hJK": 1}, "42000": {"hK": 1}}
_S = _QUARTIC | _DIAGONAL | {"40100": {"d1": 1}, "50000": {"d2": 1}, "40200": {"h1": 1},
                             "50100": {"h2": 1}, "60000": {"h3": 1}}
_EPS = {"10010000": {"eaa": 1}, "10020000": {"ebb": 1}, "10030000": {"ecc": 1},
        "10000000": {"eaa": 1, "ebb": 1, "ecc": 1}, "1000000": {"eaa": 1, "ebb": 1, "ecc": 1},
        "10040000": {"ebb": 2, "ecc": -2}, "10610000": {"eab": 0.5}}
# The operators of a quadrupole tensor are traceless, so a common part of its three diagonal
# coefficients has no effect.
_CHI = {"110010000": {"chi_aa": 2 / 3}, "110020000": {"chi_aa": -1 / 3, "chi_bb-cc": 1},
        "110030000": {"chi_aa": -1 / 3, "chi_bb-cc": -1}, "110040000": {"chi_bb-cc": 4}}
_LINEAR = {"100": {"B": 1}, "200": {"D": -1}, "300": {"H": 1}}
_SYMMETRIC = {"100": {"A": 1, "B": 1}, "1000": {"A": 1}, "10000": {"A": 1}, "200": {"DJ": -1},
              "1100": {"DJK": -1}, "2000": {"DK": -1}} | _DIAGONAL
#: model -> identifier (without states) -> {constant: how much one unit of the parameter adds to it}
CODES = {"asymmetric-top": _A, "asymmetric-top-s": _S, "asymmetric-top-quadrupole": _A | _CHI,
         "spin-rotation": _A | _EPS, "symmetric-top": _SYMMETRIC, "linear-singlet": _LINEAR,
         "linear-doublet": _LINEAR | {"10000000": {"gamma": 1}, "1000000": {"gamma": 1}}}
#: model -> [(identifier, label, {constant: coefficient})]: the parameters that are written
_WRITTEN = {
    "asymmetric-top": [("10000", "A", {"A": 1}), ("20000", "B", {"B": 1}), ("30000", "C", {"C": 1}),
                       ("200", "-DelJ", {"DJ": -1}), ("1100", "-DelJK", {"DJK": -1}), ("2000", "-DelK", {"DK": -1}),
                       ("40100", "-delJ", {"dJ": -1}), ("41000", "-delK", {"dK": -1}), ("300", "PhiJ", {"HJ": 1}),
                       ("1200", "PhiJK", {"HJK": 1}), ("2100", "PhiKJ", {"HKJ": 1}), ("3000", "PhiK", {"HK": 1}),
                       ("40200", "phiJ", {"hJ": 1}), ("41100", "phiJK", {"hJK": 1}), ("42000", "phiK", {"hK": 1})],
    "asymmetric-top-s": [("10000", "A", {"A": 1}), ("20000", "B", {"B": 1}), ("30000", "C", {"C": 1}),
                         ("200", "-DJ", {"DJ": -1}), ("1100", "-DJK", {"DJK": -1}), ("2000", "-DK", {"DK": -1}),
                         ("40100", "d1", {"d1": 1}), ("50000", "d2", {"d2": 1}), ("300", "HJ", {"HJ": 1}),
                         ("1200", "HJK", {"HJK": 1}), ("2100", "HKJ", {"HKJ": 1}), ("3000", "HK", {"HK": 1}),
                         ("40200", "h1", {"h1": 1}), ("50100", "h2", {"h2": 1}), ("60000", "h3", {"h3": 1})],
    "symmetric-top": [("100", "B", {"B": 1}), ("1000", "A-B", {"A": 1, "B": -1}), ("200", "-DJ", {"DJ": -1}),
                      ("1100", "-DJK", {"DJK": -1}), ("2000", "-DK", {"DK": -1}), ("300", "HJ", {"HJ": 1}),
                      ("1200", "HJK", {"HJK": 1}), ("2100", "HKJ", {"HKJ": 1}), ("3000", "HK", {"HK": 1})],
    "linear-singlet": [("100", "B", {"B": 1}), ("200", "-D", {"D": -1}), ("300", "H", {"H": 1})],
}
_WRITTEN["asymmetric-top-quadrupole"] = _WRITTEN["asymmetric-top"] + [
    ("110010000", "1.5Xaa", {"chi_aa": 1.5}), ("110040000", ".25X-", {"chi_bb-cc": 0.25})]
_WRITTEN["spin-rotation"] = _WRITTEN["asymmetric-top"] + [
    ("10010000", "eps_aa", {"eaa": 1}), ("10020000", "eps_bb", {"ebb": 1}), ("10030000", "eps_cc", {"ecc": 1}),
    ("10610000", "eab+eba", {"eab": 2})]
_WRITTEN["linear-doublet"] = _WRITTEN["linear-singlet"] + [("10000000", "gamma", {"gamma": 1})]

#: Uncertainties that SPFIT users give to fitted and to fixed parameters.
FLOATED, FIXED = 1e37, 1e-37
# Fields of each free-format line, with what a field left out is taken as here.
_PAR = (("npar", 0), ("nline", 0), ("nitr", 0), ("nxpar", 0), ("thresh", 0.0), ("errtst", 1e6),
        ("frac", 1.0), ("cal", 1.0))
_OPTION = (("spind", 1), ("nvib", 1), ("knmin", 0), ("knmax", 359), ("ixx", 0), ("iax", 1), ("wtpl", 1),
           ("wtmn", 1), ("vsym", 0), ("ewt", -1), ("diag", 0))
_INT = (("flags", 0), ("tag", 0), ("qrot", 1.0), ("fbgn", 0), ("fend", 0), ("str0", -100.0), ("str1", -100.0),
        ("fqlim", 9999.99), ("temp", 300.0), ("maxv", 999))


def _numbers(line, names, k):
    """Fields of a free-format line: separated by blanks or a comma; two commas in a row, or the end of
    the line or a slash, leave the default."""
    line = re.sub(r"[ \t]*,[ \t]*", ",", line.split("/")[0].strip())
    parts = re.split(r",|[ \t]+", line) if line else []
    out = {}
    for (name, default), text in zip(names, parts + [""] * len(names)):
        if not text:
            out[name] = default
            continue
        try:
            value = float(text.replace("D", "E").replace("d", "e"))
        except ValueError:
            raise InputError(f"Line {k}: cannot read {name.upper()} from {text!r}.", "file") from None
        if isinstance(default, int):
            if not value.is_integer():
                raise InputError(f"Line {k}: {name.upper()} must be a whole number.", "file")
            value = int(value)
        out[name] = value
    return out


def decode(identifier: int, states: int = 1) -> dict:
    """The digits of a parameter identifier. `code` is the identifier without the states, as text."""
    n, wide = abs(int(identifier)), 100 if abs(states) > 9 else 10
    n, v1 = divmod(n, wide)
    n, v2 = divmod(n, wide)
    code = str(n * 100)                     # as if for one state: two zeros in place of V2 and V1
    n, nsq = divmod(n, 10)
    n, ksq = divmod(n, 10)
    n, typ = divmod(n, 100)
    n, ns = divmod(n, 10)
    n, i1 = divmod(n, 10)
    ff, i2 = divmod(n, 10)
    return {"code": code, "v1": v1, "v2": v2, "nsq": nsq, "ksq": ksq, "typ": typ, "ns": ns, "i1": i1,
            "i2": i2, "ff": ff}


def degeneracies(spind: int) -> list[int]:
    """Spin degeneracies 2I + 1 from SPIND: one digit for each spin, two if the last digit is 0."""
    n, step = abs(int(spind)), 10
    if n % 10 == 0:
        n, step = n // 10, 100
    out = []
    while n:
        n, g = divmod(n, step)
        out.append(g)
    return [g for g in out if g > 1]


def read_par(text: str) -> dict:
    """A ``.par`` or ``.var`` file as a dict: ``title``, the fields of line 2 (npar, nline, nitr, nxpar,
    thresh, errtst, frac, cal), ``options`` (one dict per option line: chr, spind, nvib, knmin, knmax,
    ixx, iax, wtpl, wtmn, vsym, ewt, diag), ``parameters`` (``{"id", "value", "uncertainty", "label"}``)
    and ``cholesky``, the numbers that follow the parameters in a ``.var`` file as they stand.
    Nothing is interpreted; :func:`to_constants` does that."""
    lines = text.splitlines()
    if len(lines) < 3:
        raise InputError("A .par file needs a title, a line of counts and an option line.", "file")
    out = {"title": lines[0].strip()} | _numbers(lines[1], _PAR, 2) | {"options": [], "parameters": [],
                                                                       "cholesky": []}
    k = 2
    while True:
        if k >= len(lines):
            raise InputError("The file ends within the option lines.", "file")
        line = lines[k]
        letter = line[:1].strip() if not line[:1].isdigit() and line[:1] not in "+-," else ""
        option = {"chr": letter.lower() or "g"} | _numbers(line[1:] if letter else line, _OPTION, k + 1)
        out["options"].append(option)
        k += 1
        if option["vsym"] >= 0:
            break
    for k, line in enumerate(lines[k:], k + 1):
        if not line.strip():
            continue
        body, _, label = line.partition("/")
        fields = re.split(r"[ \t]*,[ \t]*|[ \t]+", body.strip())
        if out["cholesky"] or not re.fullmatch(r"[+-]?\d+", fields[0]):
            try:                                            # fixed fields of ten columns, 8F10.6
                out["cholesky"] += [float(line[i:i + 10]) for i in range(0, len(line.rstrip()), 10)]
            except ValueError:
                raise InputError(f"Line {k} is not a parameter: {line.strip()[:40]!r}.", "file") from None
            continue
        row = _numbers(body, (("id", 0), ("value", 0.0), ("uncertainty", FLOATED)), k)
        out["parameters"].append({"id": int(fields[0])} | {n: row[n] for n in ("value", "uncertainty")}
                                 | {"label": label.strip()})
    if not out["parameters"]:
        raise InputError("The file has no parameters.", "file")
    return out


def write_par(par: dict) -> str:
    """Text of a ``.par`` or ``.var`` file from a dict as :func:`read_par` gives it. Missing fields get the
    defaults of the format."""
    def field(name, default):
        return par.get(name, default)
    n = len(par["parameters"])
    out = [field("title", "") or "specnu",
           f"{max(field('npar', 0), n):5d}{field('nline', 1000):6d}{field('nitr', 20):5d}{field('nxpar', 0):5d}"
           f" {field('thresh', 0.0):13.4E} {field('errtst', 1e6):13.4E} {field('frac', 1.0):13.4E}"
           f" {field('cal', 1.0):13.10f}"]
    for i, o in enumerate(par["options"]):
        values = [o.get(name, default) for name, default in _OPTION]
        if (values[8] < 0) != (i + 1 < len(par["options"])):
            raise InputError("VSYM must be negative on every option line but the last.", "file")
        out.append(f"{o.get('chr', 'g')[:1]} {values[0]:6d}" + "".join(f"{v:5d}" for v in values[1:]))
    for p in par["parameters"]:
        out.append(f"{p['id']:13d} {p['value']:23.15E} {p.get('uncertainty', FLOATED):14.8E} "
                   f"/{str(p.get('label', ''))[:10]}")
    v = par.get("cholesky") or []
    out += ["".join(f"{x:10.6f}" for x in v[i:i + 8]) for i in range(0, len(v), 8)]
    return "\n".join(out) + "\n"


@dataclass
class Converted:
    """Constants of a model from a parameter file. `constants` follows the model's own list, `vary` names
    those that the file fits, `errors` has the uncertainties given for fitted ones (empty for a start file),
    `energy` is the energy of the state (identifier 0), all in `units`."""
    model: str
    constants: np.ndarray
    vary: list[str]
    errors: dict
    energy: float
    units: str
    notes: list[str] = field(default_factory=list)


def _guess(par, codes):
    """The model that fits the option line and the identifiers."""
    o = par["options"][0]
    spins = degeneracies(o["spind"])
    if len(spins) > 1:
        raise InputError("The file has more than one spin, which these models of specnu do not have.", "file")
    spin_codes = [c for c in codes if c in _EPS]
    if not o["knmin"] and not o["knmax"]:
        return "linear-doublet" if spins == [2] else "linear-singlet"
    if spins and any(c in _CHI for c in codes):
        return "asymmetric-top-quadrupole"
    if spins == [2] and spin_codes:
        return "spin-rotation"
    if o["spind"] < 0:
        return "symmetric-top"
    s = o["chr"] == "s" or o["chr"] != "a" and any(c in codes for c in ("50000", "50100", "60000"))
    return "asymmetric-top-s" if s else "asymmetric-top"


def to_constants(par: dict, *, model: str | None = None, state: int = 0, units: str = "MHz",
                 file_units: str = "MHz") -> Converted:
    """Constants of a specnu model for the vibronic state number `state` of a parameter file.

    `model` is found from the option line and the identifiers if it is not given. SPFIT works in MHz; give
    `file_units` if the numbers are in something else. InputError is raised for everything that has no
    counterpart in the model: other operators, the III^l representation (with more than A, B and C),
    further spins, and parameters that couple `state` with another state."""
    options = par["options"]
    n_states = abs(options[0]["nvib"])
    if not 0 <= state < max(n_states, 1):
        raise InputError(f"The file has the states 0 to {n_states - 1}.", "state")
    for u in (units, file_units):
        if u not in U.PER_WAVENUMBER:
            raise InputError("The unit must be cm-1, MHz or GHz.", "units")
    f = U.PER_WAVENUMBER[units] / U.PER_WAVENUMBER[file_units]
    every = 99 if n_states > 9 else 9
    rows, notes, energy = [], [], 0.0
    for p in par["parameters"]:
        d = decode(p["id"], n_states)
        mine = [v in (state, every) for v in (d["v1"], d["v2"])]
        if not any(mine):
            continue
        name = f"{p['id']}" + (f" ({p['label']})" if p.get("label") else "")
        if d["v1"] != d["v2"]:
            if p["value"]:
                raise InputError(f"Parameter {name} couples two states, which cannot be converted.", "file")
            continue
        if d["code"] == "0":
            energy += p["value"] * f
        else:
            rows.append((d["code"], p, name))
    codes = {c for c, p, _ in rows if p["value"]}
    model = model or _guess(par, codes)
    if model not in CODES:
        raise InputError(f"Parameter files cannot be converted for the model {model}. Possible: "
                         f"{', '.join(CODES)}.", "model")
    # on further option lines, NVIB names the state the line is for
    option = next((o for o in options[1:] if abs(o["nvib"]) == state), options[0])
    spins = degeneracies(option["spind"])
    wanted = {"asymmetric-top-quadrupole": "a nucleus of spin 1 or more", "spin-rotation": "one spin 1/2",
              "linear-doublet": "one spin 1/2"}.get(model, "no spin")
    good = {"one spin 1/2": spins == [2], "no spin": not spins,
            "a nucleus of spin 1 or more": len(spins) == 1 and spins[0] > 2}[wanted]
    if not good:
        raise InputError(f"The model {model} needs {wanted}, but the spin degeneracies in the file are "
                         f"{', '.join(map(str, spins)) or 'none'}.", "file")
    table, linear = CODES[model], model.startswith("linear")
    if options[0]["nvib"] < 0 and not linear and not codes <= {"10000", "20000", "30000", *_EPS, *_CHI}:
        raise InputError("The file uses the representation III^l (negative NVIB). Its distortion constants "
                         "differ from those of I^r, which specnu uses. Refit in I^r.", "file")
    m = get_model(model)
    names = [c.name for c in m.constants]
    c = np.array([0.0 if x.kind == "energy" else float(x.default) for x in m.constants])
    if model == "asymmetric-top-quadrupole":
        c[names.index("2I")] = spins[0] - 1
    for special in ("Lambda", "E state"):
        if special in names:
            c[names.index(special)] = 0
    vary, variance, linked = [], {}, []
    for code, p, name in rows:
        if code not in table:
            if not p["value"]:
                continue
            raise InputError(f"Parameter {name} has no counterpart in the model {model}.", "file")
        fitted = p["uncertainty"] > 1e-30
        for constant, share in table[code].items():
            c[names.index(constant)] += share * p["value"] * f
            if fitted and p["id"] >= 0 and constant not in vary:
                vary.append(constant)
            if fitted and p["uncertainty"] < 1e20:
                variance[constant] = variance.get(constant, 0.0) + (share * p["uncertainty"] * f) ** 2
        if p["id"] < 0:
            linked.append(name)
    if linked:
        notes.append("SPFIT keeps the ratio of these parameters to the one before them fixed; the values are "
                     f"converted, the link is not: {', '.join(linked)}.")
    order = {n: i for i, n in enumerate(names)}
    return Converted(model, c, sorted(vary, key=order.get), {k: math.sqrt(v) for k, v in variance.items()},
                     energy, units, notes)


def from_constants(model: str, ground, excited=None, *, te: float = 0.0, units: str = "MHz", vary=(),
                   errors=None, title: str = "", kmax: int = 99, weights=(1, 1), axis: int = 1) -> dict:
    """Parameter file (for :func:`write_par`) with the constants of one state, or of two with the energy
    `te` of the second. Values are converted from `units` to MHz.

    `vary` lists (state, name) of the constants that SPFIT shall fit, as in :func:`specnu.fit.fit_lines`.
    With `errors`, ``{(state, name): error}``, as from a fit, the file is a ``.var`` for SPCAT. Its
    predicted uncertainties then leave out the correlations of the constants. `weights` are
    the spin weights of even and odd states with respect to the `axis` (1 a, 2 b, 3 c)."""
    if model not in _WRITTEN:
        raise InputError(f"Parameter files cannot be written for the model {model}. Possible: "
                         f"{', '.join(_WRITTEN)}.", "model")
    m = get_model(model)
    names = [c.name for c in m.constants]
    f = U.PER_WAVENUMBER["MHz"] / U.PER_WAVENUMBER[units]
    states = [("ground", np.asarray(ground, float))] + ([] if excited is None else
                                                         [("excited", np.asarray(excited, float))])
    vary, errors = {tuple(v) for v in vary}, errors or {}
    convertible = {c for _, _, t in _WRITTEN[model] for c in t}
    rows, spin = [], 1
    for v, (state, c) in enumerate(states):
        if len(c) != len(names):
            raise InputError(f"Expected {len(names)} {state} constants.", "constants")
        value = dict(zip(names, c.tolist()))
        for x in m.constants:
            if x.name == "2I":
                if spin not in (1, int(value["2I"]) + 1):
                    raise InputError("Both states need the same nuclear spin.", "constants")
                spin = int(value["2I"]) + 1
            elif x.name not in convertible and value[x.name]:
                raise InputError(f"{state} {x.name} = {value[x.name]:g} cannot be written to a parameter file.",
                                 "constants")
        if v:
            e = errors.get(("te", "te"))
            rows.append({"id": 11, "value": te * f, "label": "E", "uncertainty": e * f if e else
                         FLOATED if ("te", "te") in vary else FIXED})
        for code, label, terms in _WRITTEN[model]:
            fitted = any((state, n) in vary for n in terms)
            number = sum(k * value[n] for n, k in terms.items()) * f
            if not number and not fitted and code not in ("10000", "20000", "30000", "100"):
                continue
            e = math.sqrt(sum((k * errors.get((state, n), 0.0) * f) ** 2 for n, k in terms.items()))
            rows.append({"id": int(code) + 11 * v, "value": number, "label": label,
                         "uncertainty": e or (FLOATED if fitted else FIXED)})
    if model in ("spin-rotation", "linear-doublet"):
        spin = 2
    linear = model.startswith("linear")
    spind = spin if spin < 10 else 10 * spin
    option = {"chr": "s" if model == "asymmetric-top-s" else "a" if model.startswith("asymmetric") or
              model == "spin-rotation" else "g", "spind": -spind if model == "symmetric-top" else spind,
              "nvib": len(states), "knmin": 0, "knmax": 0 if linear else int(kmax), "iax": int(axis),
              "wtpl": int(weights[0]), "wtmn": int(weights[1])}
    return {"title": title, "options": [option], "parameters": rows}


# ---- .int ---------------------------------------------------------------------------------------

def read_int(text: str) -> dict:
    """An SPCAT ``.int`` file: ``title``, the fields of line 2 (flags, tag, qrot, fbgn, fend, str0, str1,
    fqlim in GHz, temp in K, maxv) and ``dipoles``: ``{"id", "value"}`` in debye."""
    lines = text.splitlines()
    if len(lines) < 2:
        raise InputError("An .int file needs a title and a line of settings.", "file")
    out = {"title": lines[0].strip()} | _numbers(lines[1], _INT, 2) | {"dipoles": []}
    for k, line in enumerate(lines[2:], 3):
        if line.strip():
            row = _numbers(line, (("id", 0), ("value", 0.0)), k)
            out["dipoles"].append(row)
    return out


def write_int(data: dict) -> str:
    """Text of an ``.int`` file from a dict as :func:`read_int` gives it."""
    v = {name: data.get(name, default) for name, default in _INT}
    out = [data.get("title", "") or "specnu",
           f"{v['flags']:04d} {v['tag']:6d} {v['qrot']:15.4f} {v['fbgn']:4d} {v['fend']:4d} {v['str0']:8.3f} "
           f"{v['str1']:8.3f} {v['fqlim']:10.3f} {v['temp']:9.3f} {v['maxv']:4d}"]
    out += [f"{d['id']:10d} {d['value']:.8g}" for d in data["dipoles"]]
    return "\n".join(out) + "\n"


def to_dipole(data: dict, *, lower: int = 0, upper: int = 0, states: int = 1) -> tuple[float, float, float]:
    """(mu_a, mu_b, mu_c) in debye between two vibronic states of an ``.int`` file. InputError for
    magnetic dipoles and for dipole operators beyond the plain components."""
    wide, out = 100 if abs(states) > 9 else 10, [0.0, 0.0, 0.0]
    for d in data["dipoles"]:
        n, axis = divmod(abs(d["id"]), 10)
        n, v1 = divmod(n, wide)
        n, v2 = divmod(n, wide)
        if {v1, v2} != {lower, upper} or not d["value"]:
            continue
        if n or axis not in (1, 2, 3):
            raise InputError(f"The dipole operator {d['id']} has no counterpart in specnu.", "file")
        out[axis - 1] += d["value"]
    return tuple(out)


def from_dipole(dipole, *, lower: int = 0, upper: int = 0) -> list[dict]:
    """The dipole lines of an ``.int`` file for (mu_a, mu_b, mu_c)."""
    hi, lo = max(lower, upper), min(lower, upper)
    return [{"id": (lo * 10 + hi) * 10 + k, "value": float(mu)} for k, mu in enumerate(dipole, 1) if mu]


# ---- quantum numbers of .lin and .cat ----------------------------------------------------------

def _two_spin(model, two_i):
    """Twice the spin that is coupled last in the quantum numbers, or None without spin."""
    return {"asymmetric-top-quadrupole": two_i, "spin-rotation": 1}.get(model)


def from_pickett_qn(model: str, qn, two_i: int = 2) -> list[int]:
    """Quantum numbers of a level in a model from those of SPFIT. SPFIT writes half-integers rounded up
    (J = 3/2 as 2), the models hold twice the value. `two_i` is twice the nuclear spin."""
    qn, s = [int(q) for q in qn], _two_spin(model, two_i)
    return qn if s is None else qn[:-1] + [2 * qn[-1] - s % 2]


def to_pickett_qn(model: str, qn, two_i: int = 2) -> list[int]:
    """The reverse of :func:`from_pickett_qn`."""
    qn, s = [int(q) for q in qn], _two_spin(model, two_i)
    return qn if s is None else qn[:-1] + [(qn[-1] + s % 2) // 2]


__all__ = ["CODES", "Converted", "decode", "degeneracies", "from_constants", "from_dipole", "from_pickett_qn",
           "read_int", "read_par", "to_constants", "to_dipole", "to_pickett_qn", "write_int", "write_par"]
