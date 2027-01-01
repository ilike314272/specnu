"""Reading and writing line lists in common exchange formats.

Every reader takes the text of a file and returns a list of dicts; every writer takes such a list
and returns text. The field names are the same across formats where the meaning is the same:
``frequency`` (the line position, in the file's own unit), ``uncertainty``, ``upper`` and ``lower``
(quantum numbers), ``elower`` (lower-state energy in cm-1).

Formats (field layouts from the published descriptions cited in each function):

- SPFIT ``.lin`` assignment lines (Pickett, J. Mol. Spectrosc. 148, 371 (1991)).
- SPCAT ``.cat`` and the JPL / CDMS catalogues, which share one 80-column record
  (Pickett et al., JQSRT 60, 883 (1998); Müller et al., J. Mol. Struct. 742, 215 (2005)).
- HITRAN 160-character records (Rothman et al., JQSRT 96, 139 (2005)).
- ExoMol ``.states`` and ``.trans`` files (Tennyson et al., J. Mol. Spectrosc. 327, 73 (2016)).
- CSV with a header row, for any records and for the observations of a fit.

The parameter files of SPFIT and SPCAT (``.par``, ``.var``, ``.int``) are in :mod:`specnu.spfit`.

No data files of any catalogue are included with specnu.
"""
from __future__ import annotations

import csv
import io
import math

from .session import InputError

# ---- the catalogue's alphanumeric integers ------------------------------------------------------
#
# Fixed-width integer fields of the catalogues use a letter in the first column when the number is
# too wide: in a two-column field "A0" is 100, "B5" is 115 (A = 10, B = 11, ... tens), and "a0" is
# -10, "b3" is -23 (a = -1, b = -2, ... tens). Three-column fields (the upper-state degeneracy)
# extend the same way with hundreds: "A00" is 1000.


def _decode_int(text: str, what: str = "number"):
    """Integer of a fixed-width field, with the letter extension; None for a blank field."""
    s = text.strip()
    if not s:
        return None
    if s[0].isalpha():
        head, rest = s[0], s[1:]
        if not rest.isdigit():
            raise InputError(f"Cannot read the {what} {text!r}.", "file")
        if head.isupper():
            return (ord(head) - ord("A") + 10) * 10 ** len(rest) + int(rest)
        return -((ord(head) - ord("a") + 1) * 10 ** len(rest) + int(rest))
    try:
        return int(s)
    except ValueError:
        raise InputError(f"Cannot read the {what} {text!r}.", "file") from None


def _encode_int(value, width: int) -> str:
    """`value` right-aligned in `width` columns, with the letter extension where it is needed."""
    if value is None:
        return " " * width
    value = int(value)
    text = str(value)
    if len(text) <= width:
        return text.rjust(width)
    unit = 10 ** (width - 1)
    if value > 0:
        head, rest = divmod(value, unit)
        if head - 10 < 26:
            return chr(ord("A") + head - 10) + str(rest).zfill(width - 1)
    else:
        head, rest = divmod(-value, unit)
        if 1 <= head <= 26:
            return chr(ord("a") + head - 1) + str(rest).zfill(width - 1)
    raise InputError(f"{value} does not fit into {width} columns.", "file")


def _float(text: str, what: str):
    s = text.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        raise InputError(f"Cannot read the {what} {text!r}.", "file") from None


def _fixed(value, width: int, decimals: int) -> str:
    """Fortran Fw.d: right-aligned; a leading zero is dropped if the number is one column too wide."""
    text = f"{value:{width}.{decimals}f}"
    if len(text) > width:
        text = text.replace("0.", ".", 1) if abs(value) < 1 else text
    if len(text) > width:
        raise InputError(f"{value} does not fit into {width} columns.", "file")
    return text.rjust(width)


def _exp(value, width: int, decimals: int) -> str:
    """Fortran Ew.d, e.g. 1.234E-20 in ten columns."""
    text = f"{value:.{decimals}E}"
    if len(text) > width:
        raise InputError(f"{value} does not fit into {width} columns.", "file")
    return text.rjust(width)


def _lines(text: str):
    """Numbered lines of a file that are not blank."""
    for k, line in enumerate(text.splitlines(), 1):
        if line.strip():
            yield k, line


# ---- SPFIT .lin ------------------------------------------------------------------------------

def read_lin(text: str, n_qn: int | None = None) -> list[dict]:
    """Assignment lines of an SPFIT ``.lin`` file.

    Each line has twelve three-column integer fields of quantum numbers (the upper level's `n_qn`
    numbers, then the lower level's, then blanks), followed by free-format frequency, uncertainty
    and blend weight. `n_qn` is found from the first line if not given (half its filled fields).
    Returns ``{"upper", "lower", "frequency", "uncertainty", "weight", "line"}`` per line.
    Consecutive lines with the same frequency form a blend in SPFIT; see :func:`lin_to_assignments`.
    """
    out = []
    for k, line in _lines(text):
        fields = [_decode_int(line[i:i + 3], "quantum number") for i in range(0, 36, 3)]
        rest = line[36:].split()
        if n_qn is None:
            filled = [f for f in fields if f is not None]
            if len(filled) % 2 or not filled:
                raise InputError(f"Line {k}: cannot tell how many quantum numbers a level has. "
                                 "Give n_qn.", "file")
            n_qn = len(filled) // 2
        if not 1 <= n_qn <= 6:
            raise InputError("A level has 1 to 6 quantum numbers in a .lin file.", "file")
        qn = fields[:2 * n_qn]
        if any(q is None for q in qn) or len(rest) < 1:
            raise InputError(f"Line {k} of the .lin file is incomplete.", "file")
        values = [_float(v, "number") for v in rest[:3]]
        out.append({"upper": qn[:n_qn], "lower": qn[n_qn:], "frequency": values[0],
                    "uncertainty": values[1] if len(values) > 1 else None,
                    "weight": values[2] if len(values) > 2 else 1.0, "line": k})
    return out


def write_lin(records) -> str:
    """Text of a ``.lin`` file: ``{"upper", "lower", "frequency", "uncertainty", "weight"}``."""
    out = []
    for r in records:
        up, lo = list(r["upper"]), list(r["lower"])
        if len(up) != len(lo) or not 1 <= len(up) <= 6:
            raise InputError("Both levels need the same number (1 to 6) of quantum numbers.", "file")
        qn = "".join(_encode_int(q, 3) for q in up + lo) + " " * 3 * (12 - 2 * len(up))
        out.append(f"{qn} {r['frequency']:.6f} {r.get('uncertainty') or 0.0:.6f} "
                   f"{r.get('weight', 1.0):.4f}")
    return "\n".join(out) + "\n"


def lin_to_assignments(records, *, prefix: str = "lin") -> list[dict]:
    """Assignments for :func:`specnu.fit.fit_lines` from :func:`read_lin` records.

    The uncertainty becomes `uncertainty`. Consecutive lines with the same frequency become one
    blend, with the blend weights of the file. The quantum numbers are passed through: their
    order must already be the model's (for example J, Ka, Kc for the asymmetric top)."""
    out, group = [], 0
    for i, r in enumerate(records):
        a = {"id": f"{prefix}{i + 1}", "upper": list(r["upper"]), "lower": list(r["lower"]),
             "observed": r["frequency"]}
        if r.get("uncertainty"):
            a["uncertainty"] = abs(r["uncertainty"])
        same_prev = i and records[i - 1]["frequency"] == r["frequency"]
        same_next = i + 1 < len(records) and records[i + 1]["frequency"] == r["frequency"]
        if same_prev or same_next:
            if not same_prev:
                group += 1
            a["blend"] = f"{prefix}-blend{group}"
            a["blend_weight"] = r.get("weight") or 1.0
        out.append(a)
    return out


# ---- SPCAT .cat / JPL / CDMS catalogue ---------------------------------------------------------

_CAT = ((0, 13), (13, 21), (21, 29), (29, 31), (31, 41), (41, 44), (44, 51), (51, 55))


def read_cat(text: str) -> list[dict]:
    """Lines of an SPCAT ``.cat`` file or a JPL / CDMS catalogue entry.

    Columns: frequency (F13.4), uncertainty (F8.4), log10 intensity (F8.4), degrees of freedom of
    the partition function (I2), lower-state energy in cm-1 (F10.4), upper-state degeneracy (I3),
    species tag (I7; negative if the frequency was measured), quantum-number format (I4), then six
    two-column quantum numbers of the upper and six of the lower level. The number of quantum
    numbers per level is the last digit of the format. Values are read as they stand; the unit of
    the frequency (MHz in the catalogues) is not changed.
    """
    out = []
    for k, line in _lines(text):
        line = line.rstrip("\n").ljust(79)
        f = [line[a:b] for a, b in _CAT]
        qnfmt = _decode_int(f[7], "format") or 0
        n = qnfmt % 10 or 6
        up = [_decode_int(line[55 + 2 * i:57 + 2 * i], "quantum number") for i in range(6)]
        lo = [_decode_int(line[67 + 2 * i:69 + 2 * i], "quantum number") for i in range(6)]
        frequency = _float(f[0], "frequency")
        if frequency is None:
            raise InputError(f"Line {k} of the catalogue has no frequency.", "file")
        out.append({"frequency": frequency, "uncertainty": _float(f[1], "uncertainty"),
                    "log_intensity": _float(f[2], "intensity"), "dof": _decode_int(f[3], "dof"),
                    "elower": _float(f[4], "energy"), "gup": _decode_int(f[5], "degeneracy"),
                    "tag": _decode_int(f[6], "tag"), "qnfmt": qnfmt,
                    "upper": up[:n], "lower": lo[:n], "line": k})
    return out


def write_cat(records) -> str:
    """Text of a catalogue: ``{"frequency", "uncertainty", "log_intensity", "dof", "elower", "gup",
    "tag", "qnfmt", "upper", "lower"}`` (qnfmt defaults to the number of quantum numbers)."""
    out = []
    for r in records:
        up, lo = list(r["upper"]), list(r["lower"])
        if len(up) != len(lo) or not 1 <= len(up) <= 6:
            raise InputError("Both levels need the same number (1 to 6) of quantum numbers.", "file")
        qnfmt = r.get("qnfmt", len(up))
        out.append(_fixed(r["frequency"], 13, 4) + _fixed(r.get("uncertainty") or 0.0, 8, 4)
                   + _fixed(r.get("log_intensity", 0.0), 8, 4) + _encode_int(r.get("dof", 3), 2)
                   + _fixed(r.get("elower", 0.0), 10, 4) + _encode_int(r.get("gup", 1), 3)
                   + _encode_int(r.get("tag", 0), 7) + _encode_int(qnfmt, 4)
                   + "".join(_encode_int(q, 2) for q in up).ljust(12)
                   + "".join(_encode_int(q, 2) for q in lo).ljust(12))
    return "\n".join(s.rstrip() for s in out) + "\n"


def cat_log_intensity(intensity_cm_per_molecule: float, frequency_mhz: float | None = None) -> float:
    """log10 of a line intensity in the catalogue unit nm^2 MHz, from cm/molecule (the HITRAN
    unit, integrated over wavenumber). 1 cm^-1 = 29979.2458 MHz and 1 cm^2 = 1e14 nm^2, so
    nm^2 MHz = cm/molecule * 2.99792458e18. Both refer to the same temperature."""
    if not intensity_cm_per_molecule > 0:
        raise InputError("The intensity must be greater than 0 for a logarithm.", "intensity")
    return math.log10(intensity_cm_per_molecule * 2.99792458e18)


# ---- HITRAN 160-character records ---------------------------------------------------------------

_HITRAN = (("molecule", 0, 2), ("isotopologue", 2, 3), ("wavenumber", 3, 15),
           ("intensity", 15, 25), ("einstein_a", 25, 35), ("gamma_air", 35, 40),
           ("gamma_self", 40, 45), ("elower", 45, 55), ("n_air", 55, 59), ("delta_air", 59, 67),
           ("global_upper", 67, 82), ("global_lower", 82, 97), ("local_upper", 97, 112),
           ("local_lower", 112, 127), ("error_codes", 127, 133), ("references", 133, 145),
           ("flag", 145, 146), ("g_upper", 146, 153), ("g_lower", 153, 160))
_HITRAN_FLOATS = ("wavenumber", "intensity", "einstein_a", "gamma_air", "gamma_self", "elower",
                  "n_air", "delta_air", "g_upper", "g_lower")
#: Isotopologue numbers above 9 take one character: 0 is 10, A is 11, B is 12 and so on.
_ISO = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def read_hitran(text: str) -> list[dict]:
    """Lines of a HITRAN 160-character (".par") file.

    Fields: molecule and isotopologue numbers, wavenumber in cm-1, intensity at 296 K in
    cm/molecule, Einstein A in s-1, air and self broadening (HWHM in cm-1/atm), lower-state energy
    in cm-1, temperature exponent of the air broadening, air pressure shift in cm-1/atm, the four
    quanta fields as text, the uncertainty and reference codes as text, the line-mixing flag, and
    the upper and lower statistical weights."""
    out = []
    for k, line in _lines(text):
        if len(line.rstrip("\r\n")) < 160:
            raise InputError(f"Line {k} is shorter than a 160-character HITRAN record. (Parameter files of "
                             "SPFIT also end in .par; specnu.spfit reads them.)", "file")
        r = {"line": k}
        for name, a, b in _HITRAN:
            s = line[a:b]
            if name == "molecule":
                r[name] = _decode_int(s, "molecule number")
            elif name == "isotopologue":
                if s.strip() not in _ISO or not s.strip():
                    raise InputError(f"Line {k}: unknown isotopologue {s!r}.", "file")
                r[name] = _ISO.index(s.strip()) + 1
            elif name in _HITRAN_FLOATS:
                r[name] = _float(s, name.replace("_", " "))
            else:
                r[name] = s
        out.append(r)
    return out


def write_hitran(records) -> str:
    """Text of a HITRAN 160-character file from records with the fields of :func:`read_hitran`.
    Missing numbers are written as 0 and missing texts as blanks, as for simulated lines."""
    out = []
    for r in records:
        iso = int(r.get("isotopologue", 1))
        if not 1 <= iso <= len(_ISO):
            raise InputError("The isotopologue number must be between 1 and 36.", "file")
        g = r.get
        line = (_encode_int(g("molecule", 0), 2) + _ISO[iso - 1] + _fixed(g("wavenumber"), 12, 6)
                + _exp(g("intensity", 0.0), 10, 3) + _exp(g("einstein_a", 0.0), 10, 3)
                + _fixed(g("gamma_air", 0.0), 5, 4) + _fixed(g("gamma_self", 0.0), 5, 3)
                + _fixed(g("elower", 0.0), 10, 4) + _fixed(g("n_air", 0.0), 4, 2)
                + _fixed(g("delta_air", 0.0), 8, 6))
        for name, a, b in _HITRAN[10:17]:
            text = str(g(name, "") or "")
            if len(text) > b - a:
                raise InputError(f"The {name.replace('_', ' ')} is longer than {b - a} characters.",
                                 "file")
            line += text.rjust(b - a) if name in ("error_codes", "references") else text.ljust(b - a)
        line += _fixed(g("g_upper", 0.0), 7, 1) + _fixed(g("g_lower", 0.0), 7, 1)
        assert len(line) == 160
        out.append(line)
    return "\n".join(out) + "\n"


# ---- ExoMol ----------------------------------------------------------------------------------

def write_exomol_states(states) -> str:
    """Text of an ExoMol ``.states`` file. Each state: ``{"id", "energy" (cm-1), "g" (total
    degeneracy), "J", "uncertainty" (cm-1, optional), "labels" (optional list of text)}``. Ids
    count from 1."""
    out = []
    for s in states:
        j = s["J"]
        jtext = f"{j:7d}" if float(j).is_integer() else f"{j:7.1f}"
        extra = f" {s['uncertainty']:12.6f}" if s.get("uncertainty") is not None else ""
        labels = "".join(f" {x}" for x in s.get("labels", ()))
        out.append(f"{int(s['id']):12d} {s['energy']:12.6f} {int(s['g']):6d} {jtext}{extra}{labels}")
    return "\n".join(out) + "\n"


def write_exomol_trans(transitions) -> str:
    """Text of an ExoMol ``.trans`` file. Each transition: ``{"upper" (state id), "lower",
    "einstein_a" (s-1), "wavenumber" (cm-1, optional)}``."""
    out = []
    for t in transitions:
        nu = f" {t['wavenumber']:15.6f}" if t.get("wavenumber") is not None else ""
        out.append(f"{int(t['upper']):12d} {int(t['lower']):12d} {t['einstein_a']:10.4e}{nu}")
    return "\n".join(out) + "\n"


def read_exomol_states(text: str, with_uncertainty: bool = True) -> list[dict]:
    """States written by :func:`write_exomol_states` (the first four or five columns as numbers,
    the rest as labels)."""
    out = []
    for k, line in _lines(text):
        f = line.split()
        if len(f) < 4:
            raise InputError(f"Line {k} of the states file has fewer than four columns.", "file")
        j = float(f[3])
        s = {"id": int(f[0]), "energy": float(f[1]), "g": int(f[2]),
             "J": int(j) if j.is_integer() and "." not in f[3] else j}
        rest = f[4:]
        if with_uncertainty and rest:
            s["uncertainty"], rest = float(rest[0]), rest[1:]
        s["labels"] = rest
        out.append(s)
    return out


def read_exomol_trans(text: str) -> list[dict]:
    """Transitions of a ``.trans`` file."""
    out = []
    for k, line in _lines(text):
        f = line.split()
        if len(f) < 3:
            raise InputError(f"Line {k} of the transitions file has fewer than three columns.", "file")
        t = {"upper": int(f[0]), "lower": int(f[1]), "einstein_a": float(f[2])}
        if len(f) > 3:
            t["wavenumber"] = float(f[3])
        out.append(t)
    return out


# ---- CSV -------------------------------------------------------------------------------------

def write_csv(records, columns=None) -> str:
    """CSV text with a header row. Lists (quantum numbers) become space-separated numbers."""
    records = list(records)
    columns = list(columns or (records[0].keys() if records else ()))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in records:
        w.writerow([" ".join(map(str, v)) if isinstance(v, (list, tuple)) else
                    "" if v is None else repr(v) if isinstance(v, float) else v
                    for v in (r.get(c) for c in columns)])
    return buf.getvalue()


def read_csv(text: str, columns: dict | None = None) -> list[dict]:
    """Records from CSV text with a header row.

    `columns` maps header names to field names, e.g. ``{"Freq (MHz)": "frequency"}``; unmapped
    columns keep their header. Numbers become floats, space-separated integers (quantum numbers)
    lists, and empty cells None."""
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return []
    names = [(columns or {}).get(h.strip(), h.strip()) for h in rows[0]]
    out = []
    for row in rows[1:]:
        if not any(c.strip() for c in row):
            continue
        r = {}
        for name, cell in zip(names, row):
            r[name] = _cell(cell.strip())
        out.append(r)
    return out


#: Columns of a file of observations, in the order in which they are written.
OBSERVATION_COLUMNS = ("id", "kind", "state", "lower", "upper", "level", "reference", "observed",
                       "uncertainty", "weight", "blend", "blend_weight", "intensity",
                       "intensity_uncertainty", "data")
_LEVELS = ("lower", "upper", "level", "reference")


def write_observations(observations) -> str:
    """CSV text of observations for :func:`specnu.fit.fit_lines`: lines, energies of levels and differences.

    Quantum numbers are separated by spaces. Only columns that some observation uses are written. A
    measured line intensity may be added as `intensity` with its `intensity_uncertainty`."""
    rows = []
    for a in observations:
        unknown = set(a) - set(OBSERVATION_COLUMNS) - {"active", "lines"}
        if unknown:
            raise InputError(f"An observation has no field {sorted(unknown)[0]!r}.", "file")
        rows.append({k: [int(q) for q in v] if k in _LEVELS and v is not None else v for k, v in a.items()
                     if k in OBSERVATION_COLUMNS and not (k == "blend" and v is False)})
    used = [c for c in OBSERVATION_COLUMNS if c in ("id", "observed") or any(r.get(c) is not None for r in rows)]
    return write_csv(rows, used)


def read_observations(text: str, columns: dict | None = None) -> list[dict]:
    """Observations from CSV text with a header row, as :func:`write_observations` writes them.

    `columns` maps other header names to these fields. Needed are `observed` and the quantum numbers of
    the kind of observation: `lower` and `upper` for a line (the default kind) or a difference, `level`
    for a level. Columns with other names are ignored. Missing ids become "1", "2"... by row."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    names = [(columns or {}).get(h.strip(), h.strip()) for h in rows[0]] if rows else []
    if "observed" not in names:
        raise InputError("The file needs a header row with a column named observed.", "file")
    out, seen = [], set()
    for k, cells in enumerate(rows[1:], 2):
        if not any(c.strip() for c in cells):
            continue
        a = {"id": str(len(out) + 1)}
        for name, cell in zip(names, cells):
            cell = cell.strip()
            if not cell or name not in OBSERVATION_COLUMNS:
                continue
            if name in _LEVELS:
                try:
                    a[name] = [int(q) for q in cell.split()]
                except ValueError:
                    raise InputError(f"Row {k}: {cell!r} is not a list of whole quantum numbers.", "file") from None
            elif name in ("id", "kind", "state", "blend", "data"):
                a[name] = cell
            else:
                a[name] = _float(cell, name.replace("_", " "))
        if a.get("blend") == "True":
            a["blend"] = True
        kind = a.get("kind", "line")
        needed = {"line": ("lower", "upper"), "difference": ("lower", "upper"), "level": ("level",)}.get(kind)
        if needed is None:
            raise InputError(f"Row {k}: unknown kind of observation {kind!r}.", "file")
        missing = [n for n in ("observed", *needed) if n not in a]
        if missing:
            raise InputError(f"Row {k} has no {missing[0]}.", "file")
        if a["id"] in seen:
            raise InputError(f"Row {k}: the id {a['id']!r} occurs twice.", "file")
        seen.add(a["id"])
        out.append(a)
    return out


def _cell(s: str):
    if not s:
        return None
    parts = s.split()
    if len(parts) > 1:
        try:
            return [int(p) for p in parts]
        except ValueError:
            return s
    try:
        return float(s)
    except ValueError:
        return s


__all__ = ["cat_log_intensity", "lin_to_assignments", "read_cat", "read_csv",
           "read_exomol_states", "read_exomol_trans", "read_hitran", "read_lin", "read_observations",
           "write_cat", "write_csv", "write_exomol_states", "write_exomol_trans", "write_hitran",
           "write_lin", "write_observations"]
