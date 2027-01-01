"""Measured spectra: tolerant text import, safe storage in project files, peak snapping."""
from __future__ import annotations

import base64
import binascii
import io
import math
import re
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import units as U
from .session import InputError

MAX_POINTS = 20_000_000
MAX_BYTES = 1 << 30
X_UNITS = ("native", "nm")                  # as stored in a Dataset
READ_UNITS = X_UNITS + tuple(U.PER_WAVENUMBER)   # as a file can be read
_CHUNK = 1 << 21                # characters parsed at a time
_SAMPLE = 1000                  # lines used to recognise the format
_HEADER = 30                    # header lines that do not count against the file
_ENCODING = "f8le-shuffle-zlib-base64"

_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?")
#: Fortran drops the letter when the exponent needs three digits: 1.234-101 is 1.234E-101.
_BARE_EXPONENT = re.compile(r"([+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+))([+-][0-9]{3})")
_D_EXPONENT = re.compile(r"(?<=[0-9.])[dD](?=[+-]?[0-9])")
_THOUSANDS = re.compile(r"[+-]?[1-9][0-9]{0,2}(?:,[0-9]{3})+")
_QUOTED_COMMA = re.compile(r'"\s*[+-]?[0-9]+,[0-9]+\s*"')
_COMMENT = ("#", "!", "%", ";", "*", "/", "'")


@dataclass(eq=False)
class Dataset:
    """A measured spectrum. `x` is in session units, finite and strictly ascending.

    `skipped` counts the non-blank lines (or points) that were not used, headers and comments
    included. `x_unit` records what the source was in; `x` has already been converted.
    """
    id: str
    name: str
    x: np.ndarray
    y: np.ndarray
    skipped: int
    x_unit: str

    def to_dict(self) -> dict:
        """JSON-safe and bit-exact. See :func:`_pack` for the array encoding."""
        return {"id": self.id, "name": self.name, "skipped": self.skipped,
                "x_unit": self.x_unit, "n": len(self.x), "encoding": _ENCODING,
                "x": _pack(self.x), "y": _pack(self.y)}

    @classmethod
    def from_dict(cls, d) -> "Dataset":
        """Rebuild from :meth:`to_dict`. The input is untrusted, so everything is checked."""
        def need(ok, what):
            if not ok:
                raise InputError(f"The file contains a damaged data set ({what}).", "file")

        need(isinstance(d, dict), "not an object")
        need(isinstance(d.get("id"), str) and re.fullmatch("[0-9a-f]{8}", d["id"]), "id")
        need(isinstance(d.get("name"), str) and len(d["name"]) <= 200, "name")
        need(type(d.get("skipped")) is int and d["skipped"] >= 0, "skipped")
        need(d.get("x_unit") in X_UNITS, "x_unit")
        need(d.get("encoding") == _ENCODING, "encoding")
        n = d.get("n")
        need(type(n) is int and 1 <= n <= MAX_POINTS, "number of points")
        x, y = _unpack(d.get("x"), n), _unpack(d.get("y"), n)
        need(x is not None and y is not None, "array contents")
        need(np.isfinite(x).all() and np.isfinite(y).all(), "values that are not finite")
        need((x[1:] > x[:-1]).all(), "x is not ascending")
        return cls(d["id"], d["name"], x, y, d["skipped"], d["x_unit"])


def _pack(a) -> str:
    """Little-endian float64, bytes grouped by significance (so it compresses), zlib, base64."""
    raw = np.ascontiguousarray(a, "<f8").view(np.uint8).reshape(-1, 8).T.tobytes()
    return base64.b64encode(zlib.compress(raw, 1)).decode("ascii")


def _unpack(text, n):
    """The array, or None if `text` is not exactly `n` packed numbers."""
    if not isinstance(text, str):
        return None
    try:
        z = zlib.decompressobj()
        raw = z.decompress(base64.b64decode(text, validate=True), 8 * n + 1)    # no zip bombs
    except (binascii.Error, ValueError, zlib.error):
        return None
    if len(raw) != 8 * n or not z.eof or z.unused_data:
        return None
    b = np.frombuffer(raw, np.uint8).reshape(8, n).T
    return np.ascontiguousarray(b).view("<f8").ravel().astype(float)


# ---- loading -----------------------------------------------------------------------------


def read(source, *, name=None):
    """The numbers of a file before any conversion: ``(x, y, skipped, name)``, x as in the file.

    `source` is as for :func:`load`. Used to show a summary before the data is added."""
    if isinstance(source, (str, Path)) and "\n" not in str(source):
        path = Path(source)
        name = path.name if name is None else name
        try:
            if path.stat().st_size > MAX_BYTES:
                raise InputError("The data file is larger than 1 GB.", "data")
            source = path.read_bytes()
        except (OSError, ValueError) as e:
            if isinstance(e, InputError):
                raise
            raise InputError(f"Cannot read {path}: {getattr(e, 'strerror', None) or e}.",
                             "data") from None
    if isinstance(source, (bytes, bytearray, memoryview)):
        if len(source) > MAX_BYTES:
            raise InputError("The data file is larger than 1 GB.", "data")
        source = _decode(bytes(source))
    x, y, skipped = _parse(source) if isinstance(source, str) else _pair(source)
    return x, y, skipped, str("data" if name is None else name)[:200]


def load(source, *, name=None, x_unit="native", units="cm-1") -> Dataset:
    """Read a spectrum from a path, the bytes of a file, or an ``(x, y)`` pair of arrays.

    Text files need two numeric columns separated by whitespace, tabs, commas or semicolons;
    further columns are ignored. A ``str`` with a line break in it is taken as file content.
    Decimal commas are understood with tabs or semicolons. If a file can be read in more than
    one way it is rejected with an explanation instead of guessed at.

    `x_unit` is "native" (already in `units`), "nm" (vacuum wavelength), or one of the units
    "cm-1", "MHz", "GHz"; x is converted to `units`, intensities are left as they are. Points
    are sorted by x, and points with exactly the same x are merged into one with their average y.
    """
    check_units(x_unit, units)
    return make(read(source, name=name), x_unit=x_unit, units=units)


def check_units(x_unit, units):
    if x_unit not in READ_UNITS:
        raise InputError("The x unit must be native, nm, cm-1, MHz or GHz.", "x_unit")
    if units not in U.PER_WAVENUMBER:
        raise InputError("Units must be cm-1, MHz or GHz.", "units")


def make(raw, *, x_unit="native", units="cm-1") -> Dataset:
    """A Dataset from the result of :func:`read`, with x converted from `x_unit` to `units`.

    A unit other than nm is recorded as "native" in `Dataset.x_unit`, because x is then in the
    units of the session, as project files of all versions expect."""
    check_units(x_unit, units)
    x, y, skipped, name = raw
    if x_unit == "nm":
        if not (x > 0).all():
            raise InputError(f"Wavelengths must be greater than 0 nm; found {x.min():g}.", "data")
        with np.errstate(over="ignore"):
            x = 1e7 / x * U.PER_WAVENUMBER[units]
        if not np.isfinite(x).all():
            raise InputError("A wavelength is too close to 0 nm.", "data")
    elif x_unit != "native" and x_unit != units:
        x = x * (U.PER_WAVENUMBER[units] / U.PER_WAVENUMBER[x_unit])
    x, y = _sort_merge(x, y)
    return Dataset(uuid.uuid4().hex[:8], name, x, y, skipped, "nm" if x_unit == "nm" else "native")


def guess_x_unit(lo, hi, units, *, electronic=True, near=None) -> str:
    """The most likely unit of x values between `lo` and `hi`: one of `units`, "nm" or another
    frequency unit. `near` is the range of the present simulation, in `units`, if there is one.

    A range that overlaps the simulation is in the units of the session. Otherwise the size of
    the numbers decides: wavelengths of electronic spectra lie between about 100 and 2500 nm,
    microwave spectra in MHz above 1000, in GHz below 2000."""
    def overlaps(a, b):
        return near is not None and a <= near[1] and b >= near[0]
    if overlaps(lo, hi):
        return units
    if electronic and lo > 0 and overlaps(1e7 / hi * U.PER_WAVENUMBER[units],
                                          1e7 / lo * U.PER_WAVENUMBER[units]):
        return "nm"
    for u in U.PER_WAVENUMBER:
        f = U.PER_WAVENUMBER[units] / U.PER_WAVENUMBER[u]
        if u != units and overlaps(lo * f, hi * f):
            return u
    if electronic and 100 <= lo and hi <= 2500 and units == "cm-1":
        return "nm"
    if not electronic and units != "MHz" and hi > 2000 and lo >= 1000:
        return "MHz"
    return units


def _pair(source):
    try:
        x, y = source
        x, y = (np.array(v, dtype=float) for v in (x, y))
    except (TypeError, ValueError):
        raise InputError("Expected a file path, bytes, or a pair of arrays (x, y).",
                         "data") from None
    if x.ndim != 1 or x.shape != y.shape:
        raise InputError("x and y must be one-dimensional and equally long.", "data")
    if len(x) > MAX_POINTS:
        raise InputError(f"More than {MAX_POINTS:,} points.", "data")
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        raise InputError("The data contains no usable points.", "data")
    return x[ok], y[ok], int((~ok).sum())


def _sort_merge(x, y):
    if (x[1:] > x[:-1]).all():
        return x, y
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    first = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    count = np.diff(np.r_[first, len(x)])
    with np.errstate(over="ignore"):
        mean = np.add.reduceat(y, first) / count
    if not np.isfinite(mean).all():                         # the sum overflowed
        mean = np.add.reduceat(y / np.repeat(count, count), first)
    return x[first], mean


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", "replace")
    else:
        head = raw[:4096]
        odd, even = head[1::2].count(0), head[::2].count(0)
        if max(odd, even) > 0.4 * len(head) / 2 and min(odd, even) == 0:    # UTF-16, no BOM
            text = raw.decode("utf-16-le" if odd else "utf-16-be", "replace")
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1252", "replace")
    if "\0" in text:
        raise InputError("This is a binary file. Export the spectrum as text with two columns.",
                         "data")
    return text


def _value(token, decimal):
    """A finite float, or None."""
    token = token.strip().strip('"').strip()
    if len(token) > 400:                        # no number; the patterns below would be slow
        return None
    if decimal == ",":
        if "." in token:
            return None
        token = token.replace(",", ".", 1)
    if not _NUMBER.fullmatch(token):
        m = _BARE_EXPONENT.fullmatch(token)
        if not m:
            return None
        token = "e".join(m.groups())
    v = float(token.replace("D", "e").replace("d", "e"))
    return v if math.isfinite(v) else None


def _row(line, sep, decimal):
    """(x, y) from one line, or None."""
    if sep == "\t" and "\t" not in line:
        sep = None
    f = line.split(sep, 2)
    if len(f) < 2:
        return None
    x = _value(f[0], decimal)
    y = None if x is None else _value(f[1], decimal)
    return None if y is None else (x, y)


def _sniff(text):
    """(separator, decimal mark) from the first lines that start like a number."""
    lines = []
    for m in re.finditer(r'^[ \t]*["+\-.0-9].*$', text, re.M):
        lines.append(m.group())
        if len(lines) == _SAMPLE:
            break
    formats = [("\t", "."), (";", "."), (",", "."), (None, "."),
               ("\t", ","), (";", ","), (None, ",")]
    hits = {f: [s for s in lines if (f[0] is None or f[0] in s) and _row(s, *f)]
            for f in formats}
    sep, dec = best = max(formats, key=lambda f: len(hits[f]))
    rows = hits[best]
    if not rows:
        if any(not m.group(2).strip() for m in map(re.compile(
                r'\s*"?([+-]?[0-9.,]+)"?(.*)').match, lines) if m):
            raise InputError("Only one column of numbers was found. Two are needed: position "
                             "and intensity.", "data")
        raise InputError("No lines with two numbers were found. The file needs two columns: "
                         "position and intensity.", "data")
    # Splitting at any whitespace would read "1<tab><tab>3" as (1, 3), so prefer tabs.
    if sep is None and 2 * sum("\t" in s for s in hits["\t", dec]) >= len(rows):
        sep = "\t"
    ambiguous = None
    if dec == ",":
        tokens = [t.strip(' "') for s in rows for t in s.split(sep, 2)[:2]]
        commas = [t for t in tokens if "," in t]
        if sep is None:
            ambiguous = "commas and spaces could both be separators"
        elif all(_THOUSANDS.fullmatch(t) for t in commas):
            ambiguous = "commas could be decimal marks or thousands separators"
    elif sep == ",":
        if any(_QUOTED_COMMA.search(s) for s in rows):
            ambiguous = "commas are used both inside and between numbers"
        elif (not any("." in s for s in rows)
              and 2 * sum(s.rstrip(" ,").count(",") >= 2 for s in rows) > len(rows)):
            ambiguous = "commas could be separators or decimal marks"
    if ambiguous:
        raise InputError(f"The number format is ambiguous: {ambiguous}. Use a decimal point, "
                         "or separate the columns with tabs or semicolons.", "data")
    return sep, dec


def _fast(chunk, sep, decimal):
    """All rows of a regular chunk through numpy's C parser, or None if a line is irregular."""
    def parse(text):
        try:
            return np.loadtxt(io.StringIO(text), delimiter=sep, usecols=(0, 1), comments=None,
                              ndmin=2)
        except ValueError:
            return None

    if decimal == ",":
        if "." in chunk:
            return None
        chunk = chunk.replace(",", ".")
    out = parse(chunk)
    if out is None and _D_EXPONENT.search(chunk):
        out = parse(_D_EXPONENT.sub("e", chunk))
    return out


def _parse(text):
    """(x, y, skipped) from text. Regular stretches are fast; others go line by line."""
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("−", "-")                      # typographic minus
    if not text.strip():
        raise InputError("The data file is empty.", "data")
    if re.search(r"^##XYDATA\s*=\s*\(X\+\+", text[:100_000], re.M | re.I):
        raise InputError("This JCAMP-DX file packs several intensities per line. Export it as "
                         "two columns.", "data")
    sep, decimal = _sniff(text)
    parts, good, header, bad, comments, line_no = [], 0, 0, 0, 0, 0
    example = None
    pos = 0
    while pos < len(text):
        # The first piece is short so that a header does not slow down a large block.
        end = text.find("\n", pos + (_CHUNK if pos else 4096))
        end = len(text) if end < 0 else end + 1
        chunk = text[pos:end]
        pos = end
        if not chunk.strip():
            line_no += chunk.count("\n")
            continue
        rows = _fast(chunk, sep, decimal)
        if rows is not None:
            ok = np.isfinite(rows).all(1)
            if not ok.all():
                rows = None                                 # let the slow path account for it
        if rows is None:
            rows = []
            for i, line in enumerate(chunk.split("\n"), line_no + 1):
                s = line.strip()
                if not s:
                    continue
                r = _row(line, sep, decimal)
                if r:
                    rows.append(r)
                elif s.startswith(_COMMENT):
                    comments += 1
                elif not good and not rows:
                    header += 1
                else:
                    bad += 1
                    example = example or (i, s[:40])
            rows = np.array(rows, float).reshape(-1, 2)
        line_no += chunk.count("\n")
        good += len(rows)
        if good > MAX_POINTS:
            raise InputError(f"The file has more than {MAX_POINTS:,} points.", "data")
        parts.append(rows)
    unusable = bad + max(0, header - _HEADER)
    if unusable > good or good < 2:
        where = f" For example, line {example[0]}: {example[1]!r}." if example else ""
        raise InputError(f"Only {good} of {good + bad + header} lines have two usable numbers."
                         f"{where} The file needs two columns: position and intensity.", "data")
    xy = np.concatenate(parts)
    return xy[:, 0].copy(), xy[:, 1].copy(), header + bad + comments


# ---- peaks -------------------------------------------------------------------------------


def snap_to_peak(datasets, freq, window) -> float:
    """Position of the highest peak within `window` of `freq`, over all data sets.

    A peak is a sample higher than the samples on both sides of it, which may themselves be
    just outside the window. Its position is refined with the parabola through those three
    points, which always lies between the two neighbours; the result is also kept inside the
    window. A flat top gives its centre. Of equally high peaks the nearest to `freq` wins.

    If the highest sample is at the edge of the window because the data is still rising
    there (the flank of a line outside), it is not a peak and is ignored: the highest real
    peak inside is used, and without one `freq` is returned unchanged. The first and last
    samples of a data set never count as peaks.

    The result is rounded to about a thousandth of the sample spacing: more digits mean nothing.
    """
    freq, window = float(freq), float(window)
    lo, hi = freq - window, freq + window
    best = None
    for d in datasets:
        a, b = np.searchsorted(d.x, lo, "left"), np.searchsorted(d.x, hi, "right")
        a, b = max(a - 1, 0), min(b + 1, len(d.x))          # one neighbour on each side
        x, y = d.x[a:b], d.y[a:b]
        if len(x) < 3:
            continue
        first = np.flatnonzero(np.r_[True, y[1:] != y[:-1]])            # runs of equal y
        last = np.r_[first[1:], len(y)] - 1
        h = y[first]
        for r in 1 + np.flatnonzero((h[1:-1] > h[:-2]) & (h[1:-1] > h[2:])):
            i, j = first[r], last[r]
            if x[i] < lo or x[j] > hi or (best and h[r] < best[0]):
                continue
            at = 0.5 * (x[i] + x[j])
            if i == j:
                # The slope is linear in x: zero lies between the midpoints of the two gaps.
                m1, m2 = 0.5 * (x[i - 1] + x[i]), 0.5 * (x[i] + x[i + 1])
                with np.errstate(all="ignore"):
                    s1 = (y[i] - y[i - 1]) / (x[i] - x[i - 1])
                    s2 = (y[i] - y[i + 1]) / (x[i + 1] - x[i])
                    v = m1 + (m2 - m1) * (s1 / (s1 + s2))
                at = v if math.isfinite(v) else at
            gap = min(x[i] - x[i - 1], x[j + 1] - x[j])
            at = round(float(at), min(max(3 - math.floor(math.log10(gap)), 0), 15))
            at = float(min(max(at, lo), hi))
            key = (h[r], -abs(at - freq))
            if best is None or key > best[:2]:
                best = (*key, at)
    return freq if best is None else best[2]
