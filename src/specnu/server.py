"""The local web server behind the specnu app. Standard library and numpy only.

Every web page the user visits can send requests to a local server, so each request must
name the bound address in `Host`, must not come from another origin, and needs the random
per-launch token on every `/api` call. Files are served from a fixed list, never by path.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hmac
import inspect
import io
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from types import SimpleNamespace
from urllib.parse import parse_qsl, quote, unquote

import numpy as np

from . import cache, diagrams, tables
from .core.profile import hwhm
from .models import get_model, list_models
from .models.families import constant_group, order
from .core.units import PER_WAVENUMBER
from .session import BAND_NUMBERS, PARAMETERS, STATES, InputError, Session, SimulationError

WEB = Path(__file__).with_name("web")
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                 ".woff2": "font/woff2"}
MAX_JSON, MAX_FILE = 4 << 20, 256 << 20
MAX_LABELS, MAX_BINS = 400, 20_000
TIMEOUT = 60.0              # seconds a connection may stay silent

HEADERS = "".join(f"{k}: {v}\r\n" for k, v in {
    "Content-Security-Policy":
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store"}.items())
MISSING_UI = (b"<!doctype html><meta charset=utf-8><title>specnu</title>"
              b"<p>The specnu server is running, but its web page is not installed "
              b"(specnu/web/index.html is missing).</p>")


# ---- documents -----------------------------------------------------------------------------

def to_json(doc) -> bytes:
    """Strict JSON: NaN and infinities become null."""
    def dump(d):
        return json.dumps(d, allow_nan=False, separators=(",", ":"),
                          default=lambda o: o.tolist()).encode()

    def clean(d):
        if isinstance(d, (np.ndarray, np.generic)):
            d = d.tolist()
        if isinstance(d, float):
            return d if math.isfinite(d) else None
        if isinstance(d, dict):
            return {k: clean(v) for k, v in d.items()}
        return [clean(v) for v in d] if isinstance(d, (list, tuple)) else d
    try:
        return dump(doc)
    except ValueError:
        return dump(clean(doc))


@contextlib.contextmanager
def _numeric():
    """Overflow and the like inside a simulation is the fault of the inputs, not a bug."""
    try:
        yield
    except (InputError, SimulationError):
        raise
    except (ValueError, ArithmeticError) as e:
        raise SimulationError(f"These values cannot be simulated ({e}).") from e


@contextlib.contextmanager
def _malformed(message="The request contains a value of the wrong kind.", field=None):
    """Wrongly shaped input that the session does not check for itself."""
    try:
        yield
    except (InputError, SimulationError):
        raise
    except (TypeError, ValueError, LookupError, OverflowError) as e:
        raise InputError(message, field) from e


def snapshot(session: Session) -> Session:
    """A private copy to compute from, so a slow plot never blocks an edit.

    Cheap: the session replaces its state and cached arrays instead of changing them.
    """
    with session._lock, _numeric():
        session.simulate()
        snap = copy.copy(session)
        snap._lock = threading.RLock()
        return snap


def _widths(state, lines):
    """(smallest, largest) half width of the lines."""
    p = state["params"]
    w = np.ravel(p["lorentz"] if lines is None or not len(lines) else lines.lorentz)
    return hwhm(p["doppler"], float(w.min())), hwhm(p["doppler"], float(w.max()))


def _full_range(state, lines, datasets):
    w = _widths(state, lines)[1]
    ends = [float(v) for x in [lines.freq if lines else ()] + [d.x for d in datasets] if len(x)
            for v in (x[0], x[-1])]
    if ends:
        lo, hi = min(ends), max(ends)
        pad = max(0.02 * (hi - lo), 10 * w)
    else:
        lo = hi = 0.0 if state["mode"] == "rotational" else state["te"]
        pad = max(1.0, 100 * w)
    pad = max(pad, 1e-9 * abs(lo), 1e-9 * abs(hi))      # stay above rounding error
    return lo - pad, hi + pad


def state_document(session: Session) -> dict:
    with session._lock:
        state = session.state
        assignments = state.pop("assignments")
        bands = session.band_list()
        del state["bands"]
        model = session.model
        try:
            with _numeric():
                lines = session.spectrum()
                assignments = session.assignments()
            title = {b["id"]: b["title"] for b in bands}
            warnings = list(dict.fromkeys(f"{title[i]}: {w}" if len(bands) > 1 else w
                                          for i, r in lines.results for w in r.warnings))
        except SimulationError as e:
            # The edit stands, so the page must still get the state or the user is stuck.
            lines, warnings, f = None, [str(e)], model.format_qn
            assignments = [a | {"label": f"{f(a['upper'])} <- {f(a['lower'])}",
                                "calc": None, "residual": None} for a in assignments]
        res = [a["residual"] for a in assignments if a["active"] and a["residual"] is not None]
        n = len(lines) if lines else 0
        lo, hi = _full_range(state, lines, session.datasets)
        return {
            "revision": session.revision,
            "can_undo": session.can_undo, "can_redo": session.can_redo,
            "state": state,
            "model": {"name": model.name, "title": model.title,
                      "qn_names": list(model.qn_names),
                      "constants": [{"name": c.name, "help": c.help, "kind": c.kind,
                                     "group": constant_group(model, c)}
                                    for c in model.constants],
                      "spin_classes": list(getattr(model, "spin_classes", ()))},
            "models": [{"name": m.name, "title": m.title, "family": f}
                       for m, f in order(map(get_model, list_models()))],
            "param_limits": {k: [v[1], v[2]] for k, v in (PARAMETERS | BAND_NUMBERS).items()},
            "bands": bands,
            "datasets": session.data_list(),
            "assignments": assignments,
            "stats": {"n_lines": n,
                      "freq_min": float(lines.freq[0]) if n else None,
                      "freq_max": float(lines.freq[-1]) if n else None,
                      "max_intensity": float(lines.intensity.max()) if n else None,
                      "full_lo": lo, "full_hi": hi, "width": _widths(state, lines)[0],
                      "rms": math.hypot(*res) / math.sqrt(len(res)) if res else None,
                      "warnings": warnings},
            "fit": session.fit_readiness() | {
                "varied": [[*k, state["band"]["id"]][:3] for k in session.varied()],
                "inputs": {"lines": session.fingerprint(True), "spectrum": session.fingerprint()}},
        }


def decimate_xy(x, y, lo: float, hi: float, bins: int):
    """(centre, min, max) of every non-empty pixel column. `x` is sorted but may be uneven."""
    edges = np.linspace(lo, hi, bins + 1)
    cut = np.searchsorted(x, edges)
    cut[-1] = np.searchsorted(x, hi, "right")       # a point exactly at `hi` is in the plot
    full = np.flatnonzero(cut[1:] > cut[:-1])
    if not len(full):
        return np.empty(0), np.empty(0), np.empty(0)
    # Empty columns hold no points, so each full one ends where the next full one starts.
    y, start = y[:cut[-1]], cut[full]
    return ((edges[full] + edges[full + 1]) / 2, np.minimum.reduceat(y, start),
            np.maximum.reduceat(y, start))


def _with_neighbours(d, lo, hi, bins):
    """`decimate_xy` plus the nearest sample on each side, so the curve reaches the edges of
    the plot, also when the range falls between two samples."""
    x, low, high = decimate_xy(d.x, d.y, lo, hi, bins)
    a, b = np.searchsorted(d.x, lo), np.searchsorted(d.x, hi, "right")
    left, right = slice(max(a - 1, 0), a), slice(b, b + 1)
    return [np.concatenate((p[left], mid, p[right])).tolist()
            for p, mid in ((d.x, x), (d.y, low), (d.y, high))]


def _labels(session, lines, at) -> list[str]:
    """Names of the lines `at` of a spectrum, with the band if there are several."""
    bands = {b["id"]: b for b in session.band_list()}
    out = np.empty(len(at), object)
    for k, (bid, r) in enumerate(lines.results):
        mine = np.flatnonzero(lines.band[at] == k)
        i, f = lines.index[at[mine]], get_model(bands[bid]["model"]).format_qn
        end = f", {bands[bid]['title']}" if len(bands) > 1 else ""
        out[mine] = [f"{f(u)} <- {f(v)}{end}" for u, v in zip(
            r.upper.qn[r.lines.upper[i]].tolist(), r.lower.qn[r.lines.lower[i]].tolist())]
    return out.tolist()


def view_document(session: Session, lo: float, hi: float, bins: int, difference=False) -> dict:
    """The simulation of a range, reduced to `bins` columns, with the current data set. Both show
    only the bands that this data set is compared with. `difference` adds measured minus scaled
    simulation."""
    s = snapshot(session)
    only, now = s.compared_bands(), s.current_data
    with _numeric():
        low, high = s.trace(lo, hi, bins, only)
    r = s.spectrum(only)
    a, b = np.searchsorted(r.freq, lo), np.searchsorted(r.freq, hi, "right")
    strength = r.intensity[a:b]
    if len(strength) > MAX_LABELS:
        top = np.argpartition(-strength, MAX_LABELS)[:MAX_LABELS]
    else:
        top = np.arange(len(strength))
    top = a + top[np.argsort(-strength[top], kind="stable")]        # strongest first
    data = []
    for d in s.datasets:
        if d.id != now:
            continue
        x, ymin, ymax = _with_neighbours(d, lo, hi, bins)
        data.append({"id": d.id, "x": x, "min": ymin, "max": ymax})
    rest = None
    if difference:
        with _numeric():
            found = diagrams.difference(s, only)
        session._difference = getattr(s, "_difference", None)    # `s` is a copy: keep it for the next view
        if found is not None:
            x, ymin, ymax = _with_neighbours(SimpleNamespace(x=found[0], y=found[1]), lo, hi, bins)
            rest = {"x": x, "min": ymin, "max": ymax} | found[2]
    return {"revision": s.revision, "lo": lo, "hi": hi, "bins": bins,
            "min": low.tolist(), "max": high.tolist(),
            "lines": {"freq": r.freq[top].tolist(), "intensity": r.intensity[top].tolist(),
                      "label": _labels(s, r, top),
                      "total": int(b - a)},
            "data": data, "difference": rest}


# ---- exports -------------------------------------------------------------------------------

@dataclass
class Reply:
    body: bytes
    type: str = "application/json"
    filename: str | None = None


def content_disposition(name: str) -> str:
    """Download header for an arbitrary title: no quotes, controls or path characters."""
    name = re.sub(r'[\x00-\x1f\x7f-\x9f<>:"/\\|?*]+', "_", name).strip(" .") or "specnu"
    plain = re.sub(r"[^A-Za-z0-9 ._-]+", "_", name)
    return (f'attachment; filename="{plain}"; '
            f"filename*=UTF-8''{quote(name.encode('utf-8', 'replace'), safe='')}")


def _csv(header, rows) -> bytes:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue().encode()


def export(session: Session, kind: str, query: dict) -> Reply:
    title = session.state["title"].strip()[:80] or "specnu"
    if kind == "project":
        body = json.dumps(session.to_dict(), allow_nan=False).encode()
        return Reply(body, filename=f"{title}.specnu.json")
    if kind not in ("spectrum", "lines", "assignments", "data", *CATALOGUES):
        raise HttpError(404, "There is no such export.", "kind")
    s = snapshot(session)
    if kind == "data":
        return _export_data(s, query)
    if kind in CATALOGUES:
        return _export_catalogue(s, kind, title)
    units, bands = s.state["units"], s.band_list()
    names = list(dict.fromkeys(n for b in bands for n in get_model(b["model"]).qn_names))
    qn = [f"{side}_{n}" for side in ("upper", "lower") for n in names]
    several = len(bands) > 1

    def own(b, *levels):
        """The quantum numbers of a band in the columns that all bands have together."""
        at = [names.index(n) for n in get_model(b["model"]).qn_names]
        out = []
        for level in levels:
            row = [""] * len(names)
            for k, v in zip(at, level):
                row[k] = v
            out += row
        return out
    if kind == "spectrum":
        lo, hi = _range(query, *_full_range(s.state, s.spectrum(), s.datasets))
        points = _integer(query, "points", 2000, 2, 4_000_000)
        with _numeric():
            x, y = s.profile(lo, hi, points)
        text = "".join(map("%.15g\t%.9g\n".__mod__, zip(x.tolist(), y.tolist())))
        return Reply(text.encode(), "text/plain; charset=utf-8", f"{title}-spectrum.txt")
    if kind == "lines":
        q, known = s.spectrum(), {b["id"]: b for b in bands}
        parts = [(known[bid], r, r.upper.qn.tolist(), r.lower.qn.tolist()) for bid, r in q.results]

        def rows():
            for f, y, k, i in zip(q.freq.tolist(), q.intensity.tolist(), q.band.tolist(), q.index.tolist()):
                b, r, upper, lower = parts[k]
                u, v = r.lines.upper[i], r.lines.lower[i]
                yield [f, y, *own(b, upper[u], lower[v]), float(r.lower.energy[v]),
                       *([b["title"]] if several else [])]
        body = _csv([f"frequency_{units}", "intensity_cm_per_molecule", *qn, f"lower_energy_{units}",
                     *(["band"] if several else [])], rows())
    else:
        rows = []
        for b in bands:
            s.select_band(b["id"])
            rows += [[*own(b, a["upper"], a["lower"]), a["observed"], a["calc"], a["residual"], a["weight"],
                      "" if a.get("uncertainty") is None else a["uncertainty"], int(bool(a.get("blend"))),
                      int(a["active"]), *([b["title"]] if several else [])] for a in s.assignments()]
        body = _csv([*qn, f"observed_{units}", f"calculated_{units}", f"residual_{units}",
                     "weight", f"uncertainty_{units}", "blend", "active",
                     *(["band"] if several else [])], rows)
    return Reply(body, "text/csv; charset=utf-8", f"{title}-{kind}.csv")


#: Line list and assignment exports in exchange formats: kind -> file ending.
CATALOGUES = {"cat": ".cat", "hitran": "-hitran.par", "exomol-states": ".states",
              "exomol-trans": ".trans", "lin": ".lin", "par": ".par", "int": ".int", "predicted": "-predicted.csv"}


#: The largest uncertainty, in MHz, that the 8-column field of a .cat line holds.
CAT_MAX_UNCERTAINTY = 999.9999


def _cat_uncertainties(s) -> dict:
    """{(band id, upper qn, lower qn): predicted uncertainty in session units} for the lines of the
    current band, from the covariance of the latest line fit; empty if there is no usable fit."""
    try:
        with _numeric():
            r, sigma = s.predicted_errors()
    except (InputError, SimulationError):
        return {}
    band = s.state["band"]["id"]
    up, lo = r.upper.qn[r.lines.upper].tolist(), r.lower.qn[r.lines.lower].tolist()
    return {(band, tuple(u), tuple(v)): float(e) for u, v, e in zip(up, lo, sigma) if np.isfinite(e)}


def _export_catalogue(s, kind, title) -> Reply:
    """The simulated lines as an SPCAT catalogue (with the predicted uncertainties of the latest
    line fit, in MHz, for the lines of the current band), HITRAN records or ExoMol files; the assignments as
    an SPFIT .lin file; the constants as SPFIT .par and SPCAT .int files; or the lines of the current band with predicted uncertainties."""
    from . import linelists
    units = s.state["units"]
    name = f"{title}{CATALOGUES[kind]}"
    if kind == "lin":
        name = f"{title}-{units}.lin"
        default = s.state["fit_options"]["default_uncertainty"]
        records = []
        for b in s.band_list():
            s.select_band(b["id"])
            active = [a for a in s.state["assignments"] if a["active"]]
            # SPFIT reads consecutive lines with the same position as a blend: keep them together
            chosen, done = [], set()
            for a in active:
                k = (a.get("data"), a["observed"])
                if not a.get("blend"):
                    chosen.append(a)
                elif k not in done:
                    done.add(k)
                    chosen += [x for x in active if x.get("blend") and (x.get("data"), x["observed"]) == k]
            records += [{"upper": a["upper"], "lower": a["lower"], "frequency": a["observed"],
                         "uncertainty": a.get("uncertainty") or default or 0.0, "weight": 1.0}
                        for a in chosen]
        if not records:
            raise InputError("There are no active assignments to export.", "kind")
        text = linelists.write_lin(records)
        return Reply(text.encode(), "text/plain; charset=utf-8", name)
    if kind in ("par", "int"):
        with _numeric():
            text = s.export_par()[kind == "int"]
        return Reply(text.encode(), "text/plain; charset=utf-8", name)
    if kind == "predicted":
        with _numeric():
            r, sigma = s.predicted_errors()
        f = get_model(s.state["model"]).format_qn
        rows = ([float(x), float(e), float(y), f(r.upper.qn[u]), f(r.lower.qn[v])]
                for x, e, y, u, v in zip(r.lines.freq, sigma, r.lines.intensity, r.lines.upper, r.lines.lower))
        return Reply(_csv([f"frequency_{units}", f"uncertainty_{units}", "intensity_cm_per_molecule",
                           "upper", "lower"], rows), "text/csv; charset=utf-8", name)
    with _numeric():
        lines = s.line_records()
    if not lines:
        raise InputError("There are no lines to export.", "kind")
    per_cm = PER_WAVENUMBER[units]
    if kind == "cat":
        mhz = PER_WAVENUMBER["MHz"] / per_cm
        if max(x["freq"] for x in lines) * mhz >= 1e8:
            raise InputError("The catalogue format holds positions below 100,000,000 MHz "
                             "(about 3336 cm⁻¹). Use HITRAN or ExoMol for these lines.", "kind")
        sigma = _cat_uncertainties(s)
        text = linelists.write_cat(
            {"frequency": x["freq"] * mhz,
             "uncertainty": min(sigma.get((x["band"], tuple(x["upper"]), tuple(x["lower"])), 0.0) * mhz,
                                CAT_MAX_UNCERTAINTY),
             "log_intensity": linelists.cat_log_intensity(x["intensity"]), "dof": 3,
             "elower": x["elower"], "gup": round(x["g_upper"]), "tag": 0,
             "upper": x["upper"], "lower": x["lower"]} for x in lines if x["intensity"] > 0)
    elif kind == "hitran":
        text = linelists.write_hitran(
            {"molecule": 0, "isotopologue": 1, "wavenumber": x["freq"] / per_cm,
             "intensity": x["intensity"], "einstein_a": x["einstein_a"], "elower": x["elower"],
             "local_upper": x["upper_label"][:15], "local_lower": x["lower_label"][:15],
             "g_upper": x["g_upper"], "g_lower": x["g_lower"]} for x in lines)
    else:
        ids, states = {}, []
        for x in lines:
            for side in ("lower", "upper"):
                k = x[f"{side}_key"]
                if k not in ids:
                    ids[k] = len(ids) + 1
                    j = x[f"J_{side}"]
                    states.append({"id": ids[k], "energy": x[f"e{side}"], "g": round(x[f"g_{side}"]),
                                   "J": int(j) if float(j).is_integer() else j, "labels": [str(q) for q in x[side]]})
        if kind == "exomol-states":
            text = linelists.write_exomol_states(sorted(states, key=lambda q: q["id"]))
        else:
            text = linelists.write_exomol_trans(
                {"upper": ids[x["upper_key"]], "lower": ids[x["lower_key"]],
                 "einstein_a": x["einstein_a"], "wavenumber": x["freq"] / per_cm} for x in lines)
    return Reply(text.encode(), "text/plain; charset=utf-8", name)


def _export_data(s, query) -> Reply:
    """A measured spectrum as the plot shows it (with shift, scale and offset), in a range."""
    want = query.get("id") or s.current_data
    d = next((d for d in s.datasets if d.id == want), None)
    if d is None:
        raise InputError("That data set is no longer loaded.", "data")
    lo, hi = _range(query, float(d.x[0]) - 1, float(d.x[-1]) + 1)
    a, b = np.searchsorted(d.x, lo), np.searchsorted(d.x, hi, "right")
    text = "".join(map("%.15g\t%.9g\n".__mod__, zip(d.x[a:b].tolist(), d.y[a:b].tolist())))
    stem = re.sub(r"\.(txt|dat|csv|tsv|asc|xy)$", "", d.name, flags=re.I) or "data"
    return Reply(text.encode(), "text/plain; charset=utf-8", f"{stem}-{s.state['units']}.txt")


# ---- API -----------------------------------------------------------------------------------

class HttpError(Exception):
    def __init__(self, status, message, field=None):
        super().__init__(message)
        self.status, self.field = status, field


@dataclass
class Request:
    session: Session
    server: Server
    body: bytes = b""
    query: dict = field(default_factory=dict)
    arg: str = ""


def _float(value, name) -> float:
    """A finite number from JSON or a query string."""
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        if not isinstance(value, bool) and math.isfinite(v := float(value)):
            return v
    raise InputError("Enter a number.", name)


def _integer(query, name, default, lo, hi) -> int:
    v = _float(query.get(name, default), name)
    if v != int(v) or not lo <= v <= hi:
        raise InputError(f"Enter a whole number between {lo} and {hi}.", name)
    return int(v)


def _range(query, lo=None, hi=None):
    lo, hi = _float(query.get("lo", lo), "lo"), _float(query.get("hi", hi), "hi")
    if not hi > lo or not math.isfinite(hi - lo):
        raise InputError("The range needs hi > lo.", "hi")
    return lo, hi


def _parse(body: bytes, message="The request is not valid JSON.", field=None):
    def reject(token):
        raise ValueError(token)         # NaN and Infinity are not JSON
    try:
        return json.loads(body, parse_constant=reject)
    except (ValueError, RecursionError):
        raise InputError(message, field) from None


def _object(body: bytes, *keys) -> dict:
    d = _parse(body) if body else {}
    if not isinstance(d, dict):
        raise InputError("Expected an object.")
    if extra := set(d) - set(keys):
        raise InputError("Unknown setting.", min(extra))
    return d


def _state(q):
    return state_document(q.session)


def _update(q):
    patch = _parse(q.body)
    merge = patch.pop("merge", None) if isinstance(patch, dict) else None
    if not (merge is None or isinstance(merge, str) and len(merge) <= 40):
        raise InputError("Expected a short text.", "merge")
    with _malformed():
        more = _usable(q.session, patch)
        q.session.update(patch | more, merge=merge)
    return _state(q) | ({"adjusted": {"dipole": more.get("params"), "constants": "constants" in more}} if more else {})


def trial(session: Session) -> Session:
    """A copy of the session to try an edit on; the session itself and its history stay as they are."""
    with session._lock:
        s = copy.copy(session)
        s._lock, s._undo, s._redo = threading.RLock(), list(s._undo), list(s._redo)
        return s


def _usable(session, patch) -> dict:
    """What to change along with the model, so that a switch does not leave an empty plot.

    The new model keeps the dipole components and the constants it shares with the former one. These
    can have no lines (b-type lines of a linear molecule) or no levels (a rotational constant that
    does not go with the default potential). Then the first that gives lines of: a single dipole
    component, the default constants, both. Empty where nothing helps or nothing is needed."""
    if not isinstance(patch, dict) or set(patch) != {"model"} or patch["model"] == session.state["model"]:
        return {}
    axes, state = ("mu_a", "mu_b", "mu_c"), session.state
    size = max(abs(state["params"][k]) for k in axes) or 1.0
    dipoles = [{"params": dict.fromkeys(axes, 0.0) | {k: size}} for k in axes]
    trial(session).update(patch)        # an unknown model is the same error as without this check
    default = Session._default(patch["model"])
    Session._convert(default, state["units"])
    for constants in ({}, {"constants": default["constants"]}):
        for more in ({}, *dipoles):
            s = trial(session)
            try:
                s.update(patch | constants | more)
                with _numeric():
                    if len(s.simulate().lines):
                        return constants | more
            except (InputError, SimulationError, MemoryError):
                break                   # another dipole component would not help
    return {}


def _undo(q):
    q.session.undo()
    return _state(q)


def _redo(q):
    q.session.redo()
    return _state(q)


def _add_band(q):
    d = _object(q.body, "name")
    q.session.add_band(d.get("name") or "")
    return _state(q)


def _edit_band(q):
    """Select a band, or switch it on or off."""
    d = _object(q.body, "select", "on")
    if not all(type(v) is bool for v in d.values()):
        raise InputError("Expected true or false.", "band")
    if "on" in d:
        q.session.switch_band(q.arg, d["on"])
    if d.get("select"):
        q.session.select_band(q.arg)
    return _state(q)


def _remove_band(q):
    q.session.remove_band(q.arg)
    return _state(q)


def _view(q):
    return view_document(q.session, *_range(q.query),
                         _integer(q.query, "bins", 1500, 2, MAX_BINS),
                         q.query.get("difference") == "1")


def _diagram(q):
    """The energy levels, the branches, or a Loomis-Wood plot of a series."""
    s, get = snapshot(q.session), q.query.get
    with _numeric():
        if q.arg == "levels":
            doc = diagrams.levels(s)
        elif q.arg == "fortrat":
            doc = diagrams.fortrat(s, s.compared_bands())
        elif q.arg == "loomis-wood":
            width = _float(get("width"), "width") if get("width") else None
            doc = diagrams.loomis_wood(
                s, get("series", ""), width, _integer(q.query, "bins", 400, 2, 4000),
                _integer(q.query, "first", 0, 0, 10 ** 6), _integer(q.query, "count", 40, 1, 200),
                s.compared_bands())
        else:
            raise HttpError(404, "There is no such diagram.", "diagram")
    return doc | {"revision": s.revision}


def _file_name(q):
    # The browser sends only a name and the content. Keep the last part of anything path-like.
    name = re.split(r"[/\\]", q.query.get("name", ""))[-1]
    return re.sub(r"[\x00-\x1f\x7f]", "", name)[:200].strip() or "data"


def _preview_data(q):
    """Read a file without adding it: what it contains, and the likely unit of its x. The numbers
    are kept, so that `POST data?preview=key` can add them without sending the file again."""
    from . import data
    if not q.body:
        raise InputError("The file is empty.", "data")
    raw = data.read(q.body, name=_file_name(q))
    x = raw[0]
    s = q.session
    with s._lock:
        units, electronic = s.state["units"], s.state["mode"] == "electronic"
        try:
            with _numeric():
                lines = s.spectrum()
            near = (float(lines.freq[0]), float(lines.freq[-1])) if len(lines) else None
        except SimulationError:
            near = None
    lo, hi = float(x.min()), float(x.max())
    key = secrets.token_hex(8)
    q.server.preview = (key, raw)
    return {"key": key, "name": raw[3], "n": len(x), "x_min": lo, "x_max": hi, "skipped": raw[2],
            "guess": data.guess_x_unit(lo, hi, units, electronic=electronic, near=near)}


def _add_data(q):
    from . import data
    x_unit = q.query.get("x_unit") or "native"
    key = q.query.get("preview")
    if key is not None:
        kept = q.server.preview
        if kept is None or not hmac.compare_digest(kept[0], key):
            raise InputError("The file is no longer at hand. Import it again.", "data")
        units = q.session.state["units"]
        d = data.make(kept[1], x_unit=x_unit, units=units)
        q.server.preview = None
        q.session.add_dataset(d, units if x_unit == "native" else x_unit)
        return _state(q)
    if not q.body:
        raise InputError("The file is empty.", "data")
    q.session.load_data(q.body, name=_file_name(q), x_unit=x_unit)
    return _state(q)


def _edit_data(q):
    """Select a data set, rename it or change its settings."""
    d = _parse(q.body) if q.body else {}
    if not isinstance(d, dict):
        raise InputError("Expected an object.")
    d = dict(d)
    merge, select = d.pop("merge", None), d.pop("select", None)
    if not (merge is None or isinstance(merge, str) and len(merge) <= 40):
        raise InputError("Expected a short text.", "merge")
    if not isinstance(select, (bool, type(None))):
        raise InputError("Expected true or false.", "select")
    if d:
        q.session.edit_data(q.arg, d, merge=merge)
    if select:
        q.session.select_data(q.arg)
    elif not d and q.arg not in {e["id"] for e in q.session.data_list()}:
        raise InputError("That data set is no longer loaded.", "data")
    return _state(q)


def _remove_data(q):
    q.session.remove_data(q.arg)
    return _state(q)


def _near(q):
    freq, tol = _float(q.query.get("freq"), "freq"), _float(q.query.get("tol"), "tol")
    if tol < 0:
        raise InputError("The tolerance must not be negative.", "tol")
    s = snapshot(q.session)
    return {"lines": s.near(freq, tol, bands=s.compared_bands())}


def _assign(q):
    d = _object(q.body, "lower", "upper", "observed", "snap", "band")
    if d.get("band") is not None:
        q.session.select_band(d["band"])
    n = len(q.session.model.qn_names)
    for k in ("lower", "upper"):
        v = d.get(k)
        if not isinstance(v, list) or len(v) != n or any(type(i) is not int for i in v):
            raise InputError(f"Expected {n} whole quantum numbers.", k)
    observed = _float(d.get("observed"), "observed")
    snap = _float(d.get("snap") or 0, "snap")
    with _numeric():
        q.session.assign(d["lower"], d["upper"], observed, snap=snap)
    return _state(q)


def _edit_assignment(q):
    d = _object(q.body, "active", "weight", "observed", "uncertainty", "blend")
    for k in ("active", "blend"):
        if not isinstance(d.get(k), (bool, type(None))):
            raise InputError("Expected true or false.", k)
    if "uncertainty" in d and d["uncertainty"] is not None:
        d["uncertainty"] = _float(d["uncertainty"], "uncertainty")
    with _malformed():
        q.session.update_assignment(q.arg, **d)
    return _state(q)


def _remove_assignments(q):
    ids = _object(q.body, "ids").get("ids")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise InputError("Expected a list of assignment ids.", "ids")
    q.session.remove_assignments(ids)
    return _state(q)


def _fit(q):
    _object(q.body)
    if not q.server.fitting.acquire(blocking=False):
        raise HttpError(409, "A fit is already running.", "fit")
    try:
        with _numeric():
            result = q.session.fit(cancel=q.server.closing)
    finally:
        q.server.fitting.release()
    return _fit_document(q.session, result)


def _fit_document(session, result) -> dict:
    """A line fit for the page: the result with its statistics, the summary, and names of the
    assigned lines (the ids of other bands are "band id/assignment id")."""
    labels = {}
    with session._lock:
        now = session.state["band"]["id"]
        for b in session.bands():
            f = b.model.format_qn
            for a in b.assignments:
                k = a["id"] if b.id == now else f"{b.id}/{a['id']}"
                labels[k] = {"label": f"{f(a['upper'])} <- {f(a['lower'])}" + ("" if b.id == now else f", {b.name}"),
                             "J": a["upper"][b.model.qn_names.index("J")] if "J" in b.model.qn_names else a["upper"][0]}
    for row in result.statistics["residuals"]:
        if "lines" in row:                              # a combination difference made from two lines
            k, *two = ["/".join(i) if isinstance(i, tuple) else i for i in (row["ids"][0], *row["lines"])]
            if all(i in labels for i in two):
                labels[k] = {"label": " − ".join(labels[i]["label"] for i in two), "J": labels[two[1]]["J"]}
    out = {"fit": result.to_dict(), "summary": result.summary(), "labels": labels}
    if getattr(result, "rejected", None) is not None:
        out["rejected"] = [i if isinstance(i, str) else "/".join(i) for i in result.rejected]
    return out


def _tool(q, work):
    """Run a tool built on the line fit, one at a time like the fit itself."""
    if not q.server.fitting.acquire(blocking=False):
        raise HttpError(409, "A fit is already running.", "fit")
    try:
        with _numeric():
            return work()
    finally:
        q.server.fitting.release()


def _reject_outliers(q):
    d = _object(q.body, "threshold")
    threshold = None if d.get("threshold") is None else _float(d["threshold"], "threshold")
    result = _tool(q, lambda: q.session.reject_outliers(threshold=threshold, cancel=q.server.closing))
    return _fit_document(q.session, result)


def _round(q):
    _object(q.body)
    return _tool(q, lambda: q.session.round_constants(cancel=q.server.closing))


def _apply_values(q):
    d = _object(q.body, "values")
    with _malformed(field="values"):
        q.session.apply_values(d.get("values"))
    return _state(q)


def _parameter_tests(q):
    _object(q.body)
    return _tool(q, lambda: q.session.parameter_tests(cancel=q.server.closing))


def _multi_start(q):
    d = _object(q.body, "starts")
    out = _tool(q, lambda: q.session.multi_start(_integer(d, "starts", 24, 2, 500), cancel=q.server.closing))
    return {k: out[k] for k in ("starts", "failed", "not_converged")} | {
        "minima": [{k: m[k] for k in ("chisq", "sigma", "count")} | {
            "params": [{k: p.get(k) for k in ("state", "name", "band_name", "value", "error")}
                       for p in m["fit"].params]} for m in out["minima"][:20]]}


def _term_values(q):
    d = _object(q.body, "state")
    if d.get("state") not in (None, "excited", "ground", "both"):
        raise HttpError(400, "The state must be excited, ground or both.", "state")
    return _tool(q, lambda: q.session.term_values(d.get("state"), cancel=q.server.closing).to_dict())


def _derivatives(q):
    _object(q.body)
    return {"derivatives": _tool(q, q.session.check_derivatives)}


def _import_lin(q):
    """Assignments from an SPFIT .lin file, in the unit of the query (default: the session's)."""
    unit = q.query.get("unit") or None
    try:
        text = q.body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InputError("The file is not text.", "file") from None
    with _numeric():
        report = q.session.import_lin(text, unit=unit)
    return _state(q) | {"imported": report}


def _import_par(q):
    """Model and constants from an SPFIT .par or .var file."""
    try:
        text = q.body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InputError("The file is not text.", "file") from None
    with _numeric():
        report = q.session.import_par(text)
    return _state(q) | {"imported": report}


class Job:
    """A long fit in its own thread. The page asks for its progress."""

    def __init__(self, server, kind, work):
        self.kind, self.cancel = kind, threading.Event()
        self.stage, self.fraction, self.loss = "start", None, None
        self.result = self.error = None
        self.started, self.ended = time.monotonic(), None
        if server.closing.is_set():
            self.cancel.set()
        self._server, self._work = server, work
        self.thread = threading.Thread(target=self._run, name=f"specnu-{kind}", daemon=True)

    def _run(self):
        try:
            with _numeric():
                r = self._work(self)
            self.result = {"result": r.to_dict(), "summary": r.summary()}
        except (InputError, SimulationError) as e:
            self.error = {"message": str(e), "field": getattr(e, "field", None)}
        except Exception as e:                              # shown on the page, not lost in a thread
            traceback.print_exc()
            self.error = {"message": f"The fit failed: {e}", "field": None}
        finally:
            self.ended = time.monotonic()
            self._server.fitting.release()

    def document(self) -> dict:
        return {"kind": self.kind, "running": self.ended is None, "stage": self.stage,
                "fraction": self.fraction, "loss": self.loss,
                "seconds": (self.ended or time.monotonic()) - self.started,
                "cancelled": self.cancel.is_set(), "error": self.error, **(self.result or {})}


def _start(q, kind, work):
    if not q.server.fitting.acquire(blocking=False):
        raise HttpError(409, "A fit is already running.", "fit")
    try:
        q.server.job = job = Job(q.server, kind, work)
        job.thread.start()
    except BaseException:
        q.server.fitting.release()
        raise
    return job.document()


def _part(d) -> dict:
    """The optional range of the data that a fit uses."""
    out = {k: None if d.get(k) is None else _float(d[k], k) for k in ("lo", "hi")}
    if None not in out.values() and not out["hi"] > out["lo"]:
        raise InputError("The range needs hi > lo.", "hi")
    if not isinstance(d.get("data"), (str, type(None))):
        raise InputError("Expected the id of a data set.", "data")
    return out | {"data": d.get("data")}


def _bounds(q):
    d = _object(q.body, "keys")
    with _malformed():
        keys = None if d.get("keys") is None else [tuple(str(x) for x in k) for k in d["keys"]]
        if keys is not None and not all(len(k) in (2, 3) for k in keys):
            raise ValueError
        found = q.session.profile_bounds(keys)
    return {"bounds": [{"state": k[0], "name": k[1], "lo": a, "hi": b} | ({"band": k[2]} if len(k) > 2 else {})
                       for k, (a, b) in found.items()]}


def _profile_fit(q):
    d = _object(q.body, "bounds", "seed", "loss", "lo", "hi", "data")
    rows = d.get("bounds")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise InputError("Choose at least one parameter to fit.", "bounds")
    bounds = {}
    for r in rows:
        key = str(r.get("state")), str(r.get("name"))
        key += () if r.get("band") is None else (str(r["band"]),)
        where = ".".join(key)
        bounds[key] = _float(r.get("lo"), where), _float(r.get("hi"), where)
    seed = _integer(d, "seed", 0, 0, 2 ** 32 - 1)
    loss, part = d.get("loss", "sinkhorn"), _part(d)
    if loss not in ("sinkhorn", "wasserstein"):
        raise InputError("The loss must be sinkhorn or wasserstein.", "loss")

    def work(job):
        def progress(stage, fraction, loss):
            job.stage, job.fraction = stage, float(fraction)
            job.loss = float(loss) if loss is not None and math.isfinite(loss) else None
        return q.session.fit_profile(bounds, seed=seed, loss=loss, progress=progress,
                                     cancel=job.cancel, **part)
    return _start(q, "profile", work)


def _auto_assign(q):
    d = _object(q.body, "tolerance", "lo", "hi", "data")
    tolerance = None if d.get("tolerance") is None else _float(d["tolerance"], "tolerance")
    part = _part(d)

    def work(job):
        def progress(number, lines):
            job.stage, job.fraction = f"round {number}, {lines} lines", None
        return q.session.auto_assign(tolerance=tolerance, progress=progress, cancel=job.cancel, **part)
    return _start(q, "assign", work)


def _job(q):
    job = q.server.job
    return {"kind": None, "running": False} if job is None else job.document()


def _cancel_job(q):
    if q.server.job is not None:
        q.server.job.cancel.set()
    return _job(q)


def _table(q):
    get = q.query.get
    options = {"filter": get("filter", "")[:500], "sort": get("sort", ""),
               "descending": get("descending", "0") == "1"}
    s = snapshot(q.session)
    text = get("format") == "tsv"
    options |= {"offset": 0 if text else _integer(q.query, "offset", 0, 0, 10 ** 9),
                "limit": None if text else _integer(q.query, "limit", 200, 1, 2000)}
    if q.arg == "lines":
        table, name = tables.lines(s, **options | {"sort": options["sort"] or "nu"}), "lines"
    elif q.arg in ("ground", "excited"):
        table, name = tables.levels(s, q.arg, **options), f"levels-{q.arg}"
    else:
        raise HttpError(404, "There is no such table.", "table")
    if text:
        title = s.state["title"].strip()[:80] or "specnu"
        return Reply(tables.to_tsv(table).encode(), "text/tab-separated-values; charset=utf-8",
                     f"{title}-{name}.tsv")
    return table | {"revision": s.revision}


def _accept(q):
    q.session.accept()
    return _state(q)


def _open(q):
    with _malformed("The file is damaged.", "file"):
        q.session.open_bytes(q.body, q.query.get("name", ""))
    return _state(q) | {"notes": q.session.notes}


def _export(q):
    return export(q.session, q.arg, q.query)


def _cache_info(q=None):
    s = cache.default().stats()
    return {k: s[k] for k in ("enabled", "path", "entries", "file_bytes", "limit", "problem")}


def _clear_cache(q):
    _object(q.body)
    cache.default().clear()
    return _cache_info()


# ---- ab initio -----------------------------------------------------------------------------

#: The methods offered by the page: name for specnu.abinitio.run -> label
AB_METHODS = {"hf": "HF", "mp2": "MP2", "lda": "LDA", "blyp": "BLYP", "b3lyp": "B3LYP"}
AB_MAX_XYZ = 100_000            # characters of xyz text
AB_MAX_ATOMS = 100
_ISOTOPE = re.compile(r"^\s*(\d+)\s*[=:]\s*([A-Za-z]{1,2}\d*|\d+(?:\.\d*)?)\s*$")


def _abinitio_options(q):
    from .abinitio import available_basis_sets
    from .abinitio.engine import MAX_MEMORY, use_native
    return {"methods": [{"name": k, "title": v} for k, v in AB_METHODS.items()],
            "basis_sets": available_basis_sets(), "memory_gb": MAX_MEMORY / 1e9,
            "native": use_native(), "max_atoms": AB_MAX_ATOMS, "anharmonic": _has_anharmonic()}


def _isotopes(text, mol) -> dict:
    """'2=D, 3=18, 1=15.9949' (atoms from 1) -> {atom index from 0: mass number or mass in u}."""
    from .abinitio.elements import SYMBOLS, atomic_number
    out = {}
    for item in filter(None, (t.strip() for t in re.split(r"[,;\n]+", text))):
        m = _ISOTOPE.match(item)
        if not m:
            raise InputError(f"Cannot read '{item[:40]}'. Write atom = isotope, for example "
                             "2=D or 1=18 (atoms are numbered from 1).", "isotopes")
        i, v = int(m[1]) - 1, m[2]
        if not 0 <= i < mol.natom:
            raise InputError(f"There is no atom {i + 1}; the molecule has {mol.natom} atoms.",
                             "isotopes")
        z = int(mol.numbers[i])
        if v[0].isalpha():                          # D, T, or a symbol with a mass number
            letters, digits = re.fullmatch(r"([A-Za-z]+)(\d*)", v).groups()
            try:
                same = atomic_number(letters) == z
            except ValueError:
                same = False
            if not same:
                raise InputError(f"Atom {i + 1} is {SYMBOLS[z]}, not {v}.", "isotopes")
            number = {"D": 2, "T": 3}.get(letters.upper())
            if number is None and not digits:
                raise InputError(f"Give a mass number, for example {i + 1}={SYMBOLS[z]}"
                                 f"{int(round(mol.masses[i])) + 1}.", "isotopes")
            out[i] = number or int(digits)
        else:
            out[i] = float(v) if "." in v else int(v)
            if not 0 < out[i] < 1000:
                raise InputError("Give a mass number or a mass in u.", "isotopes")
    try:
        mol.isotopologue(out)
    except ValueError as e:
        raise InputError(str(e), "isotopes") from None
    return out


def _abinitio_request(d) -> dict:
    """Check everything the page sent before the calculation starts."""
    from .abinitio import Molecule
    from .abinitio.api import _parse_method
    from .abinitio.basis import build
    from .abinitio.engine import MAX_MEMORY
    from .abinitio.spectroscopy import rotational_constants
    xyz = d.get("xyz")
    if not isinstance(xyz, str) or not xyz.strip():
        raise InputError("Paste or load a geometry in xyz format.", "xyz")
    if len(xyz) > AB_MAX_XYZ:
        raise InputError("The geometry is too long.", "xyz")
    units = d.get("units", "angstrom")
    if units not in ("angstrom", "bohr"):
        raise InputError("Units must be angstrom or bohr.", "units")
    charge = _integer(d, "charge", 0, -20, 20)
    mult = None if d.get("multiplicity") in (None, "") else _integer(d, "multiplicity", 1, 1, 20)
    method = d.get("method", "hf")
    if method not in AB_METHODS:
        raise InputError("Choose HF, MP2, LDA, BLYP or B3LYP.", "method")
    basis = d.get("basis", "STO-3G")
    if not isinstance(basis, str) or len(basis) > 40:
        raise InputError("Choose a basis set.", "basis")
    flags = {}
    for k in ("optimize", "frequencies", "anharmonic"):
        if not isinstance(d.get(k, False), bool):
            raise InputError("Expected true or false.", k)
        flags[k] = d.get(k, False)
    if flags["anharmonic"]:
        if not _has_anharmonic():
            raise InputError("This version of specnu cannot calculate anharmonic constants.", "anharmonic")
        flags["frequencies"] = True
    state = d.get("state", "ground")
    if state not in STATES:
        raise InputError("The state must be ground or excited.", "state")
    iso = d.get("isotopes") or ""
    if not isinstance(iso, str) or len(iso) > 500:
        raise InputError("Expected a short text such as 2=D.", "isotopes")
    try:
        mol = Molecule.from_xyz(xyz if "\n" in xyz else xyz + "\n", units=units, charge=charge,
                                multiplicity=mult)
    except ValueError as e:
        m = str(e)
        raise InputError(m, "multiplicity" if m.startswith("Multiplicity")
                         else "charge" if m.startswith("The charge") else "xyz") from None
    if mol.natom > AB_MAX_ATOMS:
        raise InputError(f"At most {AB_MAX_ATOMS} atoms.", "xyz")
    if mol.natom == 1:
        raise InputError("A single atom has no rotational spectrum. Give a molecule.", "xyz")
    try:
        b = build(mol, basis)
    except ValueError as e:
        raise InputError(str(e), "basis") from None
    need = b.ncart ** 4 * 8
    if need > MAX_MEMORY:
        raise InputError(f"Too many basis functions for the memory: {b.ncart} functions need "
                         f"{need / 1e9:.1f} GB for the two-electron integrals (the limit is "
                         f"{MAX_MEMORY / 1e9:.0f} GB). Choose a smaller basis set, or raise "
                         "SPECNU_ABINITIO_MEMORY_GB before starting specnu.", "basis")
    try:
        _parse_method(method, mol, None)
    except ValueError as e:
        raise InputError(str(e), "method") from None
    isotopes = _isotopes(iso, mol)
    warnings = []
    if rotational_constants(mol)["type"] == "linear":
        warnings.append("The molecule is linear. Its constants cannot be used in the "
                        "asymmetric-top model; use B and D in a linear-molecule model.")
    if flags["frequencies"] and not flags["optimize"]:
        warnings.append("Frequencies without optimisation are only meaningful at a minimum.")
    return {"molecule": mol, "method": method, "basis": b.name, "nbf": b.nbf, "state": state,
            "isotopes": isotopes, "isotopes_text": iso.strip(), "warnings": warnings, **flags,
            "input": {k: d[k] for k in AB_FIELDS if k in d}}


def _has_anharmonic() -> bool:
    from .abinitio import run
    return "anharmonic" in inspect.signature(run).parameters


def _abinitio_document(res, isotopes: dict, text: str) -> dict:
    """What the page shows of a Result, for the parent or the isotopologue `isotopes`."""
    from .abinitio.constants import BOHR_ANGSTROM
    from .abinitio.vibrations import analyze
    s = res.spectroscopy(isotopes or None)
    mol = res.molecule
    masses = np.asarray(s["masses"])
    tiny = lambda v: 0.0 if abs(v) < 1e-6 else float(v)     # components zero by symmetry
    doc = {"method": AB_METHODS.get(res.method, res.method.upper()), "basis": res.basis,
           "energy": res.energy, "scf_energy": res.scf.energy,
           "mp2_correlation": res.mp2["correlation"] if res.mp2 else None,
           "point_group": res.point_group, "rotor": s["type"], "kappa": s["kappa"],
           "symbols": mol.symbols, "masses": masses.tolist(), "isotopes": text,
           "geometry": (mol.coords * BOHR_ANGSTROM).tolist(),
           "optimized": res.optimization is not None,
           "steps": res.optimization.steps if res.optimization is not None else None,
           "rotational_MHz": s["rotational_MHz"], "rotational_cm-1": s["rotational_cm-1"],
           "inertial_defect": s["inertial_defect_uA2"],
           "dipole": {k: tiny(v) for k, v in s["dipole_D"].items()} if "dipole_D" in s else None,
           "distortion": None, "frequencies": None, "zpe": None,
           "seconds": res.timings.get("total")}
    warnings = list(res.notes)
    if "A_reduced_MHz" in s:
        doc["distortion"] = {"A": s["A_reduced_MHz"], "S": s["S_reduced_MHz"]}
        if s.get("note"):
            warnings.append(s["note"])
    if res.vibrations is not None:
        v = res.vibrations if not isotopes else analyze(mol, res.vibrations.hessian,
                                                        res.dipole_derivatives, masses)
        ir = v.intensities
        doc["frequencies"] = [{"cm-1": float(f), "ir": None if ir is None else float(ir[i])}
                              for i, f in enumerate(v.frequencies)]
        doc["zpe"] = v.zpe()
    linear = s["type"] == "linear"
    if linear:
        warnings.append("The molecule is linear. Its constants cannot be used in the "
                        "asymmetric-top model; use B and D in a linear-molecule model.")
    doc["warnings"] = warnings
    doc["can_apply"] = not linear
    summary = res.summary()
    if isotopes:
        r = s["rotational_MHz"]
        summary += f"\nIsotopologue {text}: masses " + " ".join(f"{m:.6f}" for m in masses)
        summary += "\n  Rotational constants (MHz): " + "  ".join(f"{k} {v:.4f}" for k, v in r.items())
        if doc["dipole"]:
            summary += "\n  Dipole components (D): " + "  ".join(
                f"{k} {doc['dipole'][k]:.4f}" for k in ("mu_a", "mu_b", "mu_c"))
        for red in ("A", "S") if doc["distortion"] else ():
            summary += f"\n  Quartic distortion, Watson {red} (I^r), kHz: " + "  ".join(
                f"{k} {v * 1e3:.5g}" for k, v in doc["distortion"][red].items())
    doc["summary"] = summary
    data = res.to_dict()
    # Of the parent only: other masses change the normal modes and with them every constant.
    doc["anharmonic"] = None if isotopes else data.get("anharmonic")
    if isotopes and data.get("anharmonic"):
        doc["warnings"] = warnings + ["The anharmonic constants belong to the geometry as entered. "
                                      "Clear the isotopes to see them."]
    if isotopes:
        iso = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        data["isotopologue"] = {"isotopes": text, "spectroscopy": iso}
    doc["data"] = data
    return doc


class AbInitioJob:
    """One ab initio calculation in its own thread. The page asks for its progress."""

    def __init__(self, server, req):
        from .abinitio import run
        self.req, self.cancel = req, threading.Event()
        self.info = {"stage": "start", "scf_iteration": 0, "scf_count": 0, "step": 0,
                     "done": 0, "total": None, "energy": None}
        self.result = self.doc = self.error = None
        self.started, self.ended = time.monotonic(), None
        if server.closing.is_set():
            self.cancel.set()
        self._server, self._run_fn = server, run
        self.thread = threading.Thread(target=self._run, name="specnu-abinitio", daemon=True)

    def _progress(self, info):
        self.info = info

    def _run(self):
        from .abinitio.api import Cancelled
        r = self.req
        try:
            res = self._run_fn(r["molecule"], r["method"], r["basis"], optimize=r["optimize"],
                               frequencies=r["frequencies"], progress=self._progress,
                               cancel=self.cancel, **({"anharmonic": True} if r["anharmonic"] else {}))
            self.doc = _abinitio_document(res, r["isotopes"], r["isotopes_text"])
            self.result = res
        except Cancelled:
            pass
        except MemoryError:
            self.error = {"message": "The calculation ran out of memory. Choose a smaller "
                                     "basis set.", "field": "basis"}
        except (ValueError, ArithmeticError, RuntimeError) as e:     # input, convergence
            self.error = {"message": str(e), "field": None}
        except Exception as e:                              # shown on the page, not lost in a thread
            traceback.print_exc()
            self.error = {"message": f"The calculation failed: {e}", "field": None}
        finally:
            self.ended = time.monotonic()
            self._server.ab_lock.release()

    def document(self) -> dict:
        r = self.req
        return {"running": self.ended is None, **self.info,
                "seconds": (self.ended or time.monotonic()) - self.started,
                "cancelled": self.cancel.is_set() and self.result is None,
                "error": self.error, "warnings": r["warnings"],
                "request": {"method": AB_METHODS[r["method"]], "basis": r["basis"],
                            "nbf": r["nbf"], "natom": r["molecule"].natom,
                            "optimize": r["optimize"], "frequencies": r["frequencies"],
                            "state": r["state"], "anharmonic": r["anharmonic"]},
                "input": r["input"], "result": self.doc}


AB_FIELDS = ("xyz", "units", "charge", "multiplicity", "method", "basis", "optimize",
             "frequencies", "anharmonic", "isotopes", "state")


def _abinitio_check(q):
    """Check the input without running it: the number of atoms and basis functions."""
    req = _abinitio_request(_object(q.body, *AB_FIELDS))
    return {"natom": req["molecule"].natom, "nbf": req["nbf"], "basis": req["basis"],
            "warnings": req["warnings"]}


def _abinitio_run(q):
    req = _abinitio_request(_object(q.body, *AB_FIELDS))
    if not q.server.ab_lock.acquire(blocking=False):
        raise HttpError(409, "An ab initio calculation is already running.", "abinitio")
    try:
        q.server.ab_job = job = AbInitioJob(q.server, req)
        job.thread.start()
    except BaseException:
        q.server.ab_lock.release()
        raise
    return job.document()


def _abinitio_job(q):
    job = q.server.ab_job
    return {"running": False, "result": None} if job is None else job.document()


def _abinitio_cancel(q):
    _object(q.body)
    if q.server.ab_job is not None:
        q.server.ab_job.cancel.set()
    return _abinitio_job(q)


def _finished(q):
    job = q.server.ab_job
    if job is None or job.result is None:
        raise HttpError(409, "There is no finished calculation. Run one first.", "abinitio")
    return job


def _abinitio_isotopes(q):
    """The results again for other isotopes, without a new calculation."""
    d = _object(q.body, "isotopes")
    job = _finished(q)
    iso = d.get("isotopes") or ""
    if not isinstance(iso, str) or len(iso) > 500:
        raise InputError("Expected a short text such as 2=D.", "isotopes")
    isotopes = _isotopes(iso, job.result.molecule)
    job.doc = _abinitio_document(job.result, isotopes, iso.strip())
    job.req = job.req | {"isotopes": isotopes, "isotopes_text": iso.strip(),
                         "input": job.req["input"] | {"isotopes": iso.strip()}}
    return job.document()


def _vibrational_abc(doc, vibration) -> dict | None:
    """A, B, C in cm-1 of a vibrational state from the anharmonic results: "ground", or the number of
    the mode that is excited once (B_v = B_0 - alpha). None for "equilibrium"."""
    if vibration == "equilibrium":
        return None
    x = doc.get("anharmonic") or {}
    b0, alpha = x.get("B0"), x.get("alpha") or {}
    if not b0:
        raise InputError("There are no vibration-rotation corrections in this result.", "vibration")
    if vibration == "ground":
        return {k: b0[k] for k in "ABC" if b0.get(k) is not None}
    n = len(alpha.get("B") or ())
    if type(vibration) is not int or not 1 <= vibration <= n:
        raise InputError("Choose equilibrium, ground, or the number of a mode.", "vibration")
    return {k: b0[k] - alpha[k][vibration - 1] for k in "ABC" if b0.get(k) is not None}


def _abinitio_apply(q):
    """Put the constants into a state of the current band, as one step that can be undone. With
    `vibration`, A, B and C are those of a vibrational state instead of the equilibrium values."""
    d = _object(q.body, "state", "switch_model", "vibration")
    state = d.get("state", "ground")
    if state not in STATES:
        raise InputError("The state must be ground or excited.", "state")
    switch = d.get("switch_model", False)
    if not isinstance(switch, bool):
        raise InputError("Expected true or false.", "switch_model")
    job = _finished(q)
    abc = _vibrational_abc(job.doc, d.get("vibration", "equilibrium"))
    with q.session._lock:
        names = {c.name for c in q.session.model.constants}
        if not {"A", "B", "C"} <= names and not switch:
            raise HttpError(409, f"The model {q.session.model.title} has no A, B and C. "
                                 "Switch this band to the asymmetric top?", "switch_model")
        try:
            target = q.session if abc is None else trial(q.session)
            patch = job.result.apply_to_session(target, state, job.req["isotopes"] or None,
                                                switch_model=switch, **({"ground": True} if abc else {}))
            if abc is not None:
                f = PER_WAVENUMBER[target.state["units"]]
                patch["constants"][state] |= {k: float(v) * f for k, v in abc.items()}
                q.session.update(patch)
        except InputError:
            raise
        except ValueError as e:                     # the ab initio package's own InputError
            raise InputError(str(e), "abinitio") from None
    return _state(q) | {"applied": patch}


def _abinitio_band(q):
    """Set up the fundamental band of a mode in the current band: Te, the constants of both states and
    the transition dipole, as one step that can be undone."""
    d = _object(q.body, "mode", "switch_model")
    mode, switch = d.get("mode"), d.get("switch_model", False)
    if type(mode) is not int:
        raise InputError("Expected the number of a mode.", "mode")
    if not isinstance(switch, bool):
        raise InputError("Expected true or false.", "switch_model")
    job = _finished(q)
    if not job.doc.get("anharmonic"):
        raise InputError("There are no anharmonic constants in this result.", "mode")
    with q.session._lock:
        model = q.session.state["model"]
        keep = model in ("asymmetric-top", "asymmetric-top-s")
        try:
            target = trial(q.session)       # so that an error is shown before the question
            patch = job.result.apply_band_to_session(target, mode, model if keep else None)
        except InputError:
            raise
        except ValueError as e:                     # the ab initio package's own InputError
            raise InputError(str(e), "mode") from None
        if not keep and not switch:
            raise HttpError(409, f"This needs the asymmetric top instead of the model {q.session.model.title}.",
                            "switch_model")
        q.session.update(patch)
        ends = None
        with contextlib.suppress(SimulationError, MemoryError, ValueError, LookupError):
            freq = q.session.simulate().lines.freq
            pad = 0.05 * float(freq[-1] - freq[0])
            ends = [float(freq[0]) - pad, float(freq[-1]) + pad]
    return _state(q) | {"applied": patch, "range": ends}


#: path -> {method: (handler, body limit)}. A trailing "/" takes one more path segment.
ROUTES = {
    "state": {"GET": (_state, 0)},
    "update": {"POST": (_update, MAX_JSON)},
    "undo": {"POST": (_undo, MAX_JSON)},
    "redo": {"POST": (_redo, MAX_JSON)},
    "bands": {"POST": (_add_band, MAX_JSON)},
    "band/": {"POST": (_edit_band, MAX_JSON), "DELETE": (_remove_band, MAX_JSON)},
    "view": {"GET": (_view, 0)},
    "data": {"POST": (_add_data, MAX_FILE)},
    "data/preview": {"POST": (_preview_data, MAX_FILE)},
    "data/": {"POST": (_edit_data, MAX_JSON), "DELETE": (_remove_data, MAX_JSON)},
    "diagram/": {"GET": (_diagram, 0)},
    "near": {"GET": (_near, 0)},
    "assign": {"POST": (_assign, MAX_JSON)},
    "assignment/": {"POST": (_edit_assignment, MAX_JSON)},
    "assignments/remove": {"POST": (_remove_assignments, MAX_JSON)},
    "fit": {"POST": (_fit, MAX_JSON)},
    "fit/accept": {"POST": (_accept, MAX_JSON)},
    "fit/bounds": {"POST": (_bounds, MAX_JSON)},
    "fit/profile": {"POST": (_profile_fit, MAX_JSON)},
    "fit/assign": {"POST": (_auto_assign, MAX_JSON)},
    "fit/job": {"GET": (_job, 0)},
    "fit/outliers": {"POST": (_reject_outliers, MAX_JSON)},
    "fit/round": {"POST": (_round, MAX_JSON)},
    "fit/values": {"POST": (_apply_values, MAX_JSON)},
    "fit/tests": {"POST": (_parameter_tests, MAX_JSON)},
    "fit/derivatives": {"POST": (_derivatives, MAX_JSON)},
    "fit/starts": {"POST": (_multi_start, MAX_JSON)},
    "fit/levels": {"POST": (_term_values, MAX_JSON)},
    "import/lin": {"POST": (_import_lin, MAX_JSON)},
    "import/par": {"POST": (_import_par, MAX_JSON)},
    "fit/cancel": {"POST": (_cancel_job, MAX_JSON)},
    "table/": {"GET": (_table, 0)},
    "open": {"POST": (_open, MAX_FILE)},
    "cache": {"GET": (_cache_info, 0)},
    "cache/clear": {"POST": (_clear_cache, MAX_JSON)},
    "export/": {"GET": (_export, 0)},
    "abinitio/options": {"GET": (_abinitio_options, 0)},
    "abinitio/check": {"POST": (_abinitio_check, MAX_JSON)},
    "abinitio/run": {"POST": (_abinitio_run, MAX_JSON)},
    "abinitio/job": {"GET": (_abinitio_job, 0)},
    "abinitio/cancel": {"POST": (_abinitio_cancel, MAX_JSON)},
    "abinitio/isotopes": {"POST": (_abinitio_isotopes, MAX_JSON)},
    "abinitio/apply": {"POST": (_abinitio_apply, MAX_JSON)},
    "abinitio/band": {"POST": (_abinitio_band, MAX_JSON)},
}


# ---- HTTP ----------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = TIMEOUT

    def do_GET(self):
        self._unread = False            # True while a request body is still on the socket
        try:
            reply, status = self._respond(), 200
        except (HttpError, InputError) as e:
            reply, status = self._error(str(e), e.field), getattr(e, "status", 400)
        except SimulationError as e:
            reply, status = self._error(str(e)), 400
        except (ConnectionError, TimeoutError):
            self.close_connection = True
            return
        except Exception:
            # The path is left out because it can hold names and ids.
            print(f"specnu: error while handling a {self.command} request", file=sys.stderr)
            traceback.print_exc()
            reply, status = self._error("Something went wrong inside specnu. "
                                        "The details are in the terminal."), 500
        self._send(status, reply)

    do_POST = do_DELETE = do_PUT = do_PATCH = do_HEAD = do_OPTIONS = do_GET

    @staticmethod
    def _error(message, field=None):
        return Reply(to_json({"error": {"message": message, "field": field}}))

    def _respond(self) -> Reply:
        length = self._check()
        path, _, query = self.path.partition("?")
        if not path.startswith("/api/"):
            if self.command != "GET":
                raise HttpError(405, "Only GET is allowed here.")
            return self._static(path)
        token = self.headers.get("X-Specnu-Token", "").encode("utf-8", "replace")
        if not hmac.compare_digest(token, self.server.token.encode()):
            raise HttpError(403, "This page is not connected to the running specnu. "
                                 "Open the address shown in the terminal.", "token")
        name, arg = path[5:], ""
        if name not in ROUTES:
            head, slash, arg = name.partition("/")
            name, arg = head + slash, unquote(arg)
        if name not in ROUTES or name.endswith("/") and not arg:
            raise HttpError(404, "There is no such address.")
        if self.command not in ROUTES[name]:
            raise HttpError(405, "This method is not allowed here.")
        handler, limit = ROUTES[name][self.command]
        if length > limit:
            raise HttpError(413, f"Too large. The limit is {limit >> 20} MB.")
        try:
            query = dict(parse_qsl(query, keep_blank_values=True, max_num_fields=20))
        except ValueError:
            raise HttpError(400, "The query is not valid.") from None
        out = handler(Request(self.server.session, self.server, self._read(length), query, arg))
        return out if isinstance(out, Reply) else Reply(to_json(out))

    def _check(self) -> int:
        """Reject ambiguous or foreign requests. Returns the body length."""
        h = self.headers
        self._unread = True
        if "Transfer-Encoding" in h:
            raise HttpError(411, "Chunked requests are not supported. Send a Content-Length.")
        lengths = h.get_all("Content-Length", [])
        if h.defects or len(lengths) > 1 or not all(re.fullmatch("[0-9]{1,15}", v)
                                                    for v in lengths):
            raise HttpError(400, "The request headers are not valid.")
        length = int(lengths[0]) if lengths else 0
        self._unread = length > 0
        hosts, origins = h.get_all("Host", []), h.get_all("Origin", [])
        if len(hosts) != 1 or not self.server.is_own_host(hosts[0]):
            raise HttpError(403, "Wrong host name. Open the address shown in the terminal.")
        if any(o.lower() != "http://" + hosts[0].strip().lower() for o in origins):
            raise HttpError(403, "Requests from other sites are not allowed.")
        return length

    def handle_expect_100(self):
        return True                     # answered in _read, after the checks

    def _read(self, length) -> bytes:
        if not length:
            return b""
        if self.headers.get("Expect", "").lower() == "100-continue":
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        body = self.rfile.read(length)
        if len(body) < length:
            raise ConnectionAbortedError
        self._unread = False
        return body

    def _static(self, path) -> Reply:
        if path == "/docs":
            return Reply(b'<!doctype html><meta charset=utf-8><meta http-equiv="refresh" '
                         b'content="0; url=/docs/"><title>specnu</title>', CONTENT_TYPES[".html"])
        if path.startswith("/docs/"):
            from . import docs
            found = docs.respond(path[5:])
            if found is None:
                raise HttpError(404, "There is no such page.")
            return Reply(*found)
        file = self.server.files.get("/index.html" if path == "/" else path)
        if file is None:
            if path in ("/", "/index.html"):
                return Reply(MISSING_UI, CONTENT_TYPES[".html"])
            raise HttpError(404, "There is no such file.")
        return Reply(file.read_bytes(), CONTENT_TYPES[file.suffix])

    def _send(self, status, reply):
        self.close_connection = self.close_connection or self._unread
        head = (f"HTTP/1.1 {status} {HTTPStatus(status).phrase}\r\n"
                f"Content-Type: {reply.type}\r\nContent-Length: {len(reply.body)}\r\n{HEADERS}")
        if reply.filename:
            head += f"Content-Disposition: {content_disposition(reply.filename)}\r\n"
        if self.close_connection:
            head += "Connection: close\r\n"
        data = memoryview((head + "\r\n").encode("ascii")
                          + (b"" if self.command == "HEAD" else reply.body))
        try:
            for i in range(0, len(data), 1 << 20):      # the timeout applies to each piece
                self.connection.sendall(data[i:i + (1 << 20)])
            if self._unread:
                self._discard()
        except OSError:
            self.close_connection = True

    def _discard(self, seconds=2.0):
        """Throw away the rest of a rejected upload. Closing with bytes unread would reset
        the connection, and the browser would never see the error message."""
        self.connection.shutdown(socket.SHUT_WR)
        self.connection.settimeout(0.5)
        end = time.monotonic() + seconds
        while time.monotonic() < end and self.connection.recv(1 << 20):
            pass

    def send_error(self, code, message=None, explain=None):
        """Called by the base class for requests it cannot parse."""
        self.close_connection = self._unread = True
        self._send(code, self._error("The request is not valid HTTP."))

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 128
    # On Windows SO_REUSEADDR would let another program take over the port.
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def __init__(self, session: Session, host: str, port: int):
        self.session = session
        self.token = secrets.token_urlsafe(32)
        self.fitting, self.closing = threading.Lock(), threading.Event()
        self.job: Job | None = None
        self.ab_lock = threading.Lock()         # one ab initio calculation at a time
        self.ab_job: AbInitioJob | None = None
        self.preview = None             # (key, numbers) of the file read last by data/preview
        self.files = {f"/{p.name}": p for p in WEB.glob("*")
                      if p.suffix in CONTENT_TYPES and p.is_file()
                      and (p.suffix != ".html" or p.name == "index.html")}
        self._open, self._open_lock = set(), threading.Lock()
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__((host, port), Handler)
        self.ip = ipaddress.ip_address(self.server_address[0].partition("%")[0])
        shown = str(self.ip)
        if self.ip.is_unspecified:
            shown = "127.0.0.1" if self.ip.version == 4 else "::1"
        self.base_url = f"http://{self._with_port(shown)}"
        self._hosts = {self._with_port(n) for n in (host.lower(), str(self.ip)) if n}
        if self.server_port == 80:
            self._hosts |= {n.rpartition(":")[0] for n in self._hosts}

    def _with_port(self, name):
        return f"[{name}]:{self.server_port}" if ":" in name else f"{name}:{self.server_port}"

    def server_bind(self):
        # Not HTTPServer.server_bind: it does a name lookup that can take seconds.
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def is_own_host(self, value: str) -> bool:
        value = value.strip().lower()
        if value in self._hosts:
            return True
        if not self.ip.is_unspecified:
            return False
        # Bound to every interface: any literal address is fine, because DNS rebinding
        # always arrives with a name.
        name, _, port = value.rpartition(":")
        try:
            ipaddress.ip_address(name.strip("[]"))
        except ValueError:
            return False
        return port == str(self.server_port)

    def process_request(self, request, client_address):
        with self._open_lock:
            self._open.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        super().shutdown_request(request)
        with self._open_lock:
            self._open.discard(request)

    def drop_connections(self):
        """End idle keep-alive connections, which would otherwise hold the port."""
        with self._open_lock:
            for s in self._open:
                with contextlib.suppress(OSError):
                    s.shutdown(socket.SHUT_RDWR)
                with contextlib.suppress(OSError):      # on Windows only this wakes a reader
                    socket.close(s.detach())
        end = time.monotonic() + 1
        while self._open and time.monotonic() < end:
            time.sleep(0.005)

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), OSError):    # a closed browser tab is not an error
            traceback.print_exc()


# ---- launcher ------------------------------------------------------------------------------

class App:
    """A running server. Use `close()` or a `with` block to stop it."""

    def __init__(self, session: Session | None = None, host: str = "127.0.0.1", port: int = 0):
        self.session = Session() if session is None else session
        self._server = Server(self.session, host, port)
        self.host, self.port = host, self._server.server_port
        self.url = f"{self._server.base_url}/#token={self._server.token}"
        self._closing, self._closed = threading.Lock(), False
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.1,),
                                        name="specnu-server", daemon=True)
        self._thread.start()

    @property
    def is_loopback(self) -> bool:
        return self._server.ip.is_loopback

    def wait(self):
        """Block until the server stops. Short waits, or Ctrl+C would be ignored on Windows."""
        while self._thread.is_alive():
            self._thread.join(0.2)

    def close(self):
        with self._closing:
            if not self._closed:
                self._closed = True
                self._server.closing.set()      # ends a running fit
                for job in (self._server.job, self._server.ab_job):
                    if job is not None:
                        job.cancel.set()
                self._server.shutdown()
                self._server.server_close()
                self._server.drop_connections()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):                 # without the token: reprs end up in logs and notebooks
        return f"<specnu app at {self._server.base_url}{' (closed)' * self._closed}>"


def _interactive() -> bool:
    ipython = sys.modules.get("IPython")
    return (hasattr(sys, "ps1") or bool(sys.flags.interactive)
            or ipython is not None and ipython.get_ipython() is not None)


def launch(session: Session | None = None, *, host: str = "127.0.0.1", port: int = 0,
           open_browser: bool = True, block: bool | None = None) -> App:
    """Start the web app for `session` (a new one by default) and return an :class:`App`.

    `block=None` waits for Ctrl+C in a script, and returns at once in IPython, Jupyter or an
    interactive interpreter. `port=0` picks a free port.
    """
    app = App(session, host, port)
    try:
        if not app.is_loopback:
            print("WARNING: specnu is reachable from other computers on this network. The "
                  "connection is not encrypted, and anyone who gets the address below can "
                  "read and change this session.", file=sys.stderr, flush=True)
        print(f"specnu is running at {app.url}", flush=True)
        if block is None:
            block = not _interactive()
        if block:
            print("Press Ctrl+C to stop.", flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(app.url)
        if block:
            app.wait()
    except KeyboardInterrupt:
        app.close()
        print("Stopped.", flush=True)
    except BaseException:
        app.close()
        raise
    return app


__all__ = ["App", "launch"]
