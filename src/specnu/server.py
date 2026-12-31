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
from urllib.parse import parse_qsl, quote, unquote

import numpy as np

from . import cache, tables
from .core.profile import hwhm
from .models import get_model, list_models
from .session import BAND_NUMBERS, PARAMETERS, InputError, Session, SimulationError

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
        snap.datasets = list(session.datasets)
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
                      "constants": [{"name": c.name, "help": c.help, "kind": c.kind}
                                    for c in model.constants],
                      "spin_classes": list(getattr(model, "spin_classes", ()))},
            "models": [{"name": k, "title": get_model(k).title} for k in list_models()],
            "param_limits": {k: [v[1], v[2]] for k, v in (PARAMETERS | BAND_NUMBERS).items()},
            "bands": bands,
            "datasets": [{"id": d.id, "name": d.name, "n": len(d.x),
                          "x_min": float(d.x[0]) if len(d.x) else None,
                          "x_max": float(d.x[-1]) if len(d.x) else None,
                          "skipped": d.skipped} for d in session.datasets],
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


def view_document(session: Session, lo: float, hi: float, bins: int) -> dict:
    s = snapshot(session)
    with _numeric():
        low, high = s.trace(lo, hi, bins)
    r = s.spectrum()
    a, b = np.searchsorted(r.freq, lo), np.searchsorted(r.freq, hi, "right")
    strength = r.intensity[a:b]
    if len(strength) > MAX_LABELS:
        top = np.argpartition(-strength, MAX_LABELS)[:MAX_LABELS]
    else:
        top = np.arange(len(strength))
    top = a + top[np.argsort(-strength[top], kind="stable")]        # strongest first
    data = []
    for d in s.datasets:
        x, ymin, ymax = _with_neighbours(d, lo, hi, bins)
        data.append({"id": d.id, "x": x, "min": ymin, "max": ymax})
    return {"revision": s.revision, "lo": lo, "hi": hi, "bins": bins,
            "min": low.tolist(), "max": high.tolist(),
            "lines": {"freq": r.freq[top].tolist(), "intensity": r.intensity[top].tolist(),
                      "label": _labels(s, r, top),
                      "total": int(b - a)},
            "data": data}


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
    if kind not in ("spectrum", "lines", "assignments"):
        raise HttpError(404, "There is no such export.", "kind")
    s = snapshot(session)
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
                      int(a["active"]), *([b["title"]] if several else [])] for a in s.assignments()]
        body = _csv([*qn, f"observed_{units}", f"calculated_{units}", f"residual_{units}",
                     "weight", "active", *(["band"] if several else [])], rows)
    return Reply(body, "text/csv; charset=utf-8", f"{title}-{kind}.csv")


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
        q.session.update(patch, merge=merge)
    return _state(q)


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
                         _integer(q.query, "bins", 1500, 2, MAX_BINS))


def _add_data(q):
    # The browser sends only a name and the content. Keep the last part of anything path-like.
    name = re.split(r"[/\\]", q.query.get("name", ""))[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)[:200].strip()
    if not q.body:
        raise InputError("The file is empty.", "data")
    q.session.load_data(q.body, name=name or "data", x_unit=q.query.get("x_unit") or "native")
    return _state(q)


def _remove_data(q):
    q.session.remove_data(q.arg)
    return _state(q)


def _near(q):
    freq, tol = _float(q.query.get("freq"), "freq"), _float(q.query.get("tol"), "tol")
    if tol < 0:
        raise InputError("The tolerance must not be negative.", "tol")
    return {"lines": snapshot(q.session).near(freq, tol)}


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
    d = _object(q.body, "active", "weight", "observed")
    if not isinstance(d.get("active"), (bool, type(None))):
        raise InputError("Expected true or false.", "active")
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
    return {"fit": result.to_dict(), "summary": result.summary()}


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
    "data/": {"DELETE": (_remove_data, MAX_JSON)},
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
    "fit/cancel": {"POST": (_cancel_job, MAX_JSON)},
    "table/": {"GET": (_table, 0)},
    "open": {"POST": (_open, MAX_FILE)},
    "cache": {"GET": (_cache_info, 0)},
    "cache/clear": {"POST": (_clear_cache, MAX_JSON)},
    "export/": {"GET": (_export, 0)},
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
                if self._server.job is not None:
                    self._server.job.cancel.set()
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
