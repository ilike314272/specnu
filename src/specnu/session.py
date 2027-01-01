"""A spectrum being worked on: inputs, data, assignments, undo and cached results.

Used directly from Python and, unchanged, by the web server. All methods are thread-safe.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cache
from .core import profile as P
from .core import units as U
from .core.limits import MAX_JMAX
from .core.limits import check as check_room
from .core.simulate import SimulationError, line_list, line_shapes, log_partition, truncation
from .core.types import Levels, LineList
from .models import get_model

FORMAT, VERSION = "specnu-project", 1
MAX_GRID = 4_000_000
#: name -> (default, minimum, maximum). Widths are HWHM in session units; dipole in debye.
PARAMETERS = {
    "temperature": (10.0, 1e-3, 1e5), "jmax": (15, 0, MAX_JMAX),
    "doppler": (0.01, 0.0, 1e12), "lorentz": (0.005, 0.0, 1e12), "cutoff": (1e-4, 0.0, 0.999),
    # Lorentz half width of a line: lorentz + lorentz_j J' + lorentz_jj J'(J' + 1); see line_shapes
    "lorentz_j": (0.0, -1e12, 1e12), "lorentz_jj": (0.0, -1e12, 1e12), "saturation": (0.0, 0.0, 1e12),
    "mu_a": (0.0, -100.0, 100.0), "mu_b": (1.0, -100.0, 100.0), "mu_c": (0.0, -100.0, 100.0),
    # nuclear-spin weights of the model's `spin_classes`
    "spin_1": (1.0, 0.0, 1e6), "spin_2": (1.0, 0.0, 1e6), "spin_3": (1.0, 0.0, 1e6),
    "spin_4": (1.0, 0.0, 1e6),
}
SPIN = ("spin_1", "spin_2", "spin_3", "spin_4")
_WIDTHS = ("doppler", "lorentz")
_LORENTZ = ("lorentz", "lorentz_j", "lorentz_jj")
#: Parameters that belong to one band. The others are the same for all.
OWN = ("mu_a", "mu_b", "mu_c") + _LORENTZ + SPIN
STATES = ("ground", "excited")
MAX_BANDS = 50
#: Numbers that belong to a band: name -> (default, minimum, maximum).
#: weight: the amount of this isotopologue, or anything else that scales the band
#: energy: how far its lower state lies above that of the first band, for the Boltzmann factor
#: species: bands with the same number belong to one molecule and share its partition function
BAND_NUMBERS = {"weight": (1.0, 0.0, 1e12), "energy": (0.0, -1e30, 1e30), "species": (1, 1, 99)}
_OF_BAND = ("model", "te", "constants", "vary", "assignments")
#: Settings of a measured data set that a user can change: name -> (default, minimum, maximum).
#: shift: added to x, in session units (a calibration); scale and offset: y * scale + offset.
#: x_scale: the position after the shift is multiplied by this, so x as shown = x_scale (x + shift).
DATA_NUMBERS = {"shift": (0.0, -1e12, 1e12), "scale": (1.0, -1e12, 1e12),
                "offset": (0.0, -1e300, 1e300), "x_scale": (1.0, 1e-3, 1e3)}
MAX_NAME = 100
#: Options of the fit to the assigned lines; see specnu.fit.fit_lines. Energies in session units.
FIT_OPTIONS = {"default_uncertainty": None, "scale_errors": True, "robust": "none",
               "robust_tuning": None, "outlier_threshold": 3.0, "method": "lm",
               "max_iterations": 100, "merge_blends": False, "differences": "none", "calibrate": {},
               "constraints": [], "priors": []}
ROBUST = ("none", "huber", "bisquare", "watson")
CALIBRATE = ("none", "offset", "scale", "both")
MAX_RULES = 50
#: Kinds of constants that can be fitted. "parameter" constants (dimensionless or geometric, such as
#: the shape of a potential) are never scaled when the units change.
FITTABLE = ("energy", "parameter")


def tidy(v: float) -> float:
    """`v` without the rounding noise of a conversion: 5.65586966, not 5.6558696600000005."""
    short = float(f"{v:.13g}")
    return short if abs(v - short) <= 4 * math.ulp(v) else v


class InputError(ValueError):
    """A rejected input. `field` names the offending item, e.g. 'constants.ground.A'."""

    def __init__(self, message, field=None):
        super().__init__(message)
        self.field = field


def _number(value, field, lo=-1e30, hi=1e30):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise InputError("Enter a number.", field)
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value):
        raise InputError("Enter a finite number.", field)
    if not lo <= value <= hi:
        raise InputError(f"Enter a value between {lo:g} and {hi:g}.", field)
    return value


def spin_weights(model, params):
    """Weight of each nuclear-spin class, or None if all levels count alike."""
    n = len(getattr(model, "spin_classes", ()))
    w = np.array([params[k] for k in SPIN[:n]], float)
    return None if not n or (w == 1).all() else w


@dataclass(frozen=True)
class Result:
    """Output of one simulation."""
    lower: Levels
    upper: Levels
    lines: LineList
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Band:
    """One band as the fits see it."""
    id: str
    name: str
    model: object
    te: float
    constants: dict                     # state -> array
    params: dict                        # all parameters, the common ones included
    vary: dict
    assignments: list
    weight: float = 1.0
    energy: float = 0.0
    species: int = 1
    share: dict = field(default_factory=dict)   # state -> name of the group that has the same one


@dataclass(frozen=True)
class Spectrum:
    """The lines of all bands together, sorted by frequency. `lorentz` is one half width, or one per
    line. Line i is line `index[i]` of `results[band[i]]`, a pair (band id, Result)."""
    freq: np.ndarray
    intensity: np.ndarray
    lorentz: object
    band: np.ndarray
    index: np.ndarray
    results: list

    def __len__(self):
        return len(self.freq)


def mix(parts):
    """The factor weight * exp(-energy/kT) * Q_own / Q_species of every band.

    `parts` has one (weight, energy / kT, species, log Q_own, key) per band; all but species and key
    may be arrays. Bands with the same key have the same lower levels, which count once in Q."""
    total = {}
    for _, e, species, q, key in parts:
        total.setdefault(species, {})[key] = q - e
    logs = {s: np.logaddexp.reduce(list(v.values())) for s, v in total.items()}
    with np.errstate(invalid="ignore"):
        return [w * np.nan_to_num(np.exp(q - e - logs[s]), nan=0.0) for w, e, s, q, _ in parts]


def owner(bands, band, state) -> str:
    """Id of the first of `bands` that has the same `state` as `band`."""
    group = band.share.get(state)
    return next(b.id for b in bands if b.id == band.id or group and b.share.get(state) == group)


class Session:
    def __init__(self, model: str = "asymmetric-top"):
        self._lock = threading.RLock()
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self.revision = 0
        self.last_fit = None
        self.fit_record = None              # (FitResult, model name) of the latest line fit
        self.notes: list[str] = []          # what to check after importing an old file
        self._merge = None                  # token of the latest undo step, if it can grow
        self._cache: dict = {}              # band id -> (key, Result of the band by itself)
        self._mixed = (None, None)          # key, (Spectrum, Result of the current band)
        self._levels: dict = {}             # state -> (key, Levels) last used
        self._state = self._default(model)
        self._data_units = self._state["units"]     # units of every Dataset.x
        self._loaded_x: dict = {}                   # id -> (x, units) before any conversion
        # Measured spectra by id, as loaded. The state lists those in use, in "data", with their
        # names and settings, so that removing one, renaming it or calibrating it can be undone.
        # The dict is replaced, never changed, so that snapshots stay valid.
        self._store: dict = {}
        self._shown: dict = {}                      # id -> (key, Dataset as shown, Dataset loaded)

    # ---- state -----------------------------------------------------------------------

    @staticmethod
    def _default(name):
        m = get_model(name)
        c = {k.name: k.default for k in m.constants}
        x = c | {k.name: k.excited for k in m.constants if k.excited is not None}
        return {"model": name, "title": "", "units": "cm-1", "mode": "electronic",
                "te": 22500.0, "constants": {"ground": dict(c), "excited": x},
                "vary": {"ground": [], "excited": [], "te": True},
                "params": {k: v[0] for k, v in PARAMETERS.items()}
                | dict(zip(SPIN, getattr(m, "default_spin_weights", ()))), "assignments": [],
                "band": {"id": "b1", "name": "", "on": True, "share": dict.fromkeys(STATES, "")}
                | {k: v[0] for k, v in BAND_NUMBERS.items()},
                "bands": [{"id": "b1"}], "data": [], "current_data": "",
                "fit_options": copy.deepcopy(FIT_OPTIONS)}

    @property
    def state(self) -> dict:
        """A copy of the editable state."""
        with self._lock:
            return copy.deepcopy(self._state)

    @property
    def model(self):
        return get_model(self._state["model"])

    can_undo = property(lambda self: bool(self._undo))
    can_redo = property(lambda self: bool(self._redo))

    def _commit(self, new, merge=None):
        """Make `new` current as one undo step. Call with the lock held.

        Consecutive commits with the same `merge` token share one step.
        """
        self._sync(new)
        if new == self._state:
            return
        if merge is None or merge != self._merge:
            self._undo.append(self._state)
            del self._undo[:-200]
        self._merge = merge
        self._redo.clear()
        self._state = new
        self._convert_data()
        self._prune()
        self.revision += 1

    def _prune(self):
        """Forget measured spectra that no state in the history uses any more."""
        used = {e["id"] for s in (self._state, *self._undo, *self._redo) for e in s["data"]}
        if len(used) < len(self._store):
            self._store = {k: v for k, v in self._store.items() if k in used}
            self._loaded_x = {k: v for k, v in self._loaded_x.items() if k in used}

    def _convert_data(self):
        """Bring measured x into the current units, always from the values first loaded, so
        repeated changes and undo add no rounding. Old Dataset objects are left untouched."""
        units = self._state["units"]
        if units == self._data_units:
            return
        known = {k: self._loaded_x.get(k, (d.x, self._data_units)) for k, d in self._store.items()}
        self._store = {k: dataclasses.replace(
            d, x=x if u == units else x * (U.PER_WAVENUMBER[units] / U.PER_WAVENUMBER[u]))
            for k, d in self._store.items() for x, u in [known[k]]}
        self._loaded_x, self._data_units = known, units

    # ---- bands -----------------------------------------------------------------------
    # The band being edited lives at the top level of the state: its model, te, constants, vary,
    # assignments, the parameters in OWN, and the rest under "band". `bands` lists all bands in
    # order; the others are there in full, the current one only with its id.

    @classmethod
    def _records(cls, s) -> list[dict]:
        """All bands of the state `s` in full, in the form in which `bands` holds the others."""
        now = {**s["band"], **{k: s[k] for k in _OF_BAND}, "params": {k: s["params"][k] for k in OWN}}
        return [now if b["id"] == now["id"] else b for b in s["bands"]]

    @classmethod
    def _show(cls, s, rows, bid):
        """Make the band `bid` of `rows` the current one of the state `s`."""
        b = next((b for b in rows if b["id"] == bid), None)
        if b is None:
            raise InputError("That band no longer exists.", "band")
        s["bands"] = [{"id": bid} if x["id"] == bid else x for x in rows]
        s["band"] = {k: b[k] for k in s["band"]}
        s |= {k: b[k] for k in _OF_BAND}
        s["params"] = s["params"] | b["params"]

    @classmethod
    def _sync(cls, s):
        """Give the states of the current band to the bands that share them."""
        rows = cls._records(s)
        now = next(b for b in rows if b["id"] == s["band"]["id"])
        for st in STATES:
            groups = [b["share"][st] for b in rows]
            for b in rows:
                if groups.count(b["share"][st]) < 2:
                    b["share"] = b["share"] | {st: ""}
                elif b is not now and b["share"][st] and b["share"][st] == now["share"][st]:
                    cls._give(now, b, st)
        s["band"]["share"] = now["share"]

    @staticmethod
    def _give(a, b, st):
        b["constants"] = b["constants"] | {st: dict(a["constants"][st])}
        b["vary"] = b["vary"] | {st: list(a["vary"][st])}
        if st == "ground":              # the same levels have the same population
            b["energy"], b["species"] = a["energy"], a["species"]
            b["params"] = b["params"] | {k: a["params"][k] for k in SPIN}

    @staticmethod
    def _new_name(prefix, used):
        return next(f"{prefix}{i}" for i in range(1, len(used) + 2) if f"{prefix}{i}" not in used)

    def add_band(self, name: str = "", *, model: str | None = None, share_ground: bool = False) -> str:
        """Add a copy of the current band, without its assignments, and make it the current one.
        With `share_ground` both keep the same lower state. Returns the id."""
        with self._lock:
            new = copy.deepcopy(self._state)
            rows = self._records(new)
            if len(rows) >= MAX_BANDS:
                raise InputError(f"There can be at most {MAX_BANDS} bands.", "band")
            at = next(i for i, b in enumerate(rows) if b["id"] == new["band"]["id"])
            bid = self._new_name("b", {b["id"] for b in rows})
            b = copy.deepcopy(rows[at]) | {"id": bid, "name": str(name)[:80], "on": True, "assignments": [],
                                           "share": dict.fromkeys(STATES, "")}
            self._show(new, [*rows[:at + 1], b, *rows[at + 1:]], bid)
            if model is not None and model != new["model"]:
                new = self._other_model(new, model)
            elif share_ground:
                self._join(new, "ground", rows[at]["id"])
            self._commit(new)
            return bid

    def remove_band(self, bid: str) -> None:
        """Remove a band. Undoable. The last one cannot be removed."""
        with self._lock:
            new = copy.deepcopy(self._state)
            rows = self._records(new)
            ids = [b["id"] for b in rows]
            if bid not in ids:
                raise InputError("That band no longer exists.", "band")
            if len(ids) == 1:
                raise InputError("This is the only band.", "band")
            now = new["band"]["id"]
            if bid == now:
                at = ids.index(bid)
                now = ids[at - 1] if at else ids[1]
            self._show(new, [b for b in rows if b["id"] != bid], now)
            self._commit(new)

    def select_band(self, bid: str) -> None:
        """Make a band the current one, which all other methods edit. Not an undo step."""
        with self._lock:
            if bid != self._state["band"]["id"]:
                new = copy.deepcopy(self._state)
                self._show(new, self._records(new), bid)
                self._state, self._merge = new, None
                self.revision += 1

    def switch_band(self, bid: str, on: bool) -> None:
        """Include a band in the spectrum and the fits, or leave it out."""
        with self._lock:
            new = copy.deepcopy(self._state)
            rows = self._records(new)
            b = next((b for b in rows if b["id"] == bid), None)
            if b is None:
                raise InputError("That band no longer exists.", "band")
            b["on"] = bool(on)
            self._show(new, rows, new["band"]["id"])
            self._commit(new)

    def bands(self) -> list[Band]:
        """The bands that are switched on, the current one first."""
        with self._lock:
            s = self.state
        out = []
        for k, b in enumerate(self._records(s)):
            if b["on"]:
                m = get_model(b["model"])
                out.append(Band(
                    b["id"], b["name"] or f"Band {k + 1}", m, b["te"],
                    {st: np.array([b["constants"][st][c.name] for c in m.constants], float) for st in STATES},
                    s["params"] | b["params"], b["vary"], b["assignments"], b["weight"], b["energy"],
                    b["species"], b["share"]))
        return sorted(out, key=lambda b: b.id != s["band"]["id"])

    def _fitted_bands(self):
        out = self.bands()
        if not self._state["band"]["on"]:
            raise InputError("The selected band is switched off.", "band")
        return out

    def band_list(self) -> list[dict]:
        """All bands in order: id, title, whether it is on, and what tells them apart. `share` has the
        ids of the bands with the same ground and excited state."""
        with self._lock:
            rows = self._records(self._state)
            return [{"id": b["id"], "title": self.band_title(b["id"]), "name": b["name"], "on": b["on"],
                     "model": b["model"], "te": b["te"], "assigned": len(b["assignments"]),
                     "share": {st: [x["id"] for x in rows if x is not b and b["share"][st]
                                    and x["share"][st] == b["share"][st]] for st in STATES}} for b in rows]

    def band_title(self, bid: str) -> str:
        """The name of a band, or "Band 2" if it has none."""
        k, b = next((k, b) for k, b in enumerate(self._records(self._state)) if b["id"] == bid)
        return b["name"] or f"Band {k + 1}"

    def _join(self, new, st, other):
        """Let the current band of `new` take over and share the state `st` of the band `other`."""
        rows = self._records(new)
        now = next(b for b in rows if b["id"] == new["band"]["id"])
        b = next((b for b in rows if b["id"] == other), None)
        if b is None or b is now:
            raise InputError("That band no longer exists.", f"band.share.{st}")
        if b["model"] != now["model"]:
            raise InputError("Only bands of the same model can share a state.", f"band.share.{st}")
        if not b["share"][st]:
            b["share"] = b["share"] | {st: self._new_name("s", {x["share"][y] for x in rows for y in STATES})}
        now["share"] = now["share"] | {st: b["share"][st]}
        self._give(b, now, st)
        self._show(new, rows, now["id"])

    def _set_band(self, new, value):
        if not isinstance(value, dict):
            raise InputError("Expected an object.", "band")
        for k, v in value.items():
            if k == "name":
                new["band"]["name"] = str(v)[:80]
            elif k == "on":
                new["band"]["on"] = bool(v)
            elif k in BAND_NUMBERS:
                v = _number(v, f"band.{k}", *BAND_NUMBERS[k][1:])
                new["band"][k] = int(round(v)) if k == "species" else v
            elif k == "share" and isinstance(v, dict) and set(v) <= set(STATES):
                for st, other in v.items():         # the id of another band, or nothing
                    if other:
                        self._join(new, st, other)
                    else:
                        new["band"]["share"] = new["band"]["share"] | {st: ""}
            else:
                raise InputError("Unknown setting.", f"band.{k}")

    def _set_fit_options(self, new, value):
        """Check and apply a partial set of fit options (see FIT_OPTIONS)."""
        if not isinstance(value, dict):
            raise InputError("Expected an object.", "fit_options")
        o = new["fit_options"]
        rows = {b["id"]: b for b in self._records(new)}

        def where(k):
            return f"fit_options.{k}"

        def key(v, field):
            """A constant as [state, name, band id]; the band defaults to the current one."""
            if not isinstance(v, list) or len(v) not in (2, 3) or not all(isinstance(x, str) for x in v):
                raise InputError("Name a constant as [state, name, band].", field)
            state, name, bid = (*v, new["band"]["id"])[:3]
            b = rows.get(bid)
            if b is None:
                raise InputError("That band no longer exists.", field)
            if (state, name) != ("te", "te"):
                kinds = {c.name: c.kind for c in get_model(b["model"]).constants}
                if state not in STATES or kinds.get(name) not in FITTABLE:
                    raise InputError(f"{name} {state} is not a constant that can be fitted.", field)
            return [state, name, bid]

        def rules(v, field, make):
            if not isinstance(v, list) or len(v) > MAX_RULES or not all(isinstance(r, dict) for r in v):
                raise InputError(f"Expected a list of at most {MAX_RULES} entries.", field)
            return [make(r) for r in v]

        for k, v in value.items():
            if k == "default_uncertainty":
                o[k] = None if v is None else _number(v, where(k), 1e-15, 1e15)
            elif k in ("scale_errors", "merge_blends"):
                if not isinstance(v, bool):
                    raise InputError("Expected true or false.", where(k))
                o[k] = v
            elif k == "robust":
                if v not in ROBUST:
                    raise InputError("Choose none, Huber, bisquare or Watson.", where(k))
                o[k] = v
            elif k == "robust_tuning":
                o[k] = None if v is None else _number(v, where(k), 1e-3, 1e3)
            elif k == "outlier_threshold":
                o[k] = _number(v, where(k), 0.5, 1e6)
            elif k == "differences":
                if v not in ("none", *STATES):
                    raise InputError("Choose none, ground or excited.", where(k))
                o[k] = v
            elif k == "method":
                if v not in ("lm", "gauss-newton"):
                    raise InputError("The method must be lm or gauss-newton.", where(k))
                o[k] = v
            elif k == "max_iterations":
                v = _number(v, where(k), 1, 10000)
                if v != int(v):
                    raise InputError("This must be a whole number.", where(k))
                o[k] = int(v)
            elif k == "calibrate":
                if not isinstance(v, dict) or len(v) > 200:
                    raise InputError("Expected an object.", where(k))
                for d, how in v.items():
                    if not isinstance(d, str) or len(d) > 40 or how not in CALIBRATE:
                        raise InputError("Calibrate a data set by none, offset, scale or both.", where(k))
                o[k] = {d: how for d, how in v.items() if how != "none"}
            elif k == "constraints":
                def make(r, f=where(k)):
                    if set(r) - {"param", "source", "factor", "offset"}:
                        raise InputError("A constraint has param, source, factor and offset.", f)
                    c = {"param": key(r.get("param"), f), "source": key(r.get("source"), f),
                         "factor": _number(r.get("factor", 1.0), f),
                         "offset": _number(r.get("offset", 0.0), f)}
                    if c["param"] == c["source"]:
                        raise InputError("A constant cannot depend on itself.", f)
                    return c
                o[k] = rules(v, where(k), make)
                targets = [tuple(c["param"]) for c in o[k]]
                if len(set(targets)) < len(targets):
                    raise InputError("A constant has two constraints.", where(k))
            elif k == "priors":
                def make(r, f=where(k)):
                    if set(r) - {"param", "value", "uncertainty"}:
                        raise InputError("A prior has param, value and uncertainty.", f)
                    return {"param": key(r.get("param"), f), "value": _number(r.get("value"), f),
                            "uncertainty": _number(r.get("uncertainty"), f, 1e-300, 1e30)}
                o[k] = rules(v, where(k), make)
            else:
                raise InputError("Unknown setting.", where(k))

    def undo(self):
        with self._lock:
            if self._undo:
                self._redo.append(self._state)
                self._state = self._undo.pop()
                self._merge = None
                self._convert_data()
                self.revision += 1

    def redo(self):
        with self._lock:
            if self._redo:
                self._undo.append(self._state)
                self._state = self._redo.pop()
                self._merge = None
                self._convert_data()
                self.revision += 1

    def update(self, patch: dict, *, merge: str | None = None) -> None:
        """Apply a partial state, e.g. ``{"constants": {"ground": {"A": 5.1}}}``.

        Everything is validated first: a bad value raises InputError and changes nothing.
        Changing `units` converts Te, constants, widths, assignments and measured data. Assignments are
        edited with :meth:`assign` and friends, not here. Consecutive updates with the same
        `merge` token, such as a slider being dragged, become a single undo step.
        """
        if not isinstance(patch, dict):
            raise InputError("Expected an object.")
        with self._lock:
            new = copy.deepcopy(self._state)
            patch = dict(patch)
            if "model" in patch:
                name = patch.pop("model")
                if name != new["model"]:
                    new = self._other_model(new, name)
            if "units" in patch:
                self._convert(new, patch.pop("units"))
            names = {c.name: c for c in get_model(new["model"]).constants}
            for key, value in patch.items():
                if key == "te":
                    new["te"] = _number(value, "te")
                elif key == "title":
                    new["title"] = str(value)[:200]
                elif key == "mode":
                    if value not in ("electronic", "rotational"):
                        raise InputError("Mode must be electronic or rotational.", "mode")
                    new["mode"] = value
                elif key == "band":
                    self._set_band(new, value)
                elif key == "fit_options":
                    self._set_fit_options(new, value)
                elif key in ("constants", "vary", "params") and not isinstance(value, dict):
                    raise InputError("Expected an object.", key)
                elif key == "params":
                    for k, v in value.items():
                        if k not in PARAMETERS:
                            raise InputError("Unknown parameter.", f"params.{k}")
                        v = _number(v, f"params.{k}", *PARAMETERS[k][1:])
                        new["params"][k] = int(round(v)) if k == "jmax" else v
                    if not any(new["params"][k] for k in SPIN):
                        raise InputError("At least one nuclear-spin weight must be greater than 0.",
                                         next((f"params.{k}" for k in SPIN if k in value),
                                              "params.spin_1"))
                    if not new["params"]["doppler"] + min(b["params"]["lorentz"]
                                                          for b in self._records(new)) > 1e-15:
                        raise InputError("At least one line width must be greater than 0.",
                                         next((f"params.{k}" for k in _WIDTHS if k in value),
                                              "params.doppler"))
                elif key == "constants":
                    for st, vals in value.items():
                        if st not in STATES or not isinstance(vals, dict):
                            raise InputError("Unknown state.", f"constants.{st}")
                        for k, v in vals.items():
                            if k not in names:
                                raise InputError("Unknown constant.", f"constants.{st}.{k}")
                            c = names[k]
                            v = _number(v, f"constants.{st}.{k}", c.lo, c.hi)
                            if c.kind == "count" and v != int(v):
                                raise InputError("This must be a whole number.",
                                                 f"constants.{st}.{k}")
                            new["constants"][st][k] = int(v) if c.kind == "count" else v
                elif key == "vary":
                    for st, vals in value.items():
                        if st == "te":
                            new["vary"]["te"] = bool(vals)
                        elif st in STATES and isinstance(vals, list) and \
                                all(isinstance(v, str) and v in names
                                    and names[v].kind in FITTABLE for v in vals):
                            new["vary"][st] = [c.name for c in get_model(new["model"]).constants
                                               if c.name in vals]
                        else:
                            raise InputError("Unknown constant.", f"vary.{st}")
                else:
                    raise InputError("Unknown setting.", key)
            self._commit(new, merge)

    @classmethod
    def _other_model(cls, s, name):
        try:
            fresh = cls._default(name)
        except (TypeError, ValueError) as e:
            raise InputError(str(e), "model") from None
        return cls._switch(s, fresh)

    @classmethod
    def _switch(cls, old, fresh):
        """`fresh` with everything from `old` that the two models share. Assignments are
        dropped, because they name levels of the old model."""
        cls._convert(fresh, old["units"])
        for st in STATES:
            fresh["constants"][st] |= {k: v for k, v in old["constants"][st].items()
                                       if k in fresh["constants"][st]}
            fresh["vary"][st] = [k for k in old["vary"][st] if k in fresh["constants"][st]]
        fresh["vary"]["te"] = old["vary"]["te"]
        fresh |= {k: copy.deepcopy(old[k]) for k in ("title", "mode", "te", "params", "band", "bands",
                                                     "data", "current_data", "fit_options")}
        fresh["band"]["share"] = dict.fromkeys(STATES, "")
        # Constraints and priors on constants that the new model of this band does not have go.
        now, names = fresh["band"]["id"], {c.name for c in get_model(fresh["model"]).constants}

        def known(key):
            return key[2] != now or key[0] == "te" or key[1] in names
        o = fresh["fit_options"]
        o["constraints"] = [c for c in o["constraints"] if known(c["param"]) and known(c["source"])]
        o["priors"] = [c for c in o["priors"] if known(c["param"])]
        classes = [getattr(get_model(s["model"]), "spin_classes", ()) for s in (old, fresh)]
        if classes[0] != classes[1]:        # the weights mean something else now
            fresh["params"] |= dict.fromkeys(SPIN, 1.0)
            defaults = getattr(get_model(fresh["model"]), "default_spin_weights", ())
            fresh["params"] |= {k: float(w) for k, w in zip(SPIN, defaults)}
        return fresh

    @staticmethod
    def _convert(s, units):
        if not isinstance(units, str) or units not in U.PER_WAVENUMBER:
            raise InputError("Units must be cm-1, MHz or GHz.", "units")
        f = U.PER_WAVENUMBER[units] / U.PER_WAVENUMBER[s["units"]]
        s["units"] = units

        def scale(v):
            return tidy(v * f)
        s["params"]["doppler"] = scale(s["params"]["doppler"])
        s["band"]["energy"] = scale(s["band"]["energy"])
        for e in s["data"]:
            e["shift"] = scale(e["shift"])
        o = s["fit_options"]
        if o["default_uncertainty"] is not None:
            o["default_uncertainty"] = scale(o["default_uncertainty"])
        models = {b["id"]: b["model"] for b in s["bands"] if "model" in b} | {s["band"]["id"]: s["model"]}

        def energy(key):
            """Whether the constant [state, name, band] scales with the units ("parameter" ones do not)."""
            state, name, bid = key
            if state == "te" or bid not in models:
                return True
            return next((c.kind for c in get_model(models[bid]).constants if c.name == name), "energy") == "energy"
        for c in o["constraints"]:          # param = factor * source + offset
            p, q = energy(c["param"]), energy(c["source"])
            c["factor"] = c["factor"] if p == q else tidy(c["factor"] * f) if p else tidy(c["factor"] / f)
            c["offset"] = scale(c["offset"]) if p else c["offset"]
        for c in o["priors"]:
            if energy(c["param"]):
                c["value"], c["uncertainty"] = scale(c["value"]), scale(c["uncertainty"])
        for b in (s, *(b for b in s["bands"] if "model" in b)):
            b["te"] = scale(b["te"])
            for st in STATES:
                for c in get_model(b["model"]).constants:
                    if c.kind == "energy":
                        b["constants"][st][c.name] = scale(b["constants"][st][c.name])
            for k in _LORENTZ:
                b["params"][k] = scale(b["params"][k])
            for a in b["assignments"]:
                a["observed"] = scale(a["observed"])
                if a.get("uncertainty") is not None:
                    a["uncertainty"] = scale(a["uncertainty"])
            if b is not s:
                b["energy"] = scale(b["energy"])

    # ---- simulation ------------------------------------------------------------------

    def constants(self, state: str) -> np.ndarray:
        c = self._state["constants"][state]
        return np.array([c[k.name] for k in self.model.constants])

    def _solve(self, place, model, constants, jmax) -> Levels:
        """Levels of one state; moving Te or the temperature does not need new ones, and neither do
        two bands with a common state."""
        key = (model, jmax, constants.tobytes())
        levels = next((v for k, v in self._levels.values() if k == key), None)
        if levels is None:
            levels = model.levels(constants, jmax)
        self._levels = self._levels | {place: (key, levels)}
        return levels

    def _compute(self, s, b) -> Result:
        """Levels and lines of the band `b` by itself, with neither its weight nor saturation."""
        p = s["params"] | b["params"]
        units, jmax, rot = s["units"], p["jmax"], s["mode"] == "rotational"
        key = json.dumps([units, rot, b["model"], b["te"], b["constants"],
                          {k: v for k, v in p.items() if k not in ("doppler", "saturation", *_LORENTZ)}])
        if self._cache.get(b["id"], (None,))[0] == key:
            return self._cache[b["id"]][1]
        m = get_model(b["model"])
        ground, excited = (np.array([b["constants"][st][c.name] for c in m.constants]) for st in STATES)
        excited = None if rot else excited
        origin = 0.0 if rot else b["te"]
        dipole = p["mu_a"], p["mu_b"], p["mu_c"]
        if hasattr(m, "dipole"):
            dipole = m.dipole(dipole, ground, ground if rot else excited)
        weights = spin_weights(m, p)

        def compute():
            check_room([(m, [ground] if rot else [ground, excited])], jmax)
            lower = self._solve((b["id"], "ground"), m, ground, jmax)
            upper = lower if rot else self._solve((b["id"], "excited"), m, excited, jmax)
            spin = None if weights is None else weights[m.spin_class(lower)]
            lines = line_list(m, lower, upper, origin=origin, temperature=p["temperature"],
                              units=units, dipole=dipole, cutoff=p["cutoff"], spin=spin)
            warn = []
            t = 0.0 if getattr(m, "complete", False) else truncation(
                lower, p["temperature"], units, 1.0 if spin is None else spin)
            if t > 1e-3:
                warn.append(f"J max is too low: {t:.1%} of the population is in the highest "
                            "J. Lines are missing and intensities are too high.")
            if not len(lines):
                warn.append("No lines. Check the dipole components, Te and the cutoff.")
            return Result(lower, upper, lines, warn)

        # Every input of compute() must be in this list.
        res = cache.default().call(
            "simulate", [units, rot, origin, ground, excited, jmax, p["temperature"],
                         dipole, p["cutoff"], weights],
            compute, cache.encode_simulation, cache.decode_simulation, code=[m],
            group=(id(self), b["id"]))
        known = {x["id"] for x in s["bands"]}
        self._cache = {k: v for k, v in self._cache.items() if k in known} | {b["id"]: (key, res)}
        self._levels = {k: v for k, v in self._levels.items() if k[0] in known}
        return res

    def spectrum(self, bands=None) -> Spectrum:
        """The lines of all bands that are switched on, with their weights, widths and saturation.
        With `bands`, a collection of band ids, only the lines of those bands."""
        with self._lock:
            r = self._mix()[0]
        if not bands:
            return r
        keep = [k for k, (bid, _) in enumerate(r.results) if bid in bands]
        if len(keep) == len(r.results):
            return r
        mask = np.isin(r.band, keep)
        return Spectrum(r.freq[mask], r.intensity[mask], r.lorentz[mask] if np.ndim(r.lorentz) else r.lorentz,
                        r.band[mask], r.index[mask], r.results)

    def simulate(self) -> Result:
        """Levels and lines of the current band, from the cache if they are known. Its intensities are
        those in the spectrum of all bands."""
        with self._lock:
            return self._mix()[1]

    def _mix(self):
        s = self._state
        now, units, T = s["band"]["id"], s["units"], s["params"]["temperature"]
        key = json.dumps([s[k] for k in ("units", "mode", "params", "band", "te", "model", "constants")] + [
            {k: v for k, v in b.items() if k not in ("assignments", "vary", "name", "share")} for b in s["bands"]])
        if self._mixed[0] == key:
            return self._mixed[1]
        used = [b for b in self._records(s) if b["on"] or b["id"] == now]
        shapes, parts, results = [], [], [self._compute(s, b) for b in used]
        for b, r in zip(used, results):
            p, m = s["params"] | b["params"], get_model(b["model"])
            w = spin_weights(m, p)
            spin = None if w is None else w[m.spin_class(r.lower)]
            shapes.append(line_shapes(r.lines, r.lower, r.upper, temperature=T, units=units, spin=spin,
                                      saturation=p["saturation"], **{k: p[k] for k in _LORENTZ}))
            if len(used) > 1:
                same = json.dumps([b["model"], b["constants"]["ground"], b["energy"], w if w is None else w.tolist()])
                parts.append((b["weight"], b["energy"] / U.kt(T, units), b["species"],
                              log_partition(r.lower, T, units, spin), same))
        factors = [float(f) for f in mix(parts)] if parts else [used[0]["weight"]]
        for k, (f, (y, _)) in enumerate(zip(factors, shapes)):
            L = results[k].lines
            if y is not L.intensity or f != 1:
                results[k] = dataclasses.replace(results[k], lines=LineList(L.freq, y * f, L.lower, L.upper))
        current = next(r for b, r in zip(used, results) if b["id"] == now)

        shown = [k for k, b in enumerate(used) if b["on"]]
        lists, widths = [results[k].lines for k in shown], [shapes[k][1] for k in shown]

        def join(arrays, dtype=float):
            return np.concatenate([np.empty(0, dtype), *arrays])
        freq = join([L.freq for L in lists])
        order = np.argsort(freq, kind="stable") if len(lists) > 1 else slice(None)
        if len(lists) and not any(map(np.ndim, widths)) and len(set(widths)) == 1:
            width = widths[0]
        else:
            width = join([np.broadcast_to(w, len(L)) for w, L in zip(widths, lists)])[order]
        together = Spectrum(
            freq[order], join([L.intensity for L in lists])[order], width,
            join([np.full(len(L), k, np.int32) for k, L in enumerate(lists)], np.int32)[order],
            join([np.arange(len(L), dtype=np.int32) for L in lists], np.int32)[order],
            [(used[k]["id"], results[k]) for k in shown])
        self._mixed = (key, (together, current))
        return self._mixed[1]

    def profile(self, lo: float, hi: float, points: int = 2000):
        """Exact simulated absorption on `points` evenly spaced frequencies."""
        with self._lock:
            doppler, r = self._state["params"]["doppler"], self.spectrum()
        points = int(points)
        if not 2 <= points <= MAX_GRID or not hi > lo:
            raise InputError("The range needs hi > lo and 2 to 4,000,000 points.")
        y = P.synthesize(lo, (hi - lo) / (points - 1), points, r.freq, r.intensity, doppler, r.lorentz)
        return np.linspace(lo, hi, points), y

    def trace(self, lo: float, hi: float, bins: int = 1500, bands=None):
        """(min, max) per pixel column. Oversampled so no narrow line falls between pixels.
        `bands` limits it to some bands, as in :meth:`spectrum`."""
        with self._lock:
            g, r = self._state["params"]["doppler"], self.spectrum(bands)
        if not 2 <= bins <= MAX_GRID or not hi > lo:
            raise InputError("The range needs hi > lo and at least 2 columns.")
        if not len(r):
            return np.zeros(bins), np.zeros(bins)
        w, each = r.lorentz, np.ndim(r.lorentz) > 0
        least = P.hwhm(g, float(w.min()) if each else w)
        want = math.ceil(min((hi - lo) / bins / (least / 4), MAX_GRID))
        over = min(max(1, want), max(1, MAX_GRID // bins))
        n = bins * over
        y = P.synthesize(lo, (hi - lo) / (n - 1), n, r.freq, r.intensity, g, w)
        bottom, top = (y, y) if over == 1 else P.decimate(y, bins)
        if want > over:             # grid still too coarse: add each line's own peak height
            a, b = np.searchsorted(r.freq, [lo, hi])
            at = ((r.freq[a:b] - lo) / (hi - lo) * bins).astype(int)
            top = top.copy()
            np.maximum.at(top, np.minimum(at, bins - 1),
                          r.intensity[a:b] * P.peak_height(g, w[a:b] if each else w))
        return bottom, top

    # ---- data ------------------------------------------------------------------------
    # Each loaded spectrum has an entry in the state's "data" list: its id, the name shown on its
    # tab, the name of the file, the unit its x was read in, and the settings in DATA_NUMBERS,
    # "fit" (used in fits) and "bands" (ids of the bands it is compared with; empty: all).
    # Loading is not an undo step, as before: a new entry is added to every state in the history.
    # Removing, renaming and changing settings are undo steps.

    @property
    def datasets(self) -> list:
        """The loaded spectra in the order of their tabs, as plots and fits see them: with their
        present names, x_scale * (x + shift), and y * scale + offset."""
        with self._lock:
            out, made = [], {}
            for e in self._state["data"]:
                d = self._store[e["id"]]
                key = (e["name"], *(e[k] for k in DATA_NUMBERS))
                got = self._shown.get(e["id"])
                if got is None or got[0] != key or got[2] is not d:
                    x = d.x + e["shift"] if e["shift"] else d.x
                    x = x * e["x_scale"] if e["x_scale"] != 1 else x
                    y = d.y * e["scale"] + e["offset"] if (e["scale"], e["offset"]) != (1, 0) else d.y
                    shown = d if x is d.x and y is d.y and e["name"] == d.name else \
                        dataclasses.replace(d, name=e["name"], x=x, y=y)
                    got = key, shown, d
                made[e["id"]] = got
                out.append(got[1])
            self._shown = made
            return out

    def data_list(self) -> list[dict]:
        """Every loaded spectrum as shown, with its settings: id, name, file, n, x_min, x_max,
        skipped, x_unit, read_as, shift, scale, offset, fit, bands, current."""
        with self._lock:
            now = self.current_data
            return [{"id": d.id, "name": d.name, "file": e["file"], "n": len(d.x),
                     "x_min": float(d.x[0]) if len(d.x) else None,
                     "x_max": float(d.x[-1]) if len(d.x) else None,
                     "skipped": d.skipped, "x_unit": d.x_unit, "read_as": e["read_as"],
                     **{k: e[k] for k in (*DATA_NUMBERS, "fit", "bands")}, "current": d.id == now}
                    for e, d in zip(self._state["data"], self.datasets)]

    @property
    def current_data(self) -> str | None:
        """Id of the spectrum shown with the simulation and used by fits by default."""
        with self._lock:
            ids = [e["id"] for e in self._state["data"]]
            now = self._state["current_data"]
            return now if now in ids else ids[0] if ids else None

    def _entry(self, s, dataset_id):
        e = next((e for e in s["data"] if e["id"] == dataset_id), None)
        if e is None:
            raise InputError("That data set is no longer loaded.", "data")
        return e

    @staticmethod
    def _new_entry(d, read_as) -> dict:
        return {"id": d.id, "name": d.name, "file": d.name, "read_as": read_as,
                **{k: v[0] for k, v in DATA_NUMBERS.items()}, "fit": True, "bands": []}

    def load_data(self, source, *, name: str | None = None, x_unit: str = "native"):
        """Add a measured spectrum from a path, text/bytes, or an (x, y) pair, and show it.

        `x_unit` is "native" (the session units), "nm", or "cm-1", "MHz" or "GHz"."""
        from .data import load
        with self._lock:
            d = load(source, name=name, x_unit=x_unit, units=self._state["units"])
            self._add_loaded(d, self._state["units"] if x_unit == "native" else x_unit)
            return d

    def add_dataset(self, d, read_as: str | None = None):
        """Add a :class:`specnu.data.Dataset` whose x is in the session units, and show it."""
        with self._lock:
            self._add_loaded(d, read_as or ("nm" if d.x_unit == "nm" else self._state["units"]))
            return d

    def _add_loaded(self, d, read_as):
        e = self._new_entry(d, read_as)
        self._store = self._store | {d.id: d}
        self._state = self._state | {"data": [*self._state["data"], e], "current_data": d.id}
        self._undo = [s | {"data": [*s["data"], e]} for s in self._undo]
        self._redo = [s | {"data": [*s["data"], e]} for s in self._redo]
        self._merge = None
        self.revision += 1

    def remove_data(self, dataset_id: str):
        """Remove a measured spectrum. Undo brings it back."""
        with self._lock:
            new = copy.deepcopy(self._state)
            self._entry(new, dataset_id)
            ids = [e["id"] for e in new["data"]]
            if self.current_data == dataset_id:
                at = ids.index(dataset_id)
                new["current_data"] = ids[at + 1] if at + 1 < len(ids) else ids[at - 1] if at else ""
            new["data"] = [e for e in new["data"] if e["id"] != dataset_id]
            self._commit(new)

    def select_data(self, dataset_id: str) -> None:
        """Show this spectrum with the simulation, and use it in fits by default. Not an undo step."""
        with self._lock:
            self._entry(self._state, dataset_id)
            if dataset_id != self._state["current_data"]:
                self._state = self._state | {"current_data": dataset_id}
                self._merge = None
                self.revision += 1

    def edit_data(self, dataset_id: str, settings: dict, *, merge: str | None = None) -> None:
        """Rename a spectrum or change its settings, e.g. ``{"name": "scan 2", "shift": 0.01}``.

        Keys: name, shift, scale, offset (see DATA_NUMBERS), fit (true or false) and bands (ids
        of the bands to compare it with; an empty list means all). One undo step; updates with
        the same `merge` token are one step together."""
        if not isinstance(settings, dict):
            raise InputError("Expected an object.", "data")
        with self._lock:
            new = copy.deepcopy(self._state)
            self._entry(new, dataset_id).update(self._data_settings(new, settings))
            self._commit(new, merge)

    def _data_settings(self, s, settings) -> dict:
        """Checked settings of a data set."""
        out = {}
        for k, v in settings.items():
            if k == "name":
                if not isinstance(v, str):
                    raise InputError("Enter a name.", "data.name")
                v = " ".join(re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", v).split())
                if not v:
                    raise InputError("Enter a name.", "data.name")
                if len(v) > MAX_NAME:
                    raise InputError(f"Enter at most {MAX_NAME} characters.", "data.name")
                out[k] = v
            elif k in DATA_NUMBERS:
                v = _number(v, f"data.{k}", *DATA_NUMBERS[k][1:])
                if k == "scale" and v == 0:
                    raise InputError("Enter a number other than 0.", "data.scale")
                out[k] = v
            elif k == "fit":
                if not isinstance(v, bool):
                    raise InputError("Expected true or false.", "data.fit")
                out[k] = v
            elif k == "bands":
                ids = [b["id"] for b in s["bands"]]
                if not isinstance(v, list) or not all(isinstance(b, str) for b in v):
                    raise InputError("Expected a list of band ids.", "data.bands")
                if unknown := [b for b in v if b not in ids]:
                    raise InputError(f"There is no band {unknown[0]!r}.", "data.bands")
                out[k] = [b for b in ids if b in v]
            else:
                raise InputError("Unknown setting.", f"data.{k}")
        return out

    def compared_bands(self, dataset_id: str | None = None) -> set | None:
        """Ids of the bands a spectrum (the current one by default) is compared with, or None for
        all of them."""
        with self._lock:
            dataset_id = dataset_id or self.current_data
            e = next((e for e in self._state["data"] if e["id"] == dataset_id), None)
            ids = {b["id"] for b in self._state["bands"]}
            chosen = set(e["bands"]) & ids if e else set()
            return chosen if chosen and chosen != ids else None

    # ---- assignments and fitting -------------------------------------------------------

    def _index(self, levels: Levels, qn) -> int:
        hit = np.flatnonzero((levels.qn == np.asarray(qn)).all(1))
        if len(hit) != 1:
            raise InputError(f"There is no level {self.model.format_qn(qn)}. Raise J max.")
        return int(hit[0])

    def _qn(self, qn) -> list[int]:
        try:
            out = [int(x) for x in qn]
        except (TypeError, ValueError, OverflowError):
            out = []
        if len(out) != len(self.model.qn_names):
            raise InputError(f"A level needs the quantum numbers "
                             f"{', '.join(self.model.qn_names)}.", "assignment")
        return out

    def near(self, freq: float, tol: float, limit: int = 20, bands=None) -> list[dict]:
        """Simulated lines within `tol` of `freq`, strongest first; `bands` as in :meth:`spectrum`."""
        with self._lock:
            r = self.spectrum(bands)
            a, b = np.searchsorted(r.freq, [freq - tol, freq + tol])
            idx = a + np.argsort(-r.intensity[a:b], kind="stable")[:limit]
            return [self._line(r, int(i)) for i in idx]

    def line(self, i: int) -> dict:
        """Line `i` of :meth:`spectrum`: position, levels, and the band if there are several."""
        with self._lock:
            return self._line(self.spectrum(), i)

    def _line(self, q, i):
        with self._lock:
            bid, r = q.results[q.band[i]]
            rows = self._records(self._state)
            k = int(q.index[i])
            lo, up = r.lower.qn[r.lines.lower[k]], r.upper.qn[r.lines.upper[k]]
            f = get_model(next(b["model"] for b in rows if b["id"] == bid)).format_qn
            out = {"freq": float(q.freq[i]), "intensity": float(q.intensity[i]),
                   "lower": lo.tolist(), "upper": up.tolist(), "label": f"{f(up)} <- {f(lo)}"}
            return out | ({"band": bid, "band_name": self.band_title(bid)} if len(rows) > 1 else {})

    def assign(self, lower, upper, observed: float, *, snap: float = 0.0,
               weight: float = 1.0, uncertainty: float | None = None) -> dict:
        """Assign a measured frequency to a transition, replacing any earlier value.

        With `snap` > 0 the frequency moves to the highest data point within that distance. The
        assignment remembers the data set shown (its `data`), for a calibration in the line fit.
        """
        observed = _number(observed, "observed")
        weight = _number(weight, "weight", 1e-12, 1e12)
        uncertainty = None if uncertainty is None else _number(uncertainty, "uncertainty", 1e-15, 1e15)
        with self._lock:
            lower, upper = self._qn(lower), self._qn(upper)
            r = self.simulate()
            self._index(r.lower, lower), self._index(r.upper, upper)
            if snap > 0:
                from .data import snap_to_peak
                now = self.current_data
                observed = snap_to_peak([d for d in self.datasets if d.id == now], observed, snap)
            new = copy.deepcopy(self._state)
            new["assignments"] = [a for a in new["assignments"]
                                  if (a["lower"], a["upper"]) != (lower, upper)]
            a = {"id": uuid.uuid4().hex[:8], "lower": lower, "upper": upper,
                 "observed": observed, "weight": weight, "active": True,
                 "uncertainty": uncertainty, "blend": False, "data": self.current_data}
            new["assignments"].append(a)
            self._commit(new)
            return dict(a)

    def update_assignment(self, aid: str, *, active=None, weight=None, observed=None,
                          uncertainty=..., blend=None):
        """Change one assignment. `uncertainty` None means "use the default"; `blend` True lets it
        form one observation with the other assignments marked so at the same position."""
        with self._lock:
            new = copy.deepcopy(self._state)
            a = next((a for a in new["assignments"] if a["id"] == aid), None)
            if a is None:
                raise InputError("That assignment no longer exists.", "assignment")
            if active is not None:
                a["active"] = bool(active)
            if weight is not None:
                a["weight"] = _number(weight, "weight", 1e-12, 1e12)
            if observed is not None:
                a["observed"] = _number(observed, "observed")
            if uncertainty is not ...:
                a["uncertainty"] = None if uncertainty is None else _number(
                    uncertainty, "uncertainty", 1e-15, 1e15)
            if blend is not None:
                if not isinstance(blend, bool):
                    raise InputError("Expected true or false.", "blend")
                a["blend"] = blend
            self._commit(new)

    def remove_assignments(self, ids):
        """Remove the given assignment ids. Undoable."""
        with self._lock:
            new = copy.deepcopy(self._state)
            new["assignments"] = [a for a in new["assignments"] if a["id"] not in set(ids)]
            self._commit(new)

    def assignments(self) -> list[dict]:
        """Assignments with calculated frequency and residual (observed - calculated)."""
        with self._lock:
            r, s, f = self.simulate(), self._state, self.model.format_qn
            origin = 0.0 if s["mode"] == "rotational" else s["te"]
            out = []
            for a in s["assignments"]:
                d = copy.deepcopy(a) | {"label": f"{f(a['upper'])} <- {f(a['lower'])}"}
                try:
                    calc = float(origin + r.upper.energy[self._index(r.upper, a["upper"])]
                                 - r.lower.energy[self._index(r.lower, a["lower"])])
                    d |= {"calc": calc, "residual": a["observed"] - calc}
                except InputError:              # J max was lowered since
                    d |= {"calc": None, "residual": None}
                out.append(d)
            return out

    def varied(self) -> list[tuple]:
        """Fitted parameters as (state, name); the origin is ('te', 'te'). Those of the other bands
        that are switched on follow as (state, name, band id). A shared state appears once."""
        with self._lock:
            rot, now, bands = self._state["mode"] == "rotational", self._state["band"]["id"], self.bands()
        out = []
        for b in bands:
            keys = [("ground", n) for n in b.vary["ground"]]
            if not rot:
                keys += [("excited", n) for n in b.vary["excited"]] + ([("te", "te")] if b.vary["te"] else [])
            out += [k if (o := owner(bands, b, k[0])) == now else (*k, o) for k in keys]
        return list(dict.fromkeys(out))

    def fit_readiness(self) -> dict:
        if not self._state["band"]["on"]:
            return {"n_active": 0, "n_vary": 0, "ready": False,
                    "reason": "The selected band is switched off."}
        n = sum(a["active"] for b in self.bands() for a in b.assignments)
        only = self._state["fit_options"]["differences"]
        p = len([k for k in self.varied() if only in ("none", k[0])])
        reason = ("Tick at least one constant to fit." if not p else
                  f"Assign at least {p + 1 - n} more line{'s' * (p + 1 - n > 1)}." if n <= p
                  else "")
        return {"n_active": n, "n_vary": p, "ready": not reason, "reason": reason}

    def _fit_arguments(self, tracking="auto"):
        """(model, keyword arguments of :func:`specnu.fit.fit_lines`) for the line fit of the
        present state, with the fit options. Raises InputError if the fit cannot run."""
        with self._lock:
            ready = self.fit_readiness()
            if not ready["ready"]:
                raise InputError(ready["reason"], "fit")
            s, varied, bands = self.state, self.varied(), self._fitted_bands()
            loaded = {e["id"] for e in s["data"]}
        o, now, on = s["fit_options"], s["band"]["id"], {b.id for b in bands}

        def key(k):
            return tuple(k[:2]) if k[2] == now else tuple(k)
        # Assignments marked as blends form one observation with the others at the same position.
        def where(a):
            return (a.get("data") or "", a["observed"])
        count = {}
        for b in bands:
            for a in b.assignments:
                if a["active"] and a.get("blend"):
                    count[where(a)] = count.get(where(a), 0) + 1

        def line(a):
            out = {k: a[k] for k in ("id", "lower", "upper", "observed", "weight", "active")}
            if a.get("uncertainty") is not None:
                out["uncertainty"] = a["uncertainty"]
            if a.get("data") in loaded:
                out["data"] = a["data"]
            if a["active"] and a.get("blend") and count[where(a)] > 1:
                out["blend"] = f"{where(a)[0]}@{where(a)[1]!r}"
            return out
        bands = [dataclasses.replace(b, assignments=[line(a) for a in b.assignments]) for b in bands]
        used = {a["data"] for b in bands for a in b.assignments if a["active"] and "data" in a}
        b = bands[0]
        kw = {"mode": s["mode"], "te": b.te, "constants": b.constants, "vary": varied,
              "assignments": [a for a in b.assignments if a["active"]], "bands": bands,
              "tracking": tracking, "scale_errors": o["scale_errors"],
              "default_uncertainty": o["default_uncertainty"], "merge_blends": o["merge_blends"],
              "constraints": [{"param": key(c["param"]), "source": key(c["source"]),
                               "factor": c["factor"], "offset": c["offset"]}
                              for c in o["constraints"] if c["param"][2] in on and c["source"][2] in on],
              "priors": [{"param": key(c["param"]), "value": c["value"], "uncertainty": c["uncertainty"]}
                         for c in o["priors"] if c["param"][2] in on],
              "calibrate": {d: how for d, how in o["calibrate"].items() if d in used} or None,
              "differences": None if o["differences"] == "none" else o["differences"],
              "robust": None if o["robust"] == "none" else o["robust"],
              "robust_tuning": o["robust_tuning"], "outlier_threshold": o["outlier_threshold"],
              "method": o["method"], "max_iterations": o["max_iterations"]}
        return b.model, kw, s

    def _proposal(self, res, s):
        with self._lock:
            self.last_fit = (res, self.revision, s)
            self.fit_record = (res, s["model"], s["band"]["id"])
        return res

    def fit(self, *, tracking="auto", progress=None, cancel=None):
        """Least-squares fit to the active assignments, with the fit options of the state. Returns
        a proposal (a :class:`specnu.fit.FitResult`); nothing changes until :meth:`accept`."""
        from .fit import fit_lines
        model, kw, s = self._fit_arguments(tracking)
        return self._proposal(fit_lines(model, progress=progress, cancel=cancel, **kw), s)

    def reject_outliers(self, *, threshold=None, cancel=None):
        """Fit, switch off the line with the largest |Studentised residual| beyond `threshold`
        (default: the outlier threshold of the fit options), fit again, and so on. Returns a
        proposal; its `rejected` lists the ids that :meth:`accept` switches off."""
        from .fit import reject_outliers
        model, kw, s = self._fit_arguments()
        threshold = kw.pop("outlier_threshold") if threshold is None else _number(
            threshold, "threshold", 0.5, 1e6)
        res, dropped = reject_outliers(model, threshold=threshold, cancel=cancel, **kw)
        res.rejected = dropped
        return self._proposal(res, s)

    def round_constants(self, *, cancel=None) -> dict:
        """Le Roy's sequential rounding of the fitted constants; see
        :func:`specnu.fit.round_and_refit`. Nothing changes; :meth:`apply_values` applies them."""
        from .fit import round_and_refit
        model, kw, _ = self._fit_arguments()
        if kw["calibrate"]:
            raise InputError("Rounding needs a fit without calibration. Set Calibrate to none.",
                             "calibrate")
        kw.pop("calibrate")
        return round_and_refit(model, cancel=cancel, **kw)

    def parameter_tests(self, *, cancel=None) -> dict:
        """Which fitted constants are significant, and which constants of the current band that
        are not fitted would help; see :func:`specnu.fit.parameter_tests`."""
        from .fit import parameter_tests
        model, kw, s = self._fit_arguments()
        fitted = {tuple(k[:2]) for k in kw["vary"] if len(k) == 2}
        fitted |= {tuple(c["param"]) for c in kw["constraints"] if len(c["param"]) == 2}
        states = ("ground",) if s["mode"] == "rotational" else STATES
        states = tuple(st for st in states if kw["differences"] in (None, st))
        candidates = [(st, c.name) for st in states for c in model.constants
                      if c.kind in FITTABLE and (st, c.name) not in fitted]
        if s["mode"] != "rotational" and not kw["differences"] and ("te", "te") not in fitted:
            candidates.insert(0, ("te", "te"))
        return parameter_tests(model, candidates=candidates, cancel=cancel, **kw)

    def term_values(self, state: str | None = None, *, cancel=None):
        """Energies of the upper levels of the current band from its active assignments, each a free
        parameter, with the ticked lower-state constants fitted in the same step. `state` is
        "excited" (default), "ground" or "both"; a rotational spectrum always uses "both". See
        :func:`specnu.termvalues.fit_term_values`."""
        from .termvalues import fit_term_values
        with self._lock:
            s, b = self.state, self._fitted_bands()[0]
        o, rot = s["fit_options"], s["mode"] == "rotational"
        state = "both" if rot else state or "excited"
        lines = [dict(a, blend=a["id"] if a.get("blend") else None) for a in b.assignments if a["active"]]
        other = {"excited": "ground", "ground": "excited"}.get(state)
        vary = [(other, n) for n in b.vary[other]] if other else []
        options = {"cancel": cancel} if vary else {}
        return fit_term_values(b.model, mode=s["mode"], te=b.te, constants=b.constants, assignments=lines,
                               state=state, vary=vary, default_uncertainty=o["default_uncertainty"],
                               scale_errors=o["scale_errors"], **options)

    def multi_start(self, starts: int = 24, bounds=None, *, seed: int = 0, workers=None, cancel=None,
                    progress=None) -> dict:
        """The line fit from random starting points within `bounds` (default: :meth:`profile_bounds` of
        the ticked constants); see :func:`specnu.fit.multi_start`. The session is not changed."""
        from .fit import multi_start
        model, kw, _ = self._fit_arguments()
        if bounds is None:
            tied = {tuple(c["param"]) for c in kw["constraints"]}
            keys = [tuple(k) for k in kw["vary"] if tuple(k) not in tied and kw["differences"] in (None, k[0])]
            bounds = self.profile_bounds(keys)
        return multi_start(model, starts=starts, bounds=bounds, seed=seed, workers=workers, cancel=cancel,
                           progress=progress, **kw)

    def check_derivatives(self) -> list[dict]:
        """The derivatives of the line fit against finite differences; see
        :func:`specnu.fit.check_derivatives`."""
        from .fit import check_derivatives
        model, kw, _ = self._fit_arguments()
        return check_derivatives(model, **kw)

    def predicted_errors(self):
        """(lines, sigma): the lines of the current band (a Result's LineList with the levels) and
        the standard uncertainty of each from the covariance of the latest line fit."""
        from .fit import predict_errors
        with self._lock:
            if self.fit_record is None:
                raise InputError("Fit the assigned lines first.", "fit")
            res, model_name, _ = self.fit_record
            s, r = self.state, self.simulate()
            if model_name != s["model"]:
                raise InputError("The model changed since the fit. Fit again.", "fit")
        if not any(k[2] == s["band"]["id"] for k in res._design["keys"]):
            raise InputError("The latest fit does not include this band. Fit again.", "fit")
        model = get_model(s["model"])
        c = {st: np.array([s["constants"][st][k.name] for k in model.constants], float) for st in STATES}
        lo, up = r.lower.qn[r.lines.lower].tolist(), r.upper.qn[r.lines.upper].tolist()
        try:
            sigma = predict_errors(res, model, constants=c, transitions=list(zip(lo, up)),
                                   band=s["band"]["id"])
        except (KeyError, IndexError, ValueError):
            raise InputError("The latest fit does not include this band. Fit again.", "fit") from None
        return r, sigma

    # ---- line lists ------------------------------------------------------------------

    def import_lin(self, text: str, *, unit: str | None = None) -> dict:
        """Add the assignments of an SPFIT .lin file to the current band, as one undo step.

        The positions are in `unit` (default: the session units). Each level's quantum numbers
        must be the model's, in its order (for example J, Ka, Kc); if the file has more per level,
        the first ones are used. Lines with the same position become blends. An assignment of the
        same transition is replaced. Returns ``{"added", "replaced", "unmatched": [{"line",
        "text"}], "note"}``; nothing is added if no line matches."""
        from .linelists import read_lin
        if not isinstance(text, str) or not text.strip():
            raise InputError("The file is empty.", "file")
        with self._lock:
            s, model = self.state, self.model
            unit = unit or s["units"]
            if unit not in U.PER_WAVENUMBER:
                raise InputError("The unit must be cm-1, MHz or GHz.", "unit")
            f = U.PER_WAVENUMBER[s["units"]] / U.PER_WAVENUMBER[unit]
            names, n = model.qn_names, len(model.qn_names)
            note = ""
            try:
                records = read_lin(text)
                k = len(records[0]["upper"]) if records else n
            except InputError:
                records, k = None, n
            if records is None or k == n:
                records = read_lin(text, n) if records is None else records
            elif k > n:
                note = (f"The file has {k} quantum numbers per level; the first {n} were read as "
                        f"{', '.join(names)}.")
                for r in records:
                    r["upper"], r["lower"] = r["upper"][:n], r["lower"][:n]
            else:
                raise InputError(f"The file has {k} quantum numbers per level, but this model needs "
                                 f"{n} ({', '.join(names)}).", "file")
            r = self.simulate()
            have_lo = {tuple(q) for q in r.lower.qn.tolist()}
            have_up = have_lo if r.upper is r.lower else {tuple(q) for q in r.upper.qn.tolist()}
            fmt, unmatched, made = model.format_qn, [], []
            for i, rec in enumerate(records):
                lo, up = list(rec["lower"]), list(rec["upper"])
                label = f"{fmt(up)} <- {fmt(lo)}"
                if tuple(lo) not in have_lo or tuple(up) not in have_up:
                    missing = "lower" if tuple(lo) not in have_lo else "upper"
                    unmatched.append({"line": rec["line"], "text": f"{label}: no such {missing} level "
                                      f"at J max {s['params']['jmax']}."})
                    continue
                same = any(records[j]["frequency"] == rec["frequency"] for j in (i - 1, i + 1)
                           if 0 <= j < len(records))
                u = rec.get("uncertainty")
                made.append({"id": uuid.uuid4().hex[:8], "lower": lo, "upper": up,
                             "observed": _number(tidy(rec["frequency"] * f), "observed"),
                             "weight": 1.0, "active": True,
                             "uncertainty": _number(tidy(abs(u) * f), "uncertainty", 1e-15, 1e15) if u else None,
                             "blend": same, "data": None})
            if not made:
                raise InputError(f"No line of the file matches a level of this model"
                                 f"{': ' + unmatched[0]['text'] if unmatched else ''}", "file")
            new = copy.deepcopy(self._state)
            pairs = {(tuple(a["lower"]), tuple(a["upper"])) for a in made}
            kept = [a for a in new["assignments"] if (tuple(a["lower"]), tuple(a["upper"])) not in pairs]
            replaced = len(new["assignments"]) - len(kept)
            new["assignments"] = kept + made
            self._commit(new)
            return {"added": len(made) - replaced, "replaced": replaced, "unmatched": unmatched,
                    "note": note}

    def import_par(self, text: str, *, file_units: str = "MHz") -> dict:
        """Take model, constants and ticked constants of the current band from an SPFIT ``.par`` or
        ``.var`` file, as one undo step. State 0 of the file is the lower state; with a second
        state the spectrum is a band between the two, otherwise it is rotational. Constants of a model that
        SPFIT files cannot hold stay at their defaults. Returns ``{"model", "states", "notes"}``."""
        from .spfit import read_par, to_constants
        par = read_par(text)
        n = min(abs(par["options"][0]["nvib"]), 2)
        with self._lock:
            units = self._state["units"]
            first = to_constants(par, units=units, file_units=file_units)
            states = [first] + ([to_constants(par, model=first.model, state=1, units=units,
                                              file_units=file_units)] if n == 2 else [])
            new = copy.deepcopy(self._state)
            if new["model"] != first.model:
                new = self._other_model(new, first.model)
            names = [c.name for c in get_model(first.model).constants]
            for st, got in zip(STATES, states if n == 2 else states * 2):
                new["constants"][st] = {k: tidy(float(v)) for k, v in zip(names, got.constants)}
                new["vary"][st] = list(got.vary) if st == "ground" or n == 2 else []
            if n == 2:
                new["te"] = tidy(states[1].energy - first.energy)
                new["vary"]["te"] = True
            new["mode"] = "electronic" if n == 2 else "rotational"
            self._commit(new)
        return {"model": first.model, "states": n, "notes": [t for x in states for t in x.notes]}

    def export_par(self) -> tuple[str, str]:
        """Texts of an SPFIT ``.par`` file with the constants of the current band (the ticked ones are
        fitted) and of an SPCAT ``.int`` file with its dipole, temperature and partition function."""
        from .spfit import from_constants, from_dipole, write_int, write_par
        with self._lock:
            s, model, r = self._state, self.model, self.simulate()
            rot, p = s["mode"] == "rotational", s["params"]
            c = [np.array([s["constants"][st][k.name] for k in model.constants], float) for st in STATES]
            vary = [(st, n) for st in STATES for n in s["vary"][st]] + ([("te", "te")] if s["vary"]["te"] else [])
            w = spin_weights(model, p)
            if w is not None:
                raise InputError("Nuclear-spin weights are not converted to SPCAT. Set them to 1 and add "
                                 "them to the .int and .par files by hand.", "params.spin_1")
            title = s["title"] or "specnu"
            par = from_constants(s["model"], c[0], None if rot else c[1], te=s["te"], units=s["units"], vary=vary,
                                 title=title, kmax=max(1, min(int(p["jmax"]), 359)))
            q = math.exp(log_partition(r.lower, p["temperature"], s["units"]))
            upper = 0 if rot else 1
            out = {"title": title, "qrot": q, "fend": int(p["jmax"]) + 1, "str0": -20.0, "str1": -20.0,
                   "temp": p["temperature"], "fqlim": 2 * float(r.lines.freq.max(initial=1.0))
                   / U.PER_WAVENUMBER[s["units"]] * U.PER_WAVENUMBER["GHz"],
                   "dipoles": from_dipole((p["mu_a"], p["mu_b"], p["mu_c"]), upper=upper)}
            return write_par(par), write_int(out)

    def line_records(self) -> list[dict]:
        """Every line of the spectrum with what catalogue formats need: ``freq`` (session units),
        ``intensity`` (cm/molecule, as in the spectrum), ``einstein_a`` (s-1), ``elower`` and
        ``eupper`` (cm-1 above the lowest lower level), ``g_upper`` and ``g_lower`` (nuclear-spin
        weight times 2J + 1), ``upper`` and ``lower`` (quantum numbers), their labels, ``band``, and
        ``upper_key`` / ``lower_key``, which are equal for the same level of the same state.

        The Einstein A comes from the band's own intensity (before its weight and saturation):
        A = S 8 pi c nu^2 Q / (g' exp(-E''/kT) (1 - exp(-nu/kT)))."""
        with self._lock:
            s, q = self._state, self.spectrum()
            rows = {b["id"]: b for b in self._records(s)}
            raw = {bid: self._compute(s, rows[bid]) for bid, _ in q.results}
        units, rot = s["units"], s["mode"] == "rotational"
        per_cm, kt = U.PER_WAVENUMBER[units], U.kt(s["params"]["temperature"], units)
        parts = []
        for k, (bid, r) in enumerate(q.results):
            b, lines = rows[bid], raw[bid].lines
            m, p = get_model(b["model"]), s["params"] | b["params"]
            w = spin_weights(m, p)
            gns = np.ones(len(r.lower)) if w is None else np.asarray(w[m.spin_class(r.lower)], float)
            e0 = float(r.lower.energy.min())
            boltz = gns * np.exp(-(r.lower.energy - e0) / kt)
            Q = float(((2 * r.lower.J + 1) * boltz).sum())
            lo, up = lines.lower, lines.upper
            nu = lines.freq
            g_up = gns[lo] * (2 * r.upper.J[up] + 1)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                a = (lines.intensity * 8 * math.pi * U.C_CM * (nu / per_cm) ** 2 * Q
                     / (g_up * np.exp(-(r.lower.energy[lo] - e0) / kt) * -np.expm1(-nu / kt)))
            a = np.where(np.isfinite(a) & (nu > 0), a, 0.0)
            origin = 0.0 if rot else b["te"]
            parts.append((bid, r, m, lo, up, a, gns, e0, origin))
        out = []
        for i, k in zip(q.index.tolist(), q.band.tolist()):
            bid, r, m, lo, up, a, gns, e0, origin = parts[k]
            v, u = int(lo[i]), int(up[i])
            out.append({"freq": float(q.freq[len(out)]), "intensity": float(q.intensity[len(out)]),
                        "einstein_a": float(a[i]),
                        "elower": float((r.lower.energy[v] - e0) / per_cm),
                        "eupper": float((origin + r.upper.energy[u] - e0) / per_cm),
                        "g_upper": float(gns[v] * (2 * r.upper.J[u] + 1)),
                        "g_lower": float(gns[v] * (2 * r.lower.J[v] + 1)),
                        "J_upper": float(r.upper.J[u]), "J_lower": float(r.lower.J[v]),
                        "upper": r.upper.qn[u].tolist(), "lower": r.lower.qn[v].tolist(),
                        "upper_label": m.format_qn(r.upper.qn[u]), "lower_label": m.format_qn(r.lower.qn[v]),
                        "band": bid, "upper_key": (id(r.upper), u), "lower_key": (id(r.lower), v)})
        return out

    # ---- fits to the spectrum itself ---------------------------------------------------

    def _measured(self, data, lo, hi):
        """(x, y, bands) of one data set between lo and hi: by default the current one, or the
        first used in fits. `bands` are the ids of the bands it is compared with, or None."""
        shown, use = self.datasets, {e["id"]: e["fit"] for e in self._state["data"]}
        if not shown:
            raise InputError("Import a measured spectrum first.", "data")
        if data is None:
            now = self.current_data
            d = next((d for d in shown if d.id == now and use[d.id]), None) or \
                next((d for d in shown if use[d.id]), None)
            if d is None:
                raise InputError("No data set is used in fits. Tick Use in fits under Data.", "data")
        else:
            d = next((d for d in shown if d.id == data), None)
            if d is None:
                raise InputError("That data set is no longer loaded.", "data")
            if not use[d.id]:
                raise InputError(f"{d.name} is not used in fits. Tick Use in fits under Data.", "data")
        keep = slice(None if lo is None else int(np.searchsorted(d.x, lo)),
                     None if hi is None else int(np.searchsorted(d.x, hi, "right")))
        if len(d.x[keep]) < 20:
            raise InputError("The chosen range has fewer than 20 measured points.", "range")
        return d.x[keep], d.y[keep], self.compared_bands(d.id)

    def _compared(self, only, keys=None):
        """The bands to fit to a spectrum compared with `only`, and the keys of their parameters."""
        bands = self._fitted_bands()
        if only:
            if bands[0].id not in only:
                raise InputError("The data is not compared with the selected band. Select another "
                                 "band, or tick this one under Data.", "data")
            bands = [b for b in bands if b.id in only]
        if keys is not None:
            ids = {b.id for b in bands}
            keys = [k for k in keys if len(k) < 3 or k[2] in ids]
        return bands, keys

    def profile_bounds(self, keys=None) -> dict:
        """Reasonable bounds for a profile fit around the present values: {(state, name): (lo, hi)}.

        `keys` defaults to the ticked constants and the origin. A third item names another band."""
        with self._lock:
            s, rows = self.state, {b["id"]: b for b in self._records(self.state)}
        units = U.PER_WAVENUMBER[s["units"]]
        out = {}
        for key in keys or self.varied():
            state, name, *other = key
            b = rows.get(other[0] if other else s["band"]["id"])
            if b is None:
                raise InputError("That band no longer exists.", "bounds")
            p, limits = s["params"] | b["params"], (-1e30, 1e30)
            if state == "te":
                v, half = b["te"], max(100 * (p["doppler"] + p["lorentz"]), 2 * units)
            elif state == "band":
                v, limits = b[name], BAND_NUMBERS[name][1:]
                half = 0.5 * abs(v) if v else 100 * units if name == "energy" else 1.0
            elif state == "params":
                v, limits = p[name], PARAMETERS[name][1:]
                small = {"lorentz_j": 0.1 * p["lorentz"], "lorentz_jj": 0.01 * p["lorentz"], "saturation": 1.0}
                half = 0.5 * abs(v) if v else small.get(name) or (
                    1.0 if name.startswith(("mu", "spin")) else 0.01 * units)
            else:
                v = b["constants"][state][name]
                kind = next(c.kind for c in get_model(b["model"]).constants if c.name == name)
                half = 1.0 if kind == "dipole" else 0.1 if kind == "parameter" else \
                    1e-3 * abs(b["constants"][state].get("B", units))
                half = (0.5 if kind == "dipole" else 0.05) * abs(v) if v else half
            step = 10.0 ** (math.floor(math.log10(half)) - 2)           # outwards to short numbers
            lo = math.floor((v - half) / step + 1e-6) * step
            hi = math.ceil((v + half) / step - 1e-6) * step
            out[key] = tidy(max(lo, limits[0])), tidy(min(hi, limits[1]))
        return out

    def fit_profile(self, bounds=None, *, seed=0, loss="sinkhorn", data=None, lo=None, hi=None,
                    progress=None, cancel=None, **options):
        """Fit parameters to the measured spectrum, without assignments. See
        :func:`specnu.profilefit.fit_profile`. Returns a proposal for :meth:`accept`."""
        from .profilefit import fit_profile
        with self._lock:
            x, y, only = self._measured(data, lo, hi)
            s = self.state
            bounds = self.profile_bounds() if bounds is None else dict(bounds)
            bands, keep = self._compared(only, list(bounds))
            bounds = {k: bounds[k] for k in keep}
            if not bounds:
                raise InputError("Choose at least one parameter of the bands compared with this data.",
                                 "bounds")
        b = bands[0]
        res = fit_profile(b.model, x, y, bounds, mode=s["mode"], te=b.te, constants=b.constants,
                          params=b.params, units=s["units"], bands=bands, seed=seed, loss=loss,
                          progress=progress, cancel=cancel, **options)
        with self._lock:
            self.last_fit = (res, self.revision, s)
        return res

    def auto_assign(self, *, tolerance=None, data=None, lo=None, hi=None, vary=None, tracking="auto",
                    progress=None, cancel=None, **options):
        """Assign lines to the peaks of the measured spectrum. See
        :func:`specnu.autoassign.auto_assign`. Returns a proposal for :meth:`accept`."""
        from .autoassign import auto_assign
        with self._lock:
            x, y, only = self._measured(data, lo, hi)
            s = self.state
            bands, vary = self._compared(only, self.varied() if vary is None else list(vary))
        b = bands[0]
        res = auto_assign(b.model, x, y, mode=s["mode"], te=b.te, constants=b.constants, params=b.params,
                          units=s["units"], vary=vary, given=b.assignments, bands=bands, tolerance=tolerance,
                          tracking=tracking, progress=progress, cancel=cancel, **options)
        with self._lock:
            self.last_fit = (res, self.revision, s)
        return res

    @classmethod
    def _inputs(cls, s, lines_only):
        """Everything a fit depends on, whichever band is selected."""
        rows = [{k: v for k, v in b.items() if k != "name" and not (
            lines_only and k in ("params", *BAND_NUMBERS))} for b in cls._records(s)]
        return rows, s["units"], s["mode"], s["fit_options"], None if lines_only else {
            k: v for k, v in s["params"].items() if k not in OWN}, None if lines_only else [
            {k: v for k, v in e.items() if k != "name"} for e in s["data"]]

    def fingerprint(self, lines_only: bool = False) -> str:
        """A short text that changes when anything changes that a fit to the spectrum depends on, or
        with `lines_only` one to the assigned lines."""
        with self._lock:
            text = json.dumps(self._inputs(self._state, lines_only), sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:16]

    def accept(self, result=None):
        """Apply the result of a fit or of the automatic assignment (the latest by default) as one
        undoable edit: the fitted constants, constants set by constraints, a fitted calibration of
        a data set (its shift and position scale, and the observed positions of its assignments),
        new or relabelled assignments, and lines that outlier rejection switched off."""
        with self._lock:
            if self.last_fit is None or (result is not None and result is not self.last_fit[0]):
                raise InputError("There is no fit result to accept.", "fit")
            result, _, before = self.last_fit
            lines_only = hasattr(result, "residuals")

            if self._inputs(before, lines_only) != self._inputs(self._state, lines_only):
                raise InputError("The inputs changed after this fit. Run it again.", "fit")
            new = copy.deepcopy(self._state)
            now = before["band"]["id"]
            fit = getattr(result, "fit", result)            # of an automatic assignment
            params = [p for p in result.params if p["state"] != "calibration"]
            params += getattr(result, "derived", None) or []
            self._apply_params(new, params, now, relabel=getattr(fit, "relabel", {}),
                               added=getattr(result, "assignments", []),
                               rejected=getattr(result, "rejected", ()))
            self._calibrate(new, [p for p in result.params if p["state"] == "calibration"])
            self._commit(new)
            self.last_fit = None

    def apply_values(self, values) -> None:
        """Set constants, e.g. the rounded values of :meth:`round_constants`, as one undo step.
        Each value is ``{"state", "name", "band", "value"}``; the band defaults to the current one."""
        if not isinstance(values, list) or not values:
            raise InputError("Expected a list of values.", "values")
        with self._lock:
            new = copy.deepcopy(self._state)
            now, rows = new["band"]["id"], {b["id"]: b for b in self._records(new)}
            checked = []
            for v in values:
                if not isinstance(v, dict):
                    raise InputError("Expected a list of values.", "values")
                bid = v.get("band") or now
                b = rows.get(bid)
                if b is None:
                    raise InputError("That band no longer exists.", "values")
                state, name = v.get("state"), v.get("name")
                kinds = {c.name: c.kind for c in get_model(b["model"]).constants}
                if (state, name) != ("te", "te") and (state not in STATES or kinds.get(name) not in FITTABLE):
                    raise InputError("Unknown constant.", "values")
                checked.append({"state": state, "name": name, "band": bid,
                                "value": _number(v.get("value"), "values"), "error": None})
            self._apply_params(new, checked, now)
            self._commit(new)

    def _apply_params(self, new, params, now, *, relabel=None, added=(), rejected=()):
        """Put fitted values into the state `new`. `now` is the band that the fit called its own:
        parameters without a "band" belong to it. Errors round the values to sensible digits."""
        relabel, shown = relabel or {}, new["band"]["id"]
        off = {i if isinstance(i, str) else tuple(i) for i in rejected}
        ids = [b["id"] for b in new["bands"]]
        for bid in sorted(ids, key=lambda i: i == shown):   # the present one last: it stays
            self._show(new, self._records(new), bid)
            for p in params:
                if p.get("band", now) != bid:
                    continue
                value = p["value"]
                if p.get("error"):      # digits far below the error mean nothing
                    value = round(value, max(0, 5 - math.floor(math.log10(p["error"]))))
                if p["state"] == "te":
                    new["te"] = value
                elif p["state"] in ("params", "band"):
                    new[p["state"]][p["name"]] = value
                else:
                    new["constants"][p["state"]][p["name"]] = value
            for a in new["assignments"]:
                mine = a["id"] if bid == now else (bid, a["id"])
                a |= relabel.get(mine, {})
                if mine in off:
                    a["active"] = False
            new["assignments"] += [
                {k: v for k, v in a.items() if k != "band"} | {"id": uuid.uuid4().hex[:8], "active": True}
                for a in added if a.get("band", now) == bid]
            self._sync(new)

    def _calibrate(self, new, params):
        """Apply fitted calibrations, corrected = scale * (observed + offset), to the data sets and
        to the observed positions of their assignments. A data set shows x_scale * (x + shift), so
        the new x_scale is scale * x_scale and the new shift is shift + offset / x_scale."""
        found = {}
        for p in params:
            value = p["value"]
            if p.get("error"):
                value = round(value, max(0, 7 - math.floor(math.log10(p["error"]))))
            found.setdefault(p["data"], {"offset": 0.0, "scale": 1.0})[p["name"]] = value
        if not found:
            return
        for e in new["data"]:
            if e["id"] in found:
                c, xs = found[e["id"]], e["x_scale"]
                e["x_scale"] = tidy(c["scale"] * xs)
                e["shift"] = tidy(e["shift"] + c["offset"] / xs)
                if not DATA_NUMBERS["x_scale"][1] <= e["x_scale"] <= DATA_NUMBERS["x_scale"][2]:
                    raise InputError("The fitted scale of the data is out of range.", "calibrate")
        rows = self._records(new)
        for b in rows:
            for a in b["assignments"]:
                c = found.get(a.get("data"))
                if c:
                    a["observed"] = tidy(c["scale"] * (a["observed"] + c["offset"]))
        self._show(new, rows, new["band"]["id"])

    # ---- files -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        with self._lock:
            # Format note: "data" and "current_data" were added after specnu 0.1.0 without a new version
            # number. Older versions ignore them; each data set also carries its present name.
            return {"format": FORMAT, "version": VERSION, **copy.deepcopy(self._state),
                    "datasets": [dataclasses.replace(self._store[e["id"]], name=e["name"]).to_dict()
                                 for e in self._state["data"]]}

    def restore(self, doc: dict) -> None:
        """Replace everything with a project document. Undoable, except that the data of the file
        replaces the data in every step of the history, as if it had always been loaded."""
        if not isinstance(doc, dict) or doc.get("format") != FORMAT:
            raise InputError("This is not a specnu project file.", "file")
        if doc.get("version") != VERSION:
            raise InputError(f"This project needs a different specnu (file version "
                             f"{doc.get('version')!r}, supported {VERSION}).", "file")
        from .data import Dataset
        tmp = Session.__new__(Session)      # validate through the normal setters
        try:
            Session.__init__(tmp, doc["model"])
            if doc["units"] not in U.PER_WAVENUMBER:
                raise InputError("Unknown units in the file.", "file")
            tmp._state["units"] = doc["units"]
            rows = doc.get("bands") or [{"id": "b1"}]
            now = doc.get("band") or {"id": "b1"}
            ids = [str(b["id"])[:40] for b in rows]
            if len(set(ids)) != len(ids) or now["id"] not in ids or len(ids) > MAX_BANDS:
                raise InputError("The file contains invalid bands.", "file")
            common = {k: v for k, v in doc["params"].items() if k not in OWN}
            done = []
            for bid, b in zip(ids, rows):
                one = doc | {"params": {}} | now if bid == now["id"] else b
                own = doc["params"] if bid == now["id"] else common | b["params"]
                tmp._read_band(one, own, bid)
                done += [b for b in self._records(tmp._state) if b["id"] == bid]
                tmp._state["band"]["share"] = dict.fromkeys(STATES, "")
            self._show(tmp._state, done, now["id"])
            tmp.update({"title": doc["title"], "mode": doc["mode"]})
            options = doc.get("fit_options") or {}          # added after specnu 0.1.0
            if not isinstance(options, dict):
                raise InputError("The file contains invalid fit options.", "file")
            try:
                tmp.update({"fit_options": options})
            except InputError as x:
                raise InputError(f"The file contains invalid fit options ({x}).", "file") from None
            self._sync(tmp._state)
            data = [Dataset.from_dict(d) for d in doc["datasets"]]
            if len({d.id for d in data}) != len(data):
                raise InputError("The file contains the same data set twice.", "file")
            entries = self._read_entries(tmp._state, doc.get("data"), data)
            current = doc.get("current_data")
            current = current if current in {e["id"] for e in entries} else ""
        except InputError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise InputError(f"The project file is damaged ({e}).", "file") from None
        with self._lock:
            self._commit(tmp._state | {"data": entries, "current_data": current})
            units = self._state["units"]
            for k, d in enumerate(data):            # an id in use for other numbers gets a new one
                old = self._store.get(d.id)
                if old is not None and not (np.array_equal(old.x, d.x) and np.array_equal(old.y, d.y)):
                    data[k] = dataclasses.replace(d, id=uuid.uuid4().hex[:8])
                    entries[k] = entries[k] | {"id": data[k].id}
                    current = data[k].id if current == d.id else current
            ids = {d.id for d in data}
            self._store = self._store | {d.id: d for d in data}
            self._loaded_x = {k: v for k, v in self._loaded_x.items() if k not in ids}

            def place(s):
                f = U.PER_WAVENUMBER[s["units"]] / U.PER_WAVENUMBER[units]
                return s | {"data": [e | {"shift": tidy(e["shift"] * f)} for e in entries],
                            "current_data": current}
            self._state = place(self._state)
            self._undo, self._redo = [place(s) for s in self._undo], [place(s) for s in self._redo]
            self._prune()
            self.last_fit, self.notes, self.fit_record = None, [], None
            self.revision += 1

    def _read_entries(self, s, given, data) -> list[dict]:
        """Settings of the data sets of a project file, in the order of their tabs. Files from
        before they existed have none: each data set then gets the defaults."""
        if given is None:
            given = []
        by_id, out = {d.id: d for d in data}, []
        if not isinstance(given, list):
            raise InputError("The file contains invalid data settings.", "file")
        for g in given:
            if not isinstance(g, dict) or g.get("id") not in by_id or g["id"] in {e["id"] for e in out}:
                raise InputError("The file contains invalid data settings.", "file")
            d = by_id[g["id"]]
            e = self._new_entry(d, "nm" if d.x_unit == "nm" else s["units"])
            if isinstance(g.get("file"), str) and len(g["file"]) <= 200:
                e["file"] = g["file"]
            if g.get("read_as") in (*U.PER_WAVENUMBER, "nm"):
                e["read_as"] = g["read_as"]
            try:
                e |= self._data_settings(s, {k: g[k] for k in ("name", *DATA_NUMBERS, "fit", "bands")
                                             if k in g})
            except InputError as x:
                raise InputError(f"The file contains invalid data settings ({x}).", "file") from None
            out.append(e)
        seen = {e["id"] for e in out}
        return out + [self._new_entry(d, "nm" if d.x_unit == "nm" else s["units"])
                      for d in data if d.id not in seen]

    def _read_band(self, b, params, bid):
        """Fill the state with the band `b` of a project file."""
        fresh = self._default(b["model"])
        fresh["units"] = self._state["units"]
        fresh["band"]["id"], fresh["bands"] = bid, [{"id": bid}]
        self._state = fresh
        self.update({"constants": b["constants"], "vary": b["vary"], "te": b["te"], "params": params})
        self.update({"band": {k: b[k] for k in ("name", "on", *BAND_NUMBERS) if k in b}})
        share = b.get("share") or {}
        self._state["band"]["share"] = {st: str(share.get(st) or "")[:40] for st in STATES}
        ids = set()
        for a in b["assignments"]:
            q = [[int(x) for x in a[k]] for k in ("lower", "upper")]
            if any(len(x) != len(self.model.qn_names) for x in q) or a["id"] in ids:
                raise InputError("The file contains an invalid assignment.", "file")
            ids.add(a["id"])
            u, data = a.get("uncertainty"), a.get("data")
            self._state["assignments"].append({
                "id": str(a["id"])[:40], "lower": q[0], "upper": q[1],
                "observed": _number(a["observed"], "observed"),
                "weight": _number(a["weight"], "weight", 1e-12, 1e12),
                "active": bool(a["active"]),
                # added after specnu 0.1.0; older files have none of these
                "uncertainty": None if u is None else _number(u, "uncertainty", 1e-15, 1e15),
                "blend": bool(a.get("blend", False)),
                "data": str(data)[:40] if isinstance(data, str) else None})

    def save(self, path) -> None:
        text = json.dumps(self.to_dict(), allow_nan=False)
        path = Path(path)
        part = path.with_name(path.name + ".part")      # never leave a half-written project
        part.write_text(text, encoding="utf-8")
        part.replace(path)

    @classmethod
    def load(cls, path) -> "Session":
        """Open a project, or a SpecView .svw or .asn file; see `notes` after the latter."""
        s, data = cls(), Path(path).read_bytes()
        if s.open_bytes(data, Path(path).name):
            s._undo.clear()
            s._prune()
        return s

    def open_bytes(self, data: bytes, name: str = "") -> bool:
        """Replace everything with the contents of a project or SpecView file."""
        from . import legacy
        if legacy.is_legacy(data, name):
            old, notes = legacy.open_legacy(data)
            self.restore(old.to_dict())
            self.notes = notes
            return True
        try:
            doc = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            raise InputError("This is not a specnu project file.", "file") from None
        self.restore(doc)
        return True


__all__ = ["InputError", "Result", "Session", "SimulationError", "PARAMETERS", "Band", "Spectrum"]
