"""A spectrum being worked on: inputs, data, assignments, undo and cached results.

Used directly from Python and, unchanged, by the web server. All methods are thread-safe.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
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
        self.datasets: list = []            # specnu.data.Dataset
        self.last_fit = None
        self.notes: list[str] = []          # what to check after importing an old file
        self._merge = None                  # token of the latest undo step, if it can grow
        self._cache: dict = {}              # band id -> (key, Result of the band by itself)
        self._mixed = (None, None)          # key, (Spectrum, Result of the current band)
        self._levels: dict = {}             # state -> (key, Levels) last used
        self._state = self._default(model)
        self._data_units = self._state["units"]     # units of every Dataset.x
        self._loaded_x: dict = {}                   # id -> (x, units) before any conversion

    # ---- state -----------------------------------------------------------------------

    @staticmethod
    def _default(name):
        m = get_model(name)
        c = {k.name: k.default for k in m.constants}
        x = c | {k.name: k.excited for k in m.constants if k.excited is not None}
        return {"model": name, "title": "", "units": "cm-1", "mode": "electronic",
                "te": 22500.0, "constants": {"ground": dict(c), "excited": x},
                "vary": {"ground": [], "excited": [], "te": True},
                "params": {k: v[0] for k, v in PARAMETERS.items()}, "assignments": [],
                "band": {"id": "b1", "name": "", "on": True, "share": dict.fromkeys(STATES, "")}
                | {k: v[0] for k, v in BAND_NUMBERS.items()},
                "bands": [{"id": "b1"}]}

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
        self.revision += 1

    def _convert_data(self):
        """Bring measured x into the current units, always from the values first loaded, so
        repeated changes and undo add no rounding. Old Dataset objects are left untouched."""
        units = self._state["units"]
        if units == self._data_units:
            return
        known = {d.id: self._loaded_x.get(d.id, (d.x, self._data_units)) for d in self.datasets}
        self.datasets = [dataclasses.replace(
            d, x=x if u == units else x * (U.PER_WAVENUMBER[units] / U.PER_WAVENUMBER[u]))
            for d in self.datasets for x, u in [known[d.id]]]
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
                                    and names[v].kind == "energy" for v in vals):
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
        fresh |= {k: copy.deepcopy(old[k]) for k in ("title", "mode", "te", "params", "band", "bands")}
        fresh["band"]["share"] = dict.fromkeys(STATES, "")
        classes = [getattr(get_model(s["model"]), "spin_classes", ()) for s in (old, fresh)]
        if classes[0] != classes[1]:        # the weights mean something else now
            fresh["params"] |= dict.fromkeys(SPIN, 1.0)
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
            t = truncation(lower, p["temperature"], units, 1.0 if spin is None else spin)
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

    def spectrum(self) -> Spectrum:
        """The lines of all bands that are switched on, with their weights, widths and saturation."""
        with self._lock:
            return self._mix()[0]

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

    def trace(self, lo: float, hi: float, bins: int = 1500):
        """(min, max) per pixel column. Oversampled so no narrow line falls between pixels."""
        with self._lock:
            g, r = self._state["params"]["doppler"], self.spectrum()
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

    def load_data(self, source, *, name: str | None = None, x_unit: str = "native"):
        """Add a measured spectrum from a path, text/bytes, or an (x, y) pair."""
        from .data import load
        with self._lock:
            d = load(source, name=name, x_unit=x_unit, units=self._state["units"])
            self.datasets.append(d)
            self.revision += 1
            return d

    def remove_data(self, dataset_id: str):
        with self._lock:
            keep = [d for d in self.datasets if d.id != dataset_id]
            if len(keep) == len(self.datasets):
                raise InputError("That data set is no longer loaded.", "data")
            self.datasets = keep
            self.revision += 1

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

    def near(self, freq: float, tol: float, limit: int = 20) -> list[dict]:
        """Simulated lines within `tol` of `freq`, strongest first."""
        r = self.spectrum()
        a, b = np.searchsorted(r.freq, [freq - tol, freq + tol])
        idx = a + np.argsort(-r.intensity[a:b], kind="stable")[:limit]
        return [self.line(int(i)) for i in idx]

    def line(self, i: int) -> dict:
        """Line `i` of :meth:`spectrum`: position, levels, and the band if there are several."""
        with self._lock:
            q = self.spectrum()
            bid, r = q.results[q.band[i]]
            rows = self._records(self._state)
            k = int(q.index[i])
            lo, up = r.lower.qn[r.lines.lower[k]], r.upper.qn[r.lines.upper[k]]
            f = get_model(next(b["model"] for b in rows if b["id"] == bid)).format_qn
            out = {"freq": float(q.freq[i]), "intensity": float(q.intensity[i]),
                   "lower": lo.tolist(), "upper": up.tolist(), "label": f"{f(up)} <- {f(lo)}"}
            return out | ({"band": bid, "band_name": self.band_title(bid)} if len(rows) > 1 else {})

    def assign(self, lower, upper, observed: float, *, snap: float = 0.0,
               weight: float = 1.0) -> dict:
        """Assign a measured frequency to a transition, replacing any earlier value.

        With `snap` > 0 the frequency moves to the highest data point within that distance.
        """
        observed = _number(observed, "observed")
        weight = _number(weight, "weight", 1e-12, 1e12)
        with self._lock:
            lower, upper = self._qn(lower), self._qn(upper)
            r = self.simulate()
            self._index(r.lower, lower), self._index(r.upper, upper)
            if snap > 0:
                from .data import snap_to_peak
                observed = snap_to_peak(self.datasets, observed, snap)
            new = copy.deepcopy(self._state)
            new["assignments"] = [a for a in new["assignments"]
                                  if (a["lower"], a["upper"]) != (lower, upper)]
            a = {"id": uuid.uuid4().hex[:8], "lower": lower, "upper": upper,
                 "observed": observed, "weight": weight, "active": True}
            new["assignments"].append(a)
            self._commit(new)
            return dict(a)

    def update_assignment(self, aid: str, *, active=None, weight=None, observed=None):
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
        p = len(self.varied())
        reason = ("Tick at least one constant to fit." if not p else
                  f"Assign at least {p + 1 - n} more line{'s' * (p + 1 - n > 1)}." if n <= p
                  else "")
        return {"n_active": n, "n_vary": p, "ready": not reason, "reason": reason}

    def fit(self, *, tracking="auto", progress=None, cancel=None):
        """Least-squares fit to the active assignments. Returns a proposal; nothing changes
        until :meth:`accept`."""
        from .fit import fit_lines
        with self._lock:
            ready = self.fit_readiness()
            if not ready["ready"]:
                raise InputError(ready["reason"], "fit")
            s, varied, bands = self.state, self.varied(), self._fitted_bands()
        b = bands[0]
        res = fit_lines(b.model, mode=s["mode"], te=b.te, constants=b.constants, vary=varied,
                        assignments=[a for a in b.assignments if a["active"]], bands=bands,
                        tracking=tracking, progress=progress, cancel=cancel)
        with self._lock:
            self.last_fit = (res, self.revision, s)
        return res

    # ---- fits to the spectrum itself ---------------------------------------------------

    def _measured(self, data, lo, hi):
        """(x, y) of one data set, the first by default, between lo and hi."""
        if not self.datasets:
            raise InputError("Import a measured spectrum first.", "data")
        d = next((d for d in self.datasets if data is None or d.id == data), None)
        if d is None:
            raise InputError("That data set is no longer loaded.", "data")
        keep = slice(None if lo is None else int(np.searchsorted(d.x, lo)),
                     None if hi is None else int(np.searchsorted(d.x, hi, "right")))
        if len(d.x[keep]) < 20:
            raise InputError("The chosen range has fewer than 20 measured points.", "range")
        return d.x[keep], d.y[keep]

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
                half = 1.0 if kind == "dipole" else 1e-3 * abs(b["constants"][state].get("B", units))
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
            x, y = self._measured(data, lo, hi)
            s, bands = self.state, self._fitted_bands()
            bounds = self.profile_bounds() if bounds is None else dict(bounds)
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
            x, y = self._measured(data, lo, hi)
            s, bands = self.state, self._fitted_bands()
            vary = self.varied() if vary is None else list(vary)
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
        return rows, s["units"], s["mode"], None if lines_only else {
            k: v for k, v in s["params"].items() if k not in OWN}

    def fingerprint(self, lines_only: bool = False) -> str:
        """A short text that changes when anything changes that a fit to the spectrum depends on, or
        with `lines_only` one to the assigned lines."""
        with self._lock:
            text = json.dumps(self._inputs(self._state, lines_only), sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:16]

    def accept(self, result=None):
        """Apply the result of a fit or of the automatic assignment (the latest by default) as one
        undoable edit."""
        with self._lock:
            if self.last_fit is None or (result is not None and result is not self.last_fit[0]):
                raise InputError("There is no fit result to accept.", "fit")
            result, _, before = self.last_fit
            lines_only = hasattr(result, "residuals")

            if self._inputs(before, lines_only) != self._inputs(self._state, lines_only):
                raise InputError("The inputs changed after this fit. Run it again.", "fit")
            new = copy.deepcopy(self._state)
            now, shown = before["band"]["id"], new["band"]["id"]
            added = getattr(result, "assignments", [])
            fit = getattr(result, "fit", result)            # of an automatic assignment
            params = result.params
            relabel = getattr(fit, "relabel", {})
            ids = [b["id"] for b in new["bands"]]
            for bid in sorted(ids, key=lambda i: i == shown):   # the present one last: it stays
                self._show(new, self._records(new), bid)
                for p in params:
                    if p.get("band", now) != bid:
                        continue
                    value = p["value"]
                    if p["error"]:      # digits far below the error mean nothing
                        value = round(value, max(0, 5 - math.floor(math.log10(p["error"]))))
                    if p["state"] == "te":
                        new["te"] = value
                    elif p["state"] in ("params", "band"):
                        new[p["state"]][p["name"]] = value
                    else:
                        new["constants"][p["state"]][p["name"]] = value
                for a in new["assignments"]:
                    a |= relabel.get(a["id"] if bid == now else (bid, a["id"]), {})
                new["assignments"] += [
                    {k: v for k, v in a.items() if k != "band"} | {"id": uuid.uuid4().hex[:8], "active": True}
                    for a in added if a.get("band", now) == bid]
                self._sync(new)
            self._commit(new)
            self.last_fit = None

    # ---- files -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        with self._lock:
            return {"format": FORMAT, "version": VERSION, **copy.deepcopy(self._state),
                    "datasets": [d.to_dict() for d in self.datasets]}

    def restore(self, doc: dict) -> None:
        """Replace everything with a project document. Undoable except for the data."""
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
            self._sync(tmp._state)
            data = [Dataset.from_dict(d) for d in doc["datasets"]]
            if len({d.id for d in data}) != len(data):
                raise InputError("The file contains the same data set twice.", "file")
        except InputError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise InputError(f"The project file is damaged ({e}).", "file") from None
        with self._lock:
            self._commit(tmp._state)
            self.datasets, self.last_fit, self.notes = data, None, []
            self._data_units, self._loaded_x = self._state["units"], {}
            self.revision += 1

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
            self._state["assignments"].append({
                "id": str(a["id"])[:40], "lower": q[0], "upper": q[1],
                "observed": _number(a["observed"], "observed"),
                "weight": _number(a["weight"], "weight", 1e-12, 1e12),
                "active": bool(a["active"])})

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
