"""A spectrum being worked on: inputs, data, assignments, undo and cached results.

Used directly from Python and, unchanged, by the web server. All methods are thread-safe.
"""
from __future__ import annotations

import copy
import dataclasses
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
from .core.simulate import SimulationError, line_list, truncation
from .core.types import Levels, LineList
from .models import get_model

FORMAT, VERSION = "specnu-project", 1
MAX_JMAX = 150
MAX_GRID = 4_000_000
#: name -> (default, minimum, maximum). Widths are HWHM in session units; dipole in debye.
PARAMETERS = {
    "temperature": (10.0, 1e-3, 1e5), "jmax": (15, 0, MAX_JMAX),
    "doppler": (0.01, 0.0, 1e12), "lorentz": (0.005, 0.0, 1e12), "cutoff": (1e-4, 0.0, 0.999),
    "mu_a": (0.0, -100.0, 100.0), "mu_b": (1.0, -100.0, 100.0), "mu_c": (0.0, -100.0, 100.0),
    # nuclear-spin weights of the model's `spin_classes`
    "spin_1": (1.0, 0.0, 1e6), "spin_2": (1.0, 0.0, 1e6), "spin_3": (1.0, 0.0, 1e6),
    "spin_4": (1.0, 0.0, 1e6),
}
SPIN = ("spin_1", "spin_2", "spin_3", "spin_4")
_WIDTHS = ("doppler", "lorentz")
STATES = ("ground", "excited")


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
        self._cache = (None, None)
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
                "params": {k: v[0] for k, v in PARAMETERS.items()}, "assignments": []}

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
                    try:
                        fresh = self._default(name)
                    except (TypeError, ValueError) as e:
                        raise InputError(str(e), "model") from None
                    new = self._switch(new, fresh)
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
                    if not new["params"]["doppler"] + new["params"]["lorentz"] > 1e-15:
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
    def _switch(cls, old, fresh):
        """`fresh` with everything from `old` that the two models share. Assignments are
        dropped, because they name levels of the old model."""
        cls._convert(fresh, old["units"])
        for st in STATES:
            fresh["constants"][st] |= {k: v for k, v in old["constants"][st].items()
                                       if k in fresh["constants"][st]}
            fresh["vary"][st] = [k for k in old["vary"][st] if k in fresh["constants"][st]]
        fresh["vary"]["te"] = old["vary"]["te"]
        fresh |= {k: copy.deepcopy(old[k]) for k in ("title", "mode", "te", "params")}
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
        s["te"] = scale(s["te"])
        for st in STATES:
            for c in get_model(s["model"]).constants:
                if c.kind == "energy":
                    s["constants"][st][c.name] = scale(s["constants"][st][c.name])
        for k in _WIDTHS:
            s["params"][k] = scale(s["params"][k])
        for a in s["assignments"]:
            a["observed"] = scale(a["observed"])

    # ---- simulation ------------------------------------------------------------------

    def constants(self, state: str) -> np.ndarray:
        c = self._state["constants"][state]
        return np.array([c[k.name] for k in self.model.constants])

    def _solve(self, state, model, constants, jmax) -> Levels:
        """Levels of one state; moving Te or the temperature does not need new ones."""
        key = (model, jmax, constants.tobytes())
        if self._levels.get(state, (None,))[0] != key:
            self._levels = self._levels | {state: (key, model.levels(constants, jmax))}
        return self._levels[state][1]

    def simulate(self) -> Result:
        """Levels and lines for the current inputs, from the cache if they are known."""
        with self._lock:
            s = self._state
            key = json.dumps([s[k] for k in ("model", "units", "mode", "te", "constants")]
                             + [{k: v for k, v in s["params"].items() if k not in _WIDTHS}])
            if self._cache[0] == key:
                return self._cache[1]
            m, p, units = self.model, s["params"], s["units"]
            rot, jmax = s["mode"] == "rotational", p["jmax"]
            ground = self.constants("ground")
            excited = None if rot else self.constants("excited")
            origin = 0.0 if rot else s["te"]
            dipole = p["mu_a"], p["mu_b"], p["mu_c"]
            if hasattr(m, "dipole"):
                dipole = m.dipole(dipole, ground, ground if rot else excited)
            weights = spin_weights(m, p)

            def compute():
                lower = self._solve("ground", m, ground, jmax)
                upper = lower if rot else self._solve("excited", m, excited, jmax)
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
                group=id(self))
            self._cache = (key, res)
            return res

    def profile(self, lo: float, hi: float, points: int = 2000):
        """Exact simulated absorption on `points` evenly spaced frequencies."""
        with self._lock:
            s, r = self.state, self.simulate()
        points = int(points)
        if not 2 <= points <= MAX_GRID or not hi > lo:
            raise InputError("The range needs hi > lo and 2 to 4,000,000 points.")
        y = P.synthesize(lo, (hi - lo) / (points - 1), points, r.lines.freq, r.lines.intensity,
                         s["params"]["doppler"], s["params"]["lorentz"])
        return np.linspace(lo, hi, points), y

    def trace(self, lo: float, hi: float, bins: int = 1500):
        """(min, max) per pixel column. Oversampled so no narrow line falls between pixels."""
        with self._lock:
            p, r = self.state["params"], self.simulate()
        if not 2 <= bins <= MAX_GRID or not hi > lo:
            raise InputError("The range needs hi > lo and at least 2 columns.")
        g, w = p["doppler"], p["lorentz"]
        want = math.ceil(min((hi - lo) / bins / (P.hwhm(g, w) / 4), MAX_GRID))
        over = min(max(1, want), max(1, MAX_GRID // bins))
        n = bins * over
        y = P.synthesize(lo, (hi - lo) / (n - 1), n, r.lines.freq, r.lines.intensity, g, w)
        bottom, top = (y, y) if over == 1 else P.decimate(y, bins)
        if want > over:             # grid still too coarse: add each line's own peak height
            a, b = np.searchsorted(r.lines.freq, [lo, hi])
            at = ((r.lines.freq[a:b] - lo) / (hi - lo) * bins).astype(int)
            top = top.copy()
            np.maximum.at(top, np.minimum(at, bins - 1),
                          r.lines.intensity[a:b] * P.peak_height(g, w))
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
        r = self.simulate()
        a, b = np.searchsorted(r.lines.freq, [freq - tol, freq + tol])
        idx = a + np.argsort(-r.lines.intensity[a:b], kind="stable")[:limit]
        return [self.line(int(i)) for i in idx]

    def line(self, i: int) -> dict:
        r = self.simulate()
        lo, up = r.lower.qn[r.lines.lower[i]], r.upper.qn[r.lines.upper[i]]
        f = self.model.format_qn
        return {"freq": float(r.lines.freq[i]), "intensity": float(r.lines.intensity[i]),
                "lower": lo.tolist(), "upper": up.tolist(), "label": f"{f(up)} <- {f(lo)}"}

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

    def varied(self) -> list[tuple[str, str]]:
        """Fitted parameters as (state, name); the origin is ('te', 'te')."""
        v, rot = self._state["vary"], self._state["mode"] == "rotational"
        out = [("ground", n) for n in v["ground"]]
        if not rot:
            out += [("excited", n) for n in v["excited"]] + ([("te", "te")] if v["te"] else [])
        return out

    def fit_readiness(self) -> dict:
        n = sum(a["active"] for a in self._state["assignments"])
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
            s, varied = self.state, self.varied()
            c = {st: self.constants(st) for st in STATES}
            model = self.model
        res = fit_lines(model, mode=s["mode"], te=s["te"], constants=c, vary=varied,
                        assignments=[a for a in s["assignments"] if a["active"]],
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

        `keys` defaults to the ticked constants and the origin."""
        s = self.state
        units = U.PER_WAVENUMBER[s["units"]]
        out = {}
        for state, name in keys or self.varied():
            if state == "te":
                v, half = s["te"], max(100 * (s["params"]["doppler"] + s["params"]["lorentz"]), 2 * units)
            elif state == "params":
                v = s["params"][name]
                half = 0.5 * abs(v) if v else 1.0 if name.startswith("mu") else 0.01 * units
            else:
                v = s["constants"][state][name]
                half = 0.05 * abs(v) if v else 1e-3 * abs(s["constants"][state].get("B", units))
            step = 10.0 ** (math.floor(math.log10(half)) - 2)           # outwards to short numbers
            lo = math.floor((v - half) / step + 1e-6) * step
            hi = math.ceil((v + half) / step - 1e-6) * step
            if state == "params":
                lo, hi = max(lo, PARAMETERS[name][1]), min(hi, PARAMETERS[name][2])
            out[state, name] = tidy(lo), tidy(hi)
        return out

    def fit_profile(self, bounds=None, *, seed=0, loss="sinkhorn", data=None, lo=None, hi=None,
                    progress=None, cancel=None, **options):
        """Fit parameters to the measured spectrum, without assignments. See
        :func:`specnu.profilefit.fit_profile`. Returns a proposal for :meth:`accept`."""
        from .profilefit import fit_profile
        with self._lock:
            x, y = self._measured(data, lo, hi)
            s = self.state
            c = {st: self.constants(st) for st in STATES}
            model = self.model
            bounds = self.profile_bounds() if bounds is None else dict(bounds)
        res = fit_profile(model, x, y, bounds, mode=s["mode"], te=s["te"], constants=c,
                          params=s["params"], units=s["units"], seed=seed, loss=loss, progress=progress,
                          cancel=cancel, **options)
        with self._lock:
            self.last_fit = (res, self.revision, s)
        return res

    def auto_assign(self, *, tolerance=None, data=None, lo=None, hi=None, vary=None, tracking="auto",
                    progress=None, cancel=None):
        """Assign lines to the peaks of the measured spectrum. See
        :func:`specnu.autoassign.auto_assign`. Returns a proposal for :meth:`accept`."""
        from .autoassign import auto_assign
        with self._lock:
            x, y = self._measured(data, lo, hi)
            s = self.state
            c = {st: self.constants(st) for st in STATES}
            model = self.model
            vary = self.varied() if vary is None else list(vary)
        res = auto_assign(model, x, y, mode=s["mode"], te=s["te"], constants=c, params=s["params"],
                          units=s["units"], vary=vary, given=s["assignments"], tolerance=tolerance,
                          tracking=tracking, progress=progress, cancel=cancel)
        with self._lock:
            self.last_fit = (res, self.revision, s)
        return res

    def accept(self, result=None):
        """Apply the result of a fit or of the automatic assignment (the latest by default) as one
        undoable edit."""
        with self._lock:
            if self.last_fit is None or (result is not None and result is not self.last_fit[0]):
                raise InputError("There is no fit result to accept.", "fit")
            result, _, before = self.last_fit
            if any(before[k] != self._state[k] for k in
                   ("model", "units", "mode", "constants", "te", "vary", "assignments")
                   + (() if hasattr(result, "residuals") else ("params",))):
                raise InputError("The inputs changed after this fit. Run it again.", "fit")
            new = copy.deepcopy(self._state)
            added = getattr(result, "assignments", [])
            fit = getattr(result, "fit", result)            # of an automatic assignment
            for p in fit.params if fit is not None else ():
                value = p["value"]
                if p["error"]:      # digits far below the error mean nothing
                    value = round(value, max(0, 5 - math.floor(math.log10(p["error"]))))
                if p["state"] == "te":
                    new["te"] = value
                elif p["state"] == "params":
                    new["params"][p["name"]] = value
                else:
                    new["constants"][p["state"]][p["name"]] = value
            for a in new["assignments"]:
                a |= getattr(fit, "relabel", {}).get(a["id"], {})
            new["assignments"] += [dict(a, id=uuid.uuid4().hex[:8], active=True) for a in added]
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
            tmp._state["units"] = doc["units"]
            if doc["units"] not in U.PER_WAVENUMBER:
                raise InputError("Unknown units in the file.", "file")
            tmp.update({k: doc[k] for k in ("title", "mode", "te", "constants", "vary",
                                            "params")})
            ids = set()
            for a in doc["assignments"]:
                q = [[int(x) for x in a[k]] for k in ("lower", "upper")]
                if any(len(x) != len(tmp.model.qn_names) for x in q) or a["id"] in ids:
                    raise InputError("The file contains an invalid assignment.", "file")
                ids.add(a["id"])
                tmp._state["assignments"].append({
                    "id": str(a["id"])[:40], "lower": q[0], "upper": q[1],
                    "observed": _number(a["observed"], "observed"),
                    "weight": _number(a["weight"], "weight", 1e-12, 1e12),
                    "active": bool(a["active"])})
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


__all__ = ["InputError", "Result", "Session", "SimulationError", "PARAMETERS"]
