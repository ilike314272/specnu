"""Least-squares fit of molecular constants to assigned line positions.

    nu = te + E_upper(excited constants) - E_lower(ground constants)        electronic
    nu = E_upper(ground constants) - E_lower(ground constants)              rotational

The sum of w (observed - calculated)^2 is minimised with a Levenberg-Marquardt iteration on
the singular value decomposition of the Jacobian. Every column of the Jacobian is scaled to
unit length, so constants of 1 and of 1e-9 are judged alike. Combinations of constants that
the lines do not determine are left at their starting values and reported; they cannot run
away as they would in a plain matrix inversion.

Beyond plain line positions the fit takes blended lines (one observation, the weighted mean of
several transitions), correlated observations, constraints between constants, prior values of
constants, a calibration offset and scale per measured data set, and robust weights. The result
carries the full statistics: see :attr:`FitResult.statistics` and the page *Fitting and statistics*
of the documentation.

The layers, from the inside out:

- :class:`_Lines`: the assigned lines of one band, their calculated positions and derivatives.
- :class:`_Problem`: all bands, as functions of every constant that changes (fitted or derived).
- :class:`_System`: the observations the iteration sees: constraints, calibration, blends,
  correlations, priors and weights applied. Parameters are only the fitted ones.
- :class:`_Linear`: the scaled singular value decomposition at one point.
"""
from __future__ import annotations

import dataclasses
import math
import threading
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from . import stats
from .core.blas import one_thread
from .core.tracking import follow
from .core.limits import MAX_JMAX
from .core.parallel import Cancelled, map_tasks
from .session import STATES, Band, InputError, owner

MAX_ITERATIONS = 100
#: Scaled singular values below this fraction of the largest count as zero.
_RANK = 1e-8
#: Scaled singular values below this fraction give a "nearly degenerate" warning.
_NEAR = 1e-3
#: A constant is "weak" if its effect on the assigned lines, relative to its effect on all
#: levels up to the same J, is below this. It is dropped entirely below _NO_EFFECT.
_WEAK, _NO_EFFECT = 3e-3, 1e-10
_CORRELATED = 0.995
#: Converged once a full step would move no constant by more than about this many sigma.
_TOL = 1e-6
#: Also converged after three almost undamped steps in a row that lower chisq by less than
#: this fraction.
#: Needed where a derivative vanishes at the minimum, e.g. B = C seen only through (B - C)^2.
_FLAT = 1e-6
#: Robust reweighting stops when no weight factor changes by more than this, or after _ROUNDS.
_REWEIGHT, _ROUNDS = 1e-4, 50
#: Correlations shown in the statistics: strong above the first, nearly degenerate above the second.
_STRONG, _DEGENERATE = 0.95, 0.999
#: Singular vectors listed in the statistics show this many parameters.
_SHOW = 5
METHODS = ("lm", "gauss-newton")
#: Kinds of constants that can be fitted: energies (scaled with the units) and dimensionless or
#: geometric parameters (not scaled), e.g. the shape of a potential.
FITTABLE = ("energy", "parameter")


class FitCancelled(InputError):
    """The fit was cancelled. Nothing was changed."""

    def __init__(self):
        super().__init__("The fit was cancelled.", "fit")


@dataclass(eq=False)
class FitResult:
    """Outcome of :func:`fit_lines`. Constants are in the units of the input.

    `params` is a list of ``{state, name, start, value, error}`` in the order of `vary`, as
    are the rows of `covariance` and `correlation`. `error` is one standard deviation, scaled
    by `sigma` (unless the fit was asked for absolute weights). For a constant that the lines do
    not determine, `error` is None and its rows and columns are NaN (null in :meth:`to_dict`); its
    value is then only one of many that fit equally well. `residuals` maps assignment ids to
    observed - calculated. With several bands, parameters of the others also have a `band`, and the
    ids of their assignments are (band, id). Calibration parameters come last and have
    ``state == "calibration"``, `name` "offset" or "scale" and `data`, the data set id.

    ``chisq = sum(w r^2)``, ``sigma = sqrt(chisq / (n_lines + n_priors - n_params))`` and `rms` is
    the unweighted root mean square residual. A blend counts as one line. `converged` is True only
    if a full Gauss-Newton step from the result would change the calculated lines by less than 1e-6
    of the misfit (or by rounding error), or if three almost undamped steps in a row lowered chisq
    by less than one part in a million.

    `derived` lists the constants set by constraints, as ``{state, name, start, value, error,
    source, factor, offset}``; their errors are propagated from the covariance. `statistics` holds
    everything else (residual table, leverages, singular values, information criteria, ...); it
    is JSON-safe. See the page *Fitting and statistics*.
    """
    params: list[dict]
    covariance: np.ndarray
    correlation: np.ndarray
    residuals: dict
    chisq: float
    rms: float
    sigma: float
    n_lines: int
    n_params: int
    converged: bool
    message: str
    warnings: list[str] = field(default_factory=list)
    #: id -> new quantum numbers {"lower": [...], "upper": [...]}, where levels crossed
    relabel: dict = field(default_factory=dict)
    derived: list = field(default_factory=list)
    statistics: dict = field(default_factory=dict)
    #: What predictions need: parameter keys, the constraint map, the mode. Not part of to_dict.
    _design: dict = field(default=None, repr=False)

    def to_dict(self) -> dict:
        def table(a):
            return [[v if math.isfinite(v) else None for v in row] for row in a.tolist()]

        def mine(d):
            return {k: v for k, v in d.items() if not isinstance(k, tuple)}
        others = {}
        for what in ("residuals", "relabel"):
            for k, v in getattr(self, what).items():
                if isinstance(k, tuple):
                    others.setdefault(k[0], {"residuals": {}, "relabel": {}})[what][k[1]] = v
        return {"params": [dict(p) for p in self.params], "covariance": table(self.covariance),
                "correlation": table(self.correlation), "residuals": mine(self.residuals),
                "chisq": self.chisq, "rms": self.rms, "sigma": self.sigma,
                "n_lines": self.n_lines, "n_params": self.n_params,
                "converged": self.converged, "message": self.message,
                "warnings": list(self.warnings), "relabel": mine(self.relabel),
                "bands": others, "derived": stats.json_safe(self.derived),
                "statistics": stats.json_safe(self.statistics)}

    def report(self) -> dict:
        """The statistics as plain JSON-safe data (a copy), with the headline numbers on top."""
        out = stats.json_safe(self.statistics)
        return {"message": self.message, "converged": self.converged,
                "warnings": list(self.warnings), "derived": stats.json_safe(self.derived)} | out

    def summary(self) -> str:
        """Plain ASCII report. Errors have two significant digits, values match them."""
        rows = [("Constant", "Value", "Error (1 sigma)", "Change")]
        for p in self.params:
            value, error = _rounded(p["value"], p["error"])
            rows.append((_param_label(p), value, error, f"{p['value'] - p['start']:+.3g}"))
        for p in self.derived:
            value, error = _rounded(p["value"], p["error"])
            rows.append((_param_label(p) + " (derived)", value, error,
                         f"{p['value'] - p['start']:+.3g}"))
        w = [max(len(r[i]) for r in rows) for i in range(4)]
        out = ["Line position fit", self.message, ""]
        out += ["  ".join([r[0].ljust(w[0])] + [r[i].rjust(w[i]) for i in (1, 2, 3)])
                for r in rows]
        st = self.statistics
        out += ["", f"Lines               {self.n_lines}",
                f"Fitted constants    {self.n_params}",
                f"Degrees of freedom  {st.get('dof', self.n_lines - self.n_params)}",
                f"Sigma (weighted)    {self.sigma:.4g}",
                f"RMS (unweighted)    {self.rms:.4g}"]
        if st.get("condition_number") is not None:
            out.append(f"Condition number    {st['condition_number']:.3g}")
        if st.get("robust"):
            out.append(f"Robust weights      {st['robust']['method']}")
        if self.warnings:
            out += ["", "Warnings"] + [f"- {t}" for t in self.warnings]
        return "\n".join(out).encode("ascii", "replace").decode("ascii") + "\n"


def _label(state, name, band=None):
    return ("Te" if state == "te" else f"{state} {name}") + (f" of {band}" if band else "")


def _param_label(p):
    if p["state"] == "calibration":
        return f"{p['name']} of data {p['data']}"
    return _label(p["state"], p["name"], p.get("band_name"))


def _rounded(value, error):
    """Value and error as text, with the value rounded to the second digit of the error."""
    if error is None:
        return f"{value:.10g}", "not determined"
    if not error:
        return f"{value:.12g}", "0"
    place = int(f"{error:.1e}".split("e")[1]) - 1           # power of ten of the last digit
    top = max(abs(value), error)
    if 1e-3 <= top < 1e9:
        d = min(max(0, -place), 15)
        return f"{value:.{d}f}", f"{error:.{d}f}"
    e = math.floor(math.log10(top))
    d = min(max(0, e - place), 15)
    return f"{value:.{d}e}" if abs(value) >= error else f"{value:.1e}", f"{error:.1e}"


def _real(value, what, field="fit"):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    if not math.isfinite(value):
        raise InputError(f"{what} must be a finite number.", field)
    return value


def _id(x):
    """Assignment ids of other bands come from JSON as lists; they are (band, id) tuples here."""
    return tuple(x) if isinstance(x, list) else x


def _weight(a, scale):
    """Weight of one assignment: 1 / uncertainty^2 if it has an uncertainty, else its relative
    weight (default 1) times `scale`, which is 1 / default_uncertainty^2."""
    if a.get("uncertainty") is not None:
        u = _real(a["uncertainty"], "Each uncertainty", "uncertainty")
        if not 1e-15 <= u <= 1e15:
            raise InputError("Uncertainties must be between 1e-15 and 1e15.", "uncertainty")
        return 1.0 / (u * u)
    w = _real(a.get("weight", 1.0), "Each weight", "weight")
    if not 1e-12 <= w <= 1e12:
        raise InputError("Weights must be between 1e-12 and 1e12.", "weight")
    return w * scale


KINDS = ("line", "level", "difference")


def _slots(a, rot):
    """What an observation is made of: ((state, lower quantum numbers), (state, upper quantum
    numbers), coefficient of Te). Its calculated value is E(upper) - E(lower) + coefficient Te; the
    lower part is None for a level without a reference."""
    kind = a.get("kind") or "line"
    try:
        if kind == "line":
            return (("ground", a["lower"]), ("ground" if rot else "excited", a["upper"]), float(not rot))
        if kind not in KINDS:
            raise InputError(f"An observation is a {', a '.join(KINDS[:-1])} or a {KINDS[-1]}.", "fit")
        state = a.get("state", "ground")
        if state not in (STATES[:1] if rot else STATES):
            raise InputError("The state of a level must be ground" + (
                "." if rot else " or excited."), "fit")
        if kind == "difference":
            return (state, a["lower"]), (state, a["upper"]), 0.0
        ref = a.get("reference")
        return (None if ref is None else ("ground", ref), (state, a["level"]),
                float(state == "excited"))
    except KeyError as e:
        raise InputError(f"A {kind} needs {e.args[0]!r}.", "fit") from None


class _Lines:
    """The observations of one band: calculated values with their derivatives. Most are assigned
    lines; energies of levels and differences between levels of one state are the other kinds."""

    def __init__(self, band, rot, vary, tracking, weight_scale=1.0, jmax=0):
        self.model, self.vary = band.model, vary
        model, constants, te, assignments = band.model, band.constants, band.te, band.assignments
        self.tracking = tracking == "overlap" or (
            tracking == "auto" and not getattr(model, "exact_labels", False))
        names = [c.name for c in model.constants]
        n, p = len(assignments), len(self.vary)
        self.constants = {}
        for state in STATES[:1] if rot else STATES:
            c = np.array([_real(v, f"Each {state} constant") for v in constants[state]])
            if len(c) != len(names):
                raise InputError(f"Expected {len(names)} {state} constants.", "fit")
            self.constants[state] = c
        self.te = 0.0 if rot else _real(te, "Te")

        self.band, self.first = band.id, 0                  # place of the first line among all
        self.kinds = [a.get("kind") or "line" for a in assignments]
        self.ids = [a["id"] for a in assignments]
        if len(set(self.ids)) != n:
            raise InputError("Two assignments have the same id.", "fit")
        self.observed = np.array([_real(a["observed"], "Each observed frequency")
                                  for a in assignments])
        weight = np.array([_weight(a, weight_scale) for a in assignments])
        self.root_w = np.sqrt(weight)
        self.data = [a.get("data") for a in assignments]
        # A blend label groups lines. As in specnu.session, True means "blended with the other
        # lines marked so at the same observed position"; False means no blend.
        self.blend = [None if a.get("blend") in (None, False) else
                      ("same", a.get("data"), float(a["observed"])) if a.get("blend") is True else
                      a["blend"] for a in assignments]
        self.blend_weight = np.array([_real(a.get("blend_weight", 1.0), "Each blend weight",
                                            "blend_weight") for a in assignments])
        if (self.blend_weight <= 0).any():
            raise InputError("Blend weights must be greater than 0.", "blend_weight")

        # (slot: 0 lower, 1 upper; state; sign; rows that have a level of that state there)
        slots = [_slots(a, rot) for a in assignments]
        self.te_sign = np.array([x[2] for x in slots])
        self.sides, self.index, qns = [], [], []
        for k, sign in enumerate((-1.0, 1.0)):
            for state in STATES:
                rows = [i for i, x in enumerate(slots) if x[k] is not None and x[k][0] == state]
                if rows:
                    self.sides.append((k, state, sign, slice(None) if len(rows) == n else np.array(rows)))
                    qns.append(self._quantum_numbers([slots[i][k][1] for i in rows]))
        self.n = n
        self.jmax = {}
        needed = getattr(model, "jmax_for", None) or (
            lambda q: int(q[:, model.qn_names.index("J")].max()))
        for (_, state, _, _), qn in zip(self.sides, qns):
            self.jmax[state] = max(self.jmax.get(state, jmax if state == "ground" else 0), needed(qn))
            if not 0 <= self.jmax[state] <= MAX_JMAX:
                raise InputError(f"A level is beyond J max, which is at most {MAX_JMAX}.", "fit")
        self._cache = {}
        try:
            levels = {s: self._levels(s, self.constants[s]) for s in self.constants if s in self.jmax}
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            raise InputError("The starting constants do not give finite energies.",
                             "fit") from None
        for (_, state, _, _), qn in zip(self.sides, qns):
            where = {tuple(q): i for i, q in enumerate(levels[state].qn.tolist())}
            for q in qn.tolist():
                if tuple(q) not in where:
                    raise InputError(f"There is no level {model.format_qn(q)}.", "fit")
            self.index.append(np.array([where[tuple(q)] for q in qn.tolist()]))

        #: Levels that `index` refers to, and what every step so far has left of their identity.
        self.reference, self.kept = dict(levels), [np.ones(n), np.ones(n)]

        self.start = np.array([self.te if s == "te" else
                               self.constants[s][names.index(k)] for s, k in self.vary])
        self.column = [None if s == "te" else names.index(k) for s, k in self.vary]
        #: Typical size of each derivative over all levels, to judge a constant's leverage.
        self.typical = np.ones(p)
        for state in {s for s, _ in self.vary} & set(levels):
            lv = levels[state]
            rms = np.sqrt((model.derivatives(lv, np.arange(len(lv))) ** 2).mean(0))
            for j, (s, _) in enumerate(self.vary):
                if s == state:
                    self.typical[j] = rms[self.column[j]]
        # Rounding error of nu: both term values and Te are much larger than a residual.
        size = max([abs(self.te), np.abs(self.observed).max()]
                   + [np.abs(lv.energy).max() for lv in levels.values()])
        self.noise = 16 * np.finfo(float).eps * size * math.sqrt(weight.sum())

    def _quantum_numbers(self, qns):
        k = len(self.model.qn_names)
        for q in qns:
            if len(q) != k or any(int(v) != v for v in q):
                raise InputError(f"A level needs {k} whole quantum numbers.", "fit")
            if not all(abs(v) <= 2 * MAX_JMAX + 1 for v in q):     # 2J may be one of them
                raise InputError(f"There is no level {self.model.format_qn(q)} "
                                 f"(J max is at most {MAX_JMAX}).", "fit")
        return np.array(qns, int)

    def _levels(self, state, c):
        """Levels, reusing the last ones if this state's constants did not change."""
        key = c.tobytes()
        if self._cache.get(state, (None,))[0] != key:
            with np.errstate(all="ignore"):
                self._cache[state] = (key, self.model.levels(c, self.jmax[state]))
        return self._cache[state][1]

    def _where(self, state, levels, index):
        """(indices in `levels` of the assigned levels, squared overlaps with the reference)."""
        if not self.tracking:
            return index, np.ones(len(index))
        return follow(self.reference[state], levels, index)

    def moved_to(self, p):
        """Take the levels at `p` as the new reference."""
        _, c = self._split(p)
        levels = {s: self._levels(s, v) for s, v in c.items() if s in self.jmax}
        for i, (k, state, _, rows) in enumerate(self.sides):
            self.index[i], share = self._where(state, levels[state], self.index[i])
            self.kept[k][rows] = np.minimum(self.kept[k][rows], share)
        self.reference = levels

    def labels(self):
        """Quantum numbers of the (lower, upper) level of every line at the reference, None where
        an observation has no such level."""
        out = [[None] * self.n, [None] * self.n]
        for (k, s, _, rows), i in zip(self.sides, self.index):
            for row, q in zip(np.arange(self.n)[rows].tolist(), self.reference[s].qn[i].tolist()):
                out[k][row] = q
        return out

    def _split(self, p):
        te, c = self.te, {s: v.copy() for s, v in self.constants.items()}
        for (state, _), k, v in zip(self.vary, self.column, p):
            if state == "te":
                te = v
            else:
                c[state][k] = v
        return te, c

    def residuals(self, p):
        """observed - calculated, or None where the model cannot be evaluated."""
        te, c = self._split(p)
        try:
            with np.errstate(all="ignore"):
                calc = te * self.te_sign
                for (_, s, sign, rows), i in zip(self.sides, self.index):
                    levels = self._levels(s, c[s])
                    calc[rows] += sign * levels.energy[self._where(s, levels, i)[0]]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        return self.observed - calc if np.isfinite(calc).all() else None

    def jacobian(self, p):
        """d nu / d p, shape (lines, constants)."""
        _, c = self._split(p)
        out = np.zeros((len(self.observed), len(self.vary)))
        for (_, state, sign, rows), i in zip(self.sides, self.index):
            if any(s == state for s, _ in self.vary):
                levels = self._levels(state, c[state])
                d = sign * self.model.derivatives(levels, self._where(state, levels, i)[0])
                for j, (s, _) in enumerate(self.vary):
                    if s == state:
                        out[rows, j] += d[:, self.column[j]]
        for j, (s, _) in enumerate(self.vary):
            if s == "te":
                out[:, j] = self.te_sign
        return out


def _normalise(bands, rot, item):
    """(state, name, owner band id) of a constant named ``(state, name)`` or ``(state, name,
    band id)``, checked. The owner is the first band that has the same state."""
    by_id = {b.id: b for b in bands}
    try:
        state, name, *other = item
    except (TypeError, ValueError):
        raise InputError("Name each constant as (state, name) or (state, name, band).", "fit") from None
    b = by_id.get(str(other[0]) if other else bands[0].id)
    if b is None:
        raise InputError("A constant belongs to a band that takes no part in the fit.", "fit")
    kinds = {c.name: c.kind for c in b.model.constants}
    if (state, name) != ("te", "te"):
        if state not in STATES or name not in kinds:
            raise InputError(f"Unknown constant {state} {name}.", "fit")
        if kinds[name] == "dipole":
            raise InputError(f"{name} does not move lines. Use a profile fit for it.", "fit")
        if kinds[name] not in FITTABLE:
            raise InputError(f"{name} cannot be fitted.", "fit")
    if rot and state != "ground":
        raise InputError(f"{_label(state, name)} does not affect a rotational spectrum, "
                         "so it cannot be fitted.", "fit")
    return (str(state), str(name), owner(bands, b, state))


def _value(bands, key):
    """Current value of the constant `key` = (state, name, band id)."""
    state, name, bid = key
    b = next(b for b in bands if b.id == bid)
    if state == "te":
        return _real(b.te, "Te")
    return _real(b.constants[state][[c.name for c in b.model.constants].index(name)],
                 f"Each {state} constant")


class _Problem:
    """All bands together, as functions of the constants `keys` (fitted and derived)."""

    def __init__(self, bands, rot, keys, tracking, weight_scale=1.0):
        main = bands[0].id
        self.vary = list(keys)
        p = len(self.vary)
        self.start, self.names = np.empty(p), []
        for k, key in enumerate(self.vary):
            self.start[k] = _value(bands, key)
            self.names.append(next(b.name for b in bands if b.id == key[2])
                              if key[2] != main else None)
        self.parts, self.ids, self.typical = [], [], np.zeros(p)
        for b in bands:
            if not b.assignments:
                continue
            at = [k for k, (s, _, bid) in enumerate(self.vary) if owner(bands, b, s) == bid]
            q = _Lines(b, rot, [self.vary[k][:2] for k in at], tracking, weight_scale)
            q.first = len(self.ids)
            self.parts.append((q, at))
            self.ids += q.ids if b.id == main else [(b.id, i) for i in q.ids]
            self.typical[at] = np.maximum(self.typical[at], q.typical)
        if not self.parts:
            raise InputError("Assign at least one line.", "fit")
        self.root_w = np.concatenate([q.root_w for q, _ in self.parts])
        self.observed = np.concatenate([q.observed for q, _ in self.parts])
        self.data = sum((q.data for q, _ in self.parts), [])
        self.blend = sum((q.blend for q, _ in self.parts), [])
        self.blend_weight = np.concatenate([q.blend_weight for q, _ in self.parts])
        self.noise = math.sqrt(sum(q.noise ** 2 for q, _ in self.parts))

    @property
    def kept(self):
        return [np.concatenate([q.kept[k] for q, _ in self.parts]) for k in (0, 1)]

    def moved_to(self, p):
        for q, at in self.parts:
            q.moved_to(p[at])

    def labels(self):
        both = [q.labels() for q, _ in self.parts]
        return [sum((b[k] for b in both), []) for k in (0, 1)]

    def residuals(self, p):
        out = []
        for q, at in self.parts:
            out.append(q.residuals(p[at]))
            if out[-1] is None:
                return None
        return np.concatenate(out)

    def jacobian(self, p):
        out, i = np.zeros((len(self.ids), len(p))), 0
        for q, at in self.parts:
            out[i:i + len(q.ids), at] = q.jacobian(p[at])
            i += len(q.ids)
        return out


class _System:
    """The observations as the iteration sees them, as functions of the fitted parameters only.

    Parameters p = [fitted constants, calibration parameters]. The constants of the problem are
    q = T p[:n_float] + c, which adds the constants that constraints derive from the fitted ones.
    Observation rows are the lines (a blend is one row: B combines its members) followed by the
    priors. Rows are whitened: divided by their uncertainty, or by the Cholesky factor of their
    covariance where observations are correlated; robust weights multiply the line rows.
    """

    def __init__(self, prob, n_float, T, c, labels, calibration, blends, correlations, priors):
        self.prob, self.n_float, self.T, self.c = prob, n_float, T, c
        self.plain = T is None
        self.labels = labels
        self.calibration = calibration                     # [(data id, "offset" | "scale")]
        self.n_params = n_float + len(calibration)
        n_lines = len(prob.ids)
        self.B, self.rows = blends                         # sparse (obs x lines) or None; members
        self.n_obs = len(self.rows)
        self.root_w = prob.root_w[[r[0] for r in self.rows]]
        self.blocks = correlations                         # [(observation rows, Cholesky factor)]
        self.prior_key, self.prior_value, self.prior_sigma = priors
        self.n_priors = len(self.prior_key)
        self.n_total = self.n_obs + self.n_priors
        self.robust = np.ones(self.n_obs)
        self.start = np.concatenate([prob.start[:n_float],
                                     [1.0 if k == "scale" else 0.0 for _, k in calibration]])
        # Which lines each calibration parameter touches.
        self.cal_mask = [np.array([d == data for d in prob.data]) for data, _ in calibration]
        self.informed = np.zeros(self.n_params, bool)
        for j in self.prior_key:
            self.informed[:n_float] |= (self._T()[j] != 0)
        # Typical size of each column, to judge leverage (see _Linear).
        typical = np.zeros(self.n_params)
        Tm = np.abs(self._T())
        if n_float:
            typical[:n_float] = (Tm * prob.typical[:, None]).max(0)
        for i, m in enumerate(self.cal_mask):
            col = np.ones(m.sum()) if calibration[i][1] == "offset" else prob.observed[m]
            typical[n_float + i] = math.sqrt(float((col ** 2).mean())) if m.any() else 1.0
        self.typical = typical
        self.noise = prob.noise
        self.n_lines = n_lines

    def _T(self):
        return np.eye(len(self.prob.vary), self.n_float) if self.plain else self.T

    def constants(self, p):
        """All constants of the problem (fitted and derived) at parameters p."""
        f = p[:self.n_float]
        if self.plain:
            return f
        return self.T @ f + self.c

    def _scale_offset(self, p):
        """(scale, offset) of every line's observed frequency."""
        s, d = np.ones(self.n_lines), np.zeros(self.n_lines)
        for i, ((_, kind), m) in enumerate(zip(self.calibration, self.cal_mask)):
            if kind == "scale":
                s[m] = p[self.n_float + i]
            else:
                d[m] = p[self.n_float + i]
        return s, d

    def corrected(self, p):
        """Observed frequencies after the fitted calibration: scale * (observed + offset)."""
        if not self.calibration:
            return self.prob.observed
        s, d = self._scale_offset(p)
        return s * (self.prob.observed + d)

    def line_residuals(self, p):
        """(corrected) observed - calculated of every assigned line, or None."""
        raw = self.prob.residuals(self.constants(p))
        if raw is None or not self.calibration:
            return raw
        return raw + self.corrected(p) - self.prob.observed

    def combine(self, x):
        return x if self.B is None else self.B @ x

    def whiten(self, x):
        """Rows of the observations divided by their uncertainty (or by the Cholesky factor)."""
        y = x * (self.root_w if x.ndim == 1 else self.root_w[:, None])
        for rows, g in self.blocks:
            y[rows] = solve_triangular(g, x[rows], lower=True)
        return y

    def _prior_rows(self, q):
        return (self.prior_value - q[self.prior_key]) / self.prior_sigma

    def residuals(self, p):
        """(whitened residuals of all rows, line residuals), or (None, None)."""
        raw = self.line_residuals(p)
        if raw is None:
            return None, None
        ro = self.whiten(self.combine(raw)) * np.sqrt(self.robust)
        return np.concatenate([ro, self._prior_rows(self.constants(p))]), raw

    def nominal(self, raw):
        """Whitened observation residuals without robust weights."""
        return self.whiten(self.combine(raw))

    def jacobians(self, p):
        """(whitened Jacobian of all rows, unweighted Jacobian of the observation rows), both of
        the calculated values: d calc / d p."""
        jl = self.prob.jacobian(self.constants(p))
        if not self.plain:
            jl = jl @ self.T
        if self.calibration:
            s, d = self._scale_offset(p)
            extra = np.zeros((self.n_lines, len(self.calibration)))
            for i, ((_, kind), m) in enumerate(zip(self.calibration, self.cal_mask)):
                extra[m, i] = -s[m] if kind == "offset" else -(self.prob.observed[m] + d[m])
            jl = np.hstack([jl, extra])
        ju = self.combine(jl)
        if sparse.issparse(ju):
            ju = ju.toarray()
        jw = self.whiten(np.array(ju, float)) * np.sqrt(self.robust)[:, None]
        if self.n_priors:
            prior = np.zeros((self.n_priors, self.n_params))
            prior[:, :self.n_float] = self._T()[self.prior_key] / self.prior_sigma[:, None]
            jw = np.vstack([jw, prior])
        return jw, ju

    def moved_to(self, p):
        self.prob.moved_to(self.constants(p))


class _Linear:
    """Scaled singular value decomposition of the weighted Jacobian at one point."""

    def __init__(self, system, p):
        jw, ju = system.jacobians(p)
        self.line_leverage = np.sqrt((ju ** 2).mean(0)) / np.where(system.typical > 0,
                                                                   system.typical, 1)
        # A constant with a prior is determined by it, whatever the lines say.
        self.leverage = np.where(system.informed, np.maximum(self.line_leverage, 1.0),
                                 self.line_leverage)
        jw[:, self.leverage < _NO_EFFECT] = 0.0
        self.jw = jw
        norm = np.linalg.norm(jw, axis=0)
        self.scale = np.where(norm > 0, norm, 1.0)
        self.u, self.s, self.vt = np.linalg.svd(jw / self.scale, full_matrices=False)
        self.kept = self.s > _RANK * max(self.s[0], 1e-300)

    def project(self, r):
        return np.where(self.kept, self.u.T @ r, 0.0)

    def step(self, g, damping):
        s = np.where(self.kept, self.s, 1.0)
        return self.vt.T @ (s * g / (s * s + damping)) / self.scale

    def unit_errors(self):
        """Standard errors of the parameters for sigma_bar = 1 (NaN where undetermined)."""
        half = self.vt[self.kept] / self.s[self.kept][:, None]
        return np.sqrt((half ** 2).sum(0)) / self.scale


# ---- combination differences -----------------------------------------------------------------

def combination_differences(assignments, state="ground", *, default_uncertainty=None):
    """Differences between levels of `state` from assigned lines that share their other level.

    Two lines that end in the same upper level differ by an energy difference of the lower state,
    whatever the upper level is: nu_0 - nu_i = E''_i - E''_0. For n lines that share a level,
    the n - 1 differences from one of them (the one that makes all of them positive) are returned.
    They all contain the error of that line, so they are correlated:

        sigma_i^2 = s_0^2 + s_i^2,    rho_ij = s_0^2 / (sigma_i sigma_j)

    With these correlations the fit is exact: it gives the same constants, errors and chisq as a fit
    to the lines with one free energy per shared level, and does not depend on the choice of line 0.

    Returns ``(observations, correlations, skipped)``: what :func:`fit_lines` takes as `assignments`
    and `correlations`, and the ids of the lines that were not used because they are blended or
    share their level with no other line. Observations that are no lines are passed on. An
    observation made here has the ids of its two lines under `lines`."""
    if state not in STATES:
        raise InputError("The differences must be of the ground or the excited state.", "differences")
    scale = 1.0 if default_uncertainty is None else 1.0 / _real(
        default_uncertainty, "The default uncertainty", "uncertainty") ** 2
    shared, other = ("upper", "lower") if state == "ground" else ("lower", "upper")
    out, correlations, skipped, groups = [], [], [], {}
    for a in assignments:
        if (a.get("kind") or "line") != "line":
            out.append(a)
        elif a.get("blend") not in (None, False):
            skipped.append(a["id"])
        else:
            groups.setdefault(tuple(int(v) for v in a[shared]), []).append(a)
    for lines in groups.values():
        if len(lines) < 2:
            skipped += [a["id"] for a in lines]
            continue
        sign = 1.0 if state == "ground" else -1.0
        first, *rest = sorted(lines, key=lambda a: -sign * _real(a["observed"], "Each observed frequency"))
        s0, made = 1.0 / _weight(first, scale), []
        for a in rest:
            sigma = math.sqrt(s0 + 1.0 / _weight(a, scale))
            made.append((f"{first['id']}|{a['id']}", sigma))
            out.append({"id": made[-1][0], "kind": "difference", "state": state,
                        "lower": list(first[other]), "upper": list(a[other]),
                        "observed": sign * (float(first["observed"]) - float(a["observed"])),
                        "uncertainty": sigma, "data": a.get("data"),
                        "lines": [first["id"], a["id"]]})
        correlations += [(i, j, s0 / (si * sj)) for k, (i, si) in enumerate(made)
                         for j, sj in made[:k]]
    return out, correlations, skipped


def _to_differences(bands, rot, floated, state, correlations, calibrate, merge_blends,
                    default_uncertainty, warnings):
    """Input of :func:`_setup` with the lines of each band replaced by combination differences."""
    if state not in (STATES[:1] if rot else STATES):
        raise InputError("The differences must be of the ground or the excited state."
                         if not rot else "A rotational spectrum has only ground-state differences.",
                         "differences")
    if calibrate:
        raise InputError("Combination differences cannot be fitted together with a calibration.",
                         "calibrate")
    if merge_blends:
        raise InputError("Combination differences cannot treat lines at the same position as blends. "
                         "Mark the blends; they are left out.", "merge_blends")
    if correlations:
        raise InputError("Combination differences have correlations of their own. Use "
                         "combination_differences() to combine them with others.", "correlations")
    new, rho, unused, made = [], [], 0, 0
    for k, b in enumerate(bands):
        obs, pairs, skipped = combination_differences(b.assignments, state,
                                                      default_uncertainty=default_uncertainty)
        new.append(dataclasses.replace(b, assignments=obs))
        rho += pairs if not k else [((b.id, i), (b.id, j), r) for i, j, r in pairs]
        unused += len(skipped)
        made += len(obs)
    if not made:
        raise InputError(f"No two assigned lines share {'an upper' if state == 'ground' else 'a lower'} "
                         "level, so there are no combination differences.", "differences")
    if unused:
        warnings.append(f"{unused} assigned line{'s' * (unused > 1)} not used: blended, or the only "
                        f"one with its {'upper' if state == 'ground' else 'lower'} level.")
    left_out = [k for k in floated if k[0] != state]
    if left_out:
        warnings.append(f"Not fitted, because differences of the {state} state do not depend on "
                        f"them: {', '.join(_label(s, n) for s, n, _ in left_out)}.")
    return new, [k for k in floated if k[0] == state], rho


# ---- setting up ------------------------------------------------------------------------------

def _setup(model, mode, te, constants, vary, assignments, bands, tracking, *, constraints=(),
           priors=(), calibrate=None, correlations=(), default_uncertainty=None,
           merge_blends=False, differences=None, allow_empty=False):
    """Check the input and build the _System. Returns (system, warnings)."""
    if mode not in ("electronic", "rotational"):
        raise InputError("Mode must be electronic or rotational.", "mode")
    if tracking not in ("auto", "overlap", "label"):
        raise InputError("Tracking must be auto, overlap or label.", "tracking")
    rot = mode == "rotational"
    first = Band(bands[0].id if bands else "", "", model, te, constants, {}, {}, list(assignments),
                 share=bands[0].share if bands else {})
    others = [dataclasses.replace(b, assignments=[a for a in b.assignments if a.get("active", True)])
              for b in bands[1:]]
    all_bands = [first, *others]
    warnings = []

    floated = list(dict.fromkeys(_normalise(all_bands, rot, item) for item in vary))
    if differences is not None:
        all_bands, floated, correlations = _to_differences(
            all_bands, rot, floated, differences, correlations, calibrate, merge_blends,
            default_uncertainty, warnings)

    # Constraints: target = factor * source + offset.
    rules = {}
    for c in constraints or ():
        try:
            target, source = c["param"], c["source"]
        except (TypeError, KeyError):
            raise InputError("A constraint needs a param and a source.", "constraints") from None
        target, source = _normalise(all_bands, rot, target), _normalise(all_bands, rot, source)
        if target == source:
            raise InputError(f"{_label(target[0], target[1])} cannot depend on itself.", "constraints")
        if target in rules:
            raise InputError(f"{_label(target[0], target[1])} has two constraints.", "constraints")
        rules[target] = (source, _real(c.get("factor", 1.0), "A constraint factor", "constraints"),
                         _real(c.get("offset", 0.0), "A constraint offset", "constraints"))
    if any(t in floated for t in rules):
        dropped = [t for t in floated if t in rules]
        floated = [k for k in floated if k not in rules]
        warnings.append("Set by a constraint, so not fitted on its own: "
                        + ", ".join(_label(s, n) for s, n, _ in dropped) + ".")

    cal = []
    for data, kinds in (calibrate or {}).items():
        kinds = ("offset", "scale") if kinds == "both" else (kinds,) if isinstance(kinds, str) else tuple(kinds)
        for k in kinds:
            if k not in ("offset", "scale"):
                raise InputError("Calibrate each data set by offset, scale or both.", "calibrate")
            cal.append((data, k))
    if not floated and not cal and not allow_empty:
        raise InputError("Tick at least one constant to fit.", "fit")

    targets = list(rules)
    keys = floated + targets
    n_float = len(floated)
    prob = _Problem(all_bands, rot, keys, tracking,
                    1.0 if default_uncertainty is None else
                    1.0 / _real(default_uncertainty, "The default uncertainty", "uncertainty") ** 2)

    T = c = None
    given = prob.start.copy()                               # values as the caller gave them
    if rules:
        T, c = np.zeros((len(keys), n_float)), np.zeros(len(keys))
        T[:n_float, :n_float] = np.eye(n_float)
        done = {k: (T[i].copy(), 0.0) for i, k in enumerate(floated)}

        def resolve(key, seen):
            if key in done:
                return done[key]
            if key in seen:
                raise InputError("The constraints go round in a circle.", "constraints")
            if key not in rules:                            # a fixed constant
                return np.zeros(n_float), _value(all_bands, key)
            source, factor, offset = rules[key]
            row, const = resolve(source, seen | {key})
            done[key] = (factor * row, factor * const + offset)
            return done[key]
        for i, key in enumerate(targets):
            T[n_float + i], c[n_float + i] = resolve(key, frozenset())
        prob.start[n_float:] = c[n_float:] + T[n_float:] @ prob.start[:n_float]

    labels = [_label(s, n, b) for (s, n, _), b in zip(floated, prob.names)]
    labels += [f"{k} of data {d}" for d, k in cal]
    for d, _ in cal:
        if d not in prob.data:
            raise InputError(f"No assigned line belongs to data set {d}.", "calibrate")

    # Blends: explicit groups, and equal observed values if asked.
    groups = {}
    for i, (label, obs) in enumerate(zip(prob.blend, prob.observed)):
        key = ("blend", label) if label is not None else (
            ("same", float(obs), prob.data[i]) if merge_blends else ("line", i))
        groups.setdefault(key, []).append(i)
    rows = list(groups.values())
    for key, members in groups.items():
        if key[0] == "blend" and len(members) < 2 and not isinstance(key[1], tuple):
            raise InputError(f"Blend {key[1]} has only one line; a blend needs at least two.", "blend")
        if len(members) > 1:
            o, w = prob.observed[members], prob.root_w[members]
            if np.ptp(o) > 1e-12 * max(1.0, abs(o[0])) or np.ptp(w) > 1e-12 * w[0]:
                raise InputError(f"The lines of blend {key[1]} need the same observed value and "
                                 "the same uncertainty.", "blend")
            if len({prob.data[m] for m in members}) > 1:
                raise InputError(f"The lines of blend {key[1]} belong to different data sets.", "blend")
    B = None
    if any(len(r) > 1 for r in rows):
        ri, ci, v = [], [], []
        for k, members in enumerate(rows):
            b = prob.blend_weight[members]
            ri += [k] * len(members)
            ci += members
            v += (b / b.sum()).tolist()
        B = sparse.csr_matrix((v, (ri, ci)), shape=(len(rows), len(prob.ids)))

    # Correlated observations: blocks of the covariance, whitened by their Cholesky factor.
    row_of = {}
    for k, members in enumerate(rows):
        for m in members:
            row_of[prob.ids[m]] = (k, len(members) > 1)
    pairs, parent = [], {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for item in correlations or ():
        try:
            a, b, rho = item
        except (TypeError, ValueError):
            raise InputError("Give each correlation as (id, id, coefficient).", "correlations") from None
        a, b = _id(a), _id(b)
        rho = _real(rho, "A correlation coefficient", "correlations")
        if a not in row_of or b not in row_of:
            raise InputError("A correlation names a line that is not assigned.", "correlations")
        if row_of[a][1] or row_of[b][1]:
            raise InputError("Correlated observations cannot be blends.", "correlations")
        if not -1 < rho < 1 or a == b:
            raise InputError("Correlation coefficients must lie between -1 and 1, between two lines.",
                             "correlations")
        ka, kb = row_of[a][0], row_of[b][0]
        pairs.append((ka, kb, rho))
        parent[find(ka)] = find(kb)
    blocks, sigma_row = [], 1.0 / prob.root_w[[r[0] for r in rows]]
    comps = {}
    for x in list(parent):
        comps.setdefault(find(x), []).append(x)
    for members in comps.values():
        members = sorted(members)
        where = {m: i for i, m in enumerate(members)}
        C = np.eye(len(members))
        for ka, kb, rho in pairs:
            if ka in where:
                C[where[ka], where[kb]] = C[where[kb], where[ka]] = rho
        s = sigma_row[members]
        V = C * np.outer(s, s)
        try:
            G = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            raise InputError("The correlation coefficients are not consistent: their matrix is "
                             "not positive definite.", "correlations") from None
        ev = np.linalg.eigvalsh(C)
        if ev[0] < 1e-8 * ev[-1]:
            warnings.append("Some correlated observations are nearly redundant.")
        blocks.append((np.array(members), G))

    # Priors: pseudo-observations of constants.
    pk, pv, ps = [], [], []
    for item in priors or ():
        try:
            key, value, sigma = item["param"], item["value"], item["uncertainty"]
        except (TypeError, KeyError):
            raise InputError("A prior needs a param, a value and an uncertainty.", "priors") from None
        key = _normalise(all_bands, rot, key)
        if key not in keys:
            raise InputError(f"{_label(key[0], key[1])} is not fitted, so a prior on it has no "
                             "effect.", "priors")
        sigma = _real(sigma, "The uncertainty of a prior", "priors")
        if not sigma > 0:
            raise InputError("The uncertainty of a prior must be greater than 0.", "priors")
        pk.append(keys.index(key))
        pv.append(_real(value, "The value of a prior", "priors"))
        ps.append(sigma)
    system = _System(prob, n_float, T, c, labels, cal, (B, rows), blocks,
                     (np.array(pk, int), np.array(pv), np.array(ps)))
    system.keys, system.rules, system.rot, system.given = keys, rules, rot, given
    system.main = all_bands[0].id
    system.names = {b.id: b.name or b.id or "1" for b in bands} or {"": "1"}
    #: id -> ids of the two lines, for combination differences made from lines
    system.sources = {a["id"] if b is all_bands[0] else (b.id, a["id"]): [
        i if b is all_bands[0] else (b.id, i) for i in a["lines"]]
        for b in all_bands for a in b.assignments if a.get("kind") == "difference" and "lines" in a}
    n, p = system.n_total, system.n_params
    if n <= p and not allow_empty:
        raise InputError(f"{p} constants need at least {p + 1} assigned lines; "
                         f"there {'is' if n == 1 else 'are'} {n}.", "fit")
    return system, warnings


# ---- the fit ---------------------------------------------------------------------------------

@one_thread()
def fit_lines(model, *, mode, te, constants, vary, assignments, bands=(), tracking="auto",
              progress=None, cancel=None, scale_errors=True, default_uncertainty=None,
              merge_blends=False, correlations=(), constraints=(), priors=(), calibrate=None,
              robust=None, robust_tuning=None, outlier_threshold=3.0, method="lm",
              step_scale=1.0, max_iterations=None, tolerance=None, differences=None) -> FitResult:
    """Fit the constants in `vary` to the assigned lines. The arguments are not modified.

    `vary` lists ``(state, name)``, with ``("te", "te")`` for the origin. Each assignment has
    `id`, `lower`, `upper`, `observed` and an optional `weight`, which multiplies the squared
    residual, or an optional `uncertainty` (one standard deviation, weight = 1 / uncertainty^2).
    Every assignment passed is used; a blend assigned to several transitions counts
    once per transition unless its weights are lowered or it is marked as a blend (below).

    Besides lines, `assignments` may hold energies of levels, ``{"id", "kind": "level", "state",
    "level", "observed", ...}`` with an optional `reference`, the ground-state level from which the
    energy counts (default: the zero of the ground state's Hamiltonian; an excited level includes
    Te), and differences E(upper) - E(lower) between two levels of one state, ``{"id", "kind":
    "difference", "state", "upper", "lower", "observed", ...}``.

    `bands` fits several bands at once. It holds :class:`specnu.session.Band` objects, and the first
    of them stands for the model, constants and assignments given here. Constants of the others are
    named ``(state, name, band id)`` in `vary`. A state that bands share is fitted once.

    `tracking` says what keeps a line with its levels while the constants change: "label", their
    quantum numbers; "overlap", their eigenvectors; "auto", the overlap unless the model says
    that its labels are exact. `FitResult.relabel` has the lines whose labels changed.

    ``progress(iteration, chisq)`` is called with the start (0) and after each improvement.
    `cancel` is a ``threading.Event`` or a callable returning True; it is checked before each
    evaluation, and raises :class:`FitCancelled` (an InputError) without giving a result.
    Invalid input raises InputError.

    Options (all default to a plain weighted fit):

    - `scale_errors`: multiply the covariance by sigma^2 (default). False treats the weights as
      absolute 1 / variance.
    - `default_uncertainty`: uncertainty of a line without its own `uncertainty`; its `weight`
      then multiplies 1 / default_uncertainty^2.
    - Blends: assignments with the same `blend` label are one observation, fitted as the mean of
      their calculated positions weighted by `blend_weight` (default 1; pass the calculated
      intensities for an intensity-weighted mean). ``blend=True`` groups a line with the others
      marked True at the same observed value and data set (alone it stays a plain line);
      ``blend=False`` is no blend. `merge_blends` also treats lines with the same
      observed value (and data set) as a blend.
    - `correlations`: ``(id, id, rho)`` correlation coefficients between observations.
    - `constraints`: ``{"param": key, "source": key, "factor": 1, "offset": 0}`` sets
      param = factor * source + offset; the param is not fitted on its own. Results in
      :attr:`FitResult.derived`.
    - `priors`: ``{"param": key, "value": v, "uncertainty": s}`` adds (v - param)^2 / s^2.
    - `calibrate`: ``{data id: "offset" | "scale" | "both"}`` fits a correction of the observed
      frequencies of assignments with that `data`: scale * (observed + offset).
    - `robust`: "huber", "bisquare" or "watson" reweights iteratively; `robust_tuning` overrides
      the constant in :data:`specnu.stats.ROBUST`.
    - `outlier_threshold`: lines with a larger |Studentised residual| are flagged.
    - `differences`: "ground" fits combination differences of the ground state, made from lines
      that share an upper level, in place of the lines, so that nothing about the excited state
      matters; "excited" the reverse. See :func:`combination_differences`.
    - `method`: "lm" (Levenberg-Marquardt, default) or "gauss-newton" (undamped steps);
      `step_scale` multiplies each step; `max_iterations` (default MAX_ITERATIONS) and
      `tolerance` (default 1e-6) control convergence.
    """
    stop = getattr(cancel, "is_set", cancel)

    def check():
        if stop is not None and stop():
            raise FitCancelled

    check()
    if method not in METHODS:
        raise InputError("The method must be lm or gauss-newton.", "method")
    if robust is not None and robust not in stats.ROBUST:
        raise InputError(f"Robust weighting must be one of {', '.join(stats.ROBUST)}.", "robust")
    step_scale = _real(step_scale, "The step scale", "step_scale")
    if not 0 < step_scale <= 1:
        raise InputError("The step scale must be greater than 0 and at most 1.", "step_scale")
    opts = {"method": method, "step_scale": step_scale,
            "max_iterations": MAX_ITERATIONS if max_iterations is None else int(max_iterations),
            "tolerance": _TOL if tolerance is None else _real(tolerance, "The tolerance"),
            "scale_errors": bool(scale_errors), "threshold": _real(outlier_threshold,
                                                                  "The outlier threshold")}
    system, warnings = _setup(model, mode, te, constants, vary, assignments, bands, tracking,
                              constraints=constraints, priors=priors, calibrate=calibrate,
                              correlations=correlations, default_uncertainty=default_uncertainty,
                              merge_blends=merge_blends, differences=differences)
    prob = system.prob
    before = prob.labels()
    p = system.start.copy()
    r, raw = system.residuals(p)
    if r is None:
        raise InputError("The starting constants do not give finite energies.", "fit")
    chisq = float(r @ r)
    log, count = [], [0]

    def report(chisq_now):
        if progress:
            progress(count[0], chisq_now)
        count[0] += 1
    report(chisq)
    p, r, raw, chisq, lin, iteration, converged = _iterate(system, p, r, raw, chisq, opts,
                                                           check, report, log)
    robust_info = None
    if robust is not None:
        tuning = stats.ROBUST[robust] if robust_tuning is None else _real(robust_tuning,
                                                                          "The robust tuning")
        rounds = 0
        for rounds in range(1, _ROUNDS + 1):
            nominal = system.nominal(raw)
            dof = system.n_total - system.n_params
            scale = (math.sqrt(float(nominal @ nominal + np.sum(r[system.n_obs:] ** 2)) / dof)
                     if robust == "watson" else stats.robust_scale(nominal))
            if not scale > max(system.noise, 1e-300):
                break
            try:
                new = stats.robust_weights(robust, nominal / scale, tuning)
            except ValueError as e:
                raise InputError(str(e), "robust") from None
            if (new > 0).sum() + system.n_priors <= system.n_params:
                raise InputError("Robust weighting left too few lines with any weight. Use a "
                                 "larger tuning constant or Huber weights.", "robust")
            if np.abs(new - system.robust).max() < _REWEIGHT:
                break
            system.robust = new
            r, raw = system.residuals(p)
            chisq = float(r @ r)
            p, r, raw, chisq, lin, it, converged = _iterate(system, p, r, raw, chisq, opts,
                                                            check, report, log)
            iteration += it
        robust_info = {"method": robust, "tuning": tuning, "rounds": rounds}
    out = _result(system, p, raw, r, chisq, lin, iteration, converged, opts, log, robust_info)
    out.warnings[:0] = warnings
    after = prob.labels()
    for k, aid in enumerate(prob.ids):
        if all(a[k] == b[k] for a, b in zip(before, after)):
            continue
        if differences and aid in system.sources:       # the new labels belong to the two lines
            for line, labels in zip(system.sources[aid], after):
                out.relabel[line] = {"lower" if differences == "ground" else "upper": labels[k]}
        else:
            out.relabel[aid] = {"lower": after[0][k], "upper": after[1][k]}
    lost = int((np.minimum(*prob.kept) < 0.5).sum())
    if out.relabel:
        out.warnings.append(f"{len(out.relabel)} assigned line{'s' * (len(out.relabel) > 1)} got new "
                            "quantum numbers, because levels crossed while the constants changed.")
    if lost:
        out.warnings.append(f"{lost} assigned line{'s' * (lost > 1)} could not be followed "
                            "safely: the states changed too much in one step. Check the residuals.")
    return out


def _iterate(system, p, r, raw, chisq, opts, check, report, log):
    """Iterate from p to convergence. Returns (p, r, raw, chisq, lin, iterations, converged)."""
    damping, iteration, flat = 0.0, 0, 0
    dof = max(system.n_total - system.n_params, 1)
    while True:
        check()
        lin = _Linear(system, p)
        g = lin.project(r)
        # |g| is how far the calculated lines still move, |r| the misfit that remains.
        converged = flat == 3 or bool(
            np.linalg.norm(g) <= max(opts["tolerance"] * math.sqrt(chisq), system.noise))
        if converged or iteration >= opts["max_iterations"]:
            break
        if opts["method"] == "gauss-newton":
            step, used = opts["step_scale"] * lin.step(g, 0.0), 0.0
            for _ in range(30):                             # shorten only if it cannot be evaluated
                check()
                trial = p + step
                r_t, raw_t = system.residuals(trial)
                if r_t is not None:
                    break
                step = step / 2
            else:
                break
        else:
            slack = system.noise * (2 * math.sqrt(chisq) + system.noise)  # rounding error of chisq
            while damping < 1e10:
                check()
                trial = p + opts["step_scale"] * lin.step(g, damping)
                r_t, raw_t = system.residuals(trial)
                if r_t is not None and r_t @ r_t <= chisq + slack:
                    break
                damping = max(10 * damping, 1e-4)
            else:
                break                                       # no downhill step left
            used = damping
        new = float(r_t @ r_t)
        flat = flat + 1 if used <= 1e-4 and chisq - new <= _FLAT * chisq else 0
        unit = lin.unit_errors() * math.sqrt(chisq / dof)
        with np.errstate(invalid="ignore", divide="ignore"):
            moved = np.abs(trial - p) / unit
        moved = moved[np.isfinite(moved)]
        system.moved_to(trial)
        p, raw, r, chisq = trial, raw_t, r_t, new
        damping = damping / 10 if damping > 1e-4 else 0.0
        iteration += 1
        log.append({"iteration": len(log) + 1, "chisq": chisq, "sigma": math.sqrt(chisq / dof),
                    "damping": used, "max_change_over_error":
                    float(moved.max()) if len(moved) else None})
        report(chisq)
    return p, r, raw, chisq, lin, iteration, converged


def _result(system, p, raw, r, chisq, lin, iteration, converged, opts, log, robust_info):
    n, k = system.n_total, len(p)
    labels = system.labels
    sigma = math.sqrt(chisq / (n - k))
    # A constant is determined only if it takes no part in the null space. A constant
    # without any effect is a null vector by itself.
    unknown = np.sqrt((lin.vt[~lin.kept] ** 2).sum(0)) > 1e-5
    half = lin.vt[lin.kept] / lin.s[lin.kept][:, None]
    unit = half.T @ half                                        # inverse of the scaled J^T J
    cov = unit * (sigma ** 2 if opts["scale_errors"] else 1.0) / np.outer(lin.scale, lin.scale)
    d = np.sqrt(np.diag(unit))
    corr = np.clip(unit / np.outer(*2 * [np.where(d > 0, d, 1.0)]), -1, 1)
    np.fill_diagonal(corr, 1.0)
    for m in (cov, corr):
        m[unknown] = m[:, unknown] = np.nan
    prob, nf = system.prob, system.n_float
    params = [{"state": s, "name": name, "start": float(a), "value": float(b),
               "error": None if u else float(math.sqrt(c))}
              | ({} if band is None else {"band": bid, "band_name": band})
              for (s, name, bid), band, a, b, c, u in zip(system.keys[:nf], prob.names, system.start,
                                                          p, np.diag(cov), unknown)]
    params += [{"state": "calibration", "name": kind, "data": data, "start": float(a),
                "value": float(b), "error": None if u else float(math.sqrt(c))}
               for (data, kind), a, b, c, u in zip(system.calibration, system.start[nf:], p[nf:],
                                                   np.diag(cov)[nf:], unknown[nf:])]

    warn = []
    silent = lin.leverage < _NO_EFFECT
    if silent.any():
        warn.append(f"Not determined: {_join(labels, silent)}. The assigned lines do not "
                    "depend on it, so the starting value was kept.")
    if (unknown & ~silent).any():
        warn.append(f"Not determined separately: {_join(labels, unknown & ~silent)}. Only "
                    "combinations of these affect the assigned lines. Fix some of them or "
                    "assign other kinds of lines.")
    share = np.zeros(k, bool)
    near = lin.kept & (lin.s < _NEAR * lin.s[0])
    if near.any():      # constants whose variance comes mostly from the weak combinations
        share = ~unknown & ((half[near[lin.kept]] ** 2).sum(0) > 0.5 * np.diag(unit))
        if share.any():
            warn.append(f"Nearly degenerate: {_join(labels, share)}. The assigned lines hardly "
                        "separate them, so the values are unreliable one by one.")
    for i in range(k):
        for j in range(i):
            if abs(corr[i, j]) > _CORRELATED and not (share[i] and share[j]):
                warn.append(f"{labels[j]} and {labels[i]} are strongly correlated "
                            f"({corr[i, j]:+.4f}).")
    weak = ~unknown & (lin.leverage < _WEAK)
    if weak.any():
        warn.append(f"Weakly determined: {_join(labels, weak)}. The assigned lines hardly depend "
                    "on it. Assign lines with other quantum numbers or fix it.")
    by_prior = ~unknown & system.informed & (lin.line_leverage < _WEAK)
    if by_prior.any():
        warn.append(f"Determined mainly by its prior: {_join(labels, by_prior)}.")
    large = np.array([q["state"] not in ("te", "calibration") and q["error"] is not None
                      and q["error"] > abs(q["value"]) for q in params]) & ~weak
    if large.any():
        warn.append(f"Not significant: {_join(labels, large)}. The error is larger than the "
                    "value.")

    steps = f"{iteration} iteration{'' if iteration == 1 else 's'}"
    if not converged:
        message = (f"Not converged after {steps}. Do not trust these values; check the "
                   "assignments and starting constants.")
    elif unknown.any():
        message = f"Converged after {steps}, but not all constants are determined."
    else:
        message = f"Converged after {steps}."

    derived = _derived(system, p, cov)
    obs_raw = system.combine(raw)
    st = _statistics(system, p, raw, obs_raw, r, chisq, sigma, lin, cov, corr, params, derived,
                     unknown, opts, log, robust_info)
    design = {"keys": list(system.keys), "n_float": nf, "T": system._T(),
              "c": np.zeros(len(system.keys)) if system.plain else system.c,
              "main": system.main, "rot": system.rot,
              "calibration": list(system.calibration), "observations": _describe(system)}
    out = FitResult(params, cov, corr, dict(zip(prob.ids, raw.tolist())), chisq,
                    math.sqrt(float(np.mean(obs_raw ** 2))), sigma, system.n_obs, k, converged,
                    message, warn, derived=derived, statistics=st, _design=design)
    groups = {by: residual_groups(out, by) for by in ("band", "kind", "data", "branch")}
    st["groups"] = {by: g for by, g in groups.items() if len(g) > 1}
    return out


def _derived(system, p, cov):
    """Constants set by constraints, with errors propagated from the covariance."""
    if system.plain:
        return []
    nf = system.n_float
    q = system.constants(p)
    cf = cov[:nf, :nf]
    bad = ~np.isfinite(np.diag(cf))
    out = []
    for i in range(nf, len(system.keys)):
        state, name, bid = system.keys[i]
        g = system.T[i]
        if (np.abs(g[bad]) > 0).any():
            error = None
        else:
            gg = g[~bad]
            error = float(math.sqrt(max(0.0, gg @ cf[np.ix_(~bad, ~bad)] @ gg)))
        source, factor, offset = system.rules[system.keys[i]]
        band = system.prob.names[i]
        out.append({"state": state, "name": name, "start": float(system.given[i]),
                    "value": float(q[i]), "error": error, "source": _label(*source[:2]),
                    "factor": factor, "offset": offset}
                   | ({} if band is None else {"band": bid, "band_name": band}))
    return out


def _statistics(system, p, raw, obs_raw, r, chisq, sigma, lin, cov, corr, params, derived,
                unknown, opts, log, robust_info):
    """Everything about the fit beyond the parameter values, as plain data."""
    prob, n_obs, n, k = system.prob, system.n_obs, system.n_total, len(p)
    labels = system.labels
    ref = sigma if opts["scale_errors"] else 1.0
    h = (lin.u[:, lin.kept] ** 2).sum(1)
    t = stats.studentised(r, h, ref)
    corrected = system.corrected(p)
    robust = system.robust
    rows = []
    for i, members in enumerate(system.rows):
        ids = [prob.ids[m] for m in members]
        sig = 1.0 / system.root_w[i]
        label = prob.blend[members[0]] if len(members) > 1 else None
        if isinstance(label, tuple):                        # from blend=True: "at <observed>"
            label = f"at {label[2]!r}"
        row = {"ids": ids, "blend": label,
               "data": prob.data[members[0]], "observed": float(prob.observed[members[0]]),
               "calculated": float(corrected[members[0]] - obs_raw[i]),
               "residual": float(obs_raw[i]), "uncertainty": float(sig),
               "effective_uncertainty": float(sig / math.sqrt(robust[i])) if robust[i] > 0 else None,
               "weighted": float(r[i]), "leverage": float(h[i]), "studentised": float(t[i]),
               "outlier": bool(abs(t[i]) > opts["threshold"]) if np.isfinite(t[i]) else False}
        if ids[0] in system.sources:
            row["lines"] = system.sources[ids[0]]
        if system.calibration:
            row["corrected"] = float(corrected[members[0]])
        if system.robust is not None and robust_info:
            row["robust_weight"] = float(robust[i])
        if len(members) > 1:
            b = prob.blend_weight[members]
            row["spread"] = float(np.ptp(corrected[members] - raw[members]))
            row["components"] = [{"id": prob.ids[m], "calculated": float(corrected[m] - raw[m]),
                                  "blend_weight": float(bw / b.sum())}
                                 for m, bw in zip(members, b)]
        rows.append(row)
    q = system.constants(p)
    priors = [{"param": _label(*system.keys[j][:2]), "value": float(v), "uncertainty": float(s),
               "fitted": float(q[j]), "residual": float(v - q[j]), "weighted": float(r[n_obs + i]),
               "leverage": float(h[n_obs + i])}
              for i, (j, v, s) in enumerate(zip(system.prior_key, system.prior_value,
                                                system.prior_sigma))]
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(r[:n_obs] / ref)
    worst = int(np.argmax(np.abs(norm))) if n_obs else None
    sens = stats.rounding_sensitivity(lin.jw, sigma)
    largest = stats.largest_correlations(corr, labels)
    table = []
    for i, (q_, lab) in enumerate(zip(params, labels)):
        e = q_["error"]
        digits = stats.error_digits(e, sens[i])
        table.append({"param": lab, "value": q_["value"], "error": e, "start": q_["start"],
                      "change": q_["value"] - q_["start"],
                      "change_over_error": (q_["value"] - q_["start"]) / e if e else None,
                      "t": q_["value"] / e if e else None,
                      "sensitivity": float(sens[i]), "digits": digits,
                      "text": stats.format_value_error(q_["value"], e, digits),
                      "largest_correlation": largest[i]})
    pairs = []
    for i in range(k):
        for j in range(i):
            if np.isfinite(corr[i, j]) and abs(corr[i, j]) > _STRONG:
                pairs.append({"params": [labels[j], labels[i]], "value": float(corr[i, j]),
                              "nearly_degenerate": bool(abs(corr[i, j]) > _DEGENERATE)})
    smax = lin.s[0] if len(lin.s) else 0.0
    combos = []
    for j in range(len(lin.s)):
        rel = lin.s[j] / smax if smax > 0 else 0.0
        if rel < _NEAR or not lin.kept[j]:
            v = lin.vt[j]
            order = np.argsort(-np.abs(v))[:_SHOW]
            combos.append({"relative_singular_value": float(rel), "discarded": bool(not lin.kept[j]),
                           "parameters": [{"param": labels[i], "coefficient": float(v[i])}
                                          for i in order if abs(v[i]) > 1e-3]})
    kept_s = lin.s[lin.kept]
    nominal = system.nominal(raw)
    nominal_chisq = float(nominal @ nominal) + float(np.sum(r[n_obs:] ** 2))
    w_obs = system.root_w ** 2 * robust
    return {
        "n_assignments": len(prob.ids), "n_lines": n_obs, "n_blends": sum(len(m) > 1 for m in system.rows),
        "n_priors": system.n_priors, "n_observations": n, "n_params": k, "dof": n - k,
        "chisq": chisq, "sigma": sigma, "errors_scaled": opts["scale_errors"],
        "rms": math.sqrt(float(np.mean(obs_raw ** 2))),
        "weighted_rms": math.sqrt(float((w_obs * obs_raw ** 2).sum() / w_obs.sum()))
        if w_obs.sum() > 0 else None,
        "mean_residual": float(np.mean(obs_raw)),
        "max_normalised": None if worst is None else {"ids": rows[worst]["ids"],
                                                      "value": float(norm[worst])},
        "n_beyond_3": int((np.abs(norm) > 3).sum()),
        "outliers": [row["ids"] for row in rows if row["outlier"]],
        "condition_number": float(kept_s[0] / kept_s[-1]) if len(kept_s) else None,
        "rank": int(lin.kept.sum()), "singular_values": (lin.s / smax if smax > 0 else lin.s).tolist(),
        "column_scales": lin.scale.tolist(), "combinations": combos,
        "parameters": table, "correlated_pairs": pairs,
        "residuals": rows, "priors": priors,
        "information": stats.information_criteria(chisq, n, k),
        "robust": robust_info, "sigma_nominal": math.sqrt(nominal_chisq / (n - k)),
        "iterations": log,
        "method": opts["method"],
    }


_BRANCH = "NOPQRST"


def _describe(system):
    """What each observation is, for statistics by group: ``{"band", "kind", "data", "branch", "subband",
    "lower", "upper"}`` of the first line of each. The branch is the letter of Delta J (Delta N with
    spin), the sub-band "K' <- K''" of Ka, K or k."""
    after, lines = system.prob.labels(), []
    for q, _ in system.prob.parts:
        names = list(q.model.qn_names)
        j = next((n for n in ("N", "J", "2J", "2F") if n in names), None)
        k = next((n for n in ("Ka", "K", "k") if n in names), None)
        for a in q.kinds:
            lo, up = (x[len(lines)] for x in after)
            d = {"band": system.names.get(q.band, q.band), "kind": a, "data": q.data[len(lines) - q.first],
                 "branch": None, "subband": None, "lower": lo, "upper": up, "qn_names": names}
            if lo is not None and up is not None and a != "level":
                if j:
                    step = up[names.index(j)] - lo[names.index(j)]
                    step = step // 2 if j[0] == "2" else step
                    d["branch"] = _BRANCH[step + 3] if abs(step) <= 3 else f"{step:+d}"
                if k:
                    d["subband"] = f"{up[names.index(k)]} <- {lo[names.index(k)]}"
            lines.append(d)
    return [lines[m[0]] for m in system.rows]


def residual_groups(result: FitResult, by="branch") -> list[dict]:
    """Statistics of the residuals by group, to see which data fit badly.

    `by` is "branch" (P, Q, R...), "subband" (K' <- K''), "band", "data" (the data set of an observation),
    "kind", the name of a quantum number for the upper level ("J") or, with two primes, the lower one
    ("J''"), or a function of the description of an observation (a dict with these keys, `lower`, `upper`
    and `qn_names`). Observations without the property are left out. See
    :func:`specnu.stats.group_residuals` for what each entry has."""
    if not result._design:
        raise InputError("This result has no list of observations.", "fit")
    rows, what = result.statistics["residuals"], result._design["observations"]
    if callable(by):
        groups = [by(d) for d in what]
    elif by in ("branch", "subband", "band", "data", "kind"):
        groups = [d[by] for d in what]
    else:
        name, side = (by[:-2], "lower") if by.endswith("''") else (by.rstrip("'"), "upper")
        if not any(name in d["qn_names"] for d in what):
            raise InputError(f"There is no quantum number {name}.", "by")
        groups = [d[side][d["qn_names"].index(name)] if d[side] is not None and name in d["qn_names"] else None
                  for d in what]
    at = [i for i, g in enumerate(groups) if g is not None]
    st = result.statistics
    return stats.group_residuals([groups[i] for i in at], [rows[i]["residual"] for i in at],
                                 [rows[i]["weighted"] for i in at], [rows[i]["leverage"] for i in at], st["sigma"])


def _join(labels, mask):
    return ", ".join(t for t, m in zip(labels, mask) if m)


# ---- tools built on the fit ------------------------------------------------------------------

_SETUP = ("constraints", "priors", "calibrate", "correlations", "default_uncertainty",
          "merge_blends", "differences")


def _build(model, kw, **extra):
    """The _System for the fit_lines arguments `kw`."""
    try:
        args = [kw[k] for k in ("mode", "te", "constants", "vary", "assignments")]
    except KeyError as e:
        raise InputError(f"Missing argument {e.args[0]}.", "fit") from None
    return _setup(model, *args, kw.get("bands", ()), kw.get("tracking", "auto"),
                  **{k: kw[k] for k in _SETUP if k in kw}, **extra)


def _with_value(model, kw, key, value):
    """fit_lines arguments `kw` with the constant `key` = (state, name, band id) set to `value`, in
    every band that has this state."""
    state, name, bid = key
    kw = dict(kw)
    bands = list(kw.get("bands", ()))
    first = Band(bands[0].id if bands else "", "", model, kw["te"], kw["constants"], {}, {}, [],
                 share=bands[0].share if bands else {})
    everyone = [first] + bands[1:]
    for i, b in enumerate(everyone):
        if state != "te" and state not in b.constants or owner(everyone, b, state) != bid:
            continue
        if state == "te":
            b = dataclasses.replace(b, te=value)
        else:
            c = {s: np.array(v, float).copy() for s, v in b.constants.items()}
            c[state][[x.name for x in b.model.constants].index(name)] = value
            b = dataclasses.replace(b, constants=c)
        if i == 0:
            kw["te"], kw["constants"] = b.te, b.constants
        else:
            bands[i] = b
    if bands:
        kw["bands"] = bands
    return kw


def evaluate_lines(model, **kw) -> dict:
    """Residuals of the assigned lines for the constants as given, without fitting anything.

    Takes the arguments of :func:`fit_lines` (`vary` may be empty). Returns ``{"residuals": {id:
    observed - calculated}, "chisq", "rms", "sigma", "n_lines"}``, where sigma = sqrt(chisq / N)
    because nothing was fitted."""
    system, _ = _build(model, dict(kw, vary=(), calibrate=None, priors=()), allow_empty=True)
    p = system.start
    r, raw = system.residuals(p)
    if r is None:
        raise InputError("The constants do not give finite energies.", "fit")
    obs = system.combine(raw)
    chisq = float(r @ r)
    return {"residuals": dict(zip(system.prob.ids, raw.tolist())), "chisq": chisq,
            "rms": math.sqrt(float(np.mean(obs ** 2))), "sigma": math.sqrt(chisq / system.n_total),
            "n_lines": system.n_obs}


def check_derivatives(model, *, step: float = 1e-4, **kw) -> list[dict]:
    """Compare the analytic derivatives of the calculated lines with central differences.

    Takes the arguments of :func:`fit_lines`. Each constant is moved by ``step * |value|`` (or by
    `step` if it is 0). Returns, per fitted parameter, ``{"param", "max_relative_difference",
    "ids"}``: the largest difference between the two derivative columns divided by the largest
    derivative, and the line where it occurs. Values around 1e-6 or below mean the derivatives are
    right; large values point at a model error or at levels that swap within the step."""
    step = _real(step, "The step")
    if not step > 0:
        raise InputError("The step must be greater than 0.", "step")
    system, _ = _build(model, kw)
    p0 = system.start.copy()
    _, ju = system.jacobians(p0)
    out = []
    for k, label in enumerate(system.labels):
        h = step * abs(p0[k]) or step
        cols = []
        for sign in (1, -1):
            p = p0.copy()
            p[k] += sign * h
            raw = system.line_residuals(p)
            if raw is None:
                raise InputError(f"The lines cannot be calculated when {label} is moved by {h:g}. "
                                 "Use a smaller step.", "step")
            cols.append(-system.combine(raw))
        fd = (cols[0] - cols[1]) / (2 * h)
        diff = np.abs(ju[:, k] - fd)
        top = max(np.abs(ju[:, k]).max(), np.abs(fd).max())
        i = int(np.argmax(diff))
        out.append({"param": label, "max_relative_difference": float(diff[i] / top) if top else 0.0,
                    "ids": [system.prob.ids[m] for m in system.rows[i]]})
    return out


def _gradients(result, model, constants, te, band, sides):
    """d(value)/d(fitted parameters) for levels or lines.

    `sides` is a list of (state, sign, quantum numbers of each item). Returns (g, covariance)."""
    d = result._design
    if d is None:
        raise InputError("This result has no covariance to predict from.", "fit")
    keys, T, nf, rot = d["keys"], d["T"], d["n_float"], d["rot"]
    bid = d["main"] if band is None else str(band)
    names = [c.name for c in model.constants]
    c = {s: np.array([_real(v, f"Each {s} constant") for v in constants[s]])
         for s in (STATES[:1] if rot else STATES)}
    fitted = T @ np.array([p["value"] for p in result.params[:nf]]) + d["c"]
    for (state, name, kb), v in zip(keys, fitted):
        if kb == bid and state != "te":
            c[state][names.index(name)] = v
    n = len(sides[0][2])
    G = np.zeros((n, len(keys)))
    for state, sign, qns in sides:
        qn = np.array(qns, int).reshape(n, len(model.qn_names))
        if not n:
            continue
        needed = getattr(model, "jmax_for", None) or (
            lambda q: int(q[:, model.qn_names.index("J")].max()))
        jmax = needed(qn)
        if not 0 <= jmax <= MAX_JMAX:
            raise InputError(f"A level is beyond J max, which is at most {MAX_JMAX}.", "fit")
        levels = model.levels(c[state], jmax)
        where = {tuple(x): i for i, x in enumerate(levels.qn.tolist())}
        missing = [q for q in qn.tolist() if tuple(q) not in where]
        if missing:
            raise InputError(f"There is no level {model.format_qn(missing[0])}.", "fit")
        der = model.derivatives(levels, np.array([where[tuple(q)] for q in qn.tolist()]))
        for j, (s, name, kb) in enumerate(keys):
            if kb == bid and s == state:
                G[:, j] += sign * der[:, names.index(name)]
    g = G @ T
    return g, result.covariance[:nf, :nf]


def _propagate(g, cov):
    bad = ~np.isfinite(np.diag(cov))
    ok = ~bad
    var = np.einsum("ij,jk,ik->i", g[:, ok], cov[np.ix_(ok, ok)], g[:, ok])
    out = np.sqrt(np.maximum(var, 0.0))
    out[(np.abs(g[:, bad]) > 0).any(1)] = np.nan
    return out


def predict_errors(result: FitResult, model, *, constants, transitions, band=None) -> np.ndarray:
    """Standard uncertainty of each predicted line from the covariance of a fit.

        sigma^2(nu) = g^T cov g,   g_k = d nu / d p_k = dE'/dp_k - dE''/dp_k

    `transitions` is a sequence of (lower quantum numbers, upper quantum numbers) of the model;
    `constants` is ``{"ground": [...], "excited": [...]}`` as passed to the fit (fitted values
    are put in). `band` is the band id for a fit of several bands (default: the first). A
    transition that depends on an undetermined constant gets NaN. Derived constants count through
    their constraints."""
    transitions = list(transitions)
    rot = result._design["rot"] if result._design else False
    sides = [("ground", -1.0, [t[0] for t in transitions]),
             ("ground" if rot else "excited", 1.0, [t[1] for t in transitions])]
    g, cov = _gradients(result, model, constants, 0.0, band, sides)
    d = result._design
    for j, (s, _, kb) in enumerate(d["keys"][:d["n_float"]]):
        if s == "te" and kb == (d["main"] if band is None else str(band)):
            g[:, j] = 1.0
    return _propagate(g, cov)


def predict_level_errors(result: FitResult, model, *, state, constants, levels,
                         band=None) -> np.ndarray:
    """Standard uncertainty of the energies of `levels` (quantum numbers) of `state` ("ground" or
    "excited"), relative to the lowest level of the ground state's energy zero; Te is not
    included."""
    if state not in STATES:
        raise InputError("The state must be ground or excited.", "state")
    g, cov = _gradients(result, model, constants, 0.0, band, [(state, 1.0, list(levels))])
    return _propagate(g, cov)


def reject_outliers(model, *, threshold: float = 3.0, max_rejections: int | None = None, **kw):
    """Fit, drop the line with the largest |Studentised residual| if it is beyond `threshold`, and
    fit again, until no line is beyond it. Returns (FitResult, ids of the dropped lines).

    Lines of other bands are switched off (``active = False``) rather than dropped. One line at a
    time, because one misassigned line can make good lines look bad."""
    threshold = _real(threshold, "The threshold")
    if kw.get("differences"):
        raise InputError("A combination difference does not tell which of its two lines is wrong. "
                         "Reject outliers in a fit of the lines or of term values.", "differences")
    kw = dict(kw, outlier_threshold=threshold)
    assignments, bands, rejected = list(kw.pop("assignments")), list(kw.pop("bands", ())), []
    while True:
        res = fit_lines(model, assignments=assignments, bands=bands, **kw)
        st = res.statistics
        rows = [r for r in st["residuals"] if math.isfinite(r["studentised"])]
        if not rows or st["dof"] <= 1 or (max_rejections is not None
                                          and len(rejected) >= max_rejections):
            return res, rejected
        worst = max(rows, key=lambda r: abs(r["studentised"]))
        if abs(worst["studentised"]) <= threshold:
            return res, rejected
        for i in worst["ids"]:
            if isinstance(i, tuple):
                bands = [dataclasses.replace(b, assignments=[
                    a | {"active": False} if a["id"] == i[1] else a for a in b.assignments])
                    if b.id == i[0] else b for b in bands]
            else:
                assignments = [a for a in assignments if a["id"] != i]
            rejected.append(i)


def round_and_refit(model, **kw) -> dict:
    """Round the constants to the fewest digits the data allow (Le Roy's sequential rounding).

    Fit; round the constant with the largest relative error to its rounding sensitivity; fix it;
    fit the others again, which absorbs the rounding; repeat until every constant is rounded.
    Returns ``{"values": [{"param", "state", "name", "band", "value", "text", "sensitivity"}],
    "sigma_before", "sigma_after"}``, where both sigmas count the original number of fitted
    constants, so they can be compared."""
    if kw.get("calibrate"):
        raise InputError("Round and refit does not handle calibration parameters. Fix them first.",
                         "calibrate")
    res = fit_lines(model, **kw)
    d = res._design
    vary = list(d["keys"][:d["n_float"]])
    dof0, sigma0 = res.statistics["dof"], res.sigma
    steps, current = [], res
    while vary:
        params = current.params[:len(vary)]
        if any(p["error"] is None for p in params):
            raise InputError("Round and refit needs every constant determined. Fix the "
                             "undetermined ones first.", "fit")
        rel = [p["error"] / abs(p["value"]) if p["value"] else math.inf for p in params]
        i = int(np.argmax(rel))
        sens = current.statistics["parameters"][i]["sensitivity"]
        value, text = stats.round_to_sensitivity(params[i]["value"], sens)
        order = list(vary)
        key = vary.pop(i)
        steps.append({"param": _label(key[0], key[1], params[i].get("band_name")), "state": key[0],
                      "name": key[1], "band": key[2], "value": value, "text": text,
                      "sensitivity": sens})
        kw = _with_value(model, kw, key, value)
        for p, k in zip(params, order):                     # start the others where they were
            if k in vary:
                kw = _with_value(model, kw, k, p["value"])
        kw["vary"] = list(vary)
        if vary:
            current = fit_lines(model, **kw)
    final = evaluate_lines(model, **dict(kw, vary=()))
    return {"values": steps, "sigma_before": sigma0,
            "sigma_after": math.sqrt(final["chisq"] / dof0)}


def constants_by_group(model, *, by, fit=None, workers=None, **kw) -> dict:
    """Effective constants of parts of the data, to see where the model breaks down.

    The lines are fitted as a whole first. Then the constants in `fit` (for example ``[("excited", "B")]``,
    default: all fitted ones) are fitted again to each group of lines by itself, with all others at
    the values of the whole fit. A constant that drifts with J or K shows a missing distortion term; one that
    jumps shows a local perturbation.

    `by` is (state, name of a quantum number), e.g. ``("excited", "Ka")``, or a function of an assignment.
    Only the first band is divided. Returns ``{"whole": FitResult, "groups": [{"group", "n_lines",
    "sigma", "params": [{"state", "name", "value", "error", "change", "pull"}]}], "constancy": [{"state", "name",
    "chisq", "dof", "p_value"}]}``. `change` is the difference from the whole fit and `pull` is change / error.
    `constancy` tests whether all groups agree with their weighted mean; a small p_value means they do not.
    The whole fit contains each group, so for the right model the pulls are smaller than 1 and p_value
    is on the cautious side. A group with too few lines has "error" in place of its results. The groups
    run on several threads."""
    whole = fit_lines(model, **kw)
    if kw.get("bands") and len(kw["bands"]) > 1:
        raise InputError("Divide one band at a time: pass its assignments without bands.", "bands")
    if kw.get("correlations") or kw.get("differences"):
        raise InputError("Groups need plain lines, without correlations or combination differences.", "fit")
    lines = list(kw["assignments"])
    if callable(by):
        group_of = by
    else:
        state, name = by
        if state not in STATES or name not in model.qn_names:
            raise InputError(f"There is no quantum number {name} of a {state} state.", "by")
        k, side = list(model.qn_names).index(name), "lower" if state == "ground" else "upper"

        def group_of(a):
            return int(a[side][k]) if a.get(side) is not None else None
    for p in whole.params[:whole._design["n_float"]] + whole.derived:
        kw = _with_value(model, kw, (p["state"], p["name"], whole._design["main"]), p["value"])
    vary = [tuple(k)[:2] for k in (fit or [k[:2] for k in whole._design["keys"][:whole._design["n_float"]]])]
    groups = {}
    for a in lines:
        g = group_of(a)
        if g is not None:
            groups.setdefault(g, []).append(a)
    kw |= {"vary": vary, "scale_errors": False, "priors": (), "robust": None, "calibrate": None,
           "constraints": ()}
    factor = whole.sigma if whole.statistics["errors_scaled"] else 1.0
    start = {(p["state"], p["name"]): p["value"] for p in whole.params[:whole._design["n_float"]]}

    def one(item):
        g, mine = item
        out = {"group": g, "n_lines": len(mine)}
        try:
            res = fit_lines(model, **dict(kw, assignments=mine))
        except FitCancelled:
            raise
        except InputError as e:
            return out | {"error": str(e)}
        out |= {"sigma": res.sigma, "params": []}
        for p in res.params:
            error = None if p["error"] is None else p["error"] * factor
            change = p["value"] - start.get((p["state"], p["name"]), p["start"])
            out["params"].append({"state": p["state"], "name": p["name"], "value": p["value"], "error": error,
                                  "change": change, "pull": change / error if error else None})
        return out
    rows = map_tasks(one, sorted(groups.items(), key=lambda x: (isinstance(x[0], str), x[0])), workers)
    tests = []
    for i, (state, name) in enumerate(vary):
        good = [r["params"][i] for r in rows if "params" in r and r["params"][i]["error"]]
        v, w = np.array([p["value"] for p in good]), np.array([p["error"] ** -2.0 for p in good])
        chisq = float(w @ (v - w @ v / w.sum()) ** 2) if len(v) else 0.0
        tests.append({"state": state, "name": name, "chisq": chisq, "dof": max(len(v) - 1, 0),
                      "p_value": float(chi2.sf(chisq, len(v) - 1)) if len(v) > 1 else None})
    return {"whole": whole, "groups": rows, "constancy": tests}


def multi_start(model, *, starts: int = 24, bounds=None, spread: float = 0.02, seed: int = 0, workers=None,
                progress=None, **kw) -> dict:
    """Fit from many random starting points, to find out whether the minimum is the only one.

    `bounds` maps fitted constants, named as in `vary`, to (lowest, highest) start value. A constant
    without bounds starts within ``spread * |value|`` of its given value. The first start is the values as
    given. The fits run on several threads (`workers`; results do not depend on their number). `kw` are the
    arguments of :func:`fit_lines`; ``progress(done, starts)`` is called after each fit.

    Returns ``{"best": FitResult, "minima": [...], "starts", "failed", "not_converged"}``. Each of `minima`, the
    lowest chisq first, is a distinct converged result: ``{"chisq", "sigma", "count" (how many starts
    led to it), "params" (fitted values), "starts" (numbers of these starts), "fit"}``. Two results are the same
    if they agree in chisq to 1e-6 relative and in all determined constants within 1 % of their errors.
    Label tracking matters here: lines keep the levels that they have at each starting point, so bounds
    wide enough to reorder levels give minima with a different assignment."""
    starts = int(starts)
    if not 1 <= starts <= 10000:
        raise InputError("The number of starts must be between 1 and 10000.", "starts")
    if not 0 <= _real(spread, "The spread") <= 1:
        raise InputError("The spread must be between 0 and 1.", "spread")
    system, _ = _build(model, kw)                           # checks the input once
    keys, p0 = system.keys[:system.n_float], system.start[:system.n_float]
    low, high = p0 - spread * np.abs(p0), p0 + spread * np.abs(p0)
    for key, (a, b) in dict(bounds or {}).items():
        full = (*key[:2], key[2] if len(key) > 2 else system.main)
        if full not in keys:
            raise InputError(f"{_label(*key[:2])} is not fitted, so it has no bounds.", "bounds")
        a, b = _real(a, "A bound"), _real(b, "A bound")
        if a > b:
            raise InputError(f"The bounds of {_label(*key[:2])} are in the wrong order.", "bounds")
        low[keys.index(full)], high[keys.index(full)] = a, b
    points = low + (high - low) * np.random.default_rng(seed).random((starts, len(keys)))
    points[0] = p0
    lock, done = threading.Lock(), [0]

    def one(p):
        mine = kw
        for key, v in zip(keys, p):
            mine = _with_value(model, mine, key, float(v))
        try:
            out = fit_lines(model, **mine)
        except FitCancelled:
            raise
        except InputError:
            out = None
        with lock:
            done[0] += 1
            if progress:
                progress(done[0], starts)
        return out
    try:
        results = map_tasks(one, points, workers, cancel=kw.get("cancel"))
    except Cancelled:
        raise FitCancelled from None
    minima = []
    order = sorted((i for i, r in enumerate(results) if r is not None and r.converged),
                   key=lambda i: (results[i].chisq, i))
    noise = system.noise ** 2
    for i in order:
        r = results[i]
        for m in minima:
            s = m["fit"]
            if abs(r.chisq - s.chisq) <= 1e-6 * s.chisq + noise and all(
                    p["error"] is None or q["error"] is None
                    or abs(p["value"] - q["value"]) <= 0.01 * q["error"] + 1e-9 * abs(q["value"])
                    for p, q in zip(r.params, s.params)):
                m["starts"].append(i)
                m["count"] += 1
                break
        else:
            minima.append({"chisq": r.chisq, "sigma": r.sigma, "count": 1, "starts": [i], "fit": r,
                           "params": [p["value"] for p in r.params]})
    if not minima:
        raise InputError("No start led to a converged fit. Use narrower bounds.", "bounds")
    failed = sum(r is None for r in results)
    return {"best": minima[0]["fit"], "minima": minima, "starts": starts, "failed": failed,
            "not_converged": starts - failed - len(order)}


def compare_fits(smaller: FitResult, larger: FitResult) -> dict:
    """F-test and information criteria for two nested fits to the same observations; `larger`
    has the extra parameters. ``delta_*`` are larger minus smaller: negative favours the larger."""
    n = smaller.statistics["n_observations"]
    if larger.statistics["n_observations"] != n:
        raise InputError("The two fits must use the same observations.", "fit")
    try:
        out = stats.f_test(smaller.chisq, smaller.n_params, larger.chisq, larger.n_params, n)
    except ValueError as e:
        raise InputError(str(e), "fit") from None
    a, b = smaller.statistics["information"], larger.statistics["information"]
    for name in ("aic", "aicc", "bic", "aic_known", "bic_known"):
        out[f"delta_{name}"] = None if a[name] is None or b[name] is None else b[name] - a[name]
    return out


def parameter_tests(model, *, candidates=(), alpha: float = 0.05, **kw) -> dict:
    """Test each fitted constant by removing it, and each of `candidates` by adding it.

    Removing a constant fixes it at its starting value (usually 0 for a distortion constant).
    Returns ``{"base": {...}, "tests": [{"param", "action", "t", "f", "p_value", "delta_aic",
    "delta_bic", "significant"}]}``; `t` is value / error in the fit that has the constant,
    `significant` is p_value < alpha. A fit that fails gives an entry with "error"."""
    base = fit_lines(model, **kw)
    d = base._design
    keys = list(d["keys"][:d["n_float"]])
    tests = []

    def entry(label, action, small, large, p):
        out = {"param": label, "action": action,
               "t": p["value"] / p["error"] if p["error"] else None}
        out |= compare_fits(small, large)
        out["significant"] = bool(out["p_value"] < alpha)
        return out
    for i, key in enumerate(keys):
        label = base.statistics["parameters"][i]["param"]
        try:
            small = fit_lines(model, **dict(kw, vary=[k for k in keys if k != key]))
            tests.append(entry(label, "remove", small, base, base.params[i]))
        except InputError as e:
            tests.append({"param": label, "action": "remove", "error": str(e)})
    for cand in candidates:
        try:
            big = fit_lines(model, **dict(kw, vary=keys + [tuple(cand)]))
            if big.n_params == base.n_params:
                raise InputError(f"{' '.join(map(str, cand))} is fitted already.", "fit")
            label = big.statistics["parameters"][len(keys)]["param"]
            tests.append(entry(label, "add", base, big, big.params[len(keys)]))
        except InputError as e:
            tests.append({"param": " ".join(map(str, cand)), "action": "add", "error": str(e)})
    return {"base": {"chisq": base.chisq, "sigma": base.sigma, "n_params": base.n_params,
                     "information": base.statistics["information"]}, "tests": tests}


__all__ = ["FitCancelled", "FitResult", "check_derivatives", "combination_differences", "compare_fits",
           "constants_by_group", "evaluate_lines",
           "fit_lines", "multi_start", "parameter_tests", "predict_errors", "predict_level_errors",
           "reject_outliers", "residual_groups", "round_and_refit"]
