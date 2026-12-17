"""Least-squares fit of molecular constants to assigned line positions.

    nu = te + E_upper(excited constants) - E_lower(ground constants)        electronic
    nu = E_upper(ground constants) - E_lower(ground constants)              rotational

The sum of w (observed - calculated)^2 is minimised with a Levenberg-Marquardt iteration on
the singular value decomposition of the Jacobian. Every column of the Jacobian is scaled to
unit length, so constants of 1 and of 1e-9 are judged alike. Combinations of constants that
the lines do not determine are left at their starting values and reported; they cannot run
away as they would in a plain matrix inversion.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from .core.blas import one_thread
from .core.tracking import follow
from .core.limits import MAX_JMAX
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


class FitCancelled(InputError):
    """The fit was cancelled. Nothing was changed."""

    def __init__(self):
        super().__init__("The fit was cancelled.", "fit")


@dataclass(eq=False)
class FitResult:
    """Outcome of :func:`fit_lines`. Constants are in the units of the input.

    `params` is a list of ``{state, name, start, value, error}`` in the order of `vary`, as
    are the rows of `covariance` and `correlation`. `error` is one standard deviation, scaled
    by `sigma`. For a constant that the lines do not determine, `error` is None and its rows
    and columns are NaN (null in :meth:`to_dict`); its value is then only one of many that
    fit equally well. `residuals` maps assignment ids to observed - calculated. With several
    bands, parameters of the others also have a `band`, and the ids of their assignments are
    (band, id).

    ``chisq = sum(w r^2)``, ``sigma = sqrt(chisq / (n_lines - n_params))`` and `rms` is the
    unweighted root mean square residual. `converged` is True only if a full
    Gauss-Newton step from the result would change the calculated lines by less than 1e-6 of
    the misfit (or by rounding error), or if three almost undamped steps in a
    row lowered chisq by less than one part in a million.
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
                "bands": others}

    def summary(self) -> str:
        """Plain ASCII report. Errors have two significant digits, values match them."""
        rows = [("Constant", "Value", "Error (1 sigma)", "Change")]
        for p in self.params:
            value, error = _rounded(p["value"], p["error"])
            rows.append((_label(p["state"], p["name"], p.get("band_name")), value, error,
                         f"{p['value'] - p['start']:+.3g}"))
        w = [max(len(r[i]) for r in rows) for i in range(4)]
        out = ["Line position fit", self.message, ""]
        out += ["  ".join([r[0].ljust(w[0])] + [r[i].rjust(w[i]) for i in (1, 2, 3)])
                for r in rows]
        out += ["", f"Lines               {self.n_lines}",
                f"Fitted constants    {self.n_params}",
                f"Degrees of freedom  {self.n_lines - self.n_params}",
                f"Sigma (weighted)    {self.sigma:.4g}",
                f"RMS (unweighted)    {self.rms:.4g}"]
        if self.warnings:
            out += ["", "Warnings"] + [f"- {t}" for t in self.warnings]
        return "\n".join(out).encode("ascii", "replace").decode("ascii") + "\n"


def _label(state, name, band=None):
    return ("Te" if state == "te" else f"{state} {name}") + (f" of {band}" if band else "")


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


def _real(value, what):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    if not math.isfinite(value):
        raise InputError(f"{what} must be a finite number.", "fit")
    return value


class _Lines:
    """The assigned lines of one band: calculated frequencies with their derivatives."""

    def __init__(self, band, rot, vary, tracking):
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
        # (constants used, sign in nu) for the lower and the upper level of each line
        self.sides = (("ground", -1.0), ("ground" if rot else "excited", 1.0))

        self.ids = [a["id"] for a in assignments]
        if len(set(self.ids)) != n:
            raise InputError("Two assignments have the same id.", "fit")
        self.observed = np.array([_real(a["observed"], "Each observed frequency")
                                  for a in assignments])
        weight = np.array([_real(a.get("weight", 1.0), "Each weight") for a in assignments])
        if not ((weight >= 1e-12) & (weight <= 1e12)).all():
            raise InputError("Weights must be between 1e-12 and 1e12.", "weight")
        self.root_w = np.sqrt(weight)

        self.jmax, self.index = {}, []
        qns = [self._quantum_numbers([a[k] for a in assignments]) for k in ("lower", "upper")]
        needed = getattr(model, "jmax_for", None) or (
            lambda q: int(q[:, model.qn_names.index("J")].max()))
        for (state, _), qn in zip(self.sides, qns):
            self.jmax[state] = max(self.jmax.get(state, 0), needed(qn))
            if not 0 <= self.jmax[state] <= MAX_JMAX:
                raise InputError(f"A level is beyond J max, which is at most {MAX_JMAX}.", "fit")
        self._cache = {}
        try:
            levels = {s: self._levels(s, self.constants[s]) for s in self.constants}
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            raise InputError("The starting constants do not give finite energies.",
                             "fit") from None
        for (state, _), qn in zip(self.sides, qns):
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
        for state in {s for s, _ in self.vary} - {"te"}:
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
        levels = {s: self._levels(s, v) for s, v in c.items()}
        for k, (state, _) in enumerate(self.sides):
            self.index[k], share = self._where(state, levels[state], self.index[k])
            self.kept[k] = np.minimum(self.kept[k], share)
        self.reference = levels

    def labels(self):
        """Quantum numbers of the (lower, upper) level of every line at the reference."""
        return [self.reference[s].qn[i].tolist() for (s, _), i in zip(self.sides, self.index)]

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
                calc = te
                for (s, sign), i in zip(self.sides, self.index):
                    levels = self._levels(s, c[s])
                    calc = calc + sign * levels.energy[self._where(s, levels, i)[0]]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        return self.observed - calc if np.isfinite(calc).all() else None

    def jacobian(self, p):
        """d nu / d p, shape (lines, constants)."""
        _, c = self._split(p)
        out = np.zeros((len(self.observed), len(self.vary)))
        for (state, sign), i in zip(self.sides, self.index):
            if any(s == state for s, _ in self.vary):
                levels = self._levels(state, c[state])
                d = sign * self.model.derivatives(levels, self._where(state, levels, i)[0])
                for j, (s, _) in enumerate(self.vary):
                    if s == state:
                        out[:, j] += d[:, self.column[j]]
        out[:, [s == "te" for s, _ in self.vary]] = 1.0
        return out


class _Problem:
    """Validated input. All bands together, with one vector of parameters."""

    def __init__(self, bands, mode, vary, tracking):
        if mode not in ("electronic", "rotational"):
            raise InputError("Mode must be electronic or rotational.", "mode")
        if tracking not in ("auto", "overlap", "label"):
            raise InputError("Tracking must be auto, overlap or label.", "tracking")
        rot, main = mode == "rotational", bands[0].id
        by_id = {b.id: b for b in bands}
        self.vary = []
        for state, name, *other in vary:
            b = by_id.get(str(other[0]) if other else main)
            if b is None:
                raise InputError("A constant belongs to a band that takes no part in the fit.", "fit")
            kinds = {c.name: c.kind for c in b.model.constants}
            if (state, name) != ("te", "te"):
                if state not in STATES or name not in kinds:
                    raise InputError(f"Unknown constant {state} {name}.", "fit")
                if kinds[name] == "dipole":
                    raise InputError(f"{name} does not move lines. Use a profile fit for it.", "fit")
                if kinds[name] != "energy":
                    raise InputError(f"{name} cannot be fitted.", "fit")
            if rot and state != "ground":
                raise InputError(f"{_label(state, name)} does not affect a rotational spectrum, "
                                 "so it cannot be fitted.", "fit")
            self.vary.append((str(state), str(name), owner(bands, b, state)))
        self.vary = list(dict.fromkeys(self.vary))
        if not self.vary:
            raise InputError("Tick at least one constant to fit.", "fit")
        n, p = sum(len(b.assignments) for b in bands), len(self.vary)
        if n <= p:
            raise InputError(f"{p} constants need at least {p + 1} assigned lines; "
                             f"there {'is' if n == 1 else 'are'} {n}.", "fit")
        self.start, self.names = np.empty(p), []
        for k, (state, name, bid) in enumerate(self.vary):
            b = by_id[bid]
            self.start[k] = _real(b.te, "Te") if state == "te" else _real(
                b.constants[state][[c.name for c in b.model.constants].index(name)], f"Each {state} constant")
            self.names.append(b.name if bid != main else None)
        self.parts, self.ids, self.typical = [], [], np.zeros(p)
        for b in bands:
            if not b.assignments:
                continue
            at = [k for k, (s, _, bid) in enumerate(self.vary) if owner(bands, b, s) == bid]
            q = _Lines(b, rot, [self.vary[k][:2] for k in at], tracking)
            self.parts.append((q, at))
            self.ids += q.ids if b.id == main else [(b.id, i) for i in q.ids]
            self.typical[at] = np.maximum(self.typical[at], q.typical)
        self.root_w = np.concatenate([q.root_w for q, _ in self.parts])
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


class _Linear:
    """Scaled singular value decomposition of the weighted Jacobian at one point."""

    def __init__(self, prob, p):
        J = prob.jacobian(p)
        self.leverage = np.sqrt((J ** 2).mean(0)) / np.where(prob.typical > 0, prob.typical, 1)
        J = J * prob.root_w[:, None]
        J[:, self.leverage < _NO_EFFECT] = 0.0
        norm = np.linalg.norm(J, axis=0)
        self.scale = np.where(norm > 0, norm, 1.0)
        self.u, self.s, self.vt = np.linalg.svd(J / self.scale, full_matrices=False)
        self.kept = self.s > _RANK * max(self.s[0], 1e-300)

    def project(self, r):
        return np.where(self.kept, self.u.T @ r, 0.0)

    def step(self, g, damping):
        s = np.where(self.kept, self.s, 1.0)
        return self.vt.T @ (s * g / (s * s + damping)) / self.scale


@one_thread()
def fit_lines(model, *, mode, te, constants, vary, assignments, bands=(), tracking="auto",
              progress=None, cancel=None) -> FitResult:
    """Fit the constants in `vary` to the assigned lines. The arguments are not modified.

    `vary` lists ``(state, name)``, with ``("te", "te")`` for the origin. Each assignment has
    `id`, `lower`, `upper`, `observed` and an optional `weight`, which multiplies the squared
    residual. Every assignment passed is used; a blend assigned to several transitions counts
    once per transition unless its weights are lowered.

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
    """
    stop = getattr(cancel, "is_set", cancel)

    def check():
        if stop is not None and stop():
            raise FitCancelled

    check()
    first = Band(bands[0].id if bands else "", "", model, te, constants, {}, {}, list(assignments),
                 share=bands[0].share if bands else {})
    others = [dataclasses.replace(b, assignments=[a for a in b.assignments if a.get("active", True)])
              for b in bands[1:]]
    prob = _Problem([first, *others], mode, vary, tracking)
    before = prob.labels()
    p = prob.start.copy()
    raw = prob.residuals(p)
    if raw is None:
        raise InputError("The starting constants do not give finite energies.", "fit")
    r = raw * prob.root_w
    chisq, damping, iteration, flat = float(r @ r), 0.0, 0, 0
    if progress:
        progress(0, chisq)
    while True:
        check()
        lin = _Linear(prob, p)
        g = lin.project(r)
        # |g| is how far the calculated lines still move, |r| the misfit that remains.
        converged = flat == 3 or bool(
            np.linalg.norm(g) <= max(_TOL * math.sqrt(chisq), prob.noise))
        if converged or iteration == MAX_ITERATIONS:
            break
        slack = prob.noise * (2 * math.sqrt(chisq) + prob.noise)    # rounding error of chisq
        while damping < 1e10:
            check()
            trial = p + lin.step(g, damping)
            raw_t = prob.residuals(trial)
            if raw_t is not None:
                r_t = raw_t * prob.root_w
                if r_t @ r_t <= chisq + slack:
                    break
            damping = max(10 * damping, 1e-4)
        else:
            break                                                   # no downhill step left
        new = float(r_t @ r_t)
        flat = flat + 1 if damping <= 1e-4 and chisq - new <= _FLAT * chisq else 0
        prob.moved_to(trial)
        p, raw, r, chisq = trial, raw_t, r_t, new
        damping = damping / 10 if damping > 1e-4 else 0.0
        iteration += 1
        if progress:
            progress(iteration, chisq)
    out = _result(prob, p, raw, chisq, lin, iteration, converged)
    after = prob.labels()
    for k, aid in enumerate(prob.ids):
        if any(a[k] != b[k] for a, b in zip(before, after)):
            out.relabel[aid] = {"lower": after[0][k], "upper": after[1][k]}
    lost = int((np.minimum(*prob.kept) < 0.5).sum())
    if out.relabel:
        out.warnings.append(f"{len(out.relabel)} assigned line{'s' * (len(out.relabel) > 1)} got new "
                            "quantum numbers, because levels crossed while the constants changed.")
    if lost:
        out.warnings.append(f"{lost} assigned line{'s' * (lost > 1)} could not be followed "
                            "safely: the states changed too much in one step. Check the residuals.")
    return out


def _result(prob, p, raw, chisq, lin, iteration, converged):
    n, k = len(raw), len(p)
    labels = [_label(s, name, band) for (s, name, _), band in zip(prob.vary, prob.names)]
    sigma = math.sqrt(chisq / (n - k))
    # A constant is determined only if it takes no part in the null space. A constant
    # without any effect is a null vector by itself.
    unknown = np.sqrt((lin.vt[~lin.kept] ** 2).sum(0)) > 1e-5
    half = lin.vt[lin.kept] / lin.s[lin.kept][:, None]
    unit = half.T @ half                                        # inverse of the scaled J^T J
    cov = unit * sigma ** 2 / np.outer(lin.scale, lin.scale)
    d = np.sqrt(np.diag(unit))
    corr = np.clip(unit / np.outer(*2 * [np.where(d > 0, d, 1.0)]), -1, 1)
    np.fill_diagonal(corr, 1.0)
    for m in (cov, corr):
        m[unknown] = m[:, unknown] = np.nan
    params = [{"state": s, "name": name, "start": float(a), "value": float(b),
               "error": None if u else float(math.sqrt(c))}
              | ({} if band is None else {"band": bid, "band_name": band})
              for (s, name, bid), band, a, b, c, u in zip(prob.vary, prob.names, prob.start, p,
                                                          np.diag(cov), unknown)]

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
    large = np.array([q["state"] != "te" and q["error"] is not None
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
    return FitResult(params, cov, corr, dict(zip(prob.ids, raw.tolist())), chisq,
                     math.sqrt(float(np.mean(raw ** 2))), sigma, n, k, converged, message, warn)


def _join(labels, mask):
    return ", ".join(t for t, m in zip(labels, mask) if m)


__all__ = ["FitCancelled", "FitResult", "fit_lines"]
