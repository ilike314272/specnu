"""Least-squares fit of transition moments and temperature to measured line intensities.

    S = 8 pi^3/(3hc) * nu * |<upper|mu|lower>|^2 * [exp(-E''/kT) - exp(-E'/kT)] / Q * scale * F

in cm/molecule, as in :mod:`specnu.core.simulate`. F is the Herman-Wallis factor

    F = (1 + HW1 m + HW2 m^2)^2      P and R lines, m = -J'' and J'' + 1
    F = (1 + HWQ J''(J'' + 1))^2     Q lines

The parameters are dipole components, transition moments among the constants of the model, the
temperature, a scale (for relative intensities or an unknown amount of molecules) and Herman-Wallis
coefficients. The intensities can be fitted alone, with the molecular constants fixed, or jointly
with line positions: the constants then follow from both, which matters where mixing of states
carries intensity. The iteration and the statistics are those of :mod:`specnu.fit`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import stats
from .core import units as U
from .core.blas import one_thread
from .core.blocks import strengths
from .core.limits import MAX_JMAX
from .core.simulate import truncation
from .fit import (_TOL, FITTABLE, FitCancelled, MAX_ITERATIONS, _iterate, _label, _Lines, _real,
                  _rounded, _setup)
from .session import STATES, Band, InputError

DIPOLES = ("mu_a", "mu_b", "mu_c")
HERMAN_WALLIS = ("HW1", "HW2", "HWQ")
#: (state, name) of every parameter that is no constant of the model. The states "params" and "band"
#: are those of :class:`specnu.session.Session`.
OTHERS = tuple(("params", n) for n in (*DIPOLES, "temperature")) + (("band", "weight"),) \
    + tuple(("hw", n) for n in HERMAN_WALLIS)
#: Relative step of the central differences. Strengths are quadratic in a moment, so these
#: derivatives are exact up to rounding.
_STEP = 1e-4


@dataclass(eq=False)
class IntensityFit:
    """Outcome of :func:`fit_intensities`. `params`, `covariance`, `correlation`, `chisq`, `sigma`,
    `converged`, `message` and `warnings` are as in :class:`specnu.fit.FitResult`. `intensities` and
    `positions` are the residual tables, one row per observation; `sigma_intensities` and
    `sigma_positions` are the root mean square weighted residuals of the two kinds (about 1 each if
    the uncertainties are right)."""
    params: list[dict]
    covariance: np.ndarray
    correlation: np.ndarray
    chisq: float
    sigma: float
    dof: int
    converged: bool
    message: str
    warnings: list[str] = field(default_factory=list)
    intensities: list[dict] = field(default_factory=list)
    positions: list[dict] = field(default_factory=list)
    sigma_intensities: float | None = None
    sigma_positions: float | None = None
    truncation: float = 0.0
    jmax: int = 0

    def to_dict(self) -> dict:
        return stats.json_safe({k: getattr(self, k) for k in self.__dataclass_fields__})

    def value(self, name: str) -> float:
        """The fitted value of the parameter called `name`; ambiguous names need `params`."""
        found = [p["value"] for p in self.params if p["name"] == name]
        if len(found) != 1:
            raise KeyError(name)
        return found[0]

    def summary(self) -> str:
        """Plain ASCII report."""
        out = ["Intensity fit", self.message, ""]
        for p in self.params:
            value, error = _rounded(p["value"], p["error"])
            out.append(f"{_name(p['state'], p['name']):24s} {value:>18s} {error:>14s}")
        out += ["", f"Intensities         {len(self.intensities)}", f"Positions           {len(self.positions)}",
                f"Degrees of freedom  {self.dof}", f"Sigma (weighted)    {self.sigma:.4g}"]
        if self.warnings:
            out += ["", "Warnings"] + [f"- {t}" for t in self.warnings]
        return "\n".join(out).encode("ascii", "replace").decode("ascii") + "\n"


def _name(state, name):
    return name if state in ("params", "band", "hw") else _label(state, name)


class _Strengths:
    """Calculated intensities of assigned lines as a function of everything they depend on."""

    def __init__(self, band, rot, units, spin, jmax, temperature):
        self.model, self.rot, self.units, self.spin = band.model, rot, units, spin
        if jmax is None:            # as high as the partition function needs
            ground = np.array([_real(v, "Each ground constant") for v in band.constants["ground"]])
            jmax = max(_Lines(band, rot, [], "label").jmax["ground"], 1)
            while jmax < MAX_JMAX:
                lower = self.model.levels(ground, jmax)
                if truncation(lower, temperature, units, self._spin(lower)) < 1e-7:
                    break
                jmax = min(MAX_JMAX, int(1.3 * jmax) + 2)
        self.lines = _Lines(band, rot, [], "auto")
        if jmax > self.lines.jmax["ground"]:
            self.lines = _Lines(band, rot, [], "auto", jmax=int(jmax))
        self.jmax = self.lines.jmax["ground"]

    def _spin(self, lower):
        return 1.0 if self.spin is None else np.asarray(self.spin, float)[self.model.spin_class(lower)]

    def levels(self, c):
        """(lower levels, upper levels, index of each line in both) for the constants `c`."""
        q = self.lines
        out = [q._levels(s, c[s]) for s in (STATES[:1] * 2 if self.rot else STATES)]
        return (*out, *(q._where(s, lv, i)[0] for (_, s, _, _), lv, i in zip(q.sides, out, q.index)))

    def squares(self, at, c, dipole):
        """Line strengths in D^2."""
        lower, upper, lo, up = at
        m = self.model
        if hasattr(m, "dipole"):
            dipole = m.dipole(tuple(dipole), c["ground"], c["ground" if self.rot else "excited"])
        bl = np.searchsorted(lower.offset, lo, "right") - 1
        bu = np.searchsorted(upper.offset, up, "right") - 1
        out = np.zeros(len(lo))
        for b, d in sorted(set(zip(bl.tolist(), bu.tolist()))):
            k = np.flatnonzero((bl == b) & (bu == d))
            i, j = lo[k] - lower.offset[b], up[k] - upper.offset[d]
            if hasattr(m, "operators"):
                rows, ri = np.unique(i, return_inverse=True)
                cols, ci = np.unique(j, return_inverse=True)
                terms = m.operators(lower, b, upper, d, dipole)
                if terms:
                    out[k] = strengths(terms, lower.vectors[b][:, rows], upper.vectors[d][:, cols])[ri, ci]
            else:
                out[k] = m.strengths(lower, b, upper, d, dipole)[i, j]
        return out

    def factor(self, at, te, temperature):
        """(what multiplies the strength for scale = 1, its derivative with respect to T)."""
        lower, upper, lo, up = at
        kt, e0 = U.kt(temperature, self.units), lower.energy.min()
        pop = (2 * lower.J + 1) * np.exp(-(lower.energy - e0) / kt) * self._spin(lower)
        Q = float(pop.sum())
        mean = float(pop @ (lower.energy - e0)) / Q             # T dlnQ/dT = mean / kT
        x = (lower.energy[lo] - e0) / kt
        nu = te + upper.energy[up] - lower.energy[lo]
        g = self._spin(lower)
        g = g if np.ndim(g) == 0 else g[lo]
        lower_part, upper_part = np.exp(-x), np.exp(-x - nu / kt)
        a = U.LINE_STRENGTH / U.PER_WAVENUMBER[self.units] * nu * g / Q
        value = a * np.exp(-x) * -np.expm1(-nu / kt)
        slope = a * (x * lower_part - (x + nu / kt) * upper_part) - value * mean / kt
        return value, slope / temperature

    def herman_wallis(self, at, hw):
        lower, upper, lo, up = at
        j, k = lower.rotational_J[lo].astype(float), upper.rotational_J[up].astype(float)
        m = np.where(k > j, j + 1, -j)
        return np.where(k == j, 1 + hw[2] * j * (j + 1), 1 + hw[0] * m + hw[1] * m * m) ** 2


class _Joint:
    """Positions (a :class:`specnu.fit._System`, or None) and intensities as one set of
    observations, with the interface that the iteration of :mod:`specnu.fit` uses. The parameters are
    those of the position fit followed by those that only the intensities depend on."""

    def __init__(self, system, calc, keys, start, fixed, te, constants, rows, observed, sigma):
        self.system, self.calc, self.keys = system, calc, keys
        self.np = system.n_params if system else 0
        self.fixed = fixed                                  # (state, name) -> value, unless fitted
        self.te, self.constants_ = te, constants
        self.rows, self.observed, self.sigma = rows, observed, sigma
        self.names = [c.name for c in calc.model.constants]
        self.start = np.concatenate([system.start if system else np.empty(0), start])
        self.n_params = len(self.start)
        self.n_positions = system.n_total if system else 0
        self.n_total = self.n_positions + len(rows)
        self.noise = (system.noise if system else 0.0) + 1e-13 * float(np.linalg.norm(observed / sigma))
        self.typical = np.ones(self.n_params)
        self.informed = np.zeros(self.n_params, bool)

    def _inputs(self, p):
        """(Te, constants, values of the other parameters) at the parameters p."""
        te, c = self.te, {s: v.copy() for s, v in self.constants_.items()}
        other = dict(self.fixed)
        if self.system:
            for (state, name, _), v in zip(self.system.keys, self.system.constants(p[:self.np])):
                if state == "te":
                    te = v
                else:
                    c[state][self.names.index(name)] = v
        for key, v in zip(self.keys, p[self.np:]):
            if key in other:
                other[key] = v
            else:
                c[key[0]][self.names.index(key[1])] = v
        return te, c, other

    def intensities(self, p, levels=None):
        """(calculated intensities of the observations, their parts, levels), or None."""
        te, c, o = self._inputs(p)
        T = o["params", "temperature"]
        if not T > 0:
            return None
        try:
            with np.errstate(all="ignore"):
                at = self.calc.levels(c) if levels is None else levels
                s = self.calc.squares(at, c, [o["params", n] for n in DIPOLES])
                f, df = self.calc.factor(at, te, T)
                s = s * self.calc.herman_wallis(at, [o["hw", n] for n in HERMAN_WALLIS]) * o["band", "weight"]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        each = s * f
        return (self._sum(each), each, s * df, at) if np.isfinite(each).all() else None

    def _sum(self, each):
        return np.array([each[r].sum() for r in self.rows])

    def residuals(self, p):
        r0, raw = (self.system.residuals(p[:self.np]) if self.system else (np.empty(0), None))
        got = self.intensities(p) if r0 is not None else None
        if got is None:
            return None, None
        diff = self.observed - got[0]
        return np.concatenate([r0, diff / self.sigma]), (raw, diff)

    def _difference(self, p, j, levels=None):
        h = _STEP * (abs(p[j]) or 1.0)
        out = []
        for sign in (1, -1):
            q = p.copy()
            q[j] += sign * h
            out.append(self.intensities(q, levels))
        if None in out:
            raise InputError("The intensities cannot be calculated close to these values.", "fit")
        return (out[0][0] - out[1][0]) / (2 * h)

    def jacobians(self, p):
        _, _, slope, at = self.intensities(p)
        J = np.zeros((len(self.rows), self.n_params))
        for j in range(self.np):
            J[:, j] = self._difference(p, j)
        for j, key in enumerate(self.keys, self.np):
            J[:, j] = self._sum(slope) if key == ("params", "temperature") else self._difference(p, j, at)
        jw = J / self.sigma[:, None]
        if self.system:
            top = np.zeros((self.n_positions, self.n_params))
            top[:, :self.np] = self.system.jacobians(p[:self.np])[0]
            jw = np.vstack([top, jw])
        # a parameter without any effect has a zero column, all others count as determined
        size = np.linalg.norm(jw, axis=0) * np.maximum(np.abs(p), 1e-3)
        return jw, np.where(size > 1e-9, jw / np.where(size > 1e-9, np.linalg.norm(jw, axis=0), 1), 0.0)

    def moved_to(self, p):
        if self.system:
            self.system.moved_to(p[:self.np])
            _, c, _ = self._inputs(p)
            q = self.calc.lines
            c = {s: c[s] for s in q.constants}
            levels = {s: q._levels(s, v) for s, v in c.items()}
            for i, (k, state, _, rows) in enumerate(q.sides):
                q.index[i], share = q._where(state, levels[state], q.index[i])
                q.kept[k][rows] = np.minimum(q.kept[k][rows], share)
            q.reference = levels


@one_thread()
def fit_intensities(model, *, mode, te, constants, dipole, temperature, intensities, vary,
                    units="cm-1", scale=1.0, herman_wallis=(0.0, 0.0, 0.0), spin=None, jmax=None,
                    relative_uncertainty=0.05, assignments=(), scale_errors=True, progress=None,
                    cancel=None, max_iterations=None, tolerance=None, **position_options) -> IntensityFit:
    """Fit transition moments, temperature and other intensity parameters to line intensities.

    `intensities` lists ``{"id", "lower", "upper", "observed"}`` with the integrated intensity of each
    line, and its `uncertainty` in the same unit (default: `relative_uncertainty` times the observed
    value). Lines with the same `blend` label were measured as one feature: give them the same
    observed value, and the sum of their calculated intensities is compared with it. The unit is
    cm/molecule; with any other unit, or relative values, fit the scale.

    `vary` lists what is fitted, as (state, name):

    - ``("params", "mu_a")``, "mu_b", "mu_c" and ``("params", "temperature")``,
    - ``("band", "weight")``: the scale, which multiplies all intensities. It is not separable from a
      common factor of all dipole components: fix one of them,
    - ``("hw", "HW1")``, "HW2", "HWQ": Herman-Wallis coefficients (starting at `herman_wallis`),
    - ``("excited", name)`` or ``("ground", name)``: a constant of the model. Transition moments (kind
      "dipole") need nothing else; constants that move the levels, and ``("te", "te")``, need line
      positions, in `assignments`, as for :func:`specnu.fit.fit_lines`. Both kinds of observation then
      count with their uncertainties, which must be real ones. Of the options of fit_lines,
      `constraints`, `priors`, `correlations`, `default_uncertainty` and `merge_blends` apply to the
      positions.

    `dipole` is (mu_a, mu_b, mu_c) in D, `temperature` in K, `spin` the weights of the model's spin
    classes, and `jmax` the highest J in the partition function (default: as high as needed).
    Intensities are quadratic in the moments: only relative signs within one line matter, and a
    moment must not start at 0 unless it interferes with another one."""
    stop = getattr(cancel, "is_set", cancel)

    def check():
        if stop is not None and stop():
            raise FitCancelled
    check()
    if mode not in ("electronic", "rotational"):
        raise InputError("Mode must be electronic or rotational.", "mode")
    if units not in U.PER_WAVENUMBER:
        raise InputError("The unit must be cm-1, MHz or GHz.", "units")
    rot = mode == "rotational"
    kinds = {c.name: c.kind for c in model.constants}
    position_keys, keys = [], []
    for item in dict.fromkeys(tuple(k) for k in vary):
        if item in OTHERS:
            keys.append(item)
        elif len(item) == 2 and item[0] in (STATES[:1] if rot else STATES) and kinds.get(item[1]) == "dipole":
            keys.append(item)
        elif item == ("te", "te") and not rot or len(item) == 2 and item[0] in STATES \
                and kinds.get(item[1]) in FITTABLE:
            position_keys.append(item)
        else:
            raise InputError(f"{' '.join(map(str, item))} cannot be fitted to intensities.", "vary")
    if not keys and not position_keys:
        raise InputError("Choose at least one parameter to fit.", "vary")
    unknown = set(position_options) - {"constraints", "priors", "correlations", "default_uncertainty",
                                       "merge_blends"}
    if unknown:
        raise InputError(f"Unknown option {sorted(unknown)[0]}.", "fit")
    system, warnings = None, []
    if position_keys:
        if not assignments:
            raise InputError(f"{_label(*position_keys[0])} moves the lines. Give line positions in "
                             "assignments to fit it.", "assignments")
        system, warnings = _setup(model, mode, te, constants, position_keys, assignments, (), "auto",
                                  allow_empty=True, **position_options)
    elif assignments or position_options:
        raise InputError("Line positions are only used if constants that move the lines are fitted.",
                         "assignments")

    intensities = [dict(a) for a in intensities]
    if not intensities:
        raise InputError("Give at least one line intensity.", "intensities")
    temperature = _real(temperature, "The temperature")
    if not temperature > 0:
        raise InputError("The temperature must be greater than 0 K.", "temperature")
    fixed = {("params", n): _real(v, "Each dipole component") for n, v in zip(DIPOLES, dipole, strict=True)}
    fixed |= {("params", "temperature"): temperature, ("band", "weight"): _real(scale, "The scale")}
    fixed |= {("hw", n): _real(v, "Each Herman-Wallis coefficient")
              for n, v in zip(HERMAN_WALLIS, herman_wallis, strict=True)}
    groups = {}
    for i, a in enumerate(intensities):
        b = a.pop("blend", None)
        groups.setdefault(("line", i) if b in (None, False) else ("blend", b), []).append(i)
    rows = [np.array(r) for r in groups.values()]
    observed, sigma = np.empty(len(rows)), np.empty(len(rows))
    for k, r in enumerate(rows):
        a = intensities[r[0]]
        observed[k] = _real(a["observed"], "Each intensity", "intensities")
        if any(intensities[i]["observed"] != a["observed"] for i in r):
            raise InputError("The lines of one blend need the same observed intensity.", "intensities")
        u = a.get("uncertainty")
        sigma[k] = (abs(observed[k]) * _real(relative_uncertainty, "The relative uncertainty") if u is None
                    else _real(u, "Each uncertainty", "intensities"))
        if not sigma[k] > 0:
            raise InputError("Each intensity needs an uncertainty greater than 0.", "intensities")
    band = Band("", "", model, te, constants, {}, {}, [
        {"id": a["id"], "lower": a["lower"], "upper": a["upper"], "observed": 0.0} for a in intensities])
    calc = _Strengths(band, rot, units, spin, jmax, temperature)
    own = calc.lines.constants                              # checked copies
    start = np.array([fixed[k] if k in fixed else own[k[0]][list(kinds).index(k[1])] for k in keys], float)
    joint = _Joint(system, calc, keys, start, fixed, calc.lines.te, own, rows, observed, sigma)
    n, k = joint.n_total, joint.n_params
    if n <= k:
        raise InputError(f"{k} parameters need at least {k + 1} observations; there are {n}.", "fit")

    p = joint.start.copy()
    r, raw = joint.residuals(p)
    if r is None:
        raise InputError("The starting values do not give finite intensities.", "fit")
    _, each, _, at = joint.intensities(p)
    for i, size in enumerate(each):
        if size == 0 and not any(key[1] in DIPOLES or kinds.get(key[1]) == "dipole" for key in keys):
            raise InputError(f"The line {intensities[i]['id']} has no calculated intensity. Check the "
                             "dipole components and the assignment.", "intensities")
    chisq, count = float(r @ r), [0]

    def report(now):
        if progress:
            progress(count[0], now)
        count[0] += 1
    report(chisq)
    opts = {"method": "lm", "step_scale": 1.0, "tolerance": _TOL if tolerance is None else float(tolerance),
            "max_iterations": MAX_ITERATIONS if max_iterations is None else int(max_iterations)}
    p, r, raw, chisq, lin, iteration, converged = _iterate(joint, p, r, raw, chisq, opts, check, report, [])

    sigma_bar = math.sqrt(chisq / (n - k))
    unknown = np.sqrt((lin.vt[~lin.kept] ** 2).sum(0)) > 1e-5
    half = lin.vt[lin.kept] / lin.s[lin.kept][:, None]
    cov = half.T @ half * (sigma_bar ** 2 if scale_errors else 1.0) / np.outer(lin.scale, lin.scale)
    cov[unknown] = cov[:, unknown] = np.nan
    names = ([x[:2] for x in system.keys[:system.n_float]] if system else []) + list(keys)
    params = [{"state": s, "name": name, "start": float(a), "value": float(b),
               "error": None if u else float(math.sqrt(v))}
              for (s, name), a, b, v, u in zip(names, joint.start, p, np.diag(cov), unknown)]
    labels = [_name(*x) for x in names]
    if unknown.any():
        zero = [t for t, x, u in zip(labels, p, unknown) if u and x == 0]
        text = ", ".join(t for t, u in zip(labels, unknown) if u)
        warnings.append(f"Not determined: {text}. " + (
            "A moment that starts at 0 has no effect to first order; start it from a small value."
            if zero else "Only combinations of these affect the intensities. Fix some of them."))
    corr = stats.correlation(cov)
    for i in range(k):
        for j in range(i):
            if abs(corr[i, j]) > 0.995:
                warnings.append(f"{labels[j]} and {labels[i]} are strongly correlated ({corr[i, j]:+.4f}).")
    got, each, _, at = joint.intensities(p)
    h = (lin.u[:, lin.kept] ** 2).sum(1)
    t = stats.studentised(r, h, sigma_bar if scale_errors else 1.0)
    first = joint.n_positions
    table = [{"ids": [intensities[i]["id"] for i in row], "observed": float(observed[m]),
              "calculated": float(got[m]), "residual": float(observed[m] - got[m]),
              "ratio": float(observed[m] / got[m]) if got[m] else None, "uncertainty": float(sigma[m]),
              "weighted": float(r[first + m]), "leverage": float(h[first + m]),
              "studentised": float(t[first + m])} for m, row in enumerate(rows)]
    positions = []
    if system:
        diff = system.combine(raw[0])
        positions = [{"ids": [system.prob.ids[i] for i in row], "observed": float(system.prob.observed[row[0]]),
                      "residual": float(diff[m]), "uncertainty": float(1 / system.root_w[m]),
                      "weighted": float(r[m]), "leverage": float(h[m]), "studentised": float(t[m])}
                     for m, row in enumerate(system.rows)]
    lost = truncation(at[0], joint._inputs(p)[2]["params", "temperature"], units, calc._spin(at[0]))
    if lost > 1e-3:
        warnings.append(f"J max is too low: {lost:.1%} of the population is in the highest J, so the "
                        "partition function is too small.")
    steps = f"{iteration} iteration{'' if iteration == 1 else 's'}"
    message = (f"Converged after {steps}." if converged else
               f"Not converged after {steps}. Do not trust these values.")
    rms = [math.sqrt(float(np.mean(x ** 2))) if len(x) else None for x in (r[first:], r[:first])]
    return IntensityFit(params, cov, corr, chisq, sigma_bar, n - k, converged, message, warnings, table,
                        positions, rms[0], rms[1], lost, calc.jmax)


__all__ = ["IntensityFit", "fit_intensities"]
