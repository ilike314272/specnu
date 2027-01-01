"""Energies of levels from assigned lines, without a model for them.

`fit_term_values` takes the energy of every assigned level of one state, or of both, as a free
parameter. Ritz's combination principle is the whole model:

    nu_i = T'_u(i) - E''_l(i)

With one state free, the other one follows its Hamiltonian, whose constants can be fitted in the same
step. The free energies enter linearly, so they are eliminated exactly: the constants follow from the
combination differences (see :func:`specnu.fit.combination_differences`), and then each energy is a
weighted mean over its lines,

    T_u = sum_i w_i (nu_i + E''_i) / sum_i w_i,
    cov(T_u, T_v) = delta_uv / sum_i w_i + g_u cov(constants) g_v,

with g_u the weighted mean of dE''/dp. This is the joint least-squares solution, not an approximation.

With both states free, the lines form a graph whose vertices are the levels. Each connected part has
one energy that the lines cannot tell; it is set by the reference level of that part.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import stats
from .core.blas import one_thread
from .fit import FitResult, _gradients, _Lines, _real, _weight, fit_lines
from .session import STATES, Band, InputError

#: Most free levels with both states free: their covariance is a full matrix.
MAX_LEVELS = 6000


@dataclass(eq=False)
class TermValues:
    """Outcome of :func:`fit_term_values`.

    `levels` has one row per free level: ``{"state", "qn", "label", "energy", "error", "n_lines",
    "rms" (of the residuals of its lines), "calculated" (by the constants as given), "difference"
    (energy - calculated), "component", "reference" (True if its energy was held)}``, in the order of
    rows and columns of `covariance`. Energies are in the units of the lines and include Te for the
    excited state. An energy from a single line has n_lines = 1: nothing checks it.

    `lines` has one row per line: ``{"id", "observed", "calculated", "residual", "uncertainty", "weighted",
    "leverage", "studentised"}``. `fit` is the :class:`specnu.fit.FitResult` of the constants of the other
    state, or None. `skipped` lists blended lines, which were not used."""
    levels: list[dict]
    covariance: np.ndarray
    lines: list[dict]
    chisq: float
    dof: int
    sigma: float | None
    fit: FitResult | None = None
    skipped: list = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    components: int = 1

    def to_dict(self, covariance: bool = False) -> dict:
        out = {k: getattr(self, k) for k in ("levels", "lines", "chisq", "dof", "sigma", "skipped",
                                             "warnings", "components")}
        out["params"] = self.fit.params if self.fit else []
        if covariance:
            out["covariance"] = self.covariance
        return stats.json_safe(out)

    def energy(self, qn, state="excited") -> float:
        """Energy of one level."""
        for row in self.levels:
            if row["state"] == state and tuple(row["qn"]) == tuple(qn):
                return row["energy"]
        raise KeyError(tuple(qn))

    def observations(self, *, min_lines: int = 1) -> list[dict]:
        """The energies as observations of levels for :func:`specnu.fit.fit_lines`, with their errors as
        uncertainties. Their correlations are left out; `covariance` has them."""
        return [{"id": f"{r['state'][0]}{k}", "kind": "level", "state": r["state"], "level": r["qn"],
                 "observed": r["energy"], "uncertainty": r["error"]} for k, r in enumerate(self.levels)
                if r["n_lines"] >= min_lines and r["error"]]


@one_thread()
def fit_term_values(model, *, mode="electronic", te=0.0, constants, assignments, state="excited",
                    vary=(), references=(), default_uncertainty=None, scale_errors=True,
                    **options) -> TermValues:
    """Energies of the assigned levels of `state`: "excited", "ground" or "both".

    `assignments` are lines as for :func:`specnu.fit.fit_lines`; blended lines are left out. With one
    state free, `vary` lists constants of the other state to fit at the same time (they need levels that
    at least two lines share), and `options` are passed on to that fit (constraints, priors, `cancel`...).
    With "both", each connected part of the level scheme is tied to one level: the first of `references`
    (pairs (state, quantum numbers)) that it contains, otherwise its lowest level of the ground state.
    The reference keeps the energy that `constants` give it. A rotational spectrum has one state, so
    it needs "both".

    With `scale_errors` the covariance is multiplied by sigma^2 = chisq / dof, as in the line fit,
    unless there are no degrees of freedom."""
    if state not in (*STATES, "both"):
        raise InputError("The free levels must be ground, excited or both.", "state")
    rot = mode == "rotational"
    if rot and state != "both":
        raise InputError("In a rotational spectrum both levels of a line belong to one state. Use both.", "state")
    if state == "both" and (vary or options):
        raise InputError("With the levels of both states free there are no constants to fit.", "vary")
    lines, skipped = [], []
    for a in assignments:
        if (a.get("kind") or "line") != "line":
            raise InputError("Term values are fitted to lines only.", "fit")
        (skipped if a.get("blend") not in (None, False) else lines).append(a)
    skipped = [a["id"] for a in skipped]
    if not lines:
        raise InputError("Assign at least one line that is not blended.", "fit")
    warnings = ([f"{len(skipped)} blended line{'s' * (len(skipped) > 1)} not used."] if skipped else [])
    scale = 1.0 if default_uncertainty is None else 1.0 / _real(default_uncertainty, "The default uncertainty") ** 2
    nu = np.array([_real(a["observed"], "Each observed frequency") for a in lines])
    w = np.array([_weight(a, scale) for a in lines])
    sides = [("ground", [tuple(int(v) for v in a["lower"]) for a in lines]),
             ("ground" if rot else "excited", [tuple(int(v) for v in a["upper"]) for a in lines])]
    energies = [_energies(model, s, q, constants, 0.0 if s == "ground" else _real(te, "Te")) for s, q in sides]
    if state == "both":
        out = _both(sides, energies, nu, w, references)
        fit = None
    else:
        out, fit = _one(model, state, sides, energies, nu, w, constants, te, vary, lines,
                        default_uncertainty, options, warnings, scale_errors)
    keys, T, cov, calc, leverage, n_free, component, held = out
    r = nu - calc
    chisq, dof = float(w @ (r * r)), len(nu) - n_free
    if fit:
        chisq += sum(x["weighted"] ** 2 for x in fit.statistics["priors"])
    sigma = math.sqrt(chisq / dof) if dof > 0 else None
    if scale_errors and sigma is not None:
        cov = cov * sigma ** 2
    if not dof:
        warnings.append("There are as many free parameters as lines, so the residuals are zero and the errors "
                        "rest on the stated uncertainties.")
    weighted = r * np.sqrt(w)
    student = stats.studentised(weighted, leverage, sigma if scale_errors and sigma else 1.0)
    known = {(s, q): e for (s, qs), es in zip(sides, energies) for q, e in zip(qs, es)}
    of = {k: [] for k in keys}
    for (s, qs) in sides:
        for i, q in enumerate(qs):
            if (s, q) in of:
                of[s, q].append(i)
    rows = [{"state": s, "qn": list(q), "label": model.format_qn(q), "energy": float(T[k]),
             "error": float(math.sqrt(cov[k, k])) if np.isfinite(cov[k, k]) else None, "n_lines": len(of[s, q]),
             "rms": float(math.sqrt(np.mean(r[of[s, q]] ** 2))), "calculated": float(known[s, q]),
             "difference": float(T[k] - known[s, q]), "component": int(component[k]), "reference": k in held}
            for k, (s, q) in enumerate(keys)]
    table = [{"id": a["id"], "observed": float(nu[i]), "calculated": float(calc[i]), "residual": float(r[i]),
              "uncertainty": float(1 / math.sqrt(w[i])), "weighted": float(weighted[i]),
              "leverage": float(leverage[i]), "studentised": float(student[i])} for i, a in enumerate(lines)]
    return TermValues(rows, cov, table, chisq, dof, sigma, fit, skipped, warnings, int(max(component) + 1))


def _energies(model, state, qns, constants, origin):
    """Calculated energies of the levels `qns`."""
    # a level observation for each: this checks the constants and the quantum numbers as well
    obs = [{"id": i, "kind": "level", "state": state, "level": q, "observed": 0.0} for i, q in enumerate(qns)]
    rows = _Lines(Band("", "", model, origin, constants, {}, {}, obs), state == "ground", [], "label")
    return -rows.residuals(np.empty(0))


def _one(model, state, sides, energies, nu, w, constants, te, vary, lines, default_uncertainty, options,
         warnings, scale_errors):
    k = STATES.index(state)
    other = STATES[1 - k]
    vary = list(vary)
    if any(tuple(v)[0] not in (other, *(("te",) if other == "excited" else ())) for v in vary):
        raise InputError(f"Only constants of the {other} state can be fitted, because the levels of the "
                         f"{state} state are free.", "vary")
    if any(tuple(v)[0] == "te" for v in vary):
        raise InputError("Te is not separable from the energies of the ground state. Keep it fixed.", "vary")
    keys = list(dict.fromkeys((state, q) for q in sides[k][1]))
    at = {key: i for i, key in enumerate(keys)}
    group = np.array([at[state, q] for q in sides[k][1]])
    total = np.bincount(group, w)
    fit, e, cov = None, energies[1 - k], np.zeros((len(keys), len(keys)))
    g = np.zeros((len(nu), 0))
    if vary:
        fit = fit_lines(model, mode="electronic", te=te, constants=constants, vary=vary, assignments=lines,
                        differences=other, default_uncertainty=default_uncertainty, scale_errors=scale_errors,
                        **options)
        warnings += [t for t in fit.warnings if "not used" not in t]
        g, c = _gradients(fit, model, constants, te, None, [(other, 1.0, [list(q) for q in sides[1 - k][1]])])
        c = c / (fit.sigma ** 2 if scale_errors and fit.sigma else 1.0)
        fitted = {s: np.array(v, float) for s, v in constants.items()}
        names = [x.name for x in model.constants]
        for p in [*fit.params, *fit.derived]:
            fitted[p["state"]][names.index(p["name"])] = p["value"]
        e = _energies(model, other, sides[1 - k][1], fitted, 0.0 if other == "ground" else float(te))
        bad = ~np.isfinite(np.diag(c))
        # a combination that the differences do not determine shifts the energies by an unknown amount
        lost = (np.abs(g[:, bad]) > 0).any(1)
        mean = np.zeros((len(keys), g.shape[1]))
        np.add.at(mean, group, g * w[:, None])
        mean /= total[:, None]
        cov = mean[:, ~bad] @ c[np.ix_(~bad, ~bad)] @ mean[:, ~bad].T
        unknown = np.bincount(group, lost) > 0
        cov[unknown] = cov[:, unknown] = np.nan
    T = np.bincount(group, w * (nu + e if state == "excited" else e - nu)) / total
    calc = T[group] - e if state == "excited" else e - T[group]
    cov[np.diag_indices_from(cov)] += 1 / total
    leverage = w / total[group]
    if vary:
        dev = g[:, ~bad] - mean[group][:, ~bad]
        leverage = leverage + w * np.einsum("ij,jk,ik->i", dev, c[np.ix_(~bad, ~bad)], dev)
    n_free = len(keys) + (fit.n_params - fit.statistics["n_priors"] if fit else 0)
    return (keys, T, cov, calc, leverage, n_free, np.zeros(len(keys), int), set()), fit


def _both(sides, energies, nu, w, references):
    keys = list(dict.fromkeys((s, q) for s, qs in sides for q in qs))
    if len(keys) > MAX_LEVELS:
        raise InputError(f"At most {MAX_LEVELS} levels can be fitted at once; there are {len(keys)}.", "fit")
    at = {key: i for i, key in enumerate(keys)}
    lo, up = (np.array([at[s, q] for q in qs]) for s, qs in sides)
    if (lo == up).any():
        raise InputError("A line needs two different levels.", "fit")
    known = np.empty(len(keys))
    for idx, e in zip((lo, up), energies):
        known[idx] = e
    n = len(keys)
    count, part = connected_components(csr_matrix((np.ones(len(nu)), (lo, up)), (n, n)), directed=False)
    wanted = {}
    for item in references:
        try:
            s, q = item
            i = at[str(s), tuple(int(v) for v in q)]
        except (TypeError, ValueError, KeyError):
            raise InputError("A reference is the (state, quantum numbers) of an assigned level.", "references") from None
        wanted.setdefault(part[i], i)
    T, cov, leverage, held = np.empty(n), np.zeros((n, n)), np.empty(len(nu)), set()
    for c in range(count):
        members = np.flatnonzero(part == c)
        lowest = [i for i in members if keys[i][0] == "ground"]
        ref = wanted.get(c, min(lowest, key=lambda i: known[i]))
        held.add(int(ref))
        free = members[members != ref]
        where = np.full(n, -1)
        where[free] = np.arange(len(free))
        rows = np.flatnonzero(part[lo] == c)
        a, b = where[lo[rows]], where[up[rows]]
        N = np.zeros((len(free), len(free)))
        for i, j, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            ok = (i >= 0) & (j >= 0)
            np.add.at(N, (i[ok], j[ok]), s * w[rows][ok])
        # Solved for the change from the calculated energies, which keeps rounding errors small.
        d = nu[rows] - (known[up[rows]] - known[lo[rows]])
        y = np.zeros(len(free) + 1)                         # the last place takes the reference
        np.add.at(y, b, w[rows] * d)
        np.add.at(y, a, -w[rows] * d)
        size = 1 / np.sqrt(np.diag(N))
        factor = cho_factor(N * np.outer(size, size), lower=True)
        T[ref] = known[ref]
        T[free] = known[free] + size * cho_solve(factor, size * y[:-1])
        V = cho_solve(factor, np.eye(len(free))) * np.outer(size, size)
        cov[np.ix_(free, free)] = V
    leverage = w * (cov[lo, lo] + cov[up, up] - 2 * cov[lo, up])
    return keys, T, cov, T[up] - T[lo], leverage, n - count, part, held


__all__ = ["TermValues", "fit_term_values"]
