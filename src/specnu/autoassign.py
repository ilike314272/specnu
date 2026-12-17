"""Assign calculated lines to the peaks of a measured spectrum, and fit the constants to them.

Works from constants that are nearly right: from a profile fit, the literature or a fit by hand. Each
round matches calculated lines that stand alone with measured peaks by position and intensity, fits
the constants, throws out lines that do not follow and searches closer next time. A line is left out
whenever there is a second peak or a second line that would do almost as well.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .core.profile import hwhm, synthesize
from .core.simulate import line_list
from .fit import FitCancelled, FitResult, fit_lines
from .profilefit import _background
from .session import InputError, spin_weights


@dataclass
class AutoResult:
    """Outcome of :func:`auto_assign`.

    `assignments` are the new lines, ``{lower, upper, observed, weight}`` with quantum numbers at the
    fitted constants. `fit` is the fit to the new and the given lines, or None if nothing varies.
    `expected` is the number of calculated lines that should be visible and alone, `found` how many of
    them have a peak, `chance` how many would have one if the peaks were placed at random.
    """
    assignments: list[dict]
    fit: FitResult | None
    peaks: int
    expected: int
    found: int
    chance: float
    rounds: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"assignments": [dict(a) for a in self.assignments],
                "fit": None if self.fit is None else self.fit.to_dict(), "peaks": self.peaks,
                "expected": self.expected, "found": self.found, "chance": self.chance,
                "rounds": [dict(r) for r in self.rounds], "warnings": list(self.warnings)}

    def summary(self) -> str:
        """Plain ASCII report."""
        rows = [f"Automatic assignment: {len(self.assignments)} lines assigned to {self.peaks} peaks",
                f"{self.found} of {self.expected} lines that should be visible alone have a peak "
                f"(about {self.chance:.0f} expected by chance)"]
        rows += [f"  ! {w}" for w in self.warnings]
        if self.fit is not None:
            rows += ["", self.fit.summary()]
        return "\n".join(rows)


def pick_peaks(x, y, width, sigma=5.0):
    """(positions, heights, noise) of the peaks that rise `sigma` times the noise above everything
    around them. `width` is the half width of a line. Positions come from a parabola through the top."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5:
        raise InputError("The measured spectrum has too few points.", "data")
    step = float(np.median(np.diff(x)))
    half = max(1, int(round(0.5 * width / step)))
    base, noise = _background(y)
    smooth = y - base
    if half > 1:                    # over half a line width the noise averages out
        smooth = np.convolve(smooth, np.ones(2 * (half // 2) + 1) / (2 * (half // 2) + 1), "same")
    _, quiet = _background(smooth)
    least = max(sigma * quiet, 1e-6 * smooth.max())
    top, _ = find_peaks(smooth, height=least, prominence=least)
    where, height = [], []
    for i in top:
        a, b = max(0, i - max(half, 1)), min(len(x), i + max(half, 1) + 1)
        u = (x[a:b] - x[i]) / step
        c2, c1, c0 = np.polyfit(u, y[a:b] - base, 2)
        at = -c1 / (2 * c2) if c2 < 0 else 0.0
        ok = abs(at) <= half + 0.5
        where.append(x[i] + step * at if ok else x[i])
        height.append(c0 - c1 * c1 / (4 * c2) if ok and c2 < 0 else smooth[i])
    return np.array(where), np.array(height), noise


def _alone(freq, intensity, width):
    """For every line: its share of the intensity within reach, and the height of the profile there.
    Lines that coincide far within the width count as one, carried by the strongest of them."""
    n = len(freq)
    total = np.empty(n)
    for i in range(0, n, 4096):
        near = slice(np.searchsorted(freq, freq[i] - 6 * width),
                     np.searchsorted(freq, freq[min(i + 4096, n) - 1] + 6 * width))
        d = (freq[i:i + 4096, None] - freq[None, near]) / width
        total[i:i + 4096] = (intensity[near] / (1 + d * d)).sum(1)
    group = np.cumsum(np.append(0, np.diff(freq) > 0.1 * width))
    start = np.flatnonzero(np.append(True, np.diff(group) > 0)) if n else np.zeros(0, int)
    together = np.add.reduceat(intensity, start) if n else intensity
    leader = np.zeros(n, bool)
    if n:
        order = np.lexsort((-intensity, group))
        leader[order[np.append(True, np.diff(group[order]) > 0)]] = True
    return np.where(leader, together[group] / total, 0.0), total


def _match(freq, height, peaks, tops, tolerance):
    """One-to-one pairs (line, peak) without close rivals; heights are compared after scaling."""
    i, k = [], []
    for a, f in enumerate(freq):
        near = np.arange(np.searchsorted(peaks, f - tolerance), np.searchsorted(peaks, f + tolerance))
        i += [a] * len(near)
        k += near.tolist()
    i, k = np.array(i, int), np.array(k, int)
    if not len(i):
        return i, k
    ratio = np.log(tops[k] / height[i])
    # the common scale: the densest place among the ratios of all candidates
    s = np.sort(ratio)
    count = np.searchsorted(s, s + 0.7) - np.arange(len(s))
    a = int(count.argmax())
    ratio = ratio - np.median(s[a:a + count[a]])
    cost = ((peaks[k] - freq[i]) / tolerance) ** 2 + (ratio / 0.7) ** 2
    ok = np.abs(ratio) < 1.4
    i, k, cost = i[ok], k[ok], cost[ok]
    if not len(i):
        return i, k
    lines, li = np.unique(i, return_inverse=True)
    spots, ki = np.unique(k, return_inverse=True)
    if len(lines) * len(spots) <= 4_000_000:
        table = np.full((len(lines), len(spots)), 1e3)
        table[li, ki] = cost
        r, c = linear_sum_assignment(table)
        good = table[r, c] < 1e3
        r, c = r[good], c[good]
    else:                           # too many for the optimum: cheapest pairs first
        table, r, c, used, taken = None, [], [], set(), set()
        for q in np.argsort(cost, kind="stable"):
            if li[q] not in used and ki[q] not in taken:
                used.add(li[q]), taken.add(ki[q]), r.append(li[q]), c.append(ki[q])
        r, c = np.array(r, int), np.array(c, int)
    # a pair is safe if neither its line nor its peak has another partner that is about as good
    mine = {(int(a), int(b)): v for a, b, v in zip(li, ki, cost)}
    safe = np.ones(len(r), bool)
    partner = {int(a): (q, mine[int(a), int(b)]) for q, (a, b) in enumerate(zip(r, c))}
    owner = {int(b): (q, mine[int(a), int(b)]) for q, (a, b) in enumerate(zip(r, c))}
    for a, b, v in zip(li.tolist(), ki.tolist(), cost.tolist()):
        for q, best in (x for x in (partner.get(a), owner.get(b)) if x is not None):
            if (r[q], c[q]) != (a, b) and v < best + 0.25:
                safe[q] = False
    return lines[r[safe]], spots[c[safe]]


def auto_assign(model, x, y, *, mode, te, constants, params, units, vary=(), given=(), tolerance=None,
                tracking="auto", max_lines=1000, progress=None, cancel=None) -> AutoResult:
    """Assign lines of the spectrum (x, y) starting from the constants of a session.

    `tolerance` is how far a line may be from its peak in the first round; the default is four half
    widths. `vary` and `constants` are as in :func:`specnu.fit.fit_lines`, and `given` holds
    assignments that stay as they are and take part in the fit. With an empty `vary`, lines are
    assigned at the present constants. ``progress(round, number of lines)`` is called.
    """
    width = hwhm(params["doppler"], params["lorentz"])
    tolerance = 4 * width if tolerance is None else float(tolerance)
    if not (tolerance > 0 and math.isfinite(tolerance)):
        raise InputError("The tolerance must be greater than 0.", "tolerance")
    rotational = mode == "rotational"
    peaks, tops, noise = pick_peaks(x, y, width)
    if not len(peaks):
        raise InputError("No peaks stand out from the noise of the measured spectrum.", "data")
    g, e = (np.array(constants[s], float) for s in ("ground", "excited"))
    te = 0.0 if rotational else float(te)
    names = [c.name for c in model.constants]
    start = {"te": te} | {(s, n): v for s, c in (("ground", g), ("excited", e)) for n, v in zip(names, c.tolist())}
    given = [dict(a) for a in given if a.get("active", True)]
    known = {(*a["lower"], *a["upper"]) for a in given}
    taken = [a["observed"] for a in given]
    weights = spin_weights(model, params)
    least_tolerance = max(0.5 * width, 2 * float(np.median(np.diff(x))))

    def calculated():
        lower = model.levels(g, params["jmax"])
        upper = lower if rotational else model.levels(e, params["jmax"])
        mu = tuple(params[k] for k in ("mu_a", "mu_b", "mu_c"))
        if hasattr(model, "dipole"):
            mu = model.dipole(mu, g, g if rotational else e)
        lines = line_list(model, lower, upper, origin=te, temperature=params["temperature"], dipole=mu,
                          units=units, cutoff=max(params["cutoff"], 1e-4),
                          spin=None if weights is None else weights[model.spin_class(lower)])
        inside = (lines.freq > x[0]) & (lines.freq < x[-1])
        f, s = lines.freq[inside], lines.intensity[inside]
        share, total = _alone(f, s, width)
        return lower, upper, f, s, share, total, lines.lower[inside], lines.upper[inside]

    rounds, fit, chosen, tol, seen_before = [], None, [], tolerance, set()
    for number in range(1, 16):
        if cancel is not None and cancel.is_set():
            raise FitCancelled
        lower, upper, f, s, share, total, i, j = calculated()
        usable = np.flatnonzero(share > 0.75)
        usable = usable[np.argsort(-s[usable], kind="stable")][:max_lines]
        # strong lines first: weak ones have more neighbours and less certain constants
        part = min(1.0, 0.25 * number)
        usable = usable[:max(min(len(usable), 8 * max(len(vary), 2)), int(part * len(usable)))]
        usable = usable[np.argsort(f[usable], kind="stable")]
        free = ~np.array([any(abs(p - t) < 0.5 * width for t in taken) for p in peaks], bool)
        a, b = _match(f[usable], total[usable], peaks[free], tops[free], tol)
        a, b = usable[a], np.flatnonzero(free)[b]
        lines = [{"id": f"auto{n}", "lower": lower.qn[i[p]].tolist(), "upper": upper.qn[j[p]].tolist(),
                  "observed": float(peaks[q]), "weight": 1.0} for n, (p, q) in enumerate(zip(a, b))]
        lines = [l for l in lines if (*l["lower"], *l["upper"]) not in known]
        spread = None
        if vary:
            if len(lines) + len(given) < len(vary) + 2:
                if chosen or tol > 8 * tolerance:
                    break
                raise InputError(f"Only {len(lines)} lines match a peak within {tolerance:.3g} {units}. "
                                 "The constants are too far off, or the tolerance is too small. Try a "
                                 "profile fit first.", "tolerance")
            for _ in range(6):      # without the lines that do not follow the others
                fit = fit_lines(model, mode=mode, te=te, constants={"ground": g, "excited": e},
                                vary=vary, assignments=given + lines, tracking=tracking, cancel=cancel)
                r = np.array([abs(fit.residuals[l["id"]]) for l in lines])
                spread = max(1.4826 * float(np.median(r)), 1e-3 * width)
                keep = r <= max(4 * spread, 0.1 * width)
                if keep.all() or keep.sum() + len(given) < len(vary) + 2:
                    break
                lines = [l for l, k in zip(lines, keep) if k]
            for p in fit.params:
                if p["state"] == "te":
                    te = p["value"]
                else:
                    (g if p["state"] == "ground" else e)[names.index(p["name"])] = p["value"]
            for l in lines:
                l |= fit.relabel.get(l["id"], {})
        chosen = lines
        rounds.append({"tolerance": tol, "lines": len(lines), "spread": spread})
        if progress is not None:
            progress(number, len(lines))
        now = frozenset((*l["lower"], *l["upper"], l["observed"]) for l in lines)
        closest = max(least_tolerance, 4 * spread) if vary else tolerance
        if part == 1 and (now in seen_before or not vary) and tol <= closest * 1.01:
            break
        seen_before.add(now)
        tol = max(closest, tol / 2) if vary else tol

    # how convincing is it? lines that should be seen alone, and those that have a peak
    lower, upper, f, s, share, total, i, j = calculated()
    final = min(tol, tolerance)
    scale = 1.0
    if chosen:
        at = {(*lower.qn[p].tolist(), *upper.qn[q].tolist()): v for p, q, v in zip(i, j, total)}
        pairs = [(tops[np.abs(peaks - l["observed"]).argmin()], at.get((*l["lower"], *l["upper"])))
                 for l in chosen]
        ratios = [a / b for a, b in pairs if b]
        scale = float(np.median(ratios)) if ratios else 1.0
    seen = np.flatnonzero((share > 0.75) & (total * scale > 10 * noise))
    found = sum(1 for v in f[seen] if np.abs(peaks - v).min() <= final)
    density = len(peaks) / (x[-1] - x[0])
    chance = len(seen) * (1 - math.exp(-2 * final * density))
    notes = []
    if not chosen:
        notes.append("No calculated line has a peak of its own. Nothing was assigned.")
    elif len(seen) and found < 0.5 * len(seen):
        notes.append(f"Only {found} of {len(seen)} lines that should be visible have a peak. The "
                     "constants may be wrong, even if the residuals are small.")
    elif len(seen) and found < 2 * chance:
        notes.append("The spectrum is so dense that many matches may be chance. Use a smaller "
                     "tolerance.")
    if fit is not None:
        if rounds[-1]["spread"] > 0.4 * width:
            notes.append(f"The assigned lines scatter by {rounds[-1]['spread']:.2g} {units}, which is "
                         "much for the line width. Some of them are probably wrong.")
        notes += fit.warnings
        for p in fit.params:            # of the whole process, not of its last round
            p["start"] = start["te"] if p["state"] == "te" else start[p["state"], p["name"]]
    for l in chosen:
        del l["id"]
    return AutoResult(chosen, fit, len(peaks), len(seen), found, float(chance), rounds, notes)


__all__ = ["AutoResult", "auto_assign", "pick_peaks"]
