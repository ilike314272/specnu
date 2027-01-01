"""Assign calculated lines to the peaks of a measured spectrum, and fit the constants to them.

Works from constants that are nearly right: from a profile fit, the literature or a fit by hand. They
are refined on the spectrum itself first, which also uses the lines that overlap. Then each round matches calculated lines that stand alone with measured peaks by position and intensity, fits
the constants, throws out lines that do not follow and searches closer next time. A line is left out
whenever there is a second peak or a second line that would do almost as well.

In a crowded spectrum some peaks of other origin lie close to a line. The distances between lines
and peaks are therefore taken as a mixture: those of real pairs scatter around 0 by some multiple of
the error that the noise gives to the peak, those of chance pairs are spread evenly. A pair counts in the fit by its probability to be real.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .core.profile import hwhm, synthesize
from .core import units as U
from .core.simulate import line_list, line_shapes, log_partition
from .fit import FitCancelled, FitResult, fit_lines
from .profilefit import Local, _background
from .session import Band, InputError, mix, owner, spin_weights


#: A line can be assigned to a peak if it makes up at least this part of its calculated height.
SHARE = 0.6


@dataclass
class AutoResult:
    """Outcome of :func:`auto_assign`.

    `params` has the fitted constants as in :class:`specnu.fit.FitResult`. `assignments` are the new
    lines, ``{lower, upper, observed, weight}``, with quantum numbers at the fitted constants and a weight that follows from the height of the peak; also the `band` if it is
    not the first one. `fit` is the fit to the new and the given lines. It is None if nothing varies,
    or if too few lines stand alone; `params` then comes from a fit to the spectrum itself.
    `expected` is the number of calculated lines that should be visible and alone, `found` how many of
    them have a peak, `chance` how many would have one if the peaks were placed at random.
    """
    assignments: list[dict]
    fit: FitResult | None
    params: list[dict]
    peaks: int
    expected: int
    found: int
    chance: float
    rounds: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"assignments": [dict(a) for a in self.assignments],
                "fit": None if self.fit is None else self.fit.to_dict(),
                "params": [dict(p) for p in self.params], "peaks": self.peaks,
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
        else:
            rows += [f"  {p['state']} {p['name']} {p['value']:.10g}" for p in self.params]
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


def _maxima(freq, intensity, doppler, lorentz, width, lo, hi):
    """The peaks of the calculated spectrum: positions, heights, the line that leads each of them, and
    its share of the height. Lines that coincide far within the width count as one."""
    if not len(freq):
        return (np.zeros(0),) * 2 + (np.zeros(0, int), np.zeros(0))
    n = int(min(max((hi - lo) / (width / 10), 1000), 4_000_000)) + 1
    step = (hi - lo) / (n - 1)
    y = synthesize(lo, step, n, freq, intensity, doppler, lorentz)
    top, _ = find_peaks(y, height=1e-4 * y.max())
    top = top[(top > 0) & (top < n - 1)]
    a, b, c = y[top - 1], y[top], y[top + 1]
    bend = a - 2 * b + c
    where = lo + step * (top + np.where(bend < 0, 0.5 * (a - c) / np.where(bend < 0, bend, 1), 0))
    leader, share = np.zeros(len(top), int), np.zeros(len(top))
    for k, x in enumerate(where):
        near = np.arange(np.searchsorted(freq, x - 1.2 * width), np.searchsorted(freq, x + 1.2 * width))
        if not len(near):
            continue
        part = intensity[near] * np.exp(-math.log(2) * ((freq[near] - x) / width) ** 2)
        m = int(part.argmax())
        leader[k] = near[m]
        share[k] = part[np.abs(freq[near] - freq[near[m]]) < 0.1 * width].sum() / part.sum()
    # a line can lead only one peak: the one that it is closest to
    order = np.lexsort((np.abs(where - freq[leader]), leader))
    first = np.zeros(len(top), bool)
    first[order[np.append(True, np.diff(leader[order]) > 0)]] = True if len(top) else False
    return where, b, leader, np.where(first, share, 0.0)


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


def _real_pairs(r, error, reach):
    """(factor, probability of every pair to be real) for distances `r` found within +-`reach`.
    Those of real pairs have the standard deviation factor * error."""
    best = None
    most = max(1.0, float(np.median(0.5 * reach / error)))
    for factor in np.geomspace(1.0, most, 6):
        share = 0.7
        for _ in range(100):
            sigma = factor * error
            good = share * np.exp(-0.5 * (r / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
            total = good + (1 - share) / (2 * reach)
            p = good / total
            share = min(max(p.mean(), 0.02), 0.98)
            new = min(max(math.sqrt((p * (r / error) ** 2).sum() / max(p.sum(), 1e-300)), 1.0), 2 * most)
            done, factor = abs(new - factor) < 1e-4 * factor, new
            if done:
                break
        value = float(np.log(total).sum())
        if best is None or value > best[0] + 1e-9:
            best = value, factor, p
    return best[1], best[2]


def _calculated(bands, rotational, units, width, lo, hi):
    """All lines between lo and hi: positions, intensities, the results of `_maxima`, and the band and
    level indices; and the levels of every band."""
    levels, lists, parts = [], [], []
    for b in bands:
        m, p, c = b.model, b.params, b.constants
        same = next((lv for q, lv in zip(bands, levels) if q.model is m
                     and np.array_equal(q.constants["ground"], c["ground"])), None)
        lower = same[0] if same else m.levels(c["ground"], p["jmax"])
        upper = lower if rotational else m.levels(c["excited"], p["jmax"])
        levels.append((lower, upper))
        mu = tuple(p[k] for k in ("mu_a", "mu_b", "mu_c"))
        if hasattr(m, "dipole"):
            mu = m.dipole(mu, c["ground"], c["ground"] if rotational else c["excited"])
        weights = spin_weights(m, p)
        spin = None if weights is None else weights[m.spin_class(lower)]
        lines = line_list(m, lower, upper, origin=0.0 if rotational else b.te, dipole=mu, units=units,
                          temperature=p["temperature"], cutoff=max(p["cutoff"], 1e-4), spin=spin)
        s, _ = line_shapes(lines, lower, upper, temperature=p["temperature"], units=units, spin=spin,
                           lorentz=p["lorentz"], saturation=p["saturation"])
        lists.append((lines.freq, s, lines.lower, lines.upper))
        parts.append((b.weight, b.energy / U.kt(p["temperature"], units), b.species,
                      log_partition(lower, p["temperature"], units, spin) if len(bands) > 1 else 0.0,
                      (m.name, owner(bands, b, "ground"))))
    factors = mix(parts) if len(bands) > 1 else [1.0]
    f = np.concatenate([q[0] for q in lists])
    order = np.argsort(f, kind="stable")
    order = order[(f[order] > lo) & (f[order] < hi)]
    s = np.concatenate([q[1] * k for q, k in zip(lists, factors)])[order]
    i, j = (np.concatenate([q[k] for q in lists])[order] for k in (2, 3))
    band = np.concatenate([np.full(len(q[0]), k) for k, q in enumerate(lists)])[order]
    f = f[order]
    p = bands[0].params
    return f, s, _maxima(f, s, p["doppler"], p["lorentz"], width, lo, hi), band, i, j, levels


def _local(bands, mode, units, values, x, y, width, tolerance, cancel, main):
    """A fit to the spectrum within bounds that let the strongest lines move by some tolerances."""
    f, s, *_, band, i, j, levels = _calculated(bands, mode == "rotational", units, width, x[0], x[-1])
    strong = np.argsort(-s, kind="stable")[:200]
    bounds = {}
    for (state, name, *other), v in values:
        home = other[0] if other else main
        moved = [1.0] if state == "te" else []
        for k, b in enumerate(bands):
            if state == "te" or owner(bands, b, state) != home:
                continue
            at, column = strong[band[strong] == k], [c.name for c in b.model.constants].index(name)
            for lv, index, here in zip(levels[k], (i[at], j[at]),
                                       ("ground", "ground" if mode == "rotational" else "excited")):
                if here == state and len(at):
                    moved.extend(np.abs(b.model.derivatives(lv, index)[:, column]).tolist())
        size = float(np.sqrt(np.mean(np.square(moved)))) if moved else 0.0
        if not size > 0:
            return None
        half = 10 * tolerance / size
        bounds[(state, name, *other)] = v - half, v + half
    try:
        return Local(bands, mode, units, bounds, x, y, tolerance, cancel)
    except FitCancelled:
        raise
    except InputError:              # too many constants, or too wide a spectrum
        return None


def auto_assign(model, x, y, *, mode, te, constants, params, units, vary=(), given=(), bands=(),
                tolerance=None, tracking="auto", max_lines=1000, progress=None, cancel=None) -> AutoResult:
    """Assign lines of the spectrum (x, y) starting from the constants of a session.

    `tolerance` is how far a line may be from its peak in the first round; the default is four half
    widths. `vary`, `constants` and `bands` are as in :func:`specnu.fit.fit_lines`, and `given` holds
    assignments that stay as they are and take part in the fit. With an empty `vary`, lines are
    assigned at the present constants. ``progress(round, number of lines)`` is called.
    """
    rotational = mode == "rotational"
    first = Band(bands[0].id if bands else "", "", model, 0.0 if rotational else float(te),
                 {s: np.array(constants[s], float) for s in ("ground", "excited")}, params, {},
                 [dict(a) for a in given], *((bands[0].weight, bands[0].energy, bands[0].species,
                                              bands[0].share) if bands else ()))
    bands = [dataclasses.replace(b, assignments=[a for a in b.assignments if a.get("active", True)])
             for b in (first, *bands[1:])]
    main = first.id
    width = min(hwhm(b.params["doppler"], b.params["lorentz"]) for b in bands)
    tolerance = 4 * width if tolerance is None else float(tolerance)
    if not (tolerance > 0 and math.isfinite(tolerance)):
        raise InputError("The tolerance must be greater than 0.", "tolerance")
    peaks, tops, noise = pick_peaks(x, y, width)
    if not len(peaks):
        raise InputError("No peaks stand out from the noise of the measured spectrum.", "data")
    n_given = sum(len(b.assignments) for b in bands)
    known = {(b.id, *a["lower"], *a["upper"]) for b in bands for a in b.assignments}
    taken = [a["observed"] for b in bands for a in b.assignments]
    closest_ever = max(0.1 * width, 2 * float(np.median(np.diff(x))))
    # position error of every peak: from the noise, and 2% of the width for shapes that are not ideal
    error = np.hypot(0.02 * width, 1.5 * math.sqrt(float(np.median(np.diff(x))) * width) * noise / tops)
    typical = float(np.median(error))

    def with_values(bands, fit):
        """The bands with the constants of a fit."""
        new = [dataclasses.replace(b, constants={s: c.copy() for s, c in b.constants.items()}) for b in bands]
        for p in getattr(fit, "params", fit):
            home = p.get("band", main)
            for k, b in enumerate(new):
                if owner(bands, bands[k], p["state"]) != home:
                    continue
                if p["state"] == "te":
                    new[k] = dataclasses.replace(b, te=p["value"])
                else:
                    at = [c.name for c in b.model.constants].index(p["name"])
                    b.constants[p["state"]][at] = p["value"]
        return new

    def refine(bands, lines):
        """Fit to the lines that are in `lines` and the given ones."""
        rows = [dataclasses.replace(b, assignments=b.assignments + [
            {k: l[k] for k in ("id", "lower", "upper", "observed", "weight")} for l in lines if l["band"] == b.id]) for b in bands]
        return fit_lines(model, mode=mode, te=rows[0].te, constants=rows[0].constants, vary=vary,
                         assignments=rows[0].assignments, bands=rows, tracking=tracking, cancel=cancel)

    def key(l):
        return l["id"] if l["band"] == main else (l["band"], l["id"])

    def values(bands):
        """{key: value} of everything that varies."""
        out = {}
        for state, name, *other in vary:
            b = next(b for b in bands if b.id == (other[0] if other else main))
            out[(state, name, *other)] = b.te if state == "te" else float(
                b.constants[state][[c.name for c in b.model.constants].index(name)])
        return out

    local, start = None, values(bands)
    if vary:
        local = _local(bands, mode, units, list(values(bands).items()), x, y, width, tolerance, cancel, main)
    if local is not None:
        before = local.agreement(values(bands))
        rows = [{"state": k[0], "name": k[1], "value": v} | ({"band": k[2]} if len(k) > 2 else {})
                for k, v in local.fit()]
        better = with_values(bands, rows)
        if local.agreement(values(better)) > before:
            bands, tolerance = better, min(tolerance, 1.5 * width)
    reference = bands
    free = ~np.array([any(abs(p - t) < 0.5 * width for t in taken) for p in peaks], bool)

    def pair(bands, tol, part):
        """Lines with a peak of their own within `tol`. `part` of the lines are tried, strong ones first."""
        f, _, (top, total, leader, share), band, i, j, levels = _calculated(
            bands, rotational, units, width, x[0], x[-1])
        usable = np.flatnonzero(share > SHARE)
        usable = usable[np.argsort(-total[usable], kind="stable")][:max_lines]
        usable = np.sort(usable[:max(min(len(usable), 8 * max(len(vary), 2)), int(part * len(usable)))])
        a, b = _match(top[usable], total[usable], peaks[free], tops[free], tol)
        lines = []
        for m, q in zip(usable[a], np.flatnonzero(free)[b]):
            p = leader[m]
            shift = float(top[m] - f[p])        # by neighbours
            lower, upper = levels[band[p]]
            l = {"id": f"auto{len(lines)}", "band": bands[band[p]].id, "lower": lower.qn[i[p]].tolist(),
                 "upper": upper.qn[j[p]].tolist(), "observed": float(peaks[q]) - shift, "weight": 1.0,
                 "error": math.hypot(error[q], 0.3 * shift), "off": float(peaks[q] - top[m])}
            if (l["band"], *l["lower"], *l["upper"]) not in known:
                lines.append(l)
        return lines

    def judge(lines, off, tol):
        """Set the probability of every line to be real and its weight; returns the scatter."""
        errors = np.array([l["error"] for l in lines])
        factor, real = _real_pairs(np.array(off), errors, tol)
        for l, p in zip(lines, real.tolist()):
            l["real"] = p
            l["weight"] = max(p, 1e-6) * (typical / l["error"]) ** 2
        return factor * float(np.median(errors))

    rounds, fit, chosen, tol, seen_before, need = [], None, [], tolerance, set(), len(vary) + 2 - n_given
    for number in range(1, 16):
        if cancel is not None and cancel.is_set():
            raise FitCancelled
        # weak lines have more neighbours and less certain positions, so they come later
        part = min(1.0, 0.25 * number)
        lines = pair(bands, tol, part)
        spread = None
        if vary:
            if len(lines) < need:
                if local is not None or chosen or tol > 8 * tolerance:
                    break
                raise InputError(f"Only {len(lines)} lines match a peak within {tolerance:.3g} {units}. "
                                 "The constants are too far off, or the tolerance is too small. Try a "
                                 "profile fit first.", "tolerance")
            for _ in range(6):      # weights and constants in turn
                fit = refine(bands, lines)
                before = [l.get("real", 1.0) for l in lines]
                spread = judge(lines, [fit.residuals[key(l)] for l in lines], tol)
                after = [l["real"] for l in lines]
                if max(abs(a - b) for a, b in zip(after, before)) < 0.01 or sum(p > 0.5 for p in after) < need:
                    break
            bands = with_values(bands, fit)
            for l in lines:
                l |= fit.relabel.get(key(l), {})
            for b in bands:
                for a in b.assignments:
                    a |= fit.relabel.get(a["id"] if b.id == main else (b.id, a["id"]), {})
        chosen = [l for l in lines if l.get("real", 1.0) > 0.9]
        lines = [l for l in lines if l.get("real", 1.0) > 0.5]
        rounds.append({"tolerance": tol, "lines": len(lines), "spread": spread})
        if progress is not None:
            progress(number, len(lines))
        now = frozenset((l["band"], *l["lower"], *l["upper"], round(l["observed"] / width * 100)) for l in lines)
        closest = max(closest_ever, 10 * spread) if vary else tolerance
        if part == 1 and (now in seen_before or not vary) and tol <= closest * 1.01:
            break
        seen_before.add(now)
        tol = min(tol, max(closest, tol / 2)) if vary else tol

    def settle(lines):
        for l in lines:
            l["weight"] = float(f"{(typical / l['error']) ** 2 if vary else 1.0:.3g}")
        return lines
    chosen, notes, kept = settle(chosen), [], None
    if vary:
        fit = None
        if len(chosen) >= need and need + n_given > 0:      # the result counts only these, and fully
            fit = refine(bands, chosen)
            bands = with_values(bands, fit)
        if local is not None:
            now, then = (local.agreement(values(b)) for b in (bands, reference))
            if fit is None or now < then - 0.1 * (1 - then):
                # too few lines, or wrong ones: the spectrum as a whole knows better
                bands, fit, tol = reference, None, 2 * width
                lines = pair(bands, tol, 1.0)
                if lines:
                    judge(lines, [l["off"] for l in lines], tol)
                chosen = settle([l for l in lines if l["real"] > 0.8])
                kept = [{"state": k[0], "name": k[1], "start": start[k], "value": v, "error": None}
                        | ({"band": k[2], "band_name": next(b.name for b in bands if b.id == k[2])}
                           if len(k) > 2 else {}) for k, v in values(bands).items()]
                notes.append("Too few lines stand alone to fit the constants to them. The constants come "
                             f"from a fit to the spectrum itself (agreement {then:.3f}), without errors. "
                             "A profile fit gives those.")

    # how convincing is it? lines that should be seen alone, and those that have a peak
    f, s, (top, total, leader, share), band, i, j, levels = _calculated(bands, rotational, units, width, x[0], x[-1])
    final = min(tol, tolerance)
    scale = 1.0
    if chosen:
        at = {}
        for p, height in zip(leader, total):
            lower, upper = levels[band[p]]
            at[bands[band[p]].id, *lower.qn[i[p]].tolist(), *upper.qn[j[p]].tolist()] = height
        pairs = [(tops[np.abs(peaks - l["observed"]).argmin()], at.get((l["band"], *l["lower"], *l["upper"])))
                 for l in chosen]
        ratios = [a / b for a, b in pairs if b]
        scale = float(np.median(ratios)) if ratios else 1.0
    seen = np.flatnonzero((share > SHARE) & (total * scale > 10 * noise))
    found = sum(1 for v in top[seen] if np.abs(peaks - v).min() <= final)
    clear = seen[total[seen] * scale > 30 * noise]      # cannot be missed, if the constants are right
    absent = [float(v) for v in top[clear] if np.abs(peaks - v).min() > max(final, width)]
    density = len(peaks) / (x[-1] - x[0])
    chance = len(seen) * (1 - math.exp(-2 * final * density))
    if not chosen:
        notes.append("No calculated line has a peak of its own. Nothing was assigned.")
    elif len(seen) and found < 0.5 * len(seen):
        notes.append(f"Only {found} of {len(seen)} lines that should be visible have a peak. The "
                     "constants may be wrong, even if the residuals are small.")
    elif absent:
        where = ", ".join(f"{v:.3f}" for v in absent[:3]) + (", ..." if len(absent) > 3 else "")
        notes.append(f"{len(absent)} strong calculated line{'s have' if len(absent) > 1 else ' has'} no peak "
                     f"(at {where} {units}). The constants may belong to a wrong solution, even if the "
                     "residuals are small. Look there in the plot, or try a profile fit.")
    elif len(seen) and found < 2 * chance:
        notes.append("The spectrum is so dense that many matches may be chance. Use a smaller "
                     "tolerance.")
    if fit is not None:
        if rounds[-1]["spread"] > 0.4 * width:
            notes.append(f"The assigned lines scatter by {rounds[-1]['spread']:.2g} {units}, which is "
                         "much for the line width. Some of them are probably wrong.")
        notes += fit.warnings
        for p in fit.params:            # of the whole process, not of its last round
            p["start"] = start[(p["state"], p["name"]) + ((p["band"],) if "band" in p else ())]
    chosen = [{k: l[k] for k in ("lower", "upper", "observed", "weight")}
              | ({} if l["band"] == main else {"band": l["band"]}) for l in chosen]
    return AutoResult(chosen, fit if kept is None else None, kept or (fit.params if fit else []), len(peaks), len(seen), found, float(chance), rounds, notes)


__all__ = ["AutoResult", "auto_assign", "pick_peaks"]
