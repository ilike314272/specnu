"""Fit constants to a whole measured spectrum, without assigned lines.

Input are the parameters that may change, with a lower and an upper bound each, and a seed for the
random numbers. Three steps:

1. Search. Differential evolution inside the bounds minimises a transport distance between the
   calculated and the measured spectrum (:mod:`core.transport`). It grows with how far lines have to
   move, so it leads to the right region from far away. The blur shrinks from step to step.
2. Polish. Least squares on the spectrum itself, first with both spectra smoothed, then as measured.
3. Quantify. Nested sampling around each solution that is still in the running gives the posterior
   mean, the standard deviations, the correlations and the evidence that compares the solutions.

Intensity scale and a straight baseline are free throughout and are integrated out. So is the noise
level, whose scatter comes from the residuals; neighbouring residuals that go together (a wrong line
shape, oversampled data) reduce the number of independent points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import fft

from .core import units as U
from .core.batch import TAIL, Batch
from .core.profile import hwhm
from .core.transport import sinkhorn, wasserstein
from .fit import FitCancelled
from .session import BAND_NUMBERS, OWN, PARAMETERS, SPIN, Band, InputError, mix, owner, spin_weights

LOSSES = ("sinkhorn", "wasserstein")
#: Numbers of a band that can be fitted; they follow those of `TAIL`.
_NUMBERS = ("weight", "energy")
_FINE, _COARSE = 1 << 16, 2048          # most points of the two grids
_BATCH = 256


@dataclass
class ProfileResult:
    """Outcome of :func:`fit_profile`.

    `params` is a list of ``{state, name, start, lo, hi, value, error, best}``: the posterior mean and
    standard deviation (None for a parameter kept at a bound), and the most likely value. `state` is ground, excited, te, params or band. Parameters of
    other bands than the first also have a `band`.
    `solutions` lists every solution that was polished, best first, with `rms` relative to the
    strongest point of the data, `log_evidence` (None if it was not sampled) and `probability` among
    the sampled ones. `samples` are equally weighted draws from the posterior, one column for each of
    `params`.
    """
    params: list[dict]
    correlation: np.ndarray
    solutions: list[dict]
    rms: float
    noise: float
    points: int
    independent: float
    evaluations: int
    seed: int
    loss: str
    samples: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        def clean(v):
            return v if not isinstance(v, float) or math.isfinite(v) else None
        return {"params": [{k: clean(v) for k, v in p.items()} for p in self.params],
                "correlation": [[clean(v) for v in r] for r in self.correlation.tolist()],
                "solutions": [{k: clean(v) if not isinstance(v, list) else [clean(x) for x in v]
                               for k, v in s.items()} for s in self.solutions],
                "rms": self.rms, "noise": self.noise, "points": self.points,
                "independent": self.independent, "evaluations": self.evaluations,
                "seed": self.seed, "loss": self.loss, "warnings": list(self.warnings)}

    def summary(self) -> str:
        """Plain ASCII report."""
        rows = [f"Profile fit: rms residual {self.rms:.3g} of the strongest point, "
                f"{self.points} points, {self.evaluations} spectra calculated"]
        for p in self.params:
            name = "Te" if p["state"] == "te" else p["name"] if p["state"] in ("params", "band") else (
                f"{p['state']} {p['name']}")
            name += f" of {p['band_name']}" if "band" in p else ""
            error = "(at its bound)" if p["error"] is None else f"+- {p['error']:.2g}"
            rows.append(f"  {name:20s} {p['value']:.10g} {error}")
        rows += [f"  ! {w}" for w in self.warnings]
        return "\n".join(rows)


# ---- the data ---------------------------------------------------------------------------------

def _bin(x, y, x0, dx, n):
    """Value at x0 + i dx from the mean of the points in every bin, moved along the slope from
    their mean position to the centre; straight lines between points where a bin is empty."""
    at = np.floor((x - x0) / dx + 0.5).astype(np.int64)
    ok = (at >= 0) & (at < n)
    count = np.bincount(at[ok], minlength=n)
    grid = x0 + dx * np.arange(n)
    has = count > 0
    place, out = grid.copy(), np.interp(grid, x, y)
    place[has] = np.bincount(at[ok], x[ok], n)[has] / count[has]
    out[has] = np.bincount(at[ok], y[ok], n)[has] / count[has]
    return out + np.gradient(out, dx) * (grid - place)


def _background(y):
    """(baseline, noise) of a spectrum: the centre and the scatter of the points without lines.

    Those may be few. The centre is the densest place among the values; on one side of it there are
    lines, so the smaller one of the two scatters counts."""
    s = np.sort(y)
    while len(s) > 20:                  # the shortest interval with half of the points, and again
        h = (len(s) + 1) // 2
        i = int(np.argmin(s[h - 1:] - s[:len(s) - h + 1]))
        s = s[i:i + h]
    mid, noise = float(np.median(s)), 0.0
    for _ in range(20):
        sides = [d[d >= 0] for d in (y - mid, mid - y)]
        noise = 1.4826 * min(float(np.median(d)) if len(d) > 0.1 * len(y) else math.inf for d in sides)
        new = float(y[np.abs(y - mid) <= 1.5 * noise].mean())
        if abs(new - mid) <= 1e-3 * noise:
            break
        mid = new
    return mid, noise


class _Problem:
    """Trials in the units of the bounds: every parameter runs from 0 to 1.

    A trial of the batches is one row for all bands: constants, the numbers of TAIL, weight and energy
    of the first band, then the same for the next one."""

    def __init__(self, bands, mode, units, bounds, x, y, cancel):
        self.rotational, self.cancel, self.units = mode == "rotational", cancel, units
        states = ("ground", "excited")[:1 if self.rotational else 2]
        rows, self.parts = [], []
        for b in bands:
            at = sum(map(len, rows))
            size = len(b.model.constants) * len(states)
            rows.append(np.concatenate([*(np.array(b.constants[s], float) for s in states),
                                        [0.0 if self.rotational else b.te], [b.params[k] for k in TAIL[1:]],
                                        [b.weight, b.energy]]))
            self.parts.append((b, at, size))
        self.row = np.concatenate(rows)
        by_id, main = {b.id: b for b in bands}, bands[0].id
        self.keys, self.bands, self.columns, lo, hi = [], [], [], [], []
        for (state, name, *other), pair in bounds.items():
            label = ".".join(["bounds", state, name, *other])
            try:
                a, b = (float(v) for v in pair)
            except (TypeError, ValueError):
                raise InputError("Every bound must be a number.", label) from None
            if not (math.isfinite(a) and math.isfinite(b) and a < b):
                raise InputError("The lower bound must be less than the upper one.", label)
            home = by_id.get(other[0] if other else main)
            if home is None:
                raise InputError("This parameter belongs to a band that takes no part in the fit.", label)
            names = [c.name for c in home.model.constants]
            # what the bands have in common: everything, a state, or nothing
            tie = state if state in states else "ground" if name in SPIN or name == "energy" else None
            limits = None
            if state == "te" and not self.rotational:
                place = ("tail", 0)
            elif state == "params" and name in TAIL[1:] and not (
                    name in SPIN and SPIN.index(name) >= len(getattr(home.model, "spin_classes", ()))):
                place, limits = ("tail", TAIL.index(name)), PARAMETERS[name][1:]
            elif state == "band" and name in _NUMBERS and len(bands) > 1:
                place, limits = ("tail", len(TAIL) + _NUMBERS.index(name)), BAND_NUMBERS[name][1:]
            elif state in states and name in names:
                if home.model.constants[names.index(name)].kind == "count":
                    raise InputError(f"{name} cannot be fitted.", label)
                place = (state, names.index(name))
            else:
                raise InputError("This parameter cannot be fitted.", label)
            if limits is not None and (a < limits[0] or b > limits[1]):
                raise InputError(f"The bounds must lie between {limits[0]:g} and {limits[1]:g}.", label)
            if state == "params" and name not in OWN:
                users, bid = list(bands), main
            elif tie:
                bid = owner(bands, home, tie)
                users = [c for c in bands if owner(bands, c, tie) == bid]
            else:
                users, bid = [home], home.id
            key = (state, name) if bid == main else (state, name, bid)
            if key in self.keys:
                raise InputError("This parameter appears twice, because bands share it.", label)
            columns = [at + (size if place[0] == "tail" else len(names) * states.index(place[0])) + place[1]
                       for c, at, size in self.parts if any(c is u for u in users)]
            self.keys.append(key), self.bands.append(by_id[bid].name if bid != main else None)
            self.columns.append(columns), lo.append(a), hi.append(b)
        if not self.keys:
            raise InputError("Choose at least one parameter to fit.", "bounds")
        if len(self.keys) > 20:
            raise InputError("At most 20 parameters can be fitted to a spectrum at once.", "bounds")
        self._scale_is_fixed()
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.first = np.array([c[0] for c in self.columns])
        self.start = np.clip((self.row[self.first] - self.lo) / (self.hi - self.lo), 0, 1)
        self.evaluations = 0

        # widths: the grid has to resolve the narrowest line that may occur
        self.width = math.inf
        for b, at, size in self.parts:
            low = dict(zip(TAIL, self.row[at + size:]))
            for k, c in enumerate(self.columns):
                low |= {TAIL[q - at - size]: self.lo[k] for q in c if 0 <= q - at - size < len(TAIL)}
            steady = low["lorentz_j"] >= 0 and low["lorentz_jj"] >= 0
            self.width = min(self.width, hwhm(low["doppler"], low["lorentz"] * (1 if steady else 0.25)))
        if not self.width > 0:
            raise InputError("At least one line width must be greater than 0 within the bounds.",
                             "bounds.params.doppler" if ("params", "doppler") in self.keys
                             else "params.doppler")
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) < 20 or not np.ptp(y) > 0:
            raise InputError("The measured spectrum needs at least 20 points that are not all equal.",
                             "data")
        self.notes = []
        raw, span = float(np.median(np.diff(x))), float(x[-1] - x[0])
        group = max(1, int(self.width / 2.5 / raw), math.ceil(span / raw / (_FINE - 1)))
        step = group * raw
        if group > 1 or span / step + 1 > _FINE:
            step = max(step, span / (_FINE - 1))
            if step > self.width:
                raise InputError(f"The spectrum is too wide for lines of this width: at most "
                                 f"{_FINE * self.width:.4g} {units}. Choose a smaller range.", "range")
        self.x0, self.dx = float(x[0]) + 0.5 * (group - 1) * raw, step
        self.n = int((x[-1] - self.x0) / step) + 1
        # the mean over a bin is a little wider than the line; so is every calculated spectrum
        self.blur = math.sqrt(2 * math.log(2) * (group ** 2 - 1) / 12) * raw
        self.y = _bin(x, y, self.x0, self.dx, self.n)
        base, self.noise = _background(self.y)
        up, down = self.y.max() - base, base - self.y.min()
        if down > 2 * up:
            self.y, base = -self.y, -base
            self.notes.append("The lines in the data point down. The data were turned over.")
        self.height = float(self.y.max() - base)
        self.noise /= self.height
        self.y = (self.y - base) / self.height
        self.batch = []
        for b, at, size in self.parts:
            spins = {at + size + TAIL.index(k) for k in SPIN}
            self.batch.append(Batch(
                b.model, b.constants["ground"], b.constants["excited"], rotational=self.rotational,
                jmax=b.params["jmax"], units=units, cutoff=max(b.params["cutoff"], 1e-4), x0=self.x0,
                dx=self.dx, n=self.n, spin=spin_weights(b.model, b.params),
                spin_free=any(spins & set(c) for c in self.columns)))

    def _scale_is_fixed(self):
        """Refuse fits of parameters that only scale the spectrum, whose scale is free anyway."""
        keys, loose = set(self.keys), 0
        for b, _, _ in self.parts:
            own = () if b.id == self.parts[0][0].id else (b.id,)
            dipole = [("params", k, *own) for k in ("mu_a", "mu_b", "mu_c")
                      if ("params", k, *own) in keys or b.params[k]]
            for k, c in enumerate(b.model.constants):
                if c.kind == "dipole":
                    for s in ("ground", "excited")[:1 if self.rotational else 2]:
                        key = (s, c.name) + own
                        if key in keys or b.constants[s][k]:
                            dipole.append(key)
            free = bool(dipole) and all(k in keys for k in dipole)
            if ("band", "weight", *own) in keys:
                if free:
                    raise InputError("Keep the weight of the band or one of its dipole components fixed. "
                                     "They scale it alike.", ".".join(("bounds", "band", "weight", *own)))
                free, dipole = True, [("band", "weight", *own)]
            loose += free
            spins = [("params", k, *own) for k in SPIN[:len(getattr(b.model, "spin_classes", ()))]
                     if ("params", k, *own) in keys or b.params[k]]
            if any(k in keys for k in spins) and all(k in keys for k in spins):
                raise InputError("Keep one nuclear-spin weight that is not 0 fixed. The spectrum only "
                                 "determines their ratios.", ".".join(("bounds", *spins[0])))
        if loose == len(self.parts):
            raise InputError("Keep one dipole component" + (" or weight" if len(self.parts) > 1 else "")
                             + " that is not 0 fixed. The spectrum only determines their ratios, because its "
                             "intensity scale is free.", ".".join(("bounds", *dipole[0])))

    @property
    def size(self):
        return len(self.keys)

    def values(self, u):
        return self.lo + np.asarray(u) * (self.hi - self.lo)

    def spectra(self, u, batch, broaden=0.0):
        """Spectra for rows of scaled parameters, all lines wider by a Gaussian of this HWHM."""
        if self.cancel is not None and self.cancel.is_set():
            raise FitCancelled
        u = np.atleast_2d(u)
        rows = np.tile(self.row, (len(u), 1))
        for columns, v in zip(self.columns, self.values(u).T):
            rows[:, columns] = v[:, None]
        self.evaluations += len(u)
        out, ok, parts = [], np.ones(len(u), bool), []
        for (b, at, size), one in zip(self.parts, batch):
            own = rows[:, at:at + size + len(TAIL)]
            if broaden or self.blur:
                own = own.copy()
                own[:, size + 2] = np.hypot(own[:, size + 2], math.hypot(broaden, self.blur))
            if len(batch) == 1:
                return one.spectra(own)
            y, good, log_q = one.partitioned(own)
            ok &= good
            out.append(y)
            weight, energy = rows[:, at + size + len(TAIL):at + size + len(TAIL) + 2].T
            lower = (b.model.name, owner([q[0] for q in self.parts], b, "ground"))
            parts.append((weight, energy / U.kt(rows[:, at + size + 1], self.units), b.species, log_q, lower))
        for y, f in zip(out, mix(parts)):
            y *= f[:, None]
        return sum(out[1:], out[0]), ok


# ---- 1. search --------------------------------------------------------------------------------

class _Search:
    """Transport distance on a coarse grid. If Te is fitted, its best value for each trial comes from
    the correlation of the two spectra instead of from the search, which saves one dimension."""

    def __init__(self, prob, loss):
        self.prob, self.loss = prob, loss
        n = min(_COARSE, prob.n)
        self.dx = prob.dx * prob.n / n
        self.x0 = prob.x0 + 0.5 * (self.dx - prob.dx)
        x = prob.x0 + prob.dx * np.arange(prob.n)
        data = np.bincount(np.minimum(((x - self.x0) / self.dx + 0.5).astype(int), n - 1),
                           prob.y, n) * prob.dx / self.dx
        level = 3 * _background(data)[1]
        data = np.where(data > level, data - 0.5 * level, 0.0)      # noise has no place to go
        if not data.any():
            raise InputError("No lines stand out from the noise of the measured spectrum.", "data")
        self.data, self.n = data, n
        alone = len(prob.parts) == 1 and ("te", "te") in prob.keys
        self.te = prob.keys.index(("te", "te")) if alone else None
        self.free = [k for k in range(prob.size) if k != self.te]
        reach = prob.hi[self.te] - prob.lo[self.te] if self.te is not None else 0.0
        self.shift = int(0.5 * reach / self.dx)                     # in points, either way
        if 2 * self.shift > 32 * n:
            raise InputError("The bounds of Te are more than 32 times as far apart as the measured "
                             "spectrum is wide.", "bounds.te.te")
        self.batch = [b.on(self.x0 - self.shift * self.dx, self.dx, n + 2 * self.shift) for b in prob.batch]
        self.broaden = max(0.0, self.dx ** 2 - prob.width ** 2) ** 0.5

    def __call__(self, u, blur):
        """(distances, rows with the best Te filled in)."""
        prob, n, h = self.prob, self.n, self.shift
        full = np.empty((len(u), prob.size))
        full[:, self.free] = u
        if self.te is not None:
            full[:, self.te] = 0.5
        y, ok = prob.spectra(full, self.batch, self.broaden)
        y = np.maximum(y, 0)
        if h:
            at = self._align(y, blur)
            y = y[np.arange(len(y))[:, None], at[:, None] + np.arange(n)]
            # lines at index `at` of the long grid belong at the start of the data
            full[:, self.te] = 0.5 - (at - h) * self.dx / (prob.hi[self.te] - prob.lo[self.te])
        if self.loss == "wasserstein":
            d = wasserstein(y, self.data, self.dx)
        else:
            d = sinkhorn(y, self.data, self.dx, blur=blur, iterations=60, tol=1e-4)
        return np.where(ok, d, np.inf), np.clip(full, 0, 1)

    def _align(self, y, blur):
        """First point of the window of `y` that looks most like the data, both blurred."""
        size = y.shape[1]
        m = fft.next_fast_len(size + self.n, real=True)
        k = 2 * np.pi * fft.rfftfreq(m, self.dx)
        kernel = 1 / (1 + (k * min(blur, self.n * self.dx / 50)) ** 2)     # two-sided exponential
        both = fft.rfft(y, m, workers=8) * kernel
        a = fft.irfft(both, m, workers=8)[:, :size]
        both *= np.conj(fft.rfft(self.data, m)) * kernel
        overlap = fft.irfft(both, m, workers=8)[:, :size - self.n + 1]
        square = np.cumsum(np.pad(a * a, ((0, 0), (1, 0))), 1)
        norm = np.sqrt(np.maximum(square[:, self.n:] - square[:, :-self.n], 0))
        return (overlap / (norm + 1e-9 * norm.max(1, keepdims=True) + 1e-300)).argmax(1)


def _evolve(search, rng, trials, progress):
    """Differential evolution on several islands. Returns the final members, best first, and the
    best of every island at every blur."""
    d = len(search.free)
    if d == 0:
        found = search(np.empty((1, 0)), 4 * search.dx)[1]
        return found, found
    islands, size = 4, int(np.clip(8 * d, 24, 96))
    total = islands * size
    span = search.n * search.dx
    blurs = np.geomspace(span / 30, max(3 * search.dx, 3 * search.prob.width), 4)
    rounds = max(8, trials // (total * len(blurs)))
    u = rng.random((islands, size, d))
    u[0, 0] = search.prob.start[search.free]
    leaders = []
    for b, blur in enumerate(blurs):
        f, full = search(u.reshape(total, d), blur)
        f, full = f.reshape(islands, size), full.reshape(islands, size, -1)
        for g in range(rounds):
            best = u[np.arange(islands), f.argmin(1)][:, None]
            pick = rng.random((islands, size, size)).argsort(2)[:, :, :3]
            r1, r2, r3 = (np.take_along_axis(u, pick[:, :, i, None], 1) for i in range(3))
            F = rng.uniform(0.3, 0.9, (islands, size, 1))
            greedy = rng.random((islands, size, 1)) < 0.5
            new = np.where(greedy, u + F * (best - u) + F * (r1 - r2), r1 + F * (r2 - r3))
            keep = rng.random(new.shape) > rng.uniform(0.5, 1.0, (islands, size, 1))
            keep[np.arange(islands)[:, None], np.arange(size), rng.integers(d, size=(islands, size))] = False
            new = np.where(keep, u, new)
            new = np.abs(new)                           # reflect at the bounds
            new = np.where(new > 1, 2 - new, new)
            new = np.where((new < 0) | (new > 1), rng.random(new.shape), new)
            fn, at = search(new.reshape(total, d), blur)
            fn, at = fn.reshape(f.shape), at.reshape(full.shape)
            won = fn <= f
            u[won], f[won], full[won] = new[won], fn[won], at[won]
            progress("search", (b * rounds + g + 1) / (rounds * len(blurs)), float(f.min()))
            if np.ptp(u, axis=1).max() < 1e-4:
                break
        leaders += [full[i, k] for i, k in enumerate(f.argmin(1))]
        if b < len(blurs) - 1:                          # fresh blood for the worst quarter
            worst = np.argsort(f, 1)[:, -size // 4:]
            for i in range(islands):
                u[i, worst[i]] = rng.random((len(worst[i]), d))
    order = np.argsort(f, axis=None)
    return full.reshape(total, -1)[order], leaders[::-1]


# ---- 2. polish --------------------------------------------------------------------------------

class _Profile:
    """The spectrum itself as the model of the data: scale * spectrum + straight baseline."""

    def __init__(self, prob, broaden=0.0):
        self.prob, self.broaden = prob, broaden
        n = prob.n
        t = np.linspace(-1, 1, n)
        self.fixed = np.column_stack([np.ones(n), t]) / math.sqrt(n)
        self.fixed[:, 1] /= np.linalg.norm(self.fixed[:, 1])
        y, self.mask = prob.y, None
        if broaden:
            m = 1 << (2 * n - 1).bit_length()
            k = 2 * np.pi * np.fft.rfftfreq(m, prob.dx)
            s = broaden / math.sqrt(2 * math.log(2))
            g = np.exp(-0.5 * (k * s) ** 2)
            weight = np.fft.irfft(np.fft.rfft(np.ones(n), m) * g, m)[:n]
            y = np.fft.irfft(np.fft.rfft(y, m) * g, m)[:n] / weight
            edge = min(int(2 * broaden / prob.dx), n // 4)
            if edge:
                self.mask = np.r_[np.zeros(edge, bool), np.ones(n - 2 * edge, bool), np.zeros(edge, bool)]
                self.fixed = np.linalg.qr(self.fixed[self.mask])[0]
                y = y[self.mask]
        self.n = len(y)
        self.y = y - self.fixed @ (self.fixed.T @ y)

    def shapes(self, u):
        """Calculated spectra without their part in the baseline, (trials, n), and their norms."""
        y, ok = self.prob.spectra(u, self.prob.batch, self.broaden)
        if self.mask is not None:
            y = y[:, self.mask]
        y -= (y @ self.fixed) @ self.fixed.T
        return y, np.where(ok, np.sqrt(np.einsum("ij,ij->i", y, y)), 0.0)

    def rss(self, u):
        """(sum of squared residuals, norm of the spectrum) with the best scale >= 0."""
        y, norm = self.shapes(u)
        safe = np.where(norm > 0, norm, 1.0)
        c = np.maximum(y @ self.y / safe, 0.0)
        return np.maximum(self.y @ self.y - c * c, 0.0), norm

    def residual(self, u):
        y, norm = self.shapes(u)
        e = y[0] / norm[0] if norm[0] > 0 else y[0]
        return self.y - e * max(float(e @ self.y), 0.0)

    def jacobian(self, u, scale):
        """Derivatives of the residual; scale and baseline follow (variable projection)."""
        d = len(u)
        h = np.minimum(1e-3 * scale, 0.25)
        up, down = np.minimum(u + h, 1), np.maximum(u - h, 0)
        rows = np.repeat(u[None], 2 * d, 0)
        rows[np.arange(d), np.arange(d)], rows[d + np.arange(d), np.arange(d)] = up, down
        y, norm = self.shapes(rows)
        e = y / np.where(norm > 0, norm, 1)[:, None]
        r = self.y - e * np.maximum(e @ self.y, 0)[:, None]
        return ((r[:d] - r[d:]) / (up - down)[:, None]).T


def _hop(prob, stages, u, f, rng, starts, progress, part):
    """More starts around a solution, far along the directions that it leaves open: solutions
    that differ only by weak lines lie there."""
    last, scale = stages[-1], _scales(prob)
    for _ in range(3):
        J = last.jacobian(u, scale)
        cov = np.linalg.inv(J.T @ J * last.n / max(f, last.n * 1e-14) + 12 * np.eye(len(u)))
        scale = np.clip(30 * np.sqrt(np.diag(cov)), 1e-9, 1.0)
    L, out = np.linalg.cholesky(cov), []
    for i, far in enumerate(np.geomspace(3, 1000, starts)):
        new = u + far * L @ rng.normal(size=len(u))
        new = np.where((new < 0) | (new > 1), rng.random(len(u)), new)
        out.append(_polish(prob, stages[-3:], new)[::-1])
        progress("polish", part + 0.2 * (i + 1) / starts, math.sqrt(f / last.n))
    return out


def _scales(prob):
    """The change of each scaled parameter that matters: moves the strongest lines by a line width.
    A first guess; the steps of least squares correct it."""
    return np.minimum(prob.width / np.maximum(np.abs(prob.hi - prob.lo), 1e-300), 1.0)


def _polish(prob, stages, u):
    """Levenberg-Marquardt through the stages from smooth to sharp; returns (u, rss at the last)."""
    scale = _scales(prob)
    for profile in stages:
        lam, f = 1e-3, float(profile.rss(u)[0][0])
        for _ in range(25):
            J = profile.jacobian(u, scale)
            r = profile.residual(u)
            A, g = J.T @ J, J.T @ r
            diag = np.maximum(np.diag(A), 1e-12 * max(np.diag(A).max(), 1e-300))
            if not diag.max() > 0:
                break
            free = ~((u <= 0) & (g > 0) | (u >= 1) & (g < 0))
            lams = lam * 10.0 ** np.arange(-2, 5)
            trial = np.repeat(u[None], len(lams), 0)
            for i, v in enumerate(lams):
                H = (A + np.diag(v * diag))[np.ix_(free, free)]
                trial[i, free] -= np.linalg.lstsq(H, g[free], rcond=None)[0]
            trial = np.clip(trial, 0, 1)
            fs = profile.rss(trial)[0]
            i = int(np.argmin(fs))
            if not fs[i] < f:
                if lam > 1e6:
                    break
                lam *= 1e3
                continue
            step, gain, u, lam = np.abs(trial[i] - u), f - fs[i], trial[i], float(np.clip(lams[i], 1e-9, 1e9))
            f = float(fs[i])
            sd = np.sqrt(max(f, 1e-30) / profile.n / diag)
            scale = np.clip(sd * 30, 1e-9, 1.0)
            if gain <= 1e-9 * f or (step < 1e-3 * sd).all():
                break
    return u, f


# ---- 3. nested sampling -----------------------------------------------------------------------

def _cover(points, grow):
    """(centre, matrix) of an ellipsoid with the shape of the points that contains them all."""
    mid = points.mean(0)
    q = points - mid
    cov = q.T @ q / len(points)
    cov += 1e-12 * np.eye(len(mid)) * max(np.trace(cov), 1e-300)
    L = np.linalg.cholesky(cov)
    far = np.sqrt((np.linalg.solve(L, q.T) ** 2).sum(0).max())
    return mid, L * far * grow


def nested(loglike, d, rng, *, live=300, precision=0.02, batch=_BATCH, most=100_000, progress=None):
    """Nested sampling of `loglike` (rows of points -> values) over the cube [-1, 1]^d.

    New points come from one ellipsoid around the live points (Mukherjee et al. 2006), many at a
    time; each takes the place of the worst live point if it is better. Returns (points, log weights
    that sum to 1, log of the mean likelihood over the cube, its error, information).
    """
    u, f, tried = np.empty((0, d)), np.empty(0), 0
    while len(u) < live:                # points with no likelihood at all only count as volume
        new = rng.uniform(-1, 1, (max(batch, live), d))
        fn = loglike(new)
        good = np.flatnonzero(np.isfinite(fn))[:live - len(u)]
        tried += len(new) if len(good) < live - len(u) else int(good[-1]) + 1
        u, f = np.concatenate([u, new[good]]), np.concatenate([f, fn[good]])
        if tried > 2000 * live:
            raise _Empty("The region around the solution is almost empty.", "bounds")
    log_volume = math.log(live / tried)
    dead_u, dead_f, dead_w = [], [], []
    shrink, log_z, spent = math.log1p(-math.exp(-1 / live)), -np.inf, tried
    grow = 1.15 ** (1 / d) * (1 + 0.5 / math.sqrt(live))
    done = False
    while not done and spent < most:
        mid, M = _cover(u, grow)
        z = rng.normal(size=(batch, d))
        z *= (rng.random(batch) ** (1 / d) / np.linalg.norm(z, axis=1))[:, None]
        new = mid + z @ M.T
        fn = np.full(batch, -np.inf)
        inside = (np.abs(new) <= 1).all(1)
        if inside.any():
            fn[inside] = loglike(new[inside])
        spent += int(inside.sum())
        for p, v in zip(new, fn):
            k = int(f.argmin())
            if not v > f[k]:
                continue
            w = f[k] + log_volume + shrink
            dead_u.append(u[k].copy()), dead_f.append(f[k]), dead_w.append(w)
            log_z = np.logaddexp(log_z, w)
            log_volume -= 1 / live
            u[k], f[k] = p, v
            if f.max() + log_volume < log_z + math.log(precision):
                done = True
                break
        if progress is not None:
            left = f.max() + log_volume - log_z
            progress(left)
    points = np.concatenate([np.reshape(dead_u, (-1, d)), u])
    like = np.concatenate([dead_f, f])
    log_w = np.concatenate([dead_w, f + log_volume - math.log(live)])
    log_z = float(np.logaddexp.reduce(log_w))
    log_w -= log_z
    info = float(max((np.exp(log_w) * (like - log_z)).sum(), 0.0))
    return points, log_w, log_z, math.sqrt(info / live), info


def _independent(r):
    """Number of independent points in residuals that may be correlated with their neighbours."""
    n = len(r)
    m = 1 << (2 * n - 1).bit_length()
    a = np.fft.irfft(np.abs(np.fft.rfft(r, m)) ** 2, m)[:max(2, min(n // 4, 2000))]
    if not a[0] > 0:
        return float(n)
    rho = a / a[0]
    stop = np.flatnonzero(rho < 0.05)
    return n / max(1.0, 1 + 2 * float(rho[1:stop[0] if len(stop) else len(rho)].sum()))


class _Empty(InputError):
    """Almost all of the region that nested sampling starts from lies outside the bounds."""


class _Posterior:
    """Likelihood with scale, baseline and noise level integrated out, in coordinates that make it
    look like a unit Gaussian around the solution."""

    def __init__(self, prob, profile, u, f, half, fixed=None):
        self.prob, self.profile, self.u, self.half = prob, profile, u, half
        free = np.ones(len(u), bool) if fixed is None else ~fixed
        # below a millionth of the strongest line the data are only rounding
        self.floor = profile.n * 1e-14
        self.eff = _independent(profile.residual(u))
        self.dof = max(self.eff - 3, 1.0)
        var = (f + self.floor) / self.dof * (self.eff / profile.n)
        scale = _scales(prob)
        for _ in range(3):
            J = profile.jacobian(u, scale)
            # the bounds hold too: a parameter that the data leave open has their width
            H = J.T @ J / (var * profile.n / self.eff) + 12 * np.eye(len(u))
            cov = np.linalg.inv(H)
            scale = np.clip(30 * np.sqrt(np.diag(cov)), 1e-9, 1.0)
        self.L = np.zeros((len(u), int(free.sum())))
        self.L[free] = np.linalg.cholesky(np.linalg.inv(H[np.ix_(free, free)]))
        self.free, self.best = free, None
        self.reference = f + self.floor

    def points(self, t):
        return self.u + self.half * t @ self.L.T

    def __call__(self, t):
        u = self.points(t)
        out = np.full(len(u), -np.inf)
        ok = ((u >= 0) & (u <= 1)).all(1)
        if ok.any():
            f, norm = self.profile.rss(u[ok])
            good = norm > 0
            out[ok] = np.where(good, -0.5 * self.dof * np.log((f + self.floor) / self.reference)
                               - np.log(np.where(good, norm, 1.0)), -np.inf)
        return out

    def log_volume(self):
        """Log of the volume of the sampled region in units of the volume inside the bounds."""
        own = self.L[self.free]
        return float(np.log(np.diag(own)).sum()) + len(own) * math.log(2 * self.half)


def _sample(prob, profile, u, f, rng, live, report):
    try:
        return _sample_free(prob, profile, u, f, rng, live, report, None)
    except _Empty:                  # in a corner of the bounds: what ends there stays there
        fixed = (u < 1e-6) | (u > 1 - 1e-6)
        if not fixed.any() or fixed.all():
            raise
        return _sample_free(prob, profile, u, f, rng, live, report, fixed)


def _sample_free(prob, profile, u, f, rng, live, report, fixed):
    post = _Posterior(prob, profile, u, f, 6.0, fixed)
    for attempt in range(4):
        worst = [None]

        def progress(left):
            left = min(left, 1e9)
            worst[0] = left if worst[0] is None else max(worst[0], left)
            report(1 - min(max(left + 4, 0) / max(worst[0] + 4, 1e-9), 1))
        points, log_w, log_z, error, info = nested(post, int(post.free.sum()), rng, live=live, progress=progress)
        w = np.exp(log_w)
        # weight at the walls of the region: there is more outside, unless the bounds end there too
        wall = (np.abs(points) > 0.9).any(1)
        if w[wall].sum() < 1e-3 or attempt == 3:
            break
        # a longer, bent or asymmetric region: take its shape from the sample
        q = post.points(points)
        post.u = w @ q / w.sum()
        cov = ((q - post.u) * w[:, None]).T @ (q - post.u) / w.sum()
        cov = cov[np.ix_(post.free, post.free)]
        post.L[post.free] = np.linalg.cholesky(cov * 1.5 + 1e-12 * np.diag(np.diag(cov)))
        post.half = 6.0 + 2 * attempt
    v = post.points(points)
    return v, w / w.sum(), log_z + post.log_volume(), error, post


# ---- all together -----------------------------------------------------------------------------

def fit_profile(model, x, y, bounds, *, mode, te, constants, params, units, bands=(), seed=0,
                loss="sinkhorn", trials=30_000, live=300, solutions=40, progress=None,
                cancel=None) -> ProfileResult:
    """Fit the parameters in `bounds` to the measured spectrum (x, y).

    `bounds` maps (state, name) to (lower, upper), with the states ground, excited, te (name te) and
    params (temperature, the line widths, saturation, dipole components, nuclear-spin weights).
    `constants`, `te` and `params` are as in a session and give the values of everything else. `bands`
    fits several bands at once: it holds :class:`specnu.session.Band` objects, of which the first stands
    for the model, constants and parameters given here. Parameters of the others have the band's id as
    a third item, and the state band has the names weight and energy. The same `seed` gives the same result on the
    same computer. `loss` is "sinkhorn", which tolerates noise, foreign lines and wrong intensities,
    or "wasserstein". `trials` limits the spectra of the search; `live` is the number of live points.

    ``progress(stage, fraction, loss)`` is called with the stages search, polish and sample. Setting
    the threading.Event `cancel` raises :class:`specnu.fit.FitCancelled`.
    """
    if loss not in LOSSES:
        raise InputError(f"The loss must be one of: {', '.join(LOSSES)}.", "loss")
    if type(seed) is not int or not 0 <= seed < 2 ** 63:
        raise InputError("The seed must be a whole number from 0.", "seed")
    if not 1000 <= trials <= 10_000_000 or not 50 <= live <= 10_000:
        raise InputError("trials must be from 1000 to 10000000, and live from 50 to 10000.", "trials")
    tell = progress or (lambda *a: None)
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    bands = list(bands) or [Band("", "", model, te, constants, params, {}, [])]
    prob = _Problem(bands, mode, units, bounds, x, y, cancel)
    found, leaders = _evolve(_Search(prob, loss), rng, trials, tell)

    # the best member of every distinct region
    starts, apart = [], 0.02
    for u in (*leaders, *found):
        if all(np.abs(u - v).max() > apart for v in starts):
            starts.append(u)
        if len(starts) == solutions:
            break
    coarse = max(prob.dx * prob.n / min(prob.n, _COARSE), prob.width)
    stages = [_Profile(prob, b) for b in np.geomspace(6 * coarse, prob.width, 4)] + [_Profile(prob)]
    last = stages[-1]
    polished = []
    for i, u in enumerate(starts):
        u, f = _polish(prob, stages, u)
        tell("polish", 0.2 * (i + 1) / len(starts), math.sqrt(f / last.n))
        polished.append((f, u))
    for i in range(4):
        f, u = min(polished, key=lambda p: p[0])
        polished += _hop(prob, stages, u, f, rng, 24, tell, 0.2 + 0.2 * i)
        if not min(p[0] for p in polished) < f * (1 - 1e-6):
            break
    polished.sort(key=lambda p: p[0])
    distinct, shapes = [], []
    for f, u in polished:           # least squares may stop at two points of one long valley
        if all((np.linalg.solve(L, u - v) ** 2).sum() > 4 * len(u) for (_, v), L in zip(distinct, shapes)):
            distinct.append((f, u))
            shapes.append(_Posterior(prob, last, u, f, 1.0).L)
        if len(distinct) == 10:
            break

    # a solution far worse than the best needs no sampling: its evidence cannot matter
    eff = _independent(last.residual(distinct[0][1]))
    floor = last.n * 1e-14
    running = [(f, u) for f, u in distinct
               if 0.5 * eff * math.log((f + floor) / (distinct[0][0] + floor)) < 15 + 2 * prob.size][:3]
    sampled = []
    for i, (f, u) in enumerate(running):
        sampled.append(_sample(prob, last, u, f, rng, live, lambda q, i=i: tell(
            "sample", (i + q) / len(running), math.sqrt(distinct[0][0] / last.n))))
    # evidences are relative to each solution's own best fit and to the noise it implies
    logs = np.array([s[2] - 0.5 * s[4].dof * math.log(s[4].reference / sampled[0][4].reference)
                     for s in sampled])
    chance = np.exp(logs - np.logaddexp.reduce(logs))
    best = int(chance.argmax())
    v, w, _, error, post = sampled[best]
    f, u = running[best]
    mean = w @ v
    cov = ((v - mean) * w[:, None]).T @ (v - mean)
    sd = np.sqrt(np.diag(cov))
    width = prob.hi - prob.lo
    rows, notes = [], list(prob.notes)
    for k, (state, name, *other) in enumerate(prob.keys):
        rows.append({"state": state, "name": name, "start": float(prob.row[prob.first[k]]),
                     "lo": float(prob.lo[k]), "hi": float(prob.hi[k]),
                     "value": float(prob.lo[k] + mean[k] * width[k]),
                     "error": float(sd[k] * width[k]) if sd[k] > 1e-9 else None,
                     "best": float(prob.lo[k] + u[k] * width[k])}
                    | ({"band": other[0], "band_name": prob.bands[k]} if other else {}))
        label = name if state in ("te", "params", "band") else f"{name} ({state})"
        label += f" of {prob.bands[k]}" if other else ""
        if sd[k] > 0.15:
            notes.append(f"The spectrum does not determine {label}: it can be almost anywhere within "
                         "its bounds.")
        elif min(u[k], 1 - u[k]) < max(1e-6, 2 * sd[k]):
            notes.append(f"{label} ends at one of its bounds. Widen them and fit again.")
    rms = math.sqrt(f / last.n)
    if rms > 2 * max(prob.noise, 1e-6) and rms > 0.01:
        notes.append("The calculated spectrum misses the measured one by more than the noise. The "
                     "errors take this into account, but check the plot.")
    if len(chance) > 1 and chance[best] < 0.95:
        notes.append("Another solution fits almost as well. See the list of solutions.")
    listed = []
    for f, u in distinct:
        k = next((i for i, r in enumerate(running) if r[1] is u), None)
        listed.append({"values": prob.values(u).tolist(), "rms": math.sqrt(f / last.n),
                       "log_evidence": None if k is None else float(logs[k] - logs.max()),
                       "probability": 0.0 if k is None else float(chance[k])})
    draws = v[rng.choice(len(w), 2000, p=w)]
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = cov / np.outer(sd, sd)
    return ProfileResult(rows, correlation, listed, rms, prob.noise, prob.n, post.eff,
                         prob.evaluations, seed, loss, prob.values(draws), notes)


class Local:
    """Least squares on the spectrum itself, only near the present values. For :mod:`autoassign`."""

    def __init__(self, bands, mode, units, bounds, x, y, reach, cancel=None):
        self.prob = _Problem(bands, mode, units, bounds, x, y, cancel)
        smooth = np.geomspace(max(reach, self.prob.width), self.prob.width, 4)
        self.stages = [_Profile(self.prob, b) for b in smooth] + [_Profile(self.prob)]

    def fit(self):
        """[(key, value), ...] of the best parameters."""
        prob = self.prob
        u, _ = _polish(prob, self.stages, prob.start)
        best, score = u, self.agreement(dict(zip(prob.keys, prob.values(u))))
        for start in list(self._others(u)):
            u, _ = _polish(prob, self.stages, start)
            value = self.agreement(dict(zip(prob.keys, prob.values(u))))
            if value > score:
                best, score = u, value
        return list(zip(prob.keys, prob.values(best).tolist()))

    def _others(self, found):
        """More starting points, away from the first solution `found`. Most lines depend on the change of
        a constant between the states, so a fit that begins with equal states easily ends with the
        change reversed. Exchange the values of the two states, of one constant at a time and of all."""
        prob = self.prob
        v, at = np.asarray(prob.values(found), float), {k: i for i, k in enumerate(prob.keys)}
        pairs = [(i, at[("excited", *k[1:])]) for k, i in at.items()
                 if k[0] == "ground" and ("excited", *k[1:]) in at][:6]
        for swap in [[p] for p in pairs] + ([pairs] if len(pairs) > 1 else []):
            w = v.copy()
            for i, j in swap:
                w[i], w[j] = v[j], v[i]
            yield np.clip((w - prob.lo) / (prob.hi - prob.lo), 0.02, 0.98)
            te = at.get(("te", "te", *prob.keys[swap[0][0]][2:]))
            if te is not None and len(swap) == 1:       # where K changes by 1, the origin moves with it
                i, j = swap[0]
                w[te] += v[j] - v[i]
                yield np.clip((w - prob.lo) / (prob.hi - prob.lo), 0.02, 0.98)

    def agreement(self, values):
        """Correlation of the spectrum at `values` (a dict) with the data, 1 if they agree."""
        u = (np.array([values[k] for k in self.prob.keys]) - self.prob.lo) / (self.prob.hi - self.prob.lo)
        last = self.stages[-1]
        f, norm = last.rss(u[None])
        return math.sqrt(max(0.0, 1 - f[0] / (last.y @ last.y))) if norm[0] > 0 else 0.0


__all__ = ["LOSSES", "ProfileResult", "fit_profile", "nested"]
