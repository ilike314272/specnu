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

from .core.batch import Batch
from .core.profile import hwhm
from .core.transport import sinkhorn, wasserstein
from .fit import FitCancelled
from .session import PARAMETERS, InputError, spin_weights

LOSSES = ("sinkhorn", "wasserstein")
#: Parameters of the simulation that can be fitted, and their column after the constants.
_COLUMNS = {"temperature": 1, "doppler": 2, "lorentz": 3, "mu_a": 4, "mu_b": 5, "mu_c": 6}
_FINE, _COARSE = 1 << 16, 2048          # most points of the two grids
_BATCH = 256


@dataclass
class ProfileResult:
    """Outcome of :func:`fit_profile`.

    `params` is a list of ``{state, name, start, lo, hi, value, error, best}``: the posterior mean and
    standard deviation, and the most likely value. `state` is ground, excited, te or params.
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
            name = "Te" if p["state"] == "te" else p["name"] if p["state"] == "params" else f"{p['state']} {p['name']}"
            rows.append(f"  {name:20s} {p['value']:.10g} +- {p['error']:.2g}")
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
    """(baseline, noise) of a spectrum: the centre and the scatter of the points without lines."""
    keep = y
    for _ in range(30):
        mid = np.median(keep)
        s = 1.4826 * np.median(np.abs(keep - mid))
        new = keep[np.abs(keep - mid) <= 3 * s]
        if len(new) == len(keep) or len(new) < 10:
            break
        keep = new
    return float(mid), float(s)


class _Problem:
    """Trials in the units of the bounds: every parameter runs from 0 to 1."""

    def __init__(self, model, mode, te, constants, params, units, bounds, x, y, cutoff, cancel):
        self.model, self.rotational, self.cancel = model, mode == "rotational", cancel
        names = [c.name for c in model.constants]
        ground, excited = (np.array(constants[s], float) for s in ("ground", "excited"))
        size = len(names) * (1 if self.rotational else 2)
        row = [ground] if self.rotational else [ground, excited]
        self.row = np.concatenate([*row, [0.0 if self.rotational else te]
                                   + [params[k] for k in _COLUMNS]]).astype(float)
        self.keys, self.columns, lo, hi = [], [], [], []
        for (state, name), pair in bounds.items():
            label = f"bounds.{state}.{name}"
            try:
                a, b = (float(v) for v in pair)
            except (TypeError, ValueError):
                raise InputError("Every bound must be a number.", label) from None
            if not (math.isfinite(a) and math.isfinite(b) and a < b):
                raise InputError("The lower bound must be less than the upper one.", label)
            if state == "te" and not self.rotational:
                column = size
            elif state == "params" and name in _COLUMNS:
                column = size + _COLUMNS[name]
                _, least, most = PARAMETERS[name]
                if a < least or b > most:
                    raise InputError(f"The bounds must lie between {least:g} and {most:g}.", label)
            elif state in ("ground", "excited")[:1 if self.rotational else 2] and name in names:
                column = names.index(name) + (len(names) if state == "excited" else 0)
                if model.constants[names.index(name)].kind != "energy":
                    raise InputError(f"{name} cannot be fitted.", label)
            else:
                raise InputError("This parameter cannot be fitted.", label)
            self.keys.append((state, name))
            self.columns.append(column), lo.append(a), hi.append(b)
        if not self.keys:
            raise InputError("Choose at least one parameter to fit.", "bounds")
        if len(self.keys) > 20:
            raise InputError("At most 20 parameters can be fitted to a spectrum at once.", "bounds")
        mus = [k for k in ("mu_a", "mu_b", "mu_c") if ("params", k) in self.keys or params[k]]
        if mus and all(("params", k) in self.keys for k in mus):
            raise InputError("Keep one dipole component that is not 0 fixed. The spectrum only "
                             "determines their ratios, because its intensity scale is free.",
                             f"bounds.params.{mus[0]}")
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.start = np.clip((self.row[self.columns] - self.lo) / (self.hi - self.lo), 0, 1)
        self.evaluations = 0

        # widths: the grid has to resolve the narrowest line that may occur
        def low(k):
            return self.lo[self.keys.index(("params", k))] if ("params", k) in self.keys else params[k]
        self.width = hwhm(low("doppler"), low("lorentz"))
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
        self.batch = Batch(model, ground, excited, rotational=self.rotational, jmax=params["jmax"],
                           units=units, cutoff=max(cutoff, 1e-4), x0=self.x0, dx=self.dx, n=self.n,
                           spin=spin_weights(model, params))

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
        rows[:, self.columns] = self.values(u)
        if broaden or self.blur:
            rows[:, -5] = np.hypot(rows[:, -5], math.hypot(broaden, self.blur))
        self.evaluations += len(u)
        return batch.spectra(rows)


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
        self.te = prob.keys.index(("te", "te")) if ("te", "te") in prob.keys else None
        self.free = [k for k in range(prob.size) if k != self.te]
        reach = prob.hi[self.te] - prob.lo[self.te] if self.te is not None else 0.0
        self.shift = int(0.5 * reach / self.dx)                     # in points, either way
        if 2 * self.shift > 32 * n:
            raise InputError("The bounds of Te are more than 32 times as far apart as the measured "
                             "spectrum is wide.", "bounds.te.te")
        self.batch = prob.batch.on(self.x0 - self.shift * self.dx, self.dx, n + 2 * self.shift)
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
            raise InputError("The region around the solution is almost empty.", "bounds")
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


class _Posterior:
    """Likelihood with scale, baseline and noise level integrated out, in coordinates that make it
    look like a unit Gaussian around the solution."""

    def __init__(self, prob, profile, u, f, half):
        self.prob, self.profile, self.u, self.half = prob, profile, u, half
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
        self.L = np.linalg.cholesky(cov)
        self.best = None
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
        return float(np.log(np.diag(self.L)).sum()) + len(self.u) * math.log(2 * self.half)


def _sample(prob, profile, u, f, rng, live, report):
    post = _Posterior(prob, profile, u, f, 6.0)
    for attempt in range(4):
        worst = [None]

        def progress(left):
            worst[0] = left if worst[0] is None else max(worst[0], left)
            report(1 - min(max(left + 4, 0) / max(worst[0] + 4, 1e-9), 1))
        points, log_w, log_z, error, info = nested(post, prob.size, rng, live=live, progress=progress)
        w = np.exp(log_w)
        # weight at the walls of the region: there is more outside, unless the bounds end there too
        wall = (np.abs(points) > 0.9).any(1)
        if w[wall].sum() < 1e-3 or attempt == 3:
            break
        # a longer, bent or asymmetric region: take its shape from the sample
        q = post.points(points)
        post.u = w @ q / w.sum()
        cov = ((q - post.u) * w[:, None]).T @ (q - post.u) / w.sum()
        post.L = np.linalg.cholesky(cov * 1.5 + 1e-12 * np.diag(np.diag(cov)))
        post.half = 6.0 + 2 * attempt
    v = post.points(points)
    return v, w / w.sum(), log_z + post.log_volume(), error, post


# ---- all together -----------------------------------------------------------------------------

def fit_profile(model, x, y, bounds, *, mode, te, constants, params, units, seed=0, loss="sinkhorn",
                trials=30_000, live=300, solutions=40, progress=None, cancel=None) -> ProfileResult:
    """Fit the parameters in `bounds` to the measured spectrum (x, y).

    `bounds` maps (state, name) to (lower, upper), with the states ground, excited, te (name te) and
    params (temperature, doppler, lorentz, mu_a, mu_b, mu_c). `constants`, `te` and `params` are as in
    a session and give the values of everything else. The same `seed` gives the same result on the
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
    prob = _Problem(model, mode, te, constants, params, units, bounds, x, y, params["cutoff"], cancel)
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
    for k, (state, name) in enumerate(prob.keys):
        rows.append({"state": state, "name": name, "start": float(prob.row[prob.columns[k]]),
                     "lo": float(prob.lo[k]), "hi": float(prob.hi[k]),
                     "value": float(prob.lo[k] + mean[k] * width[k]), "error": float(sd[k] * width[k]),
                     "best": float(prob.lo[k] + u[k] * width[k])})
        label = name if state in ("te", "params") else f"{name} ({state})"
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
    return ProfileResult(rows, cov / np.outer(sd, sd), listed, rms, prob.noise, prob.n, post.eff,
                         prob.evaluations, seed, loss, prob.values(draws), notes)


__all__ = ["LOSSES", "ProfileResult", "fit_profile", "nested"]
