"""The radial Schrodinger equation of a diatomic molecule, solved in a sinc DVR.

For every J the equation is

    -K chi''(x) + [V(x) + K J(J+1)/x^2] chi(x) = E chi(x),     chi(0) = chi(inf) = 0,

with K = F/mu when x = r is in angstrom (F = hbar^2/(2 u A^2) in cm-1, mu in u), or K = Be when x = r/re
is the reduced distance. The kinetic matrix does not depend on J: it is built once and only the
diagonal changes from one J to the next.

The grid is chosen from the potential: it spans the classically allowed region of the highest level
wanted plus tails in which the WKB amplitude falls by exp(-20) (or stops at a barrier or at the edge
of the search window), with a spacing of `density` times pi/k_max, where k_max is the largest local
wave number. Levels whose wavefunction still has weight at the edge of the grid are dropped: they
are not bound in the grid or not converged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from . import dvr

#: Spacing of the grid in units of pi / k_max. Smaller is more accurate: 0.35 converges
#: the levels to about 1e-9 of their vibrational energy.
DENSITY = 0.35
#: WKB decay, integral of kappa dx, of the tails added beyond the turning points.
TAIL = 20.0
#: A level is dropped if its squared amplitude in the outermost three points exceeds this (10^4 times
#: this in the innermost three).
EDGE = 1e-10
MAX_POINTS = 6000


class RadialError(ValueError):
    """The potential or the grid cannot give the requested levels. The message is for the user."""


@dataclass
class Grid:
    x0: float
    dx: float
    n: int
    barrier: float = math.inf       # top of the well: levels above it are not bound

    @property
    def x(self) -> np.ndarray:
        return self.x0 + self.dx * np.arange(self.n)


@dataclass
class RadialLevels:
    """Levels E(v, J) and DVR eigenvectors. `energy[J]` and `vectors[J]` (n_points x n_levels) per J;
    chi_v(x_i) = vectors[J][i, v] / sqrt(dx)."""
    grid: Grid
    K: float
    energy: list = field(default_factory=list)
    vectors: list = field(default_factory=list)

    @property
    def jmax(self) -> int:
        return len(self.energy) - 1

    def E(self, v: int, J: int) -> float:
        e = self.energy[J]
        return float(e[v]) if v < len(e) else math.nan

    def table(self) -> np.ndarray:
        """Rows (v, J, E)."""
        rows = [(v, J, e) for J, es in enumerate(self.energy) for v, e in enumerate(es)]
        return np.array(rows, float).reshape(-1, 3)

    def wavefunction(self, v: int, J: int) -> tuple[np.ndarray, np.ndarray]:
        """(x, chi) normalised to 1 in x."""
        return self.grid.x, self.vectors[J][:, v] / math.sqrt(self.grid.dx)


def _well(V, window, hint=None):
    """(x sample, V sample, index of the minimum, inner limit, outer limit) of the well: the local
    minimum reached downhill from `hint` (default: the lowest sample)."""
    xs = np.linspace(window[0], window[1], 6001)
    with np.errstate(over="ignore", invalid="ignore"):
        vs = np.asarray(V(xs), float)
    if vs.shape != xs.shape:
        raise RadialError("The potential must return one value for each distance.")
    vs = np.where(np.isfinite(vs), vs, np.inf)
    if hint is None:
        e = int(np.argmin(vs))
    else:
        e = int(np.clip(np.searchsorted(xs, hint), 0, len(xs) - 1))
        while True:
            step = -1 if e > 0 and vs[e - 1] < vs[e] else 1 if e < len(xs) - 1 and vs[e + 1] < vs[e] else 0
            if not step:
                break
            e += step
    if not np.isfinite(vs[e]):
        raise RadialError("The potential has no finite values in the search window.")
    if e == 0 or e == len(xs) - 1:
        raise RadialError("The potential has no minimum inside the search window "
                          f"{window[0]:g} to {window[1]:g}.")
    # the well ends at the first maximum on either side (a barrier of a polynomial, or the window)
    with np.errstate(invalid="ignore"):
        falls = np.flatnonzero(np.diff(vs[:e + 1]) >= 0)     # going left, V must keep rising
    lo = int(falls.max()) + 1 if len(falls) else 0
    right = vs[e:]
    drops = np.flatnonzero(np.diff(right) < 0)
    hi = e + int(drops.min()) if len(drops) else len(xs) - 1
    return xs, vs, e, lo, hi


def choose_grid(V, K: float, top: float, window, density: float = DENSITY, hint=None,
                J: int = 0) -> Grid:
    """A grid for all levels up to the energy `top` in the effective potential of J, V + K J(J+1)/x^2,
    with kinetic factor K."""
    if J:
        base = V
        V = lambda x: base(x) + K * J * (J + 1.0) / (np.asarray(x, float) ** 2)
    xs, vs, e, lo, hi = _well(V, window, hint)
    barrier = float(min(vs[lo], vs[hi]))
    top = min(float(top), barrier)
    # the allowed region around the minimum
    a = b = e
    while a - 1 >= lo and vs[a - 1] <= top:
        a -= 1
    while b + 1 <= hi and vs[b + 1] <= top:
        b += 1
    h = xs[1] - xs[0]

    def tail(start, step, stop):
        acc, i = 0.0, start
        while i != stop and acc < TAIL:
            i += step
            acc += math.sqrt(max(vs[i] - top, 0.0) / K) * h
        return i
    a, b = tail(a, -1, lo), tail(b, 1, hi)
    kmax = math.sqrt(max(top - vs[e], 1e-300) / K)
    dx = density * math.pi / kmax
    n = int(math.ceil((xs[b] - xs[a]) / dx)) + 1
    if n > MAX_POINTS:
        raise RadialError(f"The grid would need {n} points. Ask for fewer vibrational levels or "
                          "a smaller range.")
    n = max(n, 8)
    return Grid(float(xs[a]), float((xs[b] - xs[a]) / (n - 1)), n, barrier)


def _union(a: Grid, b: Grid) -> Grid:
    x0, x1 = min(a.x0, b.x0), max(a.x0 + a.dx * (a.n - 1), b.x0 + b.dx * (b.n - 1))
    dx = min(a.dx, b.dx)
    n = int(math.ceil((x1 - x0) / dx)) + 1
    if n > MAX_POINTS:
        raise RadialError(f"The grid would need {n} points. Ask for fewer vibrational levels, a lower "
                          "J max or a smaller range.")
    return Grid(x0, (x1 - x0) / (n - 1), n, a.barrier)


def harmonic_estimate(V, K: float, window, hint=None) -> tuple[float, float, float]:
    """(x_e, V_min, omega) from the curvature at the minimum."""
    xs, vs, e, _, _ = _well(V, window, hint)
    x = float(xs[e])
    from scipy.optimize import minimize_scalar
    best = minimize_scalar(lambda t: float(V(np.array([t]))[0]), bracket=(xs[e - 1], x, xs[e + 1]))
    x = float(best.x)
    h = 1e-3 * (window[1] - window[0])
    v = np.asarray(V(np.array([x - h, x, x + h])), float)
    k = (v[0] - 2 * v[1] + v[2]) / (h * h)
    if not k > 0:
        raise RadialError("The potential has no curvature at its minimum.")
    return x, float(v[1]), math.sqrt(2 * k * K)


def _solve_j(T, V, x, K, J, count):
    """Lowest `count` eigenpairs for one J."""
    H = K * T
    H[np.diag_indices_from(H)] += V + K * J * (J + 1.0) / (x * x)
    count = min(count, len(x))
    return scipy.linalg.eigh(H, subset_by_index=[0, count - 1], overwrite_a=True, check_finite=False)


def solve(V, K: float, jmax: int, vmax: int | None, *, window, grid: Grid | None = None,
          density: float = DENSITY, top: float | None = None, hint: float | None = None) -> RadialLevels:
    """Levels v = 0..vmax (all bound levels if vmax is None) for J = 0..jmax.

    V is a vectorised callable of x, K the kinetic factor, `window` the range (x_lo, x_hi) in which
    to look for the well, `hint` a distance inside the well (the local minimum downhill from it is
    used; default the lowest point of the window). Raises RadialError if not even v = 0 of J = 0 is bound.
    """
    if not (K > 0 and math.isfinite(K)):
        raise RadialError("The kinetic factor (rotational constant or 1/mass) must be greater than 0.")
    jmax = int(jmax)
    if jmax < 0:
        raise RadialError("J max must be 0 or more.")
    want = None if vmax is None else int(vmax) + 1
    if want is not None and want < 1:
        raise RadialError("v max must be 0 or more.")
    xe, vmin, omega = harmonic_estimate(V, K, window, hint)
    if grid is None:
        if top is not None:
            rise = top - vmin
        elif want is None:
            rise = math.inf
        else:
            # estimate the highest level wanted on coarse grids
            rise = 1.6 * omega * (want + 0.5)
            for _ in range(10):
                g = choose_grid(V, K, vmin + rise, window, 0.7, hint)
                x = g.x
                e0, _ = _solve_j(dvr.sinc_kinetic(g.n, g.dx), np.asarray(V(x), float), x, K, 0, want)
                if (e0 < g.barrier).sum() >= want and e0[want - 1] < vmin + rise - 0.5 * omega:
                    rise = 1.05 * (e0[want - 1] - vmin) + 0.3 * omega
                    break
                if vmin + rise >= g.barrier:
                    break
                rise *= 1.6
        grid = choose_grid(V, K, vmin + rise, window, density, hint)
        if jmax:
            cent = K * jmax * (jmax + 1.0) / (xe * xe)
            grid = _union(grid, choose_grid(V, K, vmin + rise + cent, window, density, hint, jmax))
    x = grid.x
    T = dvr.sinc_kinetic(grid.n, grid.dx)
    vx = np.asarray(V(x), float)
    out = RadialLevels(grid, K)
    for J in range(jmax + 1):
        count = grid.n if want is None else want
        e, u = _solve_j(T.copy(), vx, x, K, J, count)
        veff = vx + K * J * (J + 1.0) / (x * x)
        limit = min(grid.barrier + K * J * (J + 1.0) / (x[-1] ** 2), veff[0], veff[-1])
        # the outer edge tells a level that leaks out of the grid; at a steep inner wall the DVR has
        # small amplitudes in the forbidden points even for converged levels
        ok = (e < limit) & ((u[-3:] ** 2).sum(0) < EDGE) & ((u[:3] ** 2).sum(0) < 1e4 * EDGE)
        # keep the levels up to the first one that is not bound, so that v stays the index
        keep = len(e) if ok.all() else int(np.argmin(ok))
        out.energy.append(e[:keep])
        out.vectors.append(u[:, :keep])
    if not len(out.energy[0]):
        raise RadialError("The potential has no bound level for J = 0 in the grid.")
    return out


def moments(a: RadialLevels, Ja: int, b: RadialLevels, Jb: int, mu, scale: float = 1.0) -> np.ndarray:
    """<v_a J_a | mu(x) | v_b J_b> for all v_a, v_b, shape (n_a, n_b).

    `mu` is a callable of the coordinate x of `a`. If b uses the coordinate y = scale * x (reduced
    distances with different re), its wavefunctions are mapped by sqrt(scale) chi_b(scale x). On a
    common grid this is the DVR quadrature sum_i U_ia mu(x_i) U_ib; otherwise both functions are
    interpolated (sinc) onto the finer of the two grids, which is exact for band-limited functions.
    """
    ua, ub = a.vectors[Ja], b.vectors[Jb]
    ga, gb = a.grid, b.grid
    if ua.shape[1] == 0 or ub.shape[1] == 0:
        return np.zeros((ua.shape[1], ub.shape[1]))
    same = (scale == 1.0 and ga.n == gb.n and ga.x0 == gb.x0 and ga.dx == gb.dx)
    if same:
        return ua.T @ (np.asarray(mu(ga.x), float)[:, None] * ub)
    # the quadrature grid, in x, covering both
    bx0, bx1 = gb.x0 / scale, (gb.x0 + gb.dx * (gb.n - 1)) / scale
    lo, hi = max(ga.x0, bx0), min(ga.x0 + ga.dx * (ga.n - 1), bx1)
    if not hi > lo:
        return np.zeros((ua.shape[1], ub.shape[1]))
    h = min(ga.dx, gb.dx / scale)
    q = lo + h * np.arange(int(math.ceil((hi - lo) / h)) + 1)
    fa = dvr.sinc_interpolate(ga.x0, ga.dx, ga.n, q) @ ua
    fb = math.sqrt(scale) * (dvr.sinc_interpolate(gb.x0, gb.dx, gb.n, scale * q) @ ub)
    return h * (fa.T @ (np.asarray(mu(q), float)[:, None] * fb))


def expectation(levels: RadialLevels, J: int, f) -> np.ndarray:
    """<v J| f(x) |v J> for every v."""
    u = levels.vectors[J]
    return (u * u * np.asarray(f(levels.grid.x), float)[:, None]).sum(0)
