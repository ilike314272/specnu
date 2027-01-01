"""Potential-energy curves of diatomic molecules: V(r) in cm-1 with r in angstrom.

Every potential is a callable object that accepts arrays. `minimum` is the value at the equilibrium
distance `re`, and `asymptote` the limit for r -> infinity (math.inf for a potential that keeps rising).
Energies computed from a potential count from its minimum only if `minimum` is 0, which holds for all
forms here except Lennard-Jones (minimum -epsilon) and a user grid.

Forms (D = dissociation energy De, y = r - re):

    Morse            V = De (1 - exp(-a y))^2
    Extended Morse   V = De (1 - exp(-beta(r) y))^2,  beta(r) = sum_i beta_i z^i,
                     z = (r^q - re^q) / (r^q + re^q)       (Lee, Ho, Le Roy; "EMO")
    Lennard-Jones    V = 4 eps [(sigma/r)^12 - (sigma/r)^6],  re = 2^(1/6) sigma, minimum -eps
    Dunham           V = a0 xi^2 (1 + a1 xi + a2 xi^2 + ...),  xi = (r - re)/re
    Simons-Parr-Finlan  V = b0 eta^2 (1 + b1 eta + b2 eta^2 + ...),  eta = (r - re)/r
    Harmonic         V = k y^2 / 2    (k in cm-1 / A^2)
    Grid             a cubic spline through (r_i, V_i); beyond the points it continues as
                     A exp(-b r) + C on the inside and C_inf - C6/r^6 (or the last value) outside.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline


class Potential:
    re: float
    minimum: float = 0.0
    asymptote: float = math.inf

    def __call__(self, r):
        raise NotImplementedError

    def derivative(self, r, order=1, h=None):
        """Numerical derivative of the given order (1 to 4) by central differences."""
        r = np.asarray(r, float)
        h = h or 1e-3 * self.re
        stencils = {1: ([-1, 1], [-.5, .5]), 2: ([-1, 0, 1], [1, -2, 1]),
                    3: ([-2, -1, 1, 2], [-.5, 1, -1, .5]), 4: ([-2, -1, 0, 1, 2], [1, -4, 6, -4, 1])}
        k, w = stencils[order]
        return sum(c * self(r + j * h) for j, c in zip(k, w)) / h ** order

    def check(self):
        if not (np.isfinite(self.re) and self.re > 0):
            raise ValueError("The equilibrium distance re must be greater than 0 A.")


class Morse(Potential):
    def __init__(self, De: float, a: float, re: float):
        self.De, self.a, self.re = float(De), float(a), float(re)
        if not self.De > 0 or not self.a > 0:
            raise ValueError("Morse: De and a must be greater than 0.")
        self.check()
        self.asymptote = self.De

    @classmethod
    def from_constants(cls, we: float, wexe: float, re: float, mu: float) -> "Morse":
        """The Morse potential with these harmonic and anharmonic constants (cm-1) for a reduced
        mass mu in u: De = we^2/(4 wexe), a = sqrt(mu wexe / F)."""
        from .units import F
        if not (we > 0 and wexe > 0):
            raise ValueError("Morse: we and wexe must be greater than 0.")
        return cls(we * we / (4 * wexe), math.sqrt(mu * wexe / F), re)

    def __call__(self, r):
        e = 1.0 - np.exp(-self.a * (np.asarray(r, float) - self.re))
        return self.De * e * e

    def constants(self, mu: float) -> dict:
        """Analytic we, wexe, Be, alpha_e (Pekeris) and De_cent for the reduced mass mu."""
        from .units import F
        we = 2 * self.a * math.sqrt(F * self.De / mu)
        wexe = self.a ** 2 * F / mu
        Be = F / (mu * self.re ** 2)
        alpha = 6 * math.sqrt(wexe * Be ** 3) / we - 6 * Be ** 2 / we
        return {"we": we, "wexe": wexe, "Be": Be, "alpha_e": alpha, "De_cent": 4 * Be ** 3 / we ** 2,
                "bound_levels": int(math.floor(math.sqrt(mu * self.De / F) / self.a - 0.5)) + 1}

    def levels(self, mu: float, v) -> np.ndarray:
        """Exact J = 0 levels from the minimum."""
        c = self.constants(mu)
        x = np.asarray(v, float) + 0.5
        return c["we"] * x - c["wexe"] * x * x


class ExtendedMorse(Potential):
    def __init__(self, De: float, re: float, beta, q: int = 3):
        self.De, self.re, self.beta, self.q = float(De), float(re), np.atleast_1d(np.asarray(beta, float)), int(q)
        if not self.De > 0 or not self.beta[0] > 0 or self.q < 1:
            raise ValueError("Extended Morse: De and beta_0 must be greater than 0 and q at least 1.")
        self.check()
        self.asymptote = self.De

    def __call__(self, r):
        r = np.asarray(r, float)
        z = (r ** self.q - self.re ** self.q) / (r ** self.q + self.re ** self.q)
        e = 1.0 - np.exp(-np.polynomial.polynomial.polyval(z, self.beta) * (r - self.re))
        return self.De * e * e


class LennardJones(Potential):
    def __init__(self, epsilon: float, sigma: float):
        self.epsilon, self.sigma = float(epsilon), float(sigma)
        if not self.epsilon > 0 or not self.sigma > 0:
            raise ValueError("Lennard-Jones: epsilon and sigma must be greater than 0.")
        self.re = 2 ** (1 / 6) * self.sigma
        self.minimum, self.asymptote = -self.epsilon, 0.0

    def __call__(self, r):
        s6 = (self.sigma / np.asarray(r, float)) ** 6
        return 4 * self.epsilon * (s6 * s6 - s6)


class _Series(Potential):
    """c0 u^2 (1 + c1 u + c2 u^2 + ...) in a variable u(r) that is 0 at re."""

    def __init__(self, a0: float, re: float, coefficients=()):
        self.a0, self.re, self.coefficients = float(a0), float(re), tuple(float(c) for c in coefficients)
        if not self.a0 > 0:
            raise ValueError("The leading coefficient a0 must be greater than 0.")
        self.check()
        self.asymptote = math.inf

    def _u(self, r):
        raise NotImplementedError

    def __call__(self, r):
        u = self._u(np.asarray(r, float))
        return self.a0 * u * u * np.polynomial.polynomial.polyval(u, (1.0, *self.coefficients))


class Dunham(_Series):
    """V = a0 xi^2 (1 + a1 xi + ...), xi = (r - re)/re. a0 = we^2 / (4 Be)."""

    def _u(self, r):
        return (r - self.re) / self.re


class SimonsParrFinlan(_Series):
    """V = b0 eta^2 (1 + b1 eta + ...), eta = (r - re)/r."""

    def _u(self, r):
        return (r - self.re) / r


class Harmonic(Potential):
    def __init__(self, k: float, re: float):
        self.k, self.re = float(k), float(re)
        if not self.k > 0:
            raise ValueError("The force constant k must be greater than 0.")
        self.check()

    def __call__(self, r):
        y = np.asarray(r, float) - self.re
        return 0.5 * self.k * y * y


class Grid(Potential):
    """Cubic spline through user points (r in angstrom, V in cm-1), in increasing r.

    Inside the first point the curve continues as A exp(-b r) + C matched in value and slope (it must
    fall there), outside the last point as asymptote - C6/r^6 matched in value, or as a constant if
    no `asymptote` is given.
    """

    def __init__(self, r, V, asymptote: float | None = None):
        r, V = np.asarray(r, float), np.asarray(V, float)
        if r.ndim != 1 or r.shape != V.shape or len(r) < 5:
            raise ValueError("A potential grid needs at least 5 points, r and V of the same length.")
        if not (np.isfinite(r).all() and np.isfinite(V).all()):
            raise ValueError("The potential grid contains values that are not numbers.")
        order = np.argsort(r)
        r, V = r[order], V[order]
        if not (np.diff(r) > 0).all() or r[0] <= 0:
            raise ValueError("The r values of the grid must be different and greater than 0.")
        self.r, self.V = r, V
        self.spline = CubicSpline(r, V, bc_type="not-a-knot")
        fine = np.linspace(r[0], r[-1], 20 * len(r))
        k = int(np.argmin(self.spline(fine)))
        if k == 0 or k == len(fine) - 1:
            raise ValueError("The potential grid has no minimum inside its range.")
        from scipy.optimize import minimize_scalar
        best = minimize_scalar(self.spline, bracket=(fine[k - 1], fine[k], fine[k + 1]))
        self.re, self.minimum = float(best.x), float(best.fun)
        slope = float(self.spline(r[0], 1))
        if not slope < 0:
            raise ValueError("The potential must fall at the first grid point (a repulsive wall).")
        # A exp(-b r) + C: choose b from the curvature if it is positive, else from the slope
        curv = float(self.spline(r[0], 2))
        self._b = curv / -slope if curv > 0 else 4.0 / (r[1] - r[0] + 1e-300) / len(r)
        self._A = -slope / self._b * math.exp(self._b * r[0])
        self._C = V[0] - self._A * math.exp(-self._b * r[0])
        if asymptote is None:
            self.asymptote = float(V[-1])
            self._C6 = 0.0
        else:
            self.asymptote = float(asymptote)
            self._C6 = (self.asymptote - V[-1]) * r[-1] ** 6

    def __call__(self, r):
        r = np.asarray(r, float)
        out = self.spline(np.clip(r, self.r[0], self.r[-1]))
        inner, outer = r < self.r[0], r > self.r[-1]
        if inner.any():
            out = np.where(inner, self._A * np.exp(-self._b * r) + self._C, out)
        if outer.any():
            out = np.where(outer, self.asymptote - self._C6 / np.maximum(r, 1e-300) ** 6, out)
        return out
