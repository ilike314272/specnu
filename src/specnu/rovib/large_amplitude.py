"""One large-amplitude vibration: inversion through a planar form, or internal rotation.

Everything here solves

    H = - d/dx F(x) d/dx + V(x),        F(x) = hbar^2 / (2 mu(x)),

for a coordinate x with a reduced mass (or reduced moment of inertia) mu that depends on x. Energies are
in cm-1. F is in cm-1 times the square of the unit of x: units.F / mu for x in angstrom and mu in u, or
units.F / I for an angle in radians and I in u angstrom^2. F and V may be numbers or functions of an array.

`inversion_levels` (x in an interval, psi = 0 at its ends) uses the functions
sqrt(2/L) sin(k pi (x - a)/L), k = 1..n, with Gauss-Legendre integration. The energies converge from
above, exponentially in n if the potential keeps psi away from the walls. With `symmetric=True` the even and the odd functions are solved apart.

`torsion_levels` (x an angle alpha, period 2 pi) uses exp(i m alpha), m = fold j + sigma, and

    H = (p - s) F (p - s) + V,          p = -i d/d alpha,

with the shift s = rho K of a rotating molecule. For a potential of `fold` equal wells the symmetry
number sigma = 0 (A levels) and +-1 (E levels) is conserved.

`inversion_constants` and `torsion_constants` turn a potential and a geometry into the constants of the
models "symmetric-top-inversion" and "internal-rotor".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from . import units


def _values(f, x):
    """f on the points x, for a number or a function."""
    y = np.asarray(f(x) if callable(f) else f, float)
    y = np.broadcast_to(y, x.shape)
    if not np.isfinite(y).all():
        raise ValueError("The potential or the reduced mass is not finite on the whole range.")
    return y


@lru_cache(32)
def _legendre(n):
    return leggauss(n)


@dataclass(frozen=True)
class Motion:
    """Levels of a one-dimensional problem. `functions[:, v]` holds psi_v at the points `x`, normalised
    so that sum(psi^2 * weights) = 1."""
    energy: np.ndarray
    x: np.ndarray
    weights: np.ndarray
    functions: np.ndarray
    parity: np.ndarray | None = field(default=None)     # +1, -1 for a symmetric problem

    def matrix(self, f):
        """<v|f(x)|v'> of a number or function f."""
        return self.functions.conj().T @ ((_values(f, self.x) * self.weights)[:, None] * self.functions)

    def expectation(self, f):
        """<v|f(x)|v> for every level."""
        return np.diag(self.matrix(f)).real.copy()

    def splittings(self):
        """E(2n + 1) - E(2n): the tunnelling splittings below the barrier of a double minimum."""
        e = self.energy[:len(self.energy) // 2 * 2].reshape(-1, 2)
        return e[:, 1] - e[:, 0]


def inversion_levels(V, F, x0: float, x1: float, *, levels: int = 10, n: int = 120,
                     symmetric: bool = False) -> Motion:
    """The lowest levels between hard walls at x0 and x1, for example of a double-minimum potential.

    Choose the walls where psi is negligible and check that the energies do not change with `n` and the
    walls. `symmetric` is for V and F that are even about the middle of the interval; the levels then
    have a parity."""
    if not x1 > x0 or not 1 <= levels <= n:
        raise ValueError("x1 must be greater than x0, and n at least the number of levels.")
    L = x1 - x0
    u, w = _legendre(2 * n + 20)
    x, w = x0 + L * (u + 1) / 2, w * L / 2
    v, f = _values(V, x), _values(F, x)
    if not (f > 0).all():
        raise ValueError("F must be positive.")
    if symmetric and max(np.ptp(v) and np.abs(v - v[::-1]).max() / np.ptp(v),
                         np.abs(f - f[::-1]).max() / f.max()) > 1e-8:
        raise ValueError("The potential or the reduced mass is not symmetric about the middle.")
    k = np.arange(1, n + 1)
    phase = np.pi * np.outer(x - x0, k) / L
    S, C = np.sqrt(2 / L) * np.sin(phase), np.sqrt(2 / L) * k * np.pi / L * np.cos(phase)
    H = S.T @ ((w * v)[:, None] * S) + C.T @ ((w * f)[:, None] * C)
    if not symmetric:
        e, c = np.linalg.eigh(H)
        parity = None
    else:
        e, c, parity = np.empty(n), np.zeros((n, n)), np.empty(n, int)
        for p, at in ((1, np.arange(0, n, 2)), (-1, np.arange(1, n, 2))):       # k odd: even functions
            e[at], c[np.ix_(at, at)] = np.linalg.eigh(H[np.ix_(at, at)])
            parity[at] = p
        order = np.argsort(e, kind="stable")
        e, c, parity = e[order], c[:, order], parity[order]
    psi = S @ c[:, :levels]
    psi *= np.sign(psi[np.abs(psi).argmax(0), np.arange(levels)])
    return Motion(e[:levels], x, w, psi, None if parity is None else parity[:levels])


def fourier_potential(barriers, fold: int = 3):
    """V(alpha) = sum_j V_j/2 (1 - cos(j fold alpha)) for barriers (V_3, V_6, ...)."""
    barriers = tuple(float(b) for b in barriers)
    return lambda a: sum(0.5 * b * (1 - np.cos((j + 1) * fold * np.asarray(a))) for j, b in enumerate(barriers))


def torsion_matrix(V, F, *, sigma: int = 0, shift: float = 0.0, fold: int = 3, size: int = 10):
    """(m, H) in the basis exp(i m alpha), m = fold j + sigma, |j| <= size. H is real if V and F are
    even functions of alpha."""
    m = fold * np.arange(-size, size + 1) + int(sigma)
    points = 8 * size + 8
    a = 2 * np.pi / fold * np.arange(points) / points
    lag = (m[:, None] - m[None, :]) // fold

    def fourier(f):
        return (np.fft.fft(_values(f, a)) / points)[lag % points]
    for f in (V, F):
        if callable(f) and np.abs(_values(f, a) - _values(f, a + 2 * np.pi / fold)).max() \
                > 1e-9 * (1 + np.abs(_values(f, a)).max()):
            raise ValueError(f"The potential and the reduced mass must have {fold} equal periods.")
    q = m - shift
    H = np.outer(q, q) * fourier(F) + fourier(V)
    return m, H.real if np.abs(H.imag).max() < 1e-12 * np.abs(H).max() else H


def torsion_levels(V, F, *, sigma: int = 0, shift: float = 0.0, fold: int = 3, levels: int = 5,
                   size: int = 10) -> Motion:
    """The lowest levels of an internal rotor with `fold` equal wells.

    V is a function of alpha or a sequence of barriers (V_3, V_6, ...); F a number or a function.
    `shift` is rho K. Use fold=1 for a potential without symmetry."""
    if not callable(V) and np.ndim(V):
        V = fourier_potential(V, fold)
    m, H = torsion_matrix(V, F, sigma=sigma, shift=shift, fold=fold, size=size)
    if not 1 <= levels <= len(m):
        raise ValueError("Raise `size`: the basis is smaller than the number of levels.")
    e, c = np.linalg.eigh(H)
    points = 4 * fold * (2 * size + 1)
    a = 2 * np.pi * np.arange(points) / points
    psi = np.exp(1j * np.outer(a, m)) @ c[:, :levels] / np.sqrt(2 * np.pi)
    return Motion(e[:levels], a, np.full(points, 2 * np.pi / points), psi)


# ---- inversion of XY3 ----------------------------------------------------------------------

@dataclass(frozen=True)
class Umbrella:
    """The inversion of an XY3 molecule with rigid bonds of length r (angstrom), masses in u or names of
    isotopes. The coordinate beta is the angle between a bond and the plane of a planar molecule: the
    atom X is at the height r sin(beta) above the plane of the Y atoms."""
    r: float
    x: object = "N"
    y: object = "H"

    def _masses(self):
        mx, my = units.mass(self.x), units.mass(self.y)
        return my, 3 * my * mx / (3 * my + mx)

    def F(self, beta):
        """hbar^2 / 2 I(beta): I = r^2 (mu_z cos^2 + 3 m_Y sin^2), mu_z = 3 m_Y m_X/(3 m_Y + m_X)."""
        m, mz = self._masses()
        return units.F / (self.r ** 2 * (mz * np.cos(beta) ** 2 + 3 * m * np.sin(beta) ** 2))

    def B(self, beta):
        """Rotational constant perpendicular to the axis, cm-1."""
        m, mz = self._masses()
        return units.F / (self.r ** 2 * (1.5 * m * np.cos(beta) ** 2 + mz * np.sin(beta) ** 2))

    def C(self, beta):
        """Rotational constant about the axis, cm-1."""
        m, _ = self._masses()
        return units.F / (self.r ** 2 * 3 * m * np.cos(beta) ** 2)

    def levels(self, V, *, levels=10, n=120, limit=1.2) -> Motion:
        """Inversion levels in an even potential V(beta), with walls at +-`limit` radians (< pi/2)."""
        return inversion_levels(V, self.F, -limit, limit, levels=levels, n=n, symmetric=True)


def double_minimum(barrier: float, beta_e: float, *more):
    """V = barrier ((beta/beta_e)^2 - 1)^2 (1 + c1 (beta/beta_e)^2 + ...): an even double minimum with
    minima at +-beta_e and the height `barrier` at 0."""
    def V(beta):
        u = (np.asarray(beta) / beta_e) ** 2
        return barrier * (u - 1) ** 2 * sum(c * u ** k for k, c in enumerate((1.0, *more)))
    return V


def inversion_constants(molecule: Umbrella, V, pair: int = 0, **kw) -> dict:
    """Constants {name: cm-1} of the model "symmetric-top-inversion" for the pair of levels
    (2 pair, 2 pair + 1): the means B and C over the two functions, and inv0, invJ and invK from their
    differences. "G" is the mean energy above the lowest level."""
    lv = molecule.levels(V, levels=2 * pair + 2, **kw)
    s, a = 2 * pair, 2 * pair + 1
    B, C = lv.expectation(molecule.B), lv.expectation(molecule.C)
    out = {"G": (lv.energy[s] + lv.energy[a]) / 2 - lv.energy[0],
           "B": (B[s] + B[a]) / 2, "C": (C[s] + C[a]) / 2, "inv0": lv.energy[a] - lv.energy[s],
           "invJ": B[a] - B[s], "invK": (C[a] - B[a]) - (C[s] - B[s])}
    return {k: float(v) for k, v in out.items()}


# ---- a methyl group on a frame ---------------------------------------------------------------

def torsion_constants(A: float, B: float, C: float, angle: float, *, inertia: float = None,
                      F0: float = None) -> dict:
    """Constants of the model "internal-rotor" from the structure.

    A, B, C are the rotational constants of the whole molecule (cm-1) in its principal axes, `angle` the
    angle in degrees between the axis of the top and the a axis, in the ab plane, which is a plane of
    symmetry. `inertia` is the moment of inertia of the top about its axis in u angstrom^2 (about 3.2 for
    CH3), or F0 = hbar^2/(2 inertia) in cm-1. In the principal axes

        H = A Ja^2 + B Jb^2 + C Jc^2 + F (p - rho_a Ja - rho_b Jb)^2 + V,
        rho_g = cos(g, top) G / F0 (G = A, B),   F = F0 / (1 - sum_g cos^2(g, top) G/F0).

    A turn about c by atan(rho_b/rho_a) brings the a axis along rho: the rho-axis system, in which
    rho.J = rho Ja and the rotational constants get the off-diagonal element Dab."""
    if (inertia is None) == (F0 is None):
        raise ValueError("Give either the moment of inertia of the top or F0.")
    F0 = units.F / inertia if F0 is None else F0
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    G = np.array([A, B])
    r = 1 - float(u ** 2 @ G) / F0
    if not r > 0:
        raise ValueError("The top is heavier than the molecule: check the constants.")
    vector = u * G / F0
    rho = float(np.hypot(*vector))
    c, s = (vector / rho) if rho else (1.0, 0.0)
    out = {"A": A * c * c + B * s * s, "B": A * s * s + B * c * c, "C": C, "Dab": (B - A) * s * c,
           "F": F0 / r, "rho": rho}
    return {k: float(v) for k, v in out.items()}


__all__ = ["Motion", "Umbrella", "double_minimum", "fourier_potential", "inversion_constants",
           "inversion_levels", "torsion_constants", "torsion_levels", "torsion_matrix"]
