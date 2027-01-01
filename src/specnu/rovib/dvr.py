"""Discrete variable representations (DVR) in one coordinate.

Each function returns matrices in the DVR basis, whose functions are localised at the grid points and
normalised so that a wavefunction psi has the coefficients c_i = sqrt(w_i) psi(x_i). Quadrature of
f(x) |psi|^2 is then sum_i |c_i|^2 f(x_i).

Sinc DVR (Colbert and Miller, J. Chem. Phys. 96, 1982 (1992)): the basis functions are
sinc((x - x_i)/dx) / sqrt(dx) on the uniform grid x_i = x_0 + i dx. Matrix elements of -d^2/dx^2,
derived from sinc''(n) and summed over the infinite grid, are

    T_ii = pi^2 / (3 dx^2),      T_ij = 2 (-1)^(i-j) / ((i-j)^2 dx^2).

On the half line r > 0 with r_i = i dx (i = 1, 2, ...) the basis of odd combinations
sinc((r - r_i)/dx) - sinc((r + r_i)/dx) vanishes at r = 0 and gives T_ij(line) - T_(i+j) (line), that is

    T_ii = [pi^2/3 - 1/(2 i^2)] / dx^2,    T_ij = (-1)^(i-j) [2/(i-j)^2 - 2/(i+j)^2] / dx^2.

The first derivative: <x_p|d/dx|j> = (-1)^(p-j) / ((p-j) dx), 0 for p = j. Its square D^T D over the
infinite grid is T exactly (the derivative of a band-limited function is band-limited).

Gauss-Legendre DVR in x = cos(theta) on [-1, 1]: points and weights of the N-point Gauss-Legendre
rule; L_kl = sqrt(w_k) Pn_l(x_k) with normalised Legendre polynomials Pn_l is orthogonal, and
-1/sin(theta) d/dtheta sin(theta) d/dtheta = L diag(l (l+1)) L^T.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre


def sinc_grid(x0: float, x1: float, n: int) -> tuple[np.ndarray, float]:
    """n points from x0 to x1 inclusive and their spacing."""
    if n < 2 or not x1 > x0:
        raise ValueError("A sinc grid needs at least 2 points and x1 > x0.")
    x = np.linspace(x0, x1, n)
    return x, float(x[1] - x[0])


def sinc_kinetic(n: int, dx: float) -> np.ndarray:
    """Matrix of -d^2/dx^2 on n uniform points with spacing dx (Colbert-Miller)."""
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore"):
        t = 2.0 * np.where(d % 2, -1.0, 1.0) / (d * d)
    t[i, i] = np.pi ** 2 / 3
    return t / (dx * dx)


def radial_kinetic(n: int, dx: float) -> np.ndarray:
    """Matrix of -d^2/dr^2 on r_i = i dx, i = 1..n, for functions that vanish at r = 0."""
    i = np.arange(1, n + 1)
    d, s = i[:, None] - i[None, :], i[:, None] + i[None, :]
    sign = np.where(d % 2, -1.0, 1.0)
    with np.errstate(divide="ignore"):
        t = sign * (2.0 / (d * d) - 2.0 / (s * s))
    t[i - 1, i - 1] = np.pi ** 2 / 3 - 1.0 / (2.0 * i * i)
    return t / (dx * dx)


def sinc_derivative(n: int, dx: float) -> np.ndarray:
    """Matrix of d/dx in the sinc DVR: antisymmetric."""
    i = np.arange(n)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(d % 2, -1.0, 1.0) / (d * dx)
    m[i, i] = 0.0
    return m


def sinc_interpolate(x0: float, dx: float, n: int, where: np.ndarray) -> np.ndarray:
    """Matrix S with psi(where) = S @ c for a function with sinc-DVR coefficients c, that is
    S_qj = sinc((where_q - x_j)/dx) / sqrt(dx)."""
    u = (np.asarray(where, float)[:, None] - (x0 + dx * np.arange(n))[None, :]) / dx
    return np.sinc(u) / np.sqrt(dx)


def legendre_dvr(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x_k = cos theta_k in increasing order, weights w_k, L) of the n-point Gauss-Legendre DVR."""
    if n < 1:
        raise ValueError("A Legendre DVR needs at least one point.")
    x, w = legendre.leggauss(n)
    L = np.empty((n, n))
    for l in range(n):
        c = np.zeros(l + 1)
        c[l] = 1.0
        L[:, l] = np.sqrt(w) * np.sqrt((2 * l + 1) / 2.0) * legendre.legval(x, c)
    return x, w, L


def legendre_angular(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(theta_k, matrix of -1/sin d/dtheta sin d/dtheta) in the n-point Legendre DVR."""
    x, _, L = legendre_dvr(n)
    l = np.arange(n)
    return np.arccos(x), (L * (l * (l + 1.0))) @ L.T
