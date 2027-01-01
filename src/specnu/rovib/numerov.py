"""Numerov-Cooley integration of the radial equation, a check on the DVR.

    chi''(x) = Q(x) chi(x),   Q = (V_J(x) - E) / K,   V_J = V + K J(J+1)/x^2

on a uniform grid with step h. Numerov's recursion with Y_i = (1 - h^2 Q_i / 12) chi_i is

    Y_(i+1) = 2 Y_i - Y_(i-1) + h^2 Q_i chi_i          (local error O(h^6)).

The solution is integrated outward from the inner wall and inward from the outer wall to a matching
point m at the outermost classical turning point, and the inward part is scaled to agree at m. The
mismatch of the discrete equation at m,

    D(E) = K (-Y_(m+1) + 2 Y_m - Y_(m-1)) / h^2 + (V_J(x_m) - E) chi_m,

gives Cooley's correction (the Rayleigh quotient of the discrete equation, J. W. Cooley,
Math. Comput. 15, 363 (1961)): E <- E + chi_m D / sum_i chi_i^2, repeated until it is below the
tolerance. If the number of nodes is not v, E is bisected between bounds until it is.

The inner loop runs in the compiled kernel of specnu.rovib.native when it is built, else in Python.
"""
from __future__ import annotations

import math

import numpy as np

from . import native

_BIG = 1e150


def _sweep_py(q, h2, start, stop, step):
    """chi from the wall at `start` towards `stop` (exclusive), rescaled against overflow."""
    n = len(q)
    chi = np.zeros(n)
    f = 1.0 - h2 * q / 12.0
    i = start
    chi[i] = 0.0
    chi[i + step] = 1e-30
    y_prev, y = 0.0, f[i + step] * 1e-30
    i += step
    while i != stop:
        y_next = 2.0 * y - y_prev + h2 * q[i] * chi[i]
        i += step
        chi[i] = y_next / f[i]
        y_prev, y = y, y_next
        if abs(chi[i]) > _BIG:
            lo, hi = (start, i + 1) if step > 0 else (i, start + 1)
            chi[lo:hi] /= _BIG
            y_prev /= _BIG
            y /= _BIG
    return chi


def _sweep(q, h2, start, stop, step):
    if native.available():
        return native.numerov_sweep(q, h2, start, stop, step)
    return _sweep_py(q, h2, start, stop, step)


def _combined(veff, K, h, E):
    """(chi, m) for energy E: outward and inward solutions matched at m."""
    n = len(veff)
    q = (veff - E) / K
    allowed = np.flatnonzero(q < 0)
    if len(allowed) == 0:
        m = int(np.argmin(q))
    else:
        m = int(allowed[-1])
    m = min(max(m, 2), n - 3)
    h2 = h * h
    out = _sweep(q, h2, 0, m + 1, 1)
    inn = _sweep(q, h2, n - 1, m - 1, -1)
    if inn[m] == 0 or out[m] == 0:
        return None, m
    chi = np.concatenate([out[:m + 1], inn[m + 1:] * (out[m] / inn[m])])
    return chi, m


def _nodes(chi, m_tail=1e-6):
    """Sign changes of chi where it is not negligible."""
    big = np.abs(chi) > m_tail * np.abs(chi).max()
    s = np.sign(chi[big])
    return int((s[1:] != s[:-1]).sum())


def level(x, V, K: float, J: int, v: int, guess: float, *, tol: float = 1e-9,
          bounds: tuple[float, float] | None = None, iterations: int = 200) -> tuple[float, np.ndarray]:
    """(E, chi normalised in x) of level v on the uniform grid x."""
    x = np.asarray(x, float)
    h = float(x[1] - x[0])
    veff = np.asarray(V(x), float) + K * J * (J + 1.0) / (x * x)
    lo, hi = bounds if bounds is not None else (float(veff.min()), float(max(veff[0], veff[-1])))
    E = float(guess)
    for _ in range(iterations):
        chi, m = _combined(veff, K, h, E)
        if chi is None:
            E = 0.5 * (lo + hi)
            continue
        nodes = _nodes(chi)
        if nodes != v:
            if nodes > v:
                hi = min(hi, E)
            else:
                lo = max(lo, E)
            E = 0.5 * (lo + hi)
            continue
        y = (1.0 - h * h * (veff - E) / K / 12.0) * chi
        D = K * (-y[m + 1] + 2 * y[m] - y[m - 1]) / (h * h) + (veff[m] - E) * chi[m]
        dE = chi[m] * D / float(chi @ chi)
        E_new = E + dE
        if not lo < E_new < hi:
            E_new = 0.5 * (lo + hi) if not lo < E + 0.5 * dE < hi else E + 0.5 * dE
        if abs(E_new - E) < tol * max(1.0, abs(E)):
            E = E_new
            break
        # keep the bracket: a level with v nodes lies between them
        E = E_new
    else:
        raise ArithmeticError(f"Numerov-Cooley did not converge for v = {v}, J = {J}.")
    chi, _ = _combined(veff, K, h, E)
    chi = chi / math.sqrt(h * float(chi @ chi))
    if chi[int(np.argmax(np.abs(chi)))] < 0:
        chi = -chi
    return E, chi
