"""Distances between a measured and many calculated spectra on one uniform grid.

Point by point, a calculated line that misses its peak by two widths is as wrong as one that misses
it by a hundred, so least squares does not say which way to go. These distances grow with how far
intensity has to be moved, and lead to the right place from far away.
"""
from __future__ import annotations

import numpy as np

from .. import native


def _masses(a, b):
    a, b = np.atleast_2d(np.ascontiguousarray(a, float)), np.ascontiguousarray(b, float)
    if b.ndim != 1 or a.ndim != 2 or a.shape[1] != len(b) or not len(b):
        raise ValueError("The spectra must have the same number of points.")
    total = b.sum()
    if not (np.isfinite(total) and total > 0 and b.min() >= 0 and np.isfinite(a).all()
            and (not a.size or a.min() >= 0)):
        raise ValueError("The spectra must be finite, not negative, and not empty.")
    sums = a.sum(1)
    return a / np.where(sums > 0, sums, 1)[:, None], b / total, sums > 0


def wasserstein(a, b, dx=1.0):
    """Wasserstein-1 distance between each row of `a` and `b`, in units of x.

    Both are scaled to the same area. The distance is the mean length of the way that intensity
    has to go: the area between the two cumulative distributions. A row without intensity gives
    the whole width of the grid.
    """
    a, b, ok = _masses(a, b)
    d = np.cumsum(a, 1)
    d -= np.cumsum(b)
    return np.where(ok, np.abs(d, out=d).sum(1) * dx, len(b) * dx)


def sinkhorn(a, b, dx=1.0, *, blur, reach=3, iterations=200, tol=1e-6, _threads=0):
    """Debiased unbalanced Sinkhorn divergence between each row of `a` and `b`, in units of x.

    `blur` is the entropy eps: structure that is finer does not count. Moving intensity further
    than about (2^`reach` - 1) `blur` costs more than removing it, so noise, unassigned lines and
    wrong intensities count with a limited price, unlike in :func:`wasserstein`.
    """
    a, b, ok = _masses(a, b)
    if not (blur > 0 and dx > 0 and 1 <= reach <= 10):
        raise ValueError("blur and dx must be greater than 0, and reach from 1 to 10.")
    r = float(np.exp(-dx / blur))
    if native.available():
        loss = native.sinkhorn(a, b, r, reach, iterations, tol, _threads=_threads)
    else:
        loss = _sinkhorn(a, b, r, reach, iterations, tol)
    out = (2 ** reach - 0.5) * blur * loss
    return np.where(ok, out, 2 ** reach * blur)


def _sinkhorn(a, b, r, k, iterations, tol):
    """The same fixed point as in native/transport.cpp, one vector operation at a time."""
    from scipy.signal import lfilter

    def apply(c):
        forward = lfilter([1.0], [1.0, -r], c, axis=-1)
        backward = lfilter([0.0, r], [1.0, -r], c[..., ::-1], axis=-1)[..., ::-1]
        return np.maximum(forward + backward, 1e-60)

    def solve(mass, s):
        w = s ** 0.5 ** k
        return w / s, (mass * w).sum(-1)

    def settled(new, old):
        return all((np.abs(n - o) <= tol * n).all() for n, o in zip(new, old))
    u, v, p, old = np.ones_like(a), np.ones_like(b), np.ones_like(a), [0.0]
    for i in range(iterations):
        y, bb = solve(b, apply(b * v))
        v = np.sqrt(v * y)
        if i % 4 == 3:
            if settled([bb], old):
                break
            old = [bb]
    v, old = np.broadcast_to(v, a.shape), [0.0] * 3
    for i in range(iterations):
        s, t = apply(b * v), apply(a * p)
        u, ab = solve(a, s)
        y, aa = solve(a, t)
        p = np.sqrt(p * y)
        v, ba = solve(b, apply(a * u))
        if i % 4 == 3:
            if settled([aa, ab, ba], old):
                break
            old = [aa, ab, ba]
    return (aa - ab) + (bb - ba)


__all__ = ["sinkhorn", "wasserstein"]
