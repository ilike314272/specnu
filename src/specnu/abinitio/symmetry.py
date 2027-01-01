"""Point-group detection (for labels; the calculations do not use symmetry).

The symmetry elements are found by testing candidate axes and planes built from the principal
axes of inertia, the atom positions, midpoints of equivalent atoms and normals to pairs of
atom positions. An operation is accepted if it maps every atom onto an atom of the same
element and mass within `tol` bohr. The group follows the usual flow chart (linear; several
high-order axes; principal axis with perpendicular C2 axes; mirror planes; inversion;
improper axes). Groups: C1, Cs, Ci, Cn, Cnv, Cnh, Dn, Dnh, Dnd, S2n, T, Td, Th, O, Oh, I, Ih,
C∞v, D∞h.
"""
from __future__ import annotations

import math

import numpy as np


def _rotation(axis, angle):
    a = axis / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def _reflection(normal):
    n = normal / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(n, n)


def point_group(molecule, tol: float = 0.01) -> str:
    """Schoenflies symbol of the molecule's point group."""
    m = molecule.masses
    r = molecule.coords - m @ molecule.coords / m.sum()
    kinds = [(int(z), round(float(mass), 3)) for z, mass in zip(molecule.numbers, m)]
    n = len(r)

    def is_op(R):
        rr = r @ R.T
        for i in range(n):
            d = np.linalg.norm(r - rr[i], axis=1)
            j = int(np.argmin(d + 1e9 * np.array([k != kinds[i] for k in kinds])))
            if d[j] > tol or kinds[j] != kinds[i]:
                return False
        return True

    if n == 1:
        return "Kh"
    # linear?
    d0 = r[np.argmax(np.linalg.norm(r, axis=1))]
    if np.linalg.norm(d0) < 1e-8 or all(np.linalg.norm(np.cross(v, d0)) < tol * np.linalg.norm(d0)
                                        for v in r):
        return "D∞h" if is_op(-np.eye(3)) else "C∞v"
    # candidate directions
    cand = []
    _, axes = np.linalg.eigh(molecule.inertia_tensor())
    cand += list(axes.T)
    cand += [v for v in r if np.linalg.norm(v) > tol]
    for i in range(n):
        for j in range(i):
            if kinds[i] == kinds[j]:
                mid = 0.5 * (r[i] + r[j])
                if np.linalg.norm(mid) > tol:
                    cand.append(mid)
                cand.append(r[i] - r[j])
            c = np.cross(r[i], r[j])
            if np.linalg.norm(c) > tol:
                cand.append(c)
    uniq = []
    for v in cand:
        v = v / np.linalg.norm(v)
        if not any(abs(abs(v @ u) - 1) < 1e-6 for u in uniq):
            uniq.append(v)
    rot_axes = []            # (order, axis)
    for v in uniq:
        for order in range(8, 1, -1):
            if is_op(_rotation(v, 2 * math.pi / order)):
                rot_axes.append((order, v))
                break
    planes = [v for v in uniq if is_op(_reflection(v))]
    inv = is_op(-np.eye(3))
    high = [a for o, a in rot_axes if o >= 3]
    if len(high) > 1:
        orders = [o for o, _ in rot_axes]
        if 5 in orders:
            return "Ih" if inv else "I"
        if 4 in orders:
            return "Oh" if inv else "O"
        if inv:
            return "Th"
        return "Td" if planes else "T"
    if not rot_axes:
        if planes:
            return "Cs"
        return "Ci" if inv else "C1"
    nmax = max(o for o, _ in rot_axes)
    principal = next(a for o, a in rot_axes if o == nmax)
    if nmax == 2:
        # choose as principal the C2 axis with the most perpendicular C2 axes (D2 groups)
        c2 = [a for o, a in rot_axes if o == 2]
        if len(c2) >= 3:
            principal = c2[0]
    perp_c2 = [a for o, a in rot_axes if o % 2 == 0 and abs(a @ principal) < 1e-6
               and is_op(_rotation(a, math.pi))]
    sigma_h = any(abs(abs(p @ principal) - 1) < 1e-6 for p in planes)
    sigma_v = [p for p in planes if abs(p @ principal) < 1e-6]
    if len(perp_c2) >= nmax:
        if sigma_h:
            return f"D{nmax}h"
        if sigma_v:
            return f"D{nmax}d"
        return f"D{nmax}"
    if sigma_h:
        return f"C{nmax}h"
    if sigma_v:
        return f"C{nmax}v"
    s2n = _rotation(principal, math.pi / nmax) @ _reflection(principal)
    if is_op(s2n):
        return f"S{2 * nmax}"
    return f"C{nmax}"
