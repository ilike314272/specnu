"""Rotor matrices in the molecule-fixed frame and Wigner 3j symbols.

Basis |J, k>, k = -J..J in increasing order. The molecule-fixed components obey the anomalous
commutation rules [J_x, J_y] = -i J_z (in units of hbar), so J_x + i J_y lowers k:

    <J, k|J_z|J, k> = k,
    <J, k-1|J_x + i J_y|J, k> = sqrt(J(J+1) - k(k-1)),
    <J, k+1|J_x - i J_y|J, k> = sqrt(J(J+1) - k(k+1)).

These are the phases of Bunker and Jensen (1998), ch. 10, and of Zare (1988) for the functions
|J k M> = sqrt((2J+1)/(8 pi^2)) D^J_{M k}(phi, theta, chi)^*.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


@lru_cache(256)
def matrices(J: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(J_x, J_y, J_z) as (2J+1) x (2J+1) complex matrices."""
    k = np.arange(-J, J + 1, dtype=float)
    n = 2 * J + 1
    lower = np.zeros((n, n))            # J_x + i J_y: |k> -> |k-1>
    for i in range(1, n):               # column i (k), row i-1 (k-1)
        lower[i - 1, i] = math.sqrt(J * (J + 1) - k[i] * (k[i] - 1))
    raise_ = lower.T                    # J_x - i J_y
    jx = (lower + raise_) / 2
    jy = (lower - raise_) / 2j
    jz = np.diag(k)
    out = (jx.astype(complex), jy, jz.astype(complex))
    for m in out:
        m.setflags(write=False)
    return out


@lru_cache(256)
def products(J: int) -> np.ndarray:
    """J_a J_b for a, b in x, y, z: shape (3, 3, 2J+1, 2J+1)."""
    j = matrices(J)
    out = np.array([[a @ b for b in j] for a in j])
    out.setflags(write=False)
    return out


def _lf(n: int) -> float:
    return math.lgamma(n + 1)


@lru_cache(65536)
def wigner3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """The Wigner 3j symbol (j1 j2 j3; m1 m2 m3) for integer arguments (Racah's formula)."""
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    tri = 0.5 * (_lf(j1 + j2 - j3) + _lf(j1 - j2 + j3) + _lf(-j1 + j2 + j3) - _lf(j1 + j2 + j3 + 1))
    pre = 0.5 * (_lf(j1 + m1) + _lf(j1 - m1) + _lf(j2 + m2) + _lf(j2 - m2) + _lf(j3 + m3) + _lf(j3 - m3))
    kmin = max(0, j2 - j3 - m1, j1 - j3 + m2)
    kmax = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    total = 0.0
    for k in range(kmin, kmax + 1):
        den = (_lf(k) + _lf(j1 + j2 - j3 - k) + _lf(j1 - m1 - k) + _lf(j2 + m2 - k)
               + _lf(j3 - j2 + m1 + k) + _lf(j3 - j1 - m2 + k))
        total += (-1) ** k * math.exp(tri + pre - den)
    return (-1) ** (j1 - j2 - m3) * total


@lru_cache(1024)
def dipole_factors(Ji: int, Jf: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R_sigma[k_i, k_f] = (-1)^k_f (Ji 1 Jf; k_i sigma -k_f) for sigma = -1, 0, +1, the rotor part
    of the line strength S = (2Ji+1)(2Jf+1) |sum C_f^* C_i R_sigma mu_sigma|^2."""
    out = []
    for s in (-1, 0, 1):
        R = np.zeros((2 * Ji + 1, 2 * Jf + 1))
        for a, ki in enumerate(range(-Ji, Ji + 1)):
            kf = ki + s
            if -Jf <= kf <= Jf:
                R[a, kf + Jf] = (-1) ** (kf % 2) * wigner3j(Ji, 1, Jf, ki, s, -kf)
        R.setflags(write=False)
        out.append(R)
    return tuple(out)


def asymmetric_rotor(A: float, B: float, C: float, J: int) -> np.ndarray:
    """Energies of the rigid rotor A J_z^2 + B J_x^2 + C J_y^2 (sorted)."""
    jx, jy, jz = matrices(J)
    return np.linalg.eigvalsh(A * jz @ jz + B * jx @ jx + C * jy @ jy)


def tau_labels(J: int) -> list[tuple[int, int]]:
    """(Ka, Kc) of the 2J+1 levels of J in the order of increasing energy of an asymmetric rotor
    (increasing tau = Ka - Kc)."""
    pairs = [(ka, kc) for ka in range(J + 1) for kc in range(J + 1) if ka + kc in (J, J + 1)]
    return sorted(pairs, key=lambda p: p[0] - p[1])
