"""Closed-shell asymmetric top: Watson A-reduced Hamiltonian, I^r representation.

    H = B' J^2 + (A - B') Ja^2 + (B-C)/4 (J+^2 + J-^2)
        - DJ J^4 - DJK J^2 Ja^2 - DK Ja^4
        - 1/2 [dJ J^2 + dK Ja^2, J+^2 + J-^2]_+          B' = (B + C)/2

The axis order is z=a, x=b, y=c. H couples K only to K +/- 2 and commutes with the
reflection K -> -K, so each J splits into four tridiagonal (Wang) blocks, E+/- and O+/-.
Solving those instead of the full matrix is faster, and it also keeps the two components
of a nearly degenerate K doublet from mixing arbitrarily, which would scramble labels and
selection rules. In this basis the labels are exact: "+" blocks have Ka + Kc = J and "-"
blocks have Ka + Kc = J + 1.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import eigh_tridiagonal

from ..core.blas import one_thread
from ..core.types import Levels
from .base import Constant

A, B, C, DJ, DJK, DK, dJ, dK = range(8)
_SQ2 = np.sqrt(0.5)
_pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1), thread_name_prefix="specnu-block")


def _ladder2(J, K):
    """<K+2| J-^2 or J+^2 |K>, the double ladder element (phases positive)."""
    return np.sqrt((J - K) * (J + K + 1.0) * (J - K - 1.0) * (J + K + 2.0))


def _diag(J, K2, c):
    """Diagonal element as a function of K^2 (also used with expectation values)."""
    x, bar = J * (J + 1.0), 0.5 * (c[B] + c[C])
    return bar * x - c[DJ] * x * x + (c[A] - bar - c[DJK] * x) * K2 - c[DK] * K2 * K2


def _off(J, K, c):
    """<K+2|H|K>."""
    x = J * (J + 1.0)
    return (0.25 * (c[B] - c[C]) - c[dJ] * x - 0.5 * c[dK] * (K * K + (K + 2.0) ** 2)) \
        * _ladder2(J, K)


def _solve_block(J, c):
    """Energies and |K> vectors for one J, ordered Ka ascending then Kc descending."""
    n = 2 * J + 1
    energy, vec = np.empty(n), np.zeros((n, n))
    for parity in (0, 1):
        for sign in (1, -1):
            K = np.arange(parity if parity or sign > 0 else 2, J + 1, 2, dtype=float)
            if not len(K):
                continue
            d, e = _diag(J, K * K, c), _off(J, K[:-1], c)
            if parity == 0 and sign > 0 and len(e):
                e[0] *= np.sqrt(2.0)                    # |0> couples to both |2> and |-2>
            if parity == 1:
                d[0] += sign * _off(J, -1.0, c)         # <1|H|-1>
            w, v = eigh_tridiagonal(d, e) if len(d) > 1 else (d, np.ones((1, 1)))
            k = K.astype(int)
            rank = 2 * k - J + (J if sign > 0 else J - 1)
            # rank = Ka - Kc + J with Kc = J - Ka ("+") or J + 1 - Ka ("-")
            energy[rank] = w
            full = np.zeros((n, len(k)))
            full[J + k] = v * _SQ2
            full[J - k] = sign * v * _SQ2
            if parity == 0 and sign > 0:
                full[J] = v[0]
            full *= np.where(full[np.abs(full).argmax(0), np.arange(len(k))] < 0, -1.0, 1.0)
            vec[:, rank] = full
    return energy, vec


def _cg(J, K, q, J2):
    """Clebsch-Gordan <J K; 1 q | J2 K+q>, closed form. Zero outside the valid range."""
    M = K + q
    ok = np.abs(M) <= J2
    with np.errstate(divide="ignore", invalid="ignore"):
        if J2 == J + 1:
            if q == 0:
                r = np.sqrt((J - M + 1.0) * (J + M + 1) / ((2 * J + 1.0) * (J + 1)))
            else:
                s = q * M
                r = np.sqrt((J + s) * (J + s + 1.0) / ((2 * J + 1.0) * (2 * J + 2)))
        elif J2 == J:
            if J == 0:
                return np.zeros_like(K, dtype=float)
            if q == 0:
                r = M / np.sqrt(J * (J + 1.0))
            else:
                s = q * M
                r = -q * np.sqrt((J + s) * (J - s + 1.0) / (2.0 * J * (J + 1)))
        else:
            if q == 0:
                r = -np.sqrt((J - M) * (J + M) / (J * (2.0 * J + 1)))
            else:
                s = q * M
                r = np.sqrt((J - s) * (J - s + 1.0) / (2.0 * J * (2 * J + 1)))
    return np.where(ok, np.nan_to_num(r), 0.0)


class AsymmetricTop:
    name = "asymmetric-top"
    title = "Asymmetric top"
    qn_names = ("J", "Ka", "Kc")
    constants = (
        Constant("A", 5.65586966, "Rotational constant, a axis"),
        Constant("B", 1.45190753, "Rotational constant, b axis"),
        Constant("C", 1.15664490, "Rotational constant, c axis"),
        Constant("DJ", 0.0, "Quartic distortion, Delta_J"),
        Constant("DJK", 0.0, "Quartic distortion, Delta_JK"),
        Constant("DK", 0.0, "Quartic distortion, Delta_K"),
        Constant("dJ", 0.0, "Quartic distortion, delta_J"),
        Constant("dK", 0.0, "Quartic distortion, delta_K"),
    )

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        Js = range(int(jmax) + 1)
        solve = map if jmax < 20 else _pool.map
        blocks = list(solve(lambda J: _solve_block(J, c), Js))
        J = np.repeat(np.arange(jmax + 1), 2 * np.arange(jmax + 1) + 1)
        i = np.arange(len(J)) - J * J                       # rank within the block
        qn = np.column_stack([J, (i + 1) // 2, (2 * J - i + 1) // 2]).astype(np.int32)
        return Levels(J.astype(np.int32), qn, np.concatenate([b[0] for b in blocks]),
                      np.arange(jmax + 2, dtype=np.int64) ** 2, tuple(b[1] for b in blocks))

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n and j + k > 0]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """(2J+1) |sum_g mu_g <lower|phi_Zg|upper>|^2 for real eigenvectors.

        phi_c is imaginary in this phase convention, so the a and b amplitudes add
        coherently while c contributes separately. `dipole` is (mu_a, mu_b, mu_c) in D.
        """
        J, J2 = b_lo, b_up
        Vl, Vu = lower.vectors[b_lo], upper.vectors[b_up]
        K = np.arange(-J, J + 1)

        def op(q):
            """<K+q| basis rows of Vu, weighted by the Clebsch-Gordan coefficient."""
            row = K + q + J2
            ok = (row >= 0) & (row < 2 * J2 + 1)
            out = np.zeros((2 * J + 1, Vu.shape[1]))
            out[ok] = Vu[row[ok]] * _cg(J, K[ok], q, J2)[:, None]
            return out

        mu_a, mu_b, mu_c = dipole
        re = np.zeros((2 * J + 1, Vu.shape[1]))
        im = None
        if mu_a:
            re += mu_a * op(0)
        if mu_b or mu_c:
            m, p = op(-1), op(1)
            if mu_b:
                re += mu_b * _SQ2 * (m - p)
            if mu_c:
                im = mu_c * _SQ2 * (m + p)
        S = (Vl.T @ re) ** 2
        if im is not None:
            S += (Vl.T @ im) ** 2
        return (2 * J + 1) * S

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        out = np.empty((len(index), len(self.constants)))
        for J in np.unique(levels.J[index]):
            J = int(J)
            at = np.flatnonzero(levels.J[index] == J)
            v = levels.vectors[J][:, index[at] - J * J]
            x, K = J * (J + 1.0), np.arange(-J, J + 1.0)
            K2, K4 = (K ** 2) @ v ** 2, (K ** 4) @ v ** 2
            k = K[:-2]
            vv = 2 * v[:-2] * v[2:] * _ladder2(J, k)[:, None]
            P, Q = vv.sum(0), (0.5 * (k * k + (k + 2) ** 2)) @ vv
            out[at] = np.column_stack([K2, 0.5 * (x - K2) + 0.25 * P, 0.5 * (x - K2) - 0.25 * P,
                                       np.full_like(K2, -x * x), -x * K2, -K4, -x * P, -Q])
        return out

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]})"
