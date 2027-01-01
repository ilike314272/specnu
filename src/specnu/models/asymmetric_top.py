"""Closed-shell asymmetric top: Watson A-reduced Hamiltonian, I^r representation.

    H = B' J^2 + (A - B') Ja^2 + (B-C)/4 (J+^2 + J-^2)
        - DJ J^4 - DJK J^2 Ja^2 - DK Ja^4
        - 1/2 [dJ J^2 + dK Ja^2, J+^2 + J-^2]_+          B' = (B + C)/2
        + HJ J^6 + HJK J^4 Ja^2 + HKJ J^2 Ja^4 + HK Ja^6
        + 1/2 [hJ J^4 + hJK J^2 Ja^2 + hK Ja^4, J+^2 + J-^2]_+

The axis order is z=a, x=b, y=c. H couples K only to K +/- 2 and commutes with the
reflection K -> -K, so each J splits into four tridiagonal (Wang) blocks, E+/- and O+/-.
Solving those instead of the full matrix is faster, and it also keeps the two components
of a nearly degenerate K doublet from mixing arbitrarily, which would scramble labels and
selection rules. In this basis the labels are exact: "+" blocks have Ka + Kc = J and "-"
blocks have Ka + Kc = J + 1.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.types import Levels
from .base import Constant

A, B, C, DJ, DJK, DK, dJ, dK, HJ, HJK, HKJ, HK, hJ, hJK, hK = range(15)
_SQ2 = np.sqrt(0.5)
_NONE = np.empty(0, np.int64)


def _ladder2(J, K):
    """<K+2| J-^2 or J+^2 |K>, the double ladder element (phases positive)."""
    return np.sqrt((J - K) * (J + K + 1.0) * (J - K - 1.0) * (J + K + 2.0))


def _diag(J, K2, c):
    """Diagonal element as a function of K^2 (also used with expectation values)."""
    x, bar = J * (J + 1.0), 0.5 * (c[B] + c[C])
    return (bar - (c[DJ] - c[HJ] * x) * x) * x + (c[A] - bar - (c[DJK] - c[HJK] * x) * x) * K2 \
        - (c[DK] - c[HKJ] * x - c[HK] * K2) * K2 * K2


def _off(J, K, c):
    """<K+2|H|K>."""
    x, p, q = J * (J + 1.0), K * K, (K + 2.0) ** 2
    return (0.25 * (c[B] - c[C]) - (c[dJ] - c[hJ] * x) * x - 0.5 * (c[dK] - c[hJK] * x) * (p + q)
            + 0.5 * c[hK] * (p * p + q * q)) * _ladder2(J, K)


@lru_cache(1024)
def _wang(J):
    """What does not depend on the constants for one J: the elements that the four Wang blocks
    take from the diagonal and from <K+2|H|K>, and how to return to signed K."""
    n = 2 * J + 1
    at, diag, off, factor, ranks = [], [], [], [], []
    rows, cols, amounts, start = [], [], [], 0
    for parity in (0, 1):
        for sign in (1, -1):
            K = np.arange(parity if parity or sign > 0 else 2, J + 1, 2)
            if not len(K):
                continue
            i = start + np.arange(len(K))
            f = np.ones(len(K) - 1)
            if parity == 0 and sign > 0:
                f[:1] = np.sqrt(2.0)                    # |0> couples to both |2> and |-2>
            at += [i * (n + 1), i[1:] * n + i[:-1]]
            diag.append(K)
            off.append(K[:-1])
            factor.append(f)
            if parity == 1:                             # <1|H|-1>
                at.append(i[:1] * (n + 1))
                off.append(np.array([-1]))
                factor.append(np.array([float(sign)]))
            # rank = Ka - Kc + J with Kc = J - Ka ("+") or J + 1 - Ka ("-")
            ranks.append(2 * K - J + (J if sign > 0 else J - 1))
            w = np.where(K == 0, 0.5, _SQ2)
            rows += [J + K, J - K]
            cols += [i, i]
            amounts += [w, sign * w]
            start += len(K)
    # elements in the order in which at lists them
    kind = np.concatenate([np.full(len(a), k) for a, k in zip(at, _kinds(J))])
    U = sp.csr_matrix((np.concatenate(amounts), (np.concatenate(rows), np.concatenate(cols))), (n, n))
    return (np.concatenate(at), kind, np.concatenate(diag).astype(float),
            np.concatenate(off).astype(float), np.concatenate(factor), U, ranks)


def _kinds(J):
    """0 for a diagonal, 1 for an off-diagonal piece, in the order of :func:`_wang`."""
    out = []
    for parity in (0, 1):
        for sign in (1, -1):
            if (parity if parity or sign > 0 else 2) <= J:
                out += [0, 1] + [1] * parity
    return out


def _job(J, c):
    at, kind, K, k, factor, _, _ = _wang(J)
    values = np.empty(len(at))
    values[kind == 0] = _diag(J, K * K, c)
    values[kind == 1] = _off(J, k, c) * factor
    return 2 * J + 1, at, values, _NONE, np.empty((0, 0))


def _order(J, energy, v):
    """Energies and |K> vectors for one J, ordered Ka ascending then Kc descending."""
    *_, U, ranks = _wang(J)
    of, start = np.empty(2 * J + 1, int), 0
    for rank in ranks:          # every Wang block on its own in the order of energy
        of[rank] = start + np.argsort(energy[start:start + len(rank)], kind="stable")
        start += len(rank)
    v = (U @ v)[:, of]
    v *= np.where(v[np.abs(v).argmax(0), np.arange(len(of))] < 0, -1.0, 1.0)
    return energy[of], v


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


def _cg_matrix(J, q, J2):
    """<J K|...|J2 K+q> in the basis K = -J..J."""
    K = np.arange(-J, J + 1)
    ok = np.abs(K + q) <= J2
    return sp.csr_matrix((_cg(J, K[ok], q, J2), (np.flatnonzero(ok), K[ok] + q + J2)),
                         (2 * J + 1, 2 * J2 + 1))


@lru_cache(2048)
def _dipole(J, J2):
    """sqrt(2J+1) <J K|phi_Zg|J2 K'> for g = a, b, c; the one for c without its factor i."""
    z, m, p = (np.sqrt(2 * J + 1) * _cg_matrix(J, q, J2) for q in (0, -1, 1))
    return real_csr(z), real_csr(_SQ2 * (m - p)), real_csr(_SQ2 * (m + p))


def expectations(J, v):
    """dE/dC of the levels with |K> vectors `v` (columns) for every constant of :data:`QUARTIC`
    and :data:`SEXTIC`. Column 1 minus column 2 is <J+^2 + J-^2>/2."""
    x, K = J * (J + 1.0), np.arange(-J, J + 1.0)
    K2, K4, K6 = ((K ** n) @ v ** 2 for n in (2, 4, 6))
    k = K[:-2]
    vv = 2 * v[:-2] * v[2:] * _ladder2(J, k)[:, None]
    P, Q, R = (0.5 * (k ** n + (k + 2) ** n) @ vv for n in (0, 2, 4))
    return np.column_stack([K2, 0.5 * (x - K2) + 0.25 * P, 0.5 * (x - K2) - 0.25 * P,
                            np.full_like(K2, -x * x), -x * K2, -K4, -x * P, -Q,
                            np.full_like(K2, x ** 3), x * x * K2, x * K4, K6,
                            x * x * P, x * Q, R])


QUARTIC = (
    Constant("A", 5.65586966, "Rotational constant, a axis"),
    Constant("B", 1.45190753, "Rotational constant, b axis"),
    Constant("C", 1.15664490, "Rotational constant, c axis"),
    Constant("DJ", 0.0, "Quartic distortion, Delta_J"),
    Constant("DJK", 0.0, "Quartic distortion, Delta_JK"),
    Constant("DK", 0.0, "Quartic distortion, Delta_K"),
    Constant("dJ", 0.0, "Quartic distortion, delta_J"),
    Constant("dK", 0.0, "Quartic distortion, delta_K"),
)
SEXTIC = (
    Constant("HJ", 0.0, "Sextic distortion, Phi_J"),
    Constant("HJK", 0.0, "Sextic distortion, Phi_JK"),
    Constant("HKJ", 0.0, "Sextic distortion, Phi_KJ"),
    Constant("HK", 0.0, "Sextic distortion, Phi_K"),
    Constant("hJ", 0.0, "Sextic distortion, phi_J"),
    Constant("hJK", 0.0, "Sextic distortion, phi_JK"),
    Constant("hK", 0.0, "Sextic distortion, phi_K"),
)


class AsymmetricTop:
    """Asymmetric top (model "asymmetric-top")."""
    name = "asymmetric-top"
    title = "Asymmetric top"
    qn_names = ("J", "Ka", "Kc")
    exact_labels = True
    spin_classes = ("Ka even, Kc even", "Ka even, Kc odd", "Ka odd, Kc even", "Ka odd, Kc odd")

    constants = QUARTIC + SEXTIC

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        Js = range(int(jmax) + 1)
        blocks = [_order(J, w, v)
                  for J, (w, v, _) in zip(Js, solve_blocks([_job(J, c) for J in Js]))]
        J = np.repeat(np.arange(jmax + 1), 2 * np.arange(jmax + 1) + 1)
        i = np.arange(len(J)) - J * J                       # rank within the block
        qn = np.column_stack([J, (i + 1) // 2, (2 * J - i + 1) // 2]).astype(np.int32)
        return Levels(J.astype(np.int32), qn, np.concatenate([b[0] for b in blocks]),
                      np.arange(jmax + 2, dtype=np.int64) ** 2, tuple(b[1] for b in blocks))

    def spin_class(self, levels):
        return 2 * (levels.qn[:, 1] % 2) + levels.qn[:, 2] % 2

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n and j + k > 0]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """The dipole operator; `dipole` is (mu_a, mu_b, mu_c) in D. phi_c is imaginary in this
        phase convention, so the a and b amplitudes interfere while c contributes separately."""
        return [(mu, m, 0, 0, g) for mu, m, g in zip(dipole, _dipole(b_lo, b_up), (0, 0, 1)) if mu]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """(2J+1) |sum_g mu_g <lower|phi_Zg|upper>|^2 for real eigenvectors."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        out = np.empty((len(index), len(self.constants)))
        for J in np.unique(levels.J[index]):
            J = int(J)
            at = np.flatnonzero(levels.J[index] == J)
            out[at] = expectations(J, levels.vectors[J][:, index[at] - J * J])
        return out

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]})"
