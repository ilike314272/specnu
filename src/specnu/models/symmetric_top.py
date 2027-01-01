"""Closed-shell symmetric top, in a non-degenerate (A) or a degenerate (E) vibronic state.

    E(J, k, l) = B J(J+1) + (A - B) k^2
                 - DJ J^2(J+1)^2 - DJK J(J+1) k^2 - DK k^4
                 + HJ J^3(J+1)^3 + HJK J^2(J+1)^2 k^2 + HKJ J(J+1) k^4 + HK k^6
                 + (-2 A zeta + etaJ J(J+1) + etaK k^2) k l

k is the signed projection of J on the symmetry axis and l = 0 in an A state, +-1 in an E state.
"A" is the constant about the symmetry axis, so for an oblate top it is C. The Hamiltonian is
diagonal in |J k l>, so no matrix is solved. |k l> and |-k -l> have the same energy; the levels are
their sum and difference, (|k l> + p |-k -l>)/sqrt 2 with p = +-1, so every line appears once per
component and the intensities need no degeneracy factor. The label is J, K = |k|, l (the l of the
component with k >= 0, or +1 when K = 0 in an E state) and p.

Transitions: mu_a, along the axis, gives Delta k = 0 and Delta l = 0 (a parallel band); mu_b gives
Delta k = Delta l = +-1 between an A and an E state (a perpendicular band), with
mu_b = <l = +-1|mu_(+-1)|l = 0>. Perpendicular bands between two E states are not included.
The default is a perpendicular band from an A ground state to an E excited state.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blocks import real_csr, strengths
from ..core.types import Levels
from .asymmetric_top import _cg
from .base import Constant

B, A, DJ, DJK, DK, HJ, HJK, HKJ, HK, AZETA, ETAJ, ETAK, DEG = range(13)


@lru_cache(512)
def _basis(J, degenerate):
    """(k, l) of every basis function, k = -J..J, and l = +1, -1 in turn for an E state."""
    k = np.arange(-J, J + 1)
    if not degenerate:
        return k, np.zeros_like(k)
    return np.repeat(k, 2), np.tile([1, -1], 2 * J + 1)


@lru_cache(512)
def _levels(J, degenerate):
    """Labels (K, l, p) and the matrix whose columns are the levels in the basis of _basis."""
    k, l = _basis(J, degenerate)
    where = {(a, b): i for i, (a, b) in enumerate(zip(k.tolist(), l.tolist()))}
    labels, columns = [], []
    for K in range(J + 1):
        for ll in ((0,) if not degenerate else (1,) if K == 0 else (1, -1)):
            first, mirror = where[K, ll], where[-K, -ll]
            for p in ((1,) if first == mirror else (1, -1)):
                v = np.zeros(len(k))
                v[first] += 1.0
                v[mirror] += p
                labels.append((K, ll, p))
                columns.append(v / np.linalg.norm(v))
    return np.array(labels, np.int32).reshape(-1, 3), np.column_stack(columns)


@lru_cache(4096)
def _block(J, degenerate, p):
    """Labels and basis functions (columns, in the basis of _basis) of the levels with this p."""
    labels, columns = _levels(J, degenerate)
    at = labels[:, 2] == p
    return labels[at], columns[:, at]


@lru_cache(4096)
def _block_dipole(J, p, J2, p2, lower_e, upper_e):
    """:func:`_dipole` between the levels of two blocks."""
    _, left = _block(J, lower_e, p)
    _, right = _block(J2, upper_e, p2)
    out = []
    for m in _dipole(J, J2, lower_e, upper_e):
        d = left.T @ (m @ right)
        d[np.abs(d) < 1e-14] = 0.0
        out.append(real_csr(sp.csr_matrix(d)))
    return tuple(out)


@lru_cache(2048)
def _dipole(J, J2, lower_e, upper_e):
    """sqrt(2J+1) <J k l|phi|J2 k' l'> for the parallel and the perpendicular component."""
    k, l = _basis(J, lower_e)
    k2, l2 = _basis(J2, upper_e)
    col = {(a, b): i for i, (a, b) in enumerate(zip(k2.tolist(), l2.tolist()))}
    f = np.sqrt(2 * J + 1.0)
    out = []
    for kind in ("parallel", "perpendicular"):
        rows, cols, vals = [], [], []
        for i, (a, b) in enumerate(zip(k.tolist(), l.tolist())):
            if kind == "parallel":
                steps = [(0, b)]
            elif b == 0:
                steps = [(1, 1), (-1, -1)]
            else:
                steps = [(-b, 0)]
            for q, b2 in steps:
                j = col.get((a + q, b2))
                if j is None:
                    continue
                value = float(_cg(J, np.array([a]), q, J2)[0])
                if value:
                    rows.append(i)
                    cols.append(j)
                    vals.append(f * value)
        out.append(sp.csr_matrix((vals, (rows, cols)), (len(k), len(k2))))
    return tuple(out)


class SymmetricTop:
    """Symmetric top, A or E state (model "symmetric-top")."""
    name = "symmetric-top"
    title = "Symmetric top, A or E state"
    qn_names = ("J", "K", "l", "p")
    exact_labels = True
    spin_classes = ("A1", "A2", "E")

    constants = (
        Constant("B", 0.851794, "Rotational constant perpendicular to the axis"),
        Constant("A", 5.182009, "Rotational constant about the symmetry axis (C for an oblate top)"),
        Constant("DJ", 0.0, "Quartic distortion, D_J"),
        Constant("DJK", 0.0, "Quartic distortion, D_JK"),
        Constant("DK", 0.0, "Quartic distortion, D_K"),
        Constant("HJ", 0.0, "Sextic distortion, H_J"),
        Constant("HJK", 0.0, "Sextic distortion, H_JK"),
        Constant("HKJ", 0.0, "Sextic distortion, H_KJ"),
        Constant("HK", 0.0, "Sextic distortion, H_K"),
        Constant("Azeta", 0.0, "Coriolis coupling A zeta of an E state; the levels move by -2 A zeta k l",
                 excited=1.2),
        Constant("etaJ", 0.0, "Coriolis distortion eta_J, times J(J+1) k l"),
        Constant("etaK", 0.0, "Coriolis distortion eta_K, times k^3 l"),
        Constant("E state", 0.0, "1 if the vibronic state is degenerate (E), 0 if not (A)",
                 excited=1.0, kind="count", lo=0, hi=1),
    )

    def levels(self, constants, jmax):
        """One block for each J and p, so that the two members of a degenerate pair never share a
        block and cannot mix."""
        c = np.asarray(constants, float)
        degenerate = bool(round(c[DEG]))
        qn, energy, vectors = [], [], []
        for J in range(int(jmax) + 1):
            for p in (1, -1):
                labels, _ = _block(J, degenerate, p)
                if not len(labels):         # J = 0 of an A state has no p = -1 level
                    continue
                qn.append(np.column_stack([np.full(len(labels), J), labels]))
                energy.append(self._energy(J, labels, c))
                vectors.append(np.eye(len(labels)))
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(qn[:, 0].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    @staticmethod
    def _columns(J, labels):
        x = J * (J + 1.0)
        K2 = labels[:, 0].astype(float) ** 2
        kl = labels[:, 0] * labels[:, 1].astype(float)
        one = np.ones_like(K2)
        return np.column_stack([x - K2, K2, -x * x * one, -x * K2, -K2 * K2, x ** 3 * one,
                                x * x * K2, x * K2 * K2, K2 ** 3, -2 * kl, x * kl, K2 * kl,
                                0 * one])

    def _energy(self, J, labels, c):
        return self._columns(J, labels) @ c[:len(self.constants)]

    def derivatives(self, levels, index):
        index = np.asarray(index)
        out = np.empty((len(index), len(self.constants)))
        for J in np.unique(levels.J[index]):
            at = np.flatnonzero(levels.J[index] == J)
            out[at] = self._columns(int(J), levels.qn[index[at], 1:])
        return out

    def spin_class(self, levels):
        K, l, p = levels.qn[:, 1], levels.qn[:, 2], levels.qn[:, 3]
        a1 = p * (1 - 2 * (levels.J % 2)) > 0
        return np.where((K - l) % 3 != 0, 2, np.where(a1, 0, 1))

    @staticmethod
    def _degenerate(levels):
        return bool(levels.qn[:, 2].any())

    @staticmethod
    def _blocks(levels):
        """(J, p) of every block."""
        first = levels.qn[levels.offset[:-1]]
        return first[:, 0], first[:, 3]

    def block_pairs(self, lower, upper):
        (Jl, _), (Ju, _) = self._blocks(lower), self._blocks(upper)
        return [(a, b) for a in range(len(Jl))
                for b in np.flatnonzero((np.abs(Ju - Jl[a]) <= 1) & (Ju + Jl[a] > 0)).tolist()]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_a drives the parallel and mu_b the perpendicular transitions."""
        (Jl, pl), (Ju, pu) = self._blocks(lower), self._blocks(upper)
        ops = _block_dipole(int(Jl[b_lo]), int(pl[b_lo]), int(Ju[b_up]), int(pu[b_up]),
                            self._degenerate(lower), self._degenerate(upper))
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, ops) if mu and m.nnz]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def format_qn(self, qn):
        J, K, l, p = (int(x) for x in qn[:4])
        sign = "+" if p > 0 else "-"
        if l == 0:
            return f"{J}({K}){sign if K else ''}"
        return f"{J}({K},l={l:+d}){sign}"
