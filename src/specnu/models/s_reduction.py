"""Closed-shell asymmetric top, Watson's S reduction, I^r representation.

    H = B' J^2 + (A - B') Ja^2 + (B-C)/4 (J+^2 + J-^2)                    B' = (B + C)/2
        - DJ J^4 - DJK J^2 Ja^2 - DK Ja^4 + d1 J^2 (J+^2 + J-^2) + d2 (J+^4 + J-^4)
        + HJ J^6 + HJK J^4 Ja^2 + HKJ J^2 Ja^4 + HK Ja^6
        + h1 J^4 (J+^2 + J-^2) + h2 J^2 (J+^4 + J-^4) + h3 (J+^6 + J-^6)

The S reduction suits tops close to the symmetric limit, where the A reduction becomes ill-determined.
H still couples K only to K + 2n and commutes with K -> -K, so the four Wang blocks of
:mod:`.asymmetric_top` stay apart and the labels are exact; the blocks are no longer tridiagonal.
Line strengths and spin classes are those of the A reduction.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blas import one_thread
from ..core.blocks import solve_blocks
from ..core.types import Levels
from .asymmetric_top import QUARTIC, AsymmetricTop, _order, _wang
from .base import Constant

_NONE = np.empty(0, np.int64)


@lru_cache(256)
def _operators(J):
    """The operator of every constant, in the basis |K>, K = -J..J, as sparse matrices."""
    n, K = 2 * J + 1, np.arange(-J, J + 1.0)
    x = J * (J + 1.0)
    up = sp.diags(np.sqrt(x - K[:-1] * (K[:-1] + 1)), -1, (n, n), "csr")     # J+ |K> -> |K+1>
    down = up.T.tocsr()
    z = sp.diags(K, 0, (n, n), "csr")
    eye = sp.identity(n, format="csr")
    p2, p4, p6 = ((up ** m + down ** m) for m in (2, 4, 6))
    z2, z4, z6 = z @ z, z @ z @ z @ z, z @ z @ z @ z @ z @ z
    ops = [z2, 0.5 * (x * eye - z2) + 0.25 * p2, 0.5 * (x * eye - z2) - 0.25 * p2,
           -x * x * eye, -x * z2, -z4, x * p2, p4,
           x ** 3 * eye, x * x * z2, x * z4, z6, x * x * p2, x * p4, p6]
    return [sp.csr_matrix(o) for o in ops]


@lru_cache(256)
def _elements(J):
    """Lower-triangle positions of H in the basis of the Wang functions of
    :func:`.asymmetric_top._wang`, and the value of every operator there, [operators, positions]."""
    U = _wang(J)[5].toarray()
    n = 2 * J + 1
    mats = [U.T @ (o @ U) for o in _operators(J)]
    total = sum(abs(m) for m in mats)
    # elements between different Wang blocks are zero up to rounding; leaving them out keeps the
    # blocks apart
    rows, cols = np.nonzero(np.tril(total > 1e-12 * max(1.0, total.max())))
    at = (rows * n + cols).astype(np.int64)
    return at, np.array([m.flat[at] for m in mats])


def _job(J, c):
    at, values = _elements(J)
    return 2 * J + 1, at, np.asarray(c, float) @ values, _NONE, np.empty((0, 0))


class SReducedTop(AsymmetricTop):
    """Asymmetric top, S reduction (model "asymmetric-top-s")."""
    name = "asymmetric-top-s"
    title = "Asymmetric top, S reduction"

    constants = QUARTIC[:6] + (
        Constant("d1", 0.0, "Quartic distortion, d1"),
        Constant("d2", 0.0, "Quartic distortion, d2"),
        Constant("HJ", 0.0, "Sextic distortion, H_J"),
        Constant("HJK", 0.0, "Sextic distortion, H_JK"),
        Constant("HKJ", 0.0, "Sextic distortion, H_KJ"),
        Constant("HK", 0.0, "Sextic distortion, H_K"),
        Constant("h1", 0.0, "Sextic distortion, h1"),
        Constant("h2", 0.0, "Sextic distortion, h2"),
        Constant("h3", 0.0, "Sextic distortion, h3"),
    )

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        Js = range(int(jmax) + 1)
        blocks = [_order(J, w, v)
                  for J, (w, v, _) in zip(Js, solve_blocks([_job(J, c) for J in Js]))]
        J = np.repeat(np.arange(jmax + 1), 2 * np.arange(jmax + 1) + 1)
        i = np.arange(len(J)) - J * J
        qn = np.column_stack([J, (i + 1) // 2, (2 * J - i + 1) // 2]).astype(np.int32)
        return Levels(J.astype(np.int32), qn, np.concatenate([b[0] for b in blocks]),
                      np.arange(jmax + 2, dtype=np.int64) ** 2, tuple(b[1] for b in blocks))

    def derivatives(self, levels, index):
        """Hellmann-Feynman: <v|O_k|v> for the operator of every constant."""
        index = np.asarray(index)
        out = np.empty((len(index), len(self.constants)))
        for J in np.unique(levels.J[index]):
            J = int(J)
            at = np.flatnonzero(levels.J[index] == J)
            v = levels.vectors[J][:, index[at] - J * J]
            out[at] = np.column_stack([np.einsum("ij,ij->j", v, o @ v) for o in _operators(J)])
        return out
