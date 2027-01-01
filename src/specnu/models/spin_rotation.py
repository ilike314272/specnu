"""Doublet (S = 1/2) asymmetric top with spin-rotation coupling, Hund's case (b).

    H = H_rot(N) + 1/2 sum_ij eps_ij (N_i S_j + S_j N_i)

H_rot is the Watson A-reduced Hamiltonian of :mod:`asymmetric_top`, acting on N = J - S.
`eab` is the symmetrised off-diagonal component (eps_ab + eps_ba)/2, which is twice the
constant called "1/4(Eab+Eba)" in the old SpecView model.

Each J contains N = J + 1/2 and N = J - 1/2, which spin-rotation mixes. Within one N the
coupling only shifts the rotational constants, B_i -> B_i + g eps_ii, with g = <N.S>/N(N+1).
Between the two it has the elements in :func:`_elements` (Raynes 1964, worked out for
I^r). The parity of Kc is always conserved and that of Ka as well when eab = 0, so every
label follows from symmetry, from which N dominates and from the energy order within one N.

Levels are labelled N, Ka, Kc and 2J, since quantum numbers are stored as integers.
`jmax` counts N here: both spin components are complete for every N up to `jmax`.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.types import Levels
from .asymmetric_top import _SQ2, QUARTIC, SEXTIC, _cg_matrix, _diag, _off
from .base import Constant

_ROT = len(QUARTIC)
EAA, EBB, ECC, EAB = range(_ROT, _ROT + 4)


def _elements(N, c):
    """H of J = N - 1/2 for signed K, lower triangle: (rows, columns, values). Basis: K = -N..N of
    N, then K = -(N-1)..N-1 of N - 1. Which elements there are depends on N only."""
    start = {N: N, N - 1: 3 * N}                            # position of K = 0
    out = []
    for n, g in ((N, -0.5 / N), (N - 1, 0.5 / N)):
        eff = np.concatenate([c[:_ROT], c[EAB + 1:]])
        eff[:3] += g * np.asarray(c[EAA:EAB])
        K = np.arange(-n, n + 1)
        i = start[n] + K
        out.append((i, i, _diag(n, (K * K).astype(float), eff)))
        k = K[:-1]
        out.append((i[1:], i[:-1], g * c[EAB] * (k + 0.5) * np.sqrt((n - k) * (n + k + 1.0))))
        out.append((i[2:], i[:-2], _off(n, K[:-2].astype(float), eff)))

    # <N-1, K| H |N, K'>
    a, o = start[N - 1], start[N]
    bc, K = 0.5 * (c[EBB] - c[ECC]), np.arange(-(N - 1), N)
    f = -0.25 / N
    out.append((a + K, o + K,
                2 * f * K * np.sqrt(N * N - K * K) * (c[EAA] - 0.5 * (c[EBB] + c[ECC]))))
    for s in (1, -1):                                       # K' = K + s, K' = K + 2s
        k = s * K
        out.append((a + K, o + K + s,
                    f * c[EAB] * (N - 2 * k - 1) * np.sqrt((N + k + 1.0) * (N + k))))
        ok = np.abs(K + 2 * s) <= N
        k = k[ok]
        out.append((a + K[ok], o + K[ok] + 2 * s, -s * f * bc * np.sqrt(
            (N + k + 2.0) * (N + k + 1) * (N + k) * (N - k - 1))))
    return tuple(np.concatenate(x) for x in zip(*out))


class _Basis:
    """Wang functions (|N K> + s|N -K>)/sqrt 2 of J = N - 1/2 with one parity of Kc."""

    def __init__(self, N, kc_parity):
        n = np.repeat([N, N - 1], [N + 1, N])
        K = np.concatenate([np.arange(N + 1), np.arange(N)])
        keep = (K > 0) | (n % 2 == kc_parity)
        self.N, self.K = n[keep], K[keep]
        plus = (self.N - self.K) % 2 == kc_parity           # Kc = N - Ka, else N + 1 - Ka
        self.Kc = self.N - self.K + ~plus
        zero = np.where(self.N == N, N, 3 * N)
        self.size, self.pos, self.neg = 4 * N, zero + self.K, zero - self.K
        self.w = np.where(self.K == 0, 0.5, _SQ2)           # K = 0 is counted twice
        self.qn = np.column_stack([self.N, self.K, self.Kc,
                                   np.full(len(self.K), 2 * N - 1)]).astype(np.int32)
        n = len(self.K)
        one = np.arange(n)
        #: Wang functions as columns in terms of signed K
        self.U = sp.csr_matrix((np.concatenate([self.w, self.w * np.where(plus, 1.0, -1.0)]),
                                (np.concatenate([self.pos, self.neg]), np.tile(one, 2))),
                               (self.size, n))
        # Every signed |K> belongs to at most one function here, so elements move one by one:
        # H_wang.flat[at] += factor * values[use].
        row, col, _ = _elements(N, np.zeros(len(SpinRotation.constants)))
        place, amount = np.full(self.size, -1), np.zeros(self.size)
        coo = self.U.tocoo()
        place[coo.row] = coo.col
        np.add.at(amount, coo.row, coo.data)
        i, j = place[row], place[col]
        self.use = np.flatnonzero((i >= 0) & (j >= 0))
        i, j, row, col = (x[self.use] for x in (i, j, row, col))
        self.at = np.maximum(i, j) * n + np.minimum(i, j)
        self.factor = amount[row] * amount[col] * np.where((i == j) & (row != col), 2.0, 1.0)
        #: projectors on N = J + 1/2 and on odd K, to tell the eigenvectors apart
        self.diagonal = one * (n + 1)
        self.kinds = np.array([self.N == N, self.K % 2 == 1], float)


_basis = lru_cache(1024)(_Basis)


def _label(b, split, energy, v, kinds):
    """(qn, energy, vectors) of one block, ordered by descending N, then ascending Ka. `split`:
    even and odd K do not mix."""
    n, of = len(b.K), np.empty(len(b.K), int)               # which eigenvector each label gets
    high, odd = kinds
    for p in (0, 1) if split else (None,):
        rows = np.arange(n) if p is None else np.flatnonzero(b.K % 2 == p)
        cols = np.arange(n) if p is None else np.flatnonzero((odd > 0.5) == p)
        cols = cols[np.argsort(energy[cols], kind="stable")]
        up = b.N[rows] == b.N.max()
        order = np.argsort(-high[cols], kind="stable")
        of[rows[up]] = cols[np.sort(order[:up.sum()])]      # basis rows ascend in Ka
        of[rows[~up]] = cols[np.sort(order[up.sum():])]
    v = v[:, of]
    v *= np.where(v[np.abs(v).argmax(0), np.arange(n)] < 0, -1.0, 1.0)
    return energy[of], v


def _sixj_half(N, J2, N2, K2):
    """{N J 1/2; J' N' 1} by Racah's formula in exact integers, with J = J2/2, J' = K2/2."""
    a, b, c, d, e, f = 2 * N, J2, 1, K2, 2 * N2, 2          # all doubled
    F = math.factorial
    num = den = 1
    for x, y, z in ((a, b, c), (a, e, f), (d, b, f), (d, e, c)):
        if z < abs(x - y) or z > x + y:
            return 0.0
        num *= F((x + y - z) // 2) * F((x - y + z) // 2) * F((y + z - x) // 2)
        den *= F((x + y + z) // 2 + 1)
    lo = max(a + b + c, a + e + f, d + b + f, d + e + c) // 2
    hi = min(a + b + d + e, b + c + e + f, a + c + d + f) // 2
    total = sum(
        (-1) ** t * (F(t + 1) * 10 ** 40 // (
            F(t - (a + b + c) // 2) * F(t - (a + e + f) // 2) * F(t - (d + b + f) // 2)
            * F(t - (d + e + c) // 2) * F((a + b + d + e) // 2 - t)
            * F((b + c + e + f) // 2 - t) * F((a + c + d + f) // 2 - t)))
        for t in range(lo, hi + 1))
    return math.copysign(math.sqrt(total * total * num / (den * 10 ** 80)), total)


@lru_cache(4096)
def _recoupling(N, J2, N2, K2):
    """Factor taking <N K|mu|N' K'> to <N K J|mu|N' K' J'>, up to a phase of J and J'."""
    return (-1) ** N2 * math.sqrt((J2 + 1) * (K2 + 1)) * _sixj_half(N, J2, N2, K2)


@lru_cache(8192)
def _dipole(b_lo, b_up):
    """(a, b, c) components between two blocks; None where symmetry forbids them."""
    Nl, Nu = b_lo // 2 + 1, b_up // 2 + 1
    parts = {q: [[None, None], [None, None]] for q in (-1, 0, 1)}
    for i, n in enumerate((Nl, Nl - 1)):
        for k, n2 in enumerate((Nu, Nu - 1)):
            f = 0.0
            if abs(n - n2) <= 1 and n + n2:
                f = math.sqrt(2 * n + 1) * _recoupling(n, 2 * Nl - 1, n2, 2 * Nu - 1)
            for q in parts:
                parts[q][i][k] = f * _cg_matrix(n, q, n2) if f else \
                    sp.csr_matrix((2 * n + 1, 2 * n2 + 1))
    L, R = _basis(Nl, b_lo % 2).U.T, _basis(Nu, b_up % 2).U
    z, m, p = (L @ sp.bmat(parts[q], "csr") @ R for q in (0, -1, 1))
    if b_lo % 2 == b_up % 2:
        return None, None, real_csr(_SQ2 * (m + p))
    return real_csr(z), real_csr(_SQ2 * (m - p)), None


class SpinRotation:
    """Doublet with spin-rotation (model "spin-rotation")."""
    name = "spin-rotation"
    title = "Doublet with spin-rotation"
    qn_names = ("N", "Ka", "Kc", "2J")
    spin_classes = ("Ka even, Kc even", "Ka even, Kc odd", "Ka odd, Kc even", "Ka odd, Kc odd")

    constants = QUARTIC + (
        Constant("eaa", 0.0, "Spin-rotation, a axis"),
        Constant("ebb", 0.0, "Spin-rotation, b axis"),
        Constant("ecc", 0.0, "Spin-rotation, c axis"),
        Constant("eab", 0.0, "Spin-rotation, (eps_ab + eps_ba)/2"),
    ) + SEXTIC

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        blocks, jobs = [], []
        for N in range(1, int(jmax) + 2):
            values = _elements(N, c)[2]
            for parity in (0, 1):
                b = _basis(N, parity)
                blocks.append(b)
                jobs.append((len(b.K), b.at, b.factor * values[b.use], b.diagonal, b.kinds))
        split = not c[EAB]
        parts = [_label(b, split, *r) for b, r in zip(blocks, solve_blocks(jobs))]
        offset = np.cumsum([0] + [len(b.K) for b in blocks], dtype=np.int64)
        qn = np.concatenate([b.qn for b in blocks])
        return Levels(0.5 * qn[:, 3], qn, np.concatenate([p[0] for p in parts]), offset,
                      tuple(p[1] for p in parts))

    def jmax_for(self, qn):
        """Smallest `jmax` that contains the given levels."""
        return int((np.asarray(qn)[:, 3].max() - 1) // 2)

    def spin_class(self, levels):
        return 2 * (levels.qn[:, 1] % 2) + levels.qn[:, 2] % 2

    def block_pairs(self, lower, upper):
        n = len(upper.vectors) // 2
        return [(2 * j + p, 2 * k + q) for j in range(len(lower.vectors) // 2)
                for k in (j - 1, j, j + 1) if 0 <= k < n for p in (0, 1) for q in (0, 1)]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """As in the asymmetric top, a and b amplitudes interfere and c stands apart: c keeps
        the parity of Kc while a and b change it."""
        ops = _dipole(b_lo, b_up)
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, ops) if mu and m is not None]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        block = np.searchsorted(levels.offset, index, "right") - 1
        out = np.empty((len(index), len(self.constants)))
        for b in np.unique(block):
            N, parity = int(b) // 2 + 1, int(b) % 2
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            w = _basis(N, parity)
            i, j = w.at // len(w.K), w.at % len(w.K)
            vv = v[i] * v[j] * (w.factor * np.where(i == j, 1.0, 2.0))[:, None]
            for k, unit in enumerate(np.eye(len(self.constants))):
                out[at, k] = _elements(N, unit)[2][w.use] @ vv
        return out

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]}) J={qn[3]}/2"
