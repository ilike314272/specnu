"""Doublet (S = 1/2) asymmetric top with spin-rotation coupling, Hund's case (b).

    H = H_rot(N) + 1/2 sum_ij eps_ij (N_i S_j + S_j N_i)

H_rot is the Watson A-reduced Hamiltonian of :mod:`asymmetric_top`, acting on N = J - S.
`eab` is the symmetrised off-diagonal component (eps_ab + eps_ba)/2, which is twice the
constant called "1/4(Eab+Eba)" in the old SpecView model.

Each J contains N = J + 1/2 and N = J - 1/2, which spin-rotation mixes. Within one N the
coupling only shifts the rotational constants, B_i -> B_i + g eps_ii, with g = <N.S>/N(N+1).
Between the two it has the elements in :func:`_hamiltonian` (Raynes 1964, worked out for
I^r). The parity of Kc is always conserved and that of Ka as well when eab = 0, so every
label follows from symmetry, from which N dominates and from the energy order within one N.

Levels are labelled N, Ka, Kc and 2J, since quantum numbers are stored as integers.
`jmax` counts N here: both spin components are complete for every N up to `jmax`.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..core.blas import one_thread
from ..core.types import Levels
from .asymmetric_top import _SQ2, AsymmetricTop, _cg, _diag, _off, _pool
from .base import Constant

_ROT = len(AsymmetricTop.constants)
EAA, EBB, ECC, EAB = range(_ROT, _ROT + 4)


def _hamiltonian(N, c):
    """H of J = N - 1/2 for signed K: rows -N..N of N, then -(N-1)..N-1 of N - 1."""
    size = 4 * N
    H = np.zeros((size, size))
    start = {N: N, N - 1: 3 * N}                            # position of K = 0
    for n, g in ((N, -0.5 / N), (N - 1, 0.5 / N)):
        eff = np.array(c[:_ROT], float)
        eff[:3] += g * np.asarray(c[EAA:EAB])
        K = np.arange(-n, n + 1)
        i = start[n] + K
        H[i, i] = _diag(n, (K * K).astype(float), eff)
        k = K[:-1]
        H[i[1:], i[:-1]] = g * c[EAB] * (k + 0.5) * np.sqrt((n - k) * (n + k + 1.0))
        H[i[2:], i[:-2]] = _off(n, K[:-2].astype(float), eff)

    # <N-1, K| H |N, K'>. These sit below the diagonal, so only that half is filled.
    a, o = start[N - 1], start[N]
    bc, K = 0.5 * (c[EBB] - c[ECC]), np.arange(-(N - 1), N)
    f = -0.25 / N
    H[a + K, o + K] = 2 * f * K * np.sqrt(N * N - K * K) * (c[EAA] - 0.5 * (c[EBB] + c[ECC]))
    for s in (1, -1):                                       # K' = K + s, K' = K + 2s
        k = s * K
        H[a + K, o + K + s] = f * c[EAB] * (N - 2 * k - 1) * np.sqrt((N + k + 1.0) * (N + k))
        ok = np.abs(K + 2 * s) <= N
        k = k[ok]
        H[a + K[ok], o + K[ok] + 2 * s] = -s * f * bc * np.sqrt(
            (N + k + 2.0) * (N + k + 1) * (N + k) * (N - k - 1))
    return H + np.tril(H, -1).T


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
        self.ws = self.w * np.where(plus, 1.0, -1.0)

    def project(self, H):
        H = H[:, self.pos] * self.w + H[:, self.neg] * self.ws
        return H[self.pos] * self.w[:, None] + H[self.neg] * self.ws[:, None]

    def expand(self, v):
        """Wang coefficients to signed K."""
        out = np.zeros((self.size, v.shape[1]))
        out[self.pos] = v * self.w[:, None]
        out[self.neg] += v * self.ws[:, None]
        return out


_basis = lru_cache(1024)(_Basis)


def _solve_block(N, kc_parity, c):
    """(qn, energy, vectors) of one block, ordered by descending N, then ascending Ka."""
    b = _basis(N, kc_parity)
    H = b.project(_hamiltonian(N, c))
    n = len(b.K)
    energy, vec = np.empty(n), np.zeros((n, n))
    sets = [np.arange(n)] if c[EAB] else [np.flatnonzero(b.K % 2 == p) for p in (0, 1)]
    for rows in sets:
        if not len(rows):
            continue
        w, v = np.linalg.eigh(H[np.ix_(rows, rows)])
        high = b.N[rows] == N
        order = np.argsort(-(v[high] ** 2).sum(0), kind="stable")
        of = np.empty(len(rows), int)                       # which eigenvector each label gets
        of[high] = np.sort(order[:high.sum()])              # basis rows ascend in Ka
        of[~high] = np.sort(order[high.sum():])
        v = v[:, of]
        v *= np.where(v[np.abs(v).argmax(0), np.arange(len(rows))] < 0, -1.0, 1.0)
        energy[rows] = w[of]
        vec[np.ix_(rows, rows)] = v
    qn = np.column_stack([b.N, b.K, b.Kc, np.full(n, 2 * N - 1)]).astype(np.int32)
    return qn, energy, vec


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


class SpinRotation:
    name = "spin-rotation"
    title = "Doublet with spin-rotation"
    qn_names = ("N", "Ka", "Kc", "2J")
    constants = AsymmetricTop.constants + (
        Constant("eaa", 0.0, "Spin-rotation, a axis"),
        Constant("ebb", 0.0, "Spin-rotation, b axis"),
        Constant("ecc", 0.0, "Spin-rotation, c axis"),
        Constant("eab", 0.0, "Spin-rotation, (eps_ab + eps_ba)/2"),
    )

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        jobs = [(N, p) for N in range(1, int(jmax) + 2) for p in (0, 1)]
        solve = map if jmax < 8 else _pool.map
        parts = list(solve(lambda q: _solve_block(*q, c), jobs))
        qn = np.concatenate([p[0] for p in parts])
        offset = np.cumsum([0] + [len(p[1]) for p in parts], dtype=np.int64)
        return Levels(0.5 * qn[:, 3], qn, np.concatenate([p[1] for p in parts]), offset,
                      tuple(p[2] for p in parts))

    def jmax_for(self, qn):
        """Smallest `jmax` that contains the given levels."""
        return int((np.asarray(qn)[:, 3].max() - 1) // 2)

    def block_pairs(self, lower, upper):
        n = len(upper.vectors) // 2
        return [(2 * j + p, 2 * k + q) for j in range(len(lower.vectors) // 2)
                for k in (j - 1, j, j + 1) if 0 <= k < n for p in (0, 1) for q in (0, 1)]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2. As in the asymmetric top, a and b amplitudes add
        coherently and c stands apart; c keeps the parity of Kc while a and b change it."""
        Nl, Nu = b_lo // 2 + 1, b_up // 2 + 1
        Vl, Vu = lower.vectors[b_lo], upper.vectors[b_up]
        mu_a, mu_b, mu_c = dipole
        same = b_lo % 2 == b_up % 2
        if same:
            q_weight = {-1: mu_c * _SQ2, 1: mu_c * _SQ2}
        else:
            q_weight = {0: mu_a, -1: mu_b * _SQ2, 1: -mu_b * _SQ2}
        q_weight = {q: w for q, w in q_weight.items() if w}
        if not q_weight:
            return np.zeros((Vl.shape[1], Vu.shape[1]))
        full = _basis(Nu, b_up % 2).expand(Vu)
        acted = np.zeros((4 * Nl, Vu.shape[1]))             # mu |upper>, in the lower basis
        for n, o in ((Nl, Nl), (Nl - 1, 3 * Nl)):
            K = np.arange(-n, n + 1)
            for n2, o2 in ((Nu, Nu), (Nu - 1, 3 * Nu)):
                if abs(n - n2) > 1 or n + n2 == 0:
                    continue
                f = math.sqrt(2 * n + 1) * _recoupling(n, 2 * Nl - 1, n2, 2 * Nu - 1)
                for q, w in q_weight.items():
                    ok = np.abs(K + q) <= n2
                    acted[o + K[ok]] += full[o2 + K[ok] + q] * (f * w * _cg(n, K[ok], q, n2))[:, None]
        return (_basis(Nl, b_lo % 2).expand(Vl).T @ acted) ** 2

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        block = np.searchsorted(levels.offset, index, "right") - 1
        out = np.empty((len(index), len(self.constants)))
        for b in np.unique(block):
            N, parity = int(b) // 2 + 1, int(b) % 2
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            for i, unit in enumerate(np.eye(len(self.constants))):
                out[at, i] = ((_basis(N, parity).project(_hamiltonian(N, unit)) @ v) * v).sum(0)
        return out

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]}) J={qn[3]}/2"
