"""Doublets without symmetry, and two coupled electronic states of a doublet.

Both models are written with operator matrices instead of tabulated matrix elements. In the
Hund's case (a) basis |J P>|S Sigma> the components of J and S along the molecular axes have
simple exact matrices and N = J - S, so every term of

    H = H_rot(N) + 1/2 sum_ij eps_ij (N_i S_j + S_j N_i) + Dz N_a + Dx N_b + D3 N_a^3

is a product of matrices within one J. H_rot is the Watson A-reduced Hamiltonian, I^r
(z = a, x = b, y = c). The components of J, and so of N, obey the anomalous commutators
[J_a, J_b] = -i J_c; those of S the normal ones.

`CoupledStates` adds two electronic states, 1 and 2, with the electronic angular momentum
operator L = [[0, -i], [i, 0]] between them (Liu and Miller's twofold model):

    H = H_1 (+) (H_2 + dE) + L (-2 sum_g G_g N_g + sum_g a_g S_g)

with G_g = B_g zeta_t,g (Coriolis) and a_g the components of a zeta_e d (spin-orbit). It also has the
Jahn-Teller terms written out in :mod:`multiplet`, and Dz, Dx, D3 in both states.

Except for Dz, Dx and D3, H is even under time reversal T, and T^2 = +1 for functions of the
molecular angles with M left out. In the basis |x> + T|x>, i(|x> - T|x>) used here, such an H
is therefore a real symmetric matrix, and it falls into blocks by itself if the molecule has
a plane of symmetry. The reference code for these models is discussed in
docs/agents/08-reference-models.md.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.types import Levels
from .asymmetric_top import _SQ2, QUARTIC, SEXTIC, _cg
from .base import Constant

_EPS = ("aa", "bb", "cc", "ab", "bc", "ac")
_AXES = "abc"


def _spin_rotation_constants():
    help_ = {p: f"Spin-rotation, {p[0]} axis" if p[0] == p[1]
             else f"Spin-rotation, (eps_{p} + eps_{p[::-1]})/2" for p in _EPS}
    return tuple(Constant("e" + p, 0.0, help_[p]) for p in _EPS)


@lru_cache(512)
def _angular(J2, S2=1):
    """Sparse N_g and S_g (g = a, b, c) for J = J2/2 and S = S2/2. Basis: Sigma = S..-S (slow),
    P = -J..J (fast)."""
    def axes(j2, descending):
        j = j2 / 2
        m = np.arange(j2 + 1) - j
        up = np.sqrt((j - m[:-1]) * (j + m[:-1] + 1))       # <m+1|J|m>
        ladder = sp.diags([up], [-1], (j2 + 1, j2 + 1)) if j2 else sp.csr_matrix((1, 1))
        out = sp.diags([m], [0]), (ladder + ladder.T) / 2, (ladder - ladder.T) * 0.5j
        return [sp.csr_matrix(x)[::-1, ::-1] for x in out] if descending else out
    Jg, s = axes(J2, False), axes(S2, True)
    # J obeys the anomalous commutators, S the normal ones
    S = [sp.csr_matrix(sp.kron(m, sp.identity(J2 + 1)), dtype=complex) for m in (s[0], s[1], -s[2])]
    return [sp.csr_matrix(sp.kron(sp.identity(S2 + 1), j)) - k for j, k in zip(Jg, S)], S


@lru_cache(512)
def _real_basis(J2, S2=1):
    """Columns (|x> + T|x>)/sqrt 2 and i(|x> - T|x>)/sqrt 2, with time reversal
    T|P Sigma> = (-1)^(J - P + S - Sigma)|-P -Sigma>. T^2 = 1, because 2J + 2S is even."""
    n = J2 + 1
    size = (S2 + 1) * n
    x = np.arange(size)
    partner = size - 1 - x
    sign = np.where((n - 1 - x % n + x // n) % 2, -1.0, 1.0)
    x = x[x < partner]
    k = np.arange(len(x))
    rows = np.concatenate([x, partner[x], x, partner[x]])
    cols = np.concatenate([k, k, k + len(x), k + len(x)])
    vals = np.concatenate([np.ones(len(x)), sign[x], np.full(len(x), 1j), -1j * sign[x]]) * _SQ2
    if size % 2:                        # |0 0> is its own partner
        m = size // 2
        rows, cols = np.append(rows, m), np.append(cols, size - 1)
        vals = np.append(vals, 1.0 if sign[m] > 0 else 1j)
    return sp.csr_matrix((vals, (rows, cols)), (size, size))


def _clean(M, tol):
    M = sp.csr_matrix(M)
    M.data.real[np.abs(M.data.real) < tol] = 0
    M.data.imag[np.abs(M.data.imag) < tol] = 0
    M.eliminate_zeros()
    return M


def _in_real_basis(m, J2, S2=1):
    U = _real_basis(J2, S2)
    return _clean(U.conj().T @ m @ U, 1e-11 * max(1.0, abs(m).max()))


@lru_cache(512)
def _terms(J2, S2=1):
    """Operators of one electronic state by constant name, plus N2 = N^2."""
    N, S = _angular(J2, S2)
    A2, B2, C2 = (n @ n for n in N)
    N2 = A2 + B2 + C2
    d = B2 - C2
    out = {"A": A2, "B": B2, "C": C2, "DJ": -N2 @ N2, "DJK": -N2 @ A2, "DK": -A2 @ A2,
           "dJ": -2 * N2 @ d, "dK": -(A2 @ d + d @ A2)}
    N4, A4, e = N2 @ N2, A2 @ A2, A2 @ d + d @ A2
    out |= {"HJ": N4 @ N2, "HJK": N4 @ A2, "HKJ": N2 @ A4, "HK": A4 @ A2,
            "hJ": 2 * N4 @ d, "hJK": N2 @ e, "hK": A4 @ d + d @ A4}
    for p in _EPS:
        i, j = (_AXES.index(x) for x in p)
        m = 0.5 * (N[i] @ S[j] + S[j] @ N[i])
        out["e" + p] = m if i == j else m + 0.5 * (N[j] @ S[i] + S[i] @ N[j])
    out |= {"Dz": N[0], "Dx": N[1], "D3": N[0] @ A2, "N2": N2}
    return {k: _in_real_basis(m, J2, S2) for k, m in out.items()}


class _Pattern:
    """All operators of one J on their common sparsity pattern: H.flat[at] = (values @ c)."""

    def __init__(self, ops, extra=1):
        self.size = n = ops[0].shape[0]
        coo = [sp.coo_matrix(m) for m in ops]
        flat = [m.row.astype(np.int64) * n + m.col for m in coo]
        self.at = np.unique(np.concatenate(flat))
        shape = (len(self.at), len(ops))
        where = np.searchsorted(self.at, np.concatenate(flat))
        k = np.repeat(np.arange(len(ops)), [len(f) for f in flat])
        v = np.concatenate([m.data for m in coo])
        self.re = sp.csr_matrix((v.real, (where, k)), shape)
        self.im = sp.csr_matrix((v.imag, (where, k)), shape)
        self.re.eliminate_zeros(), self.im.eliminate_zeros()
        self.im_terms = np.unique(self.im.indices)
        self.row, self.col = self.at // n, self.at % n
        #: the last operators, whose constants are 0, for expectation values; N^2 is one of them
        self.extra = self.re[:, len(ops) - extra:].toarray().T
        self.n2 = self.extra[:1]

    def values(self, c):
        """The elements H.flat[self.at]."""
        values = self.re @ c
        if c[self.im_terms].any():
            values = values + 1j * (self.im @ c)
        return values

    def expectations(self, v):
        """<v_j|O_k|v_j>, shape (columns of v, operators)."""
        d = v[self.row].conj() * v[self.col]
        out = self.re.T @ d.real
        if d.dtype.kind == "c" and len(self.im_terms):
            out = out - self.im.T @ d.imag
        return np.asarray(out).T


@lru_cache(4096)
def _dipole(J2, K2, S2=1):
    """<J|D_g|J'> for the dipole along g = a, b, c, spin untouched, in the real basis.

    Scaled so that a squared element is a line strength summed over M. All three get the same
    phase, which makes them real."""
    J, K = J2 / 2, K2 / 2
    P = np.arange(J2 + 1) - J
    parts = {}
    for q in (-1, 0, 1):
        ok = np.abs(P + q) <= K
        # <J P q|J' P'> from the 3j-type coefficient for (J', P + q) <- (J, P)
        v = np.sqrt(J2 + 1.0) * _cg(J, P[ok], q, K)
        parts[q] = sp.csr_matrix((v, (np.flatnonzero(ok), (P[ok] + q + K).astype(int))),
                                 (J2 + 1, K2 + 1))
    # mu_(+-1) = -+(mu_b +- i mu_c)/sqrt 2
    g = (parts[0], (parts[-1] - parts[1]) * _SQ2, (parts[-1] + parts[1]) * _SQ2 * 1j)
    L, R, two = _real_basis(J2, S2).conj().T, _real_basis(K2, S2), sp.identity(S2 + 1)
    g = [L @ sp.kron(two, m) @ R for m in g]
    big = [max((abs(p).max() if p.nnz else 0.0) for p in (m.real, m.imag)) for m in g]
    phase = 1.0
    if max(abs(m.imag).max() for m in g) > 0.5 * max(big):
        phase = -1j
    g = [_clean(m * phase, 1e-11 * (1 + max(big))) for m in g]
    if any(abs(m.imag).max() > 0 for m in g):
        raise AssertionError("the dipole operator is not real in this basis")
    return tuple(real_csr(m.real) for m in g)


def _ranks(energy, n2, J2, S2=1):
    """(N, Ka, Kc) for the levels of one J and one electronic state: those with the largest
    <N^2> have N = J + S and so on, and within one N the energy order gives Ka and Kc."""
    by_n, start = np.argsort(-n2, kind="stable"), 0
    out = np.empty((len(energy), 3), int)
    for n in range((J2 + S2) // 2, abs(J2 - S2) // 2 - 1, -1):
        rows = by_n[start:start + 2 * n + 1]
        start += 2 * n + 1
        rows = rows[np.argsort(energy[rows], kind="stable")]
        rank = np.arange(len(rows))
        ka = (rank + 1) // 2
        out[rows] = np.column_stack([np.full(len(rows), n), ka, n - ka + rank % 2])
    return out


ELECTRONIC = (
    Constant("eta", 0.0, "Coriolis coupling along a, change with N"),
    Constant("etaK", 0.0, "Coriolis coupling along a, change with K"),
    Constant("aD", 0.0, "Spin-orbit coupling along a, change with K"),
    Constant("h1", 0.0, "Jahn-Teller term, N_b^2 - N_c^2"),
    Constant("h2", 0.0, "Jahn-Teller term, N_a N_b + N_b N_a"),
    Constant("e1", 0.0, "Spin-rotation between the components, N_b S_b - N_c S_c"),
    Constant("e2a", 0.0, "Spin-rotation between the components, N_a S_b"),
    Constant("e2b", 0.0, "Spin-rotation between the components, N_b S_a"),
    Constant("h1N", 0.0, "Jahn-Teller term h1, change with N"),
    Constant("h2N", 0.0, "Jahn-Teller term h2, change with N"),
    Constant("h1K", 0.0, "Jahn-Teller term h1, change with K"),
    Constant("h2K", 0.0, "Jahn-Teller term h2, change with K"),
    Constant("h4", 0.0, "Jahn-Teller term of fourth order, K and K +- 4"),
)


@lru_cache(512)
def _electronic(J2):
    """The operators of ELECTRONIC for two electronic functions |x>, |y> that point along b and c,
    in the real basis. See :mod:`multiplet`."""
    N, S = _angular(J2)
    L, Z, X = np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]), np.array([[0, 1.0], [1, 0]])
    a2, n2 = N[0] @ N[0], sum(n @ n for n in N)
    up = N[1] + 1j * N[2]
    up = up @ up @ up @ up
    down = up.conj().T

    def both(p, q):
        return 0.5 * (p @ q + q @ p)

    def pair(x, y):
        return sp.kron(Z, x) + sp.kron(X, y)
    one = np.eye(2)
    ops = {"eta": sp.kron(L, N[0] @ n2), "etaK": sp.kron(L, N[0] @ a2),
           "aD": sp.kron(L, both(a2, S[0])),
           "h1": pair(N[1] @ N[1] - N[2] @ N[2], 2 * both(N[1], N[2])),
           "h2": 2 * pair(both(N[0], N[1]), -both(N[0], N[2])),
           "e1": pair(both(N[1], S[1]) - both(N[2], S[2]), both(N[1], S[2]) + both(N[2], S[1])),
           "e2a": pair(both(N[0], S[1]), -both(N[0], S[2])),
           "e2b": pair(both(N[1], S[0]), -both(N[2], S[0])),
           "h4": pair((up + down) / 2, (up - down) * 0.5j)}
    for k in ("h1", "h2"):
        ops |= {k + "N": both(sp.kron(one, n2), ops[k]), k + "K": both(sp.kron(one, a2), ops[k])}
    U = sp.kron(np.eye(2), _real_basis(J2))
    return {k: _clean(U.conj().T @ m @ U, 1e-11 * max(1.0, abs(m).max())) for k, m in ops.items()}


class _OperatorModel:
    """Shared parts: one entry of Levels.vectors per J, ascending. The
    last quantum number is 2J."""

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, -1].max() // 2)

    def _first(self, c):
        """2J of the first block."""
        return 1

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n]

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        J2s = range(self._first(c), 2 * int(jmax) + 2, 2)
        solved = solve_blocks([self._job(J2, c) for J2 in J2s])
        parts = [self._label(J2, *r) for J2, r in zip(J2s, solved)]
        qn = np.concatenate([p[0] for p in parts]).astype(np.int32)
        offset = np.cumsum([0] + [len(p[1]) for p in parts], dtype=np.int64)
        return Levels(0.5 * qn[:, -1], qn, np.concatenate([p[1] for p in parts]), offset,
                      tuple(p[2] for p in parts))

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2. Without symmetry all components interfere."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        block = np.searchsorted(levels.offset, index, "right") - 1
        out = np.empty((len(index), len(self.constants)))
        for b in np.unique(block):
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            out[at] = self._slopes(int(levels.qn[levels.offset[b], -1]), v)
        return out


TORSION = (
    Constant("Dz", 0.0, "Torsion-rotation, times N_a"),
    Constant("Dx", 0.0, "Torsion-rotation, times N_b"),
    Constant("D3", 0.0, "Torsion-rotation, times N_a cubed"),
)


class SpinRotationC1(_OperatorModel):
    """Doublet, no symmetry (model "spin-rotation-c1")."""
    name = "spin-rotation-c1"
    title = "Doublet, no symmetry"
    qn_names = ("N", "Ka", "Kc", "2J")
    constants = QUARTIC + _spin_rotation_constants() + TORSION + SEXTIC

    @staticmethod
    @lru_cache(512)
    def _pattern(J2):
        t = _terms(J2)
        return _Pattern([t[c.name] for c in SpinRotationC1.constants] + [t["N2"]])

    def _job(self, J2, c):
        p = self._pattern(J2)
        return 2 * J2 + 2, p.at, p.values(np.append(c, 0.0)), p.at, p.n2

    def _label(self, J2, energy, v, expect):
        qn = _ranks(energy, expect[0], J2)
        order = np.lexsort((qn[:, 2] - qn[:, 1], qn[:, 1], -qn[:, 0]))
        qn = np.column_stack([qn, np.full(len(qn), J2)])
        return qn[order], energy[order], v[:, order]

    def _slopes(self, J2, v):
        return self._pattern(J2).expectations(v)[:, :-1]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        return [(mu, m, 0, 0, 0)
                for mu, m in zip(dipole, _dipole(2 * b_lo + 1, 2 * b_up + 1)) if mu]

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]}) J={qn[3]}/2"


class CoupledStates(_OperatorModel):
    """Two coupled doublet states (model "coupled-states")."""
    name = "coupled-states"
    title = "Two coupled doublet states"
    qn_names = ("State", "N", "Ka", "Kc", "2J")
    constants = (
        Constant("states", 2, "Number of electronic states, 1 or 2. With 1, only A to eac are used",
                 excited=1, kind="count", lo=1, hi=2),
    ) + QUARTIC + _spin_rotation_constants() + (
        Constant("dE", 50.0, "Energy of state 2 minus state 1, without spin-orbit coupling"),
        Constant("Ga", 0.0, "Coriolis coupling, A zeta_t along a"),
        Constant("Gb", 0.0, "Coriolis coupling, B zeta_t along b"),
        Constant("Gc", 0.0, "Coriolis coupling, C zeta_t along c"),
        Constant("aa", 0.0, "Spin-orbit coupling, a zeta_e d along a"),
        Constant("ab", 0.0, "Spin-orbit coupling, a zeta_e d along b"),
        Constant("ac", 0.0, "Spin-orbit coupling, a zeta_e d along c"),
    ) + tuple(Constant(f"{n}2-{n}", 0.0, f"{n} of state 2 minus {n} of state 1")
              for n in ("A", "B", "C") + tuple("e" + p for p in _EPS)) + (
        Constant("m2a", 0.0, "Dipole from state 2, a component, in debye", kind="dipole"),
        Constant("m2b", 0.0, "Dipole from state 2, b component, in debye", kind="dipole"),
        Constant("m2c", 0.0, "Dipole from state 2, c component, in debye", kind="dipole"),
    ) + ELECTRONIC + TORSION + SEXTIC
    _names = [c.name for c in constants]

    @staticmethod
    @lru_cache(256)
    def _pattern(J2, states):
        t = _terms(J2)
        N, S = _angular(J2)
        U = _real_basis(J2)
        zero = sp.csr_matrix(U.shape, dtype=complex)
        L = np.array([[0, -1j], [1j, 0]])
        first, second, both = np.diag([1.0, 0]), np.diag([0, 1.0]), np.eye(2)
        ops = []
        for c in CoupledStates.constants + (Constant("N2", 0.0),):
            n = c.name
            if states == 1:
                ops.append(t[n] if n in t else zero)
            elif n in t:
                ops.append(sp.kron(both, t[n]))
            elif n == "dE":
                ops.append(sp.kron(second, sp.identity(U.shape[0])))
            elif n.split("2-")[0] in t:
                ops.append(sp.kron(second, t[n.split("2-")[0]]))
            elif n in _electronic(J2):
                ops.append(_electronic(J2)[n])
            elif n[0] == "G" or n in ("aa", "ab", "ac"):
                g = _AXES.index(n[1])
                m = -2 * N[g] if n[0] == "G" else S[g]
                ops.append(sp.kron(L, _clean(U.conj().T @ m @ U, 1e-11 * J2)))
            else:
                ops.append(sp.kron(first, zero))
        return _Pattern(ops)

    def _job(self, J2, c):
        states = int(c[0])
        p = self._pattern(J2, states)
        c = np.append(c, 0.0)
        e = p.n2
        if states == 2:     # the electronic-spin Hamiltonian alone, to tell the two states apart
            i = [self._names.index(n) for n in ("dE", "aa", "ab", "ac")]
            electronic = np.zeros(len(c))
            electronic[i] = c[i]
            e = np.vstack([e, p.values(electronic)])
        return p.size, p.at, p.values(c), p.at, e

    def _label(self, J2, energy, v, expect):
        states = len(energy) // (2 * J2 + 2)
        state = np.ones(len(energy), int)
        if states == 2:     # the half with the lower electronic energy is state 1
            state[np.lexsort((energy, expect[1]))[len(energy) // 2:]] = 2
        qn = np.empty((len(energy), 3), int)
        for s in range(1, states + 1):
            rows = np.flatnonzero(state == s)
            qn[rows] = _ranks(energy[rows], expect[0][rows], J2)
        order = np.lexsort((qn[:, 2] - qn[:, 1], qn[:, 1], -qn[:, 0], state))
        qn = np.column_stack([state, qn, np.full(len(qn), J2)])
        return qn[order], energy[order], v[:, order]

    def _slopes(self, J2, v):
        return self._pattern(J2, len(v) // (2 * J2 + 2)).expectations(v)[:, :-1]

    def dipole(self, dipole, lower, upper):
        """The dipoles from both electronic states; `strengths` gets the result."""
        i = self._names.index("m2a")
        two = lower if lower[0] == 2 else upper
        return tuple(dipole) + tuple(float(x) for x in two[i:i + 3])

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """Between one and two electronic states, `dipole[:3]` belongs to state 1 and
        `dipole[3:]` to state 2, and the two contributions interfere. Between two pairs of
        states, each keeps its state and uses `dipole[:3]`."""
        J2, K2 = 2 * b_lo + 1, 2 * b_up + 1
        n, m = 2 * J2 + 2, 2 * K2 + 2
        two = len(lower.vectors[b_lo]) > n, len(upper.vectors[b_up]) > m
        first, second = dipole[:3], dipole[3:6]
        parts = [(first, 0, 0)]
        if all(two):
            parts.append((first, n, m))
        elif any(two):
            parts.append((second, n * two[0], m * two[1]))
        return [(mu, D, r, k, 0) for d, r, k in parts for mu, D in zip(d, _dipole(J2, K2)) if mu]

    def format_qn(self, qn):
        return f"[{qn[0]}] {qn[1]}({qn[2]},{qn[3]}) J={qn[4]}/2"
