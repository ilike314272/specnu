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

with G_g = B_g zeta_t,g (Coriolis) and a_g the components of a zeta_e d (spin-orbit).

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
from .asymmetric_top import _SQ2, AsymmetricTop, _cg
from .base import Constant

_WATSON = AsymmetricTop.constants
_EPS = ("aa", "bb", "cc", "ab", "bc", "ac")
_AXES = "abc"


def _spin_rotation_constants():
    help_ = {p: f"Spin-rotation, {p[0]} axis" if p[0] == p[1]
             else f"Spin-rotation, (eps_{p} + eps_{p[::-1]})/2" for p in _EPS}
    return tuple(Constant("e" + p, 0.0, help_[p]) for p in _EPS)


@lru_cache(512)
def _angular(J2):
    """Sparse N_g and S_g (g = a, b, c) for J = J2/2 in the basis Sigma = 1/2, -1/2; P = -J..J."""
    J, n = J2 / 2, J2 + 1
    P = np.arange(n) - J
    up = np.sqrt((J - P[:-1]) * (J + P[:-1] + 1))           # <P+1|J|P>
    ladder = sp.diags([up], [-1], (n, n))
    one, two = sp.identity(n), sp.identity(2)
    Jg = (sp.diags([P], [0]), (ladder + ladder.T) / 2, (ladder - ladder.T) * 0.5j)
    s = (np.diag([0.5, -0.5]), np.array([[0, 0.5], [0.5, 0]]), np.array([[0, -0.5j], [0.5j, 0]]))
    S = [sp.csr_matrix(sp.kron(m, one), dtype=complex) for m in s]
    return [sp.csr_matrix(sp.kron(two, j)) - k for j, k in zip(Jg, S)], S


@lru_cache(512)
def _real_basis(J2):
    """Columns (|x> + T|x>)/sqrt 2 and i(|x> - T|x>)/sqrt 2, with T |P Sigma> = +-|-P -Sigma>."""
    n = J2 + 1
    x = np.arange(n)                                        # Sigma = 1/2; partners Sigma = -1/2
    partner = 2 * n - 1 - x
    sign = np.where((n - 1 - x) % 2, -1.0, 1.0)
    rows = np.concatenate([x, partner, x, partner])
    cols = np.concatenate([x, x, x + n, x + n])
    vals = np.concatenate([np.ones(n), sign, np.full(n, 1j), -1j * sign]) * _SQ2
    return sp.csr_matrix((vals, (rows, cols)), (2 * n, 2 * n))


def _clean(M, tol):
    M = sp.csr_matrix(M)
    M.data.real[np.abs(M.data.real) < tol] = 0
    M.data.imag[np.abs(M.data.imag) < tol] = 0
    M.eliminate_zeros()
    return M


@lru_cache(512)
def _terms(J2):
    """Operators of one electronic state by constant name, plus N2 = N^2."""
    N, S = _angular(J2)
    A2, B2, C2 = (n @ n for n in N)
    N2 = A2 + B2 + C2
    d = B2 - C2
    out = {"A": A2, "B": B2, "C": C2, "DJ": -N2 @ N2, "DJK": -N2 @ A2, "DK": -A2 @ A2,
           "dJ": -2 * N2 @ d, "dK": -(A2 @ d + d @ A2)}
    for p in _EPS:
        i, j = (_AXES.index(x) for x in p)
        m = 0.5 * (N[i] @ S[j] + S[j] @ N[i])
        out["e" + p] = m if i == j else m + 0.5 * (N[j] @ S[i] + S[i] @ N[j])
    out |= {"Dz": N[0], "Dx": N[1], "D3": N[0] @ A2, "N2": N2}
    U = _real_basis(J2)
    return {k: _clean(U.conj().T @ m @ U, 1e-11 * max(1.0, abs(m).max())) for k, m in out.items()}


class _Pattern:
    """All operators of one J on their common sparsity pattern: H.flat[at] = (values @ c)."""

    def __init__(self, ops):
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
        self.n2 = self.re[:, [len(ops) - 1]].toarray().T       # N^2 is the last one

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
def _dipole(J2, K2):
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
    L, R, two = _real_basis(J2).conj().T, _real_basis(K2), sp.identity(2)
    g = [L @ sp.kron(two, m) @ R for m in g]
    big = [max((abs(p).max() if p.nnz else 0.0) for p in (m.real, m.imag)) for m in g]
    phase = 1.0
    if max(abs(m.imag).max() for m in g) > 0.5 * max(big):
        phase = -1j
    g = [_clean(m * phase, 1e-11 * (1 + max(big))) for m in g]
    if any(abs(m.imag).max() > 0 for m in g):
        raise AssertionError("the dipole operator is not real in this basis")
    return tuple(real_csr(m.real) for m in g)


def _ranks(energy, n2, J2):
    """(N, Ka, Kc) for the levels of one J and one electronic state: the half with the larger
    <N^2> has N = J + 1/2, and within one N the energy order gives Ka and Kc."""
    N = (J2 + 1) // 2
    by_n = np.argsort(-n2, kind="stable")
    out = np.empty((len(energy), 3), int)
    for n, rows in ((N, by_n[:2 * N + 1]), (N - 1, by_n[2 * N + 1:])):
        rows = rows[np.argsort(energy[rows], kind="stable")]
        rank = np.arange(len(rows))
        ka = (rank + 1) // 2
        out[rows] = np.column_stack([np.full(len(rows), n), ka, n - ka + rank % 2])
    return out


class _OperatorModel:
    """Shared parts: one entry of Levels.vectors per J, J = 1/2, 3/2, ..."""

    def jmax_for(self, qn):
        return int((np.asarray(qn)[:, -1].max() - 1) // 2)

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n]

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        J2s = range(1, 2 * int(jmax) + 2, 2)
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
            out[at] = self._slopes(2 * int(b) + 1, v)
        return out


class SpinRotationC1(_OperatorModel):
    name = "spin-rotation-c1"
    title = "Doublet, no symmetry"
    qn_names = ("N", "Ka", "Kc", "2J")
    constants = _WATSON + _spin_rotation_constants() + (
        Constant("Dz", 0.0, "Torsion-rotation, times N_a"),
        Constant("Dx", 0.0, "Torsion-rotation, times N_b"),
        Constant("D3", 0.0, "Torsion-rotation, times N_a cubed"),
    )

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
    name = "coupled-states"
    title = "Two coupled doublet states"
    qn_names = ("State", "N", "Ka", "Kc", "2J")
    constants = (
        Constant("states", 2, "Number of electronic states, 1 or 2. With 1, only A to eac are used",
                 excited=1, kind="count", lo=1, hi=2),
    ) + _WATSON + _spin_rotation_constants() + (
        Constant("dE", 50.0, "Energy of state 2 minus state 1, without spin-orbit coupling"),
        Constant("Ga", 0.0, "Coriolis coupling, A zeta_t along a"),
        Constant("Gb", 0.0, "Coriolis coupling, B zeta_t along b"),
        Constant("Gc", 0.0, "Coriolis coupling, C zeta_t along c"),
        Constant("aa", 0.0, "Spin-orbit coupling, a zeta_e d along a"),
        Constant("ab", 0.0, "Spin-orbit coupling, a zeta_e d along b"),
        Constant("ac", 0.0, "Spin-orbit coupling, a zeta_e d along c"),
    ) + tuple(Constant(f"{n}2-{n}", 0.0, f"{n} of state 2 minus {n} of state 1")
              for n in ("A", "B", "C") + tuple("e" + p for p in _EPS)) + (
        Constant("m2a", 0.0, "Dipole from state 2, a component, in debye", kind="number"),
        Constant("m2b", 0.0, "Dipole from state 2, b component, in debye", kind="number"),
        Constant("m2c", 0.0, "Dipole from state 2, c component, in debye", kind="number"),
    )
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
