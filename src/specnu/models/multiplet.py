"""Molecules of any spin, and the 2-E states of symmetric tops.

`AsymmetricMultiplet` is the operator model of :mod:`doublet` with S as an input:

    H = H_rot(N) + 1/2 sum_ij eps_ij (N_i S_j + S_j N_i) + Dss (S_a^2 - S^2/3) + Ess (S_b^2 - S_c^2)

`LinearMultiplet` has basis functions |Lambda, S Sigma, J Omega> and N = J - S, N_a = Lambda:

    H = B N^2 - D N^4 + H N^6 + gamma N.S + 2/3 lambda (3 S_a^2 - S^2) + Aso L_a S_a
        + 1/3 lambdaD {3 S_a^2 - S^2, N^2}
        + 1/2 (o+p+q)(S+^2 + S-^2) - 1/2 (p+2q)(J+ S+ + J- S-) + 1/2 q (J+^2 + J-^2)

with the last line for Pi states only (Brown and Merer 1979).

`SymmetricTopE` is a 2-E state of a C3v molecule such as methoxy, or a 2-A1 state. Its electronic
functions |x>, |y> point along b and c. L = [[0, -i], [i, 0]], Z = diag(1, -1) and X = [[0, 1], [1, 0]]
act on them, {P, Q} = PQ + QP, and

    H = A N_a^2 + B (N_b^2 + N_c^2) - DN N^4 - DNK N^2 N_a^2 - DK N_a^4
        + HN N^6 + HNK N^4 N_a^2 + HKN N^2 N_a^4 + HK N_a^6
        + eaa N_a S_a + ebc (N_b S_b + N_c S_c) + L (Aso S_a - 2 Azt N_a + eta N_a N^2)
        + h1 [Z (N_b^2 - N_c^2) + X {N_b, N_c}] + h2 [Z {N_a, N_b} - X {N_a, N_c}]
        + e1 [Z (N_b S_b - N_c S_c) + X (N_b S_c + N_c S_b)]
        + e2a [Z N_a S_b - X N_a S_c] + e2b [Z N_b S_a - X N_c S_a] + L (etaK N_a^3 + aD N_a^2 S_a)
        + {h1N N^2 + h1K N_a^2, [h1 term]}/2 + {h2N N^2 + h2K N_a^2, [h2 term]}/2
        + h4 [Z (P + P+)/2 + i X (P - P+)/2],   P = (N_b + i N_c)^4

(products symmetrised; [h1 term] is the bracket after h1). h1, h2, e1, e2a and e2b are all the terms of second
order that Jahn-Teller and spin-orbit coupling allow between the two components. They commute with C3, so G = L - N_a is conserved modulo 3: levels
with G = 0 are of A1 or A2 symmetry, the others come in pairs of E symmetry.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blas import one_thread
from ..core.blocks import real_csr, strengths
from ..core.types import Levels
from .asymmetric_top import QUARTIC, SEXTIC, _cg
from .base import Constant
from .doublet import (ELECTRONIC, _OperatorModel, _Pattern, _angular, _clean, _dipole, _electronic,
                      _in_real_basis, _ranks, _real_basis, _spin_rotation_constants, _terms)

_MULT = Constant("mult", 3, "Multiplicity 2S+1: 1 for a singlet, 2 for a doublet, 3 for a triplet",
                 kind="count", lo=1, hi=9)


def _half(J2):
    return f"{J2}/2" if J2 % 2 else str(J2 // 2)


class AsymmetricMultiplet(_OperatorModel):
    """Asymmetric top, any spin (model "asymmetric-multiplet")."""
    name = "asymmetric-multiplet"
    title = "Asymmetric top, any spin"
    qn_names = ("N", "Ka", "Kc", "2J")
    constants = (_MULT,) + QUARTIC + _spin_rotation_constants() + (
        Constant("Dss", 0.0, "Spin-spin coupling (zero-field splitting) D, axis a"),
        Constant("Ess", 0.0, "Spin-spin coupling (zero-field splitting) E, axes b and c"),
    ) + SEXTIC

    @staticmethod
    @lru_cache(512)
    def _pattern(J2, S2):
        t = dict(_terms(J2, S2))
        _, S = _angular(J2, S2)
        a, b, c = (s @ s for s in S)
        t |= {"Dss": _in_real_basis(a - (a + b + c) / 3, J2, S2), "Ess": _in_real_basis(b - c, J2, S2),
              "mult": t["N2"] * 0}
        return _Pattern([t[k.name] for k in AsymmetricMultiplet.constants] + [t["N2"]])

    def _first(self, c):
        return (int(c[0]) - 1) % 2

    def _job(self, J2, c):
        p = self._pattern(J2, int(c[0]) - 1)
        return p.size, p.at, p.values(np.append(c, 0.0)), p.at, p.n2

    def _label(self, J2, energy, v, expect):
        qn = _ranks(energy, expect[0], J2, len(energy) // (J2 + 1) - 1)
        order = np.lexsort((qn[:, 2] - qn[:, 1], qn[:, 1], -qn[:, 0]))
        qn = np.column_stack([qn, np.full(len(qn), J2)])
        return qn[order], energy[order], v[:, order]

    def _slopes(self, J2, v):
        return self._pattern(J2, len(v) // (J2 + 1) - 1).expectations(v)[:, :-1]

    def block_pairs(self, lower, upper):
        if len(lower.vectors[0]) * (upper.qn[0, -1] + 1) != len(upper.vectors[0]) * (lower.qn[0, -1] + 1):
            return []                   # different spin
        return super().block_pairs(lower, upper)

    def operators(self, lower, b_lo, upper, b_up, dipole):
        J2, K2 = (int(x.qn[x.offset[b], -1]) for x, b in ((lower, b_lo), (upper, b_up)))
        S2 = len(lower.vectors[b_lo]) // (J2 + 1) - 1
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, _dipole(J2, K2, S2)) if mu]

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]}) J={_half(qn[3])}"


# ---- linear molecules ------------------------------------------------------------------------

@lru_cache(4096)
def _linear_basis(J2, S2, lam, minus):
    """(rows (Lambda, 2 Sigma), matrix of symmetrised functions as columns, +1 for e or -1 for f
    of every column)."""
    rows = [(l, s) for l in ((lam, -lam) if lam else (0,)) for s in range(S2, -S2 - 1, -2)
            if abs(2 * l + s) <= J2]
    cols, sym = [], []
    e = (-1) ** (S2 // 2 + minus)       # symmetry of |x> + |-x>
    for i, (l, s) in enumerate(rows):
        k = rows.index((-l, -s))
        if k < i:
            continue
        v = np.zeros(len(rows))
        if k == i:
            v[i] = 1
            cols.append(v), sym.append(e)
            continue
        for sign in (1, -1):
            v = np.zeros(len(rows))
            v[i], v[k] = np.sqrt(.5), sign * np.sqrt(.5)
            cols.append(v), sym.append(sign * e)
    order = np.argsort(-np.array(sym), kind="stable")           # e first
    return rows, np.array(cols).reshape(len(cols), len(rows)).T[:, order], np.array(sym, int)[order]


def _up(j2, m2):
    """<m+1|J+|m> of a standard angular momentum, arguments doubled."""
    return 0.5 * np.sqrt(max((j2 - m2) * (j2 + m2 + 2), 0))


@lru_cache(4096)
def _linear_operators(J2, S2, lam, minus):
    """Operators of B, D, H, gamma, lambda, lambdaD, Aso, o, p, q between the symmetrised functions."""
    rows, U, _ = _linear_basis(J2, S2, lam, minus)
    n = len(rows)
    js, ss, so, ops = (np.zeros((n, n)) for _ in range(4))
    s_s, s_j, j_j = (np.zeros((n, n)) for _ in range(3))
    s = S2 / 2 * (S2 / 2 + 1)
    for i, (l, a) in enumerate(rows):
        P = 2 * l + a
        js[i, i], so[i, i] = P * a / 4, l * a / 2
        ss[i, i] = 2 * (a * a / 4 - s / 3)
        for k, (m, b) in enumerate(rows):
            if m == l and b == a + 2:
                js[i, k] = js[k, i] = 0.5 * _up(J2, P) * _up(S2, a)
            if lam == 1 and m == 1 and l == -1:
                if b == a - 4:
                    s_s[i, k] = s_s[k, i] = 0.5 * _up(S2, a - 2) * _up(S2, a - 4)
                elif b == a - 2:
                    s_j[i, k] = s_j[k, i] = -0.5 * _up(J2, P) * _up(S2, a - 2)
                elif b == a:
                    j_j[i, k] = j_j[k, i] = 0.5 * _up(J2, P) * _up(J2, P + 2)
    one = np.eye(n)
    n2 = (J2 / 2 * (J2 / 2 + 1) + s) * one - 2 * js
    ops = [n2, -n2 @ n2, n2 @ n2 @ n2, js - s * one, ss, (ss @ n2 + n2 @ ss) / 2, so, s_s, s_s + s_j, s_s + 2 * s_j + j_j]
    return np.array([U.T @ m @ U for m in ops])


@lru_cache(4096)
def _linear_dipole(J2, K2, S2, lam1, minus1, lam2, minus2):
    """As in :mod:`linear`: the parts with Delta Lambda = 0 and +-1."""
    rows, U, _ = _linear_basis(J2, S2, lam1, minus1)
    cols, W, _ = _linear_basis(K2, S2, lam2, minus2)
    D = np.zeros((2, len(rows), len(cols)))
    parallel = not (lam1 == lam2 == 0 and minus1 != minus2)
    odd = minus1 if lam1 == 0 else minus2 if lam2 == 0 else 0
    for i, (l, s) in enumerate(rows):
        for k, (m, t) in enumerate(cols):
            q = m - l
            if s == t and abs(q) <= 1 and (q or parallel):
                cg = _cg(J2 / 2, np.array([l + s / 2]), q, K2 / 2)[0]
                D[abs(q), i, k] = np.sqrt(J2 + 1.0) * cg * (-1 if q and odd and min(l, m) < 0 else 1)
    return tuple(real_csr(U.T @ d @ W) for d in D)


class LinearMultiplet:
    """Linear molecule, any spin (model "linear-multiplet")."""
    name = "linear-multiplet"
    title = "Linear molecule, any spin"
    qn_names = ("N", "e/f", "2J")
    exact_labels = True
    spin_classes = ("Parity +", "Parity -")
    constants = (
        _MULT,
        Constant("Lambda", 0, "0 for a Sigma state, 1 for Pi, 2 for Delta", excited=1, kind="count",
                 lo=0, hi=9),
        Constant("minus", 0, "1 for a Sigma- state, else 0", kind="count", lo=0, hi=1),
        Constant("B", 1.4, "Rotational constant"),
        Constant("D", 5e-6, "Centrifugal distortion"),
        Constant("H", 0.0, "Centrifugal distortion, sixth order"),
        Constant("gamma", 0.0, "Spin-rotation"),
        Constant("lambda", 0.0, "Spin-spin coupling"),
        Constant("lambdaD", 0.0, "Spin-spin coupling, change with N"),
        Constant("Aso", 0.0, "Spin-orbit coupling"),
        Constant("o", 0.0, "Lambda doubling of a Pi state, from triplets on"),
        Constant("p", 0.0, "Lambda doubling of a Pi state, from doublets on"),
        Constant("q", 0.0, "Lambda doubling of a Pi state"),
    )

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        S2, lam, minus = int(c[0]) - 1, int(c[1]), int(c[2])
        energy, vectors, qn = [], [], []
        for J2 in range(S2 % 2, 2 * int(jmax) + 2, 2):
            _, _, sym = _linear_basis(J2, S2, lam, minus)
            H = np.tensordot(c[3:], _linear_operators(J2, S2, lam, minus), 1)
            V, E = np.zeros_like(H), np.zeros(len(H))
            for s in (1, -1):
                at = np.flatnonzero(sym == s)
                if not len(at):
                    continue
                E[at], V[np.ix_(at, at)] = np.linalg.eigh(H[np.ix_(at, at)])
                N = np.arange(max(abs(J2 - S2) // 2, lam), (J2 + S2) // 2 + 1)
                if lam == 0:            # the parity of a Sigma state is (-1)^(N + minus)
                    N = N[(N + minus + J2 // 2) % 2 == (s < 0)]
                qn += [(n, s, J2) for n in N]
            energy.append(E), vectors.append(V)
        qn = np.array(qn, np.int32).reshape(-1, 3)
        offset = np.cumsum([0] + [len(e) for e in energy], dtype=np.int64)
        if not len(qn):
            raise ValueError("J max is too low: this state has no levels up to it.")
        return Levels(0.5 * qn[:, 2], qn, np.concatenate(energy), offset, tuple(vectors))

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 2].max() // 2)

    def spin_class(self, levels):
        """Parity (-1)^J for e, or (-1)^(J - 1/2) with half-integer J; the opposite for f."""
        return ((levels.qn[:, 2] // 2) % 2) ^ (levels.qn[:, 1] < 0)

    def block_pairs(self, lower, upper):
        if (lower.qn[0, 2] - upper.qn[0, 2]) % 2:
            return []
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n and len(lower.vectors[j]) and len(upper.vectors[k])]

    def dipole(self, dipole, lower, upper):
        """Adds multiplicity, Lambda and the Sigma- flag of both states for `operators`."""
        return tuple(dipole) + tuple(float(v) for v in (*lower[:3], *upper[:3]))

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_a is the dipole for Delta Lambda = 0, mu_b the one for Delta Lambda = +-1."""
        m1, l1, s1, m2, l2, s2 = (int(x) for x in dipole[3:])
        if m1 != m2:
            return []
        odd = (m1 - 1) % 2
        ops = _linear_dipole(2 * b_lo + odd, 2 * b_up + odd, m1 - 1, l1, s1, l2, s2)
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, ops) if mu]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        index = np.asarray(index)
        block = np.searchsorted(levels.offset, index, "right") - 1
        out = np.zeros((len(index), len(self.constants)))
        # the multiplicity and Lambda from the numbers of levels: 2S+1 and, for Lambda > 0, twice
        # that once J >= Lambda + S; the Sigma- flag from the parity of N
        sizes = np.diff(levels.offset)
        odd, full = int(levels.qn[0, 2] % 2), int(sizes.max())
        S2, lam, minus = self._state(levels, sizes, full, odd)
        for b in np.unique(block):
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            ops = _linear_operators(2 * int(b) + odd, S2, lam, minus)
            out[at, 3:] = np.einsum("im,kij,jm->mk", v, ops, v)
        return out

    @staticmethod
    def _state(levels, sizes, full, odd):
        for S2 in range(odd, 9, 2):
            for lam in range(10):
                n = [len(_linear_basis(2 * b + odd, S2, lam, 0)[0]) for b in range(len(sizes))]
                if np.array_equal(n, sizes):
                    q = levels.qn[0]
                    minus = int(lam == 0 and (q[0] + q[2] // 2 + (q[1] < 0)) % 2)
                    return S2, lam, minus
        raise ValueError("These levels do not belong to this model.")

    def format_qn(self, qn):
        return f"N={qn[0]}{'e' if qn[1] > 0 else 'f'} J={_half(qn[2])}"


# ---- 2-E states of symmetric tops ------------------------------------------------------------

class SymmetricTopE(_OperatorModel):
    """Symmetric top, doublet E state (model "symmetric-top-e")."""
    name = "symmetric-top-e"
    title = "Symmetric top, doublet E state"
    qn_names = ("N", "K", "Sym", "n", "2J")
    spin_classes = ("A1 and A2 levels", "E levels")
    constants = (
        Constant("E", 1, "1 for a 2-E state, 0 for a 2-A1 state. With 0, only A to ebc are used",
                 excited=0, kind="count", lo=0, hi=1),
        Constant("A", 5.2, "Rotational constant along the symmetry axis"),
        Constant("B", 0.93, "Rotational constant across the symmetry axis"),
        Constant("DN", 0.0, "Quartic distortion, Delta_N"),
        Constant("DNK", 0.0, "Quartic distortion, Delta_NK"),
        Constant("DK", 0.0, "Quartic distortion, Delta_K"),
        Constant("eaa", 0.0, "Spin-rotation, symmetry axis"),
        Constant("ebc", 0.0, "Spin-rotation, across: eps_bb = eps_cc"),
        Constant("Aso", -60.0, "Spin-orbit coupling, a zeta_e d", excited=0.0),
        Constant("Azt", 1.7, "Coriolis coupling, A zeta_t", excited=0.0),
    ) + ELECTRONIC + (
        Constant("HN", 0.0, "Sextic distortion, Phi_N"),
        Constant("HNK", 0.0, "Sextic distortion, Phi_NK"),
        Constant("HKN", 0.0, "Sextic distortion, Phi_KN"),
        Constant("HK", 0.0, "Sextic distortion, Phi_K"),
    )

    @staticmethod
    @lru_cache(512)
    def _pattern(J2, orbital):
        """Operators of the constants, then N^2, N_a^2 and the projector on G = 0 modulo 3."""
        N, S = _angular(J2)
        n2 = sum(n @ n for n in N)

        def both(p, q):
            return 0.5 * (p @ q + q @ p)
        a2 = N[0] @ N[0]
        plain = {"A": a2, "B": n2 - a2, "DN": -n2 @ n2, "DNK": -n2 @ a2, "DK": -a2 @ a2,
                 "HN": n2 @ n2 @ n2, "HNK": n2 @ n2 @ a2, "HKN": n2 @ a2 @ a2, "HK": a2 @ a2 @ a2,
                 "eaa": both(N[0], S[0]), "ebc": both(N[1], S[1]) + both(N[2], S[2])}
        size = 2 * J2 + 2
        one = np.eye(2) if orbital else np.eye(1)
        zero = sp.csr_matrix((size * len(one),) * 2, dtype=complex)
        ops = {k: sp.kron(one, m) for k, m in plain.items()}
        # N_a = J_a - S_a is diagonal in the case (a) basis before it is made real
        k = np.round(N[0].diagonal().real).astype(int)
        if orbital:
            L = np.array([[0, -1j], [1j, 0]])
            ops |= {"Aso": sp.kron(L, S[0]), "Azt": -2 * sp.kron(L, N[0])}
            project = sum(sp.kron(0.5 * (np.eye(2) + l * L), sp.diags([((l - k) % 3 == 0) * 1.0], [0]))
                          for l in (1, -1))
        else:
            project = sp.diags([(k % 3 == 0) * 1.0], [0])
        U = sp.kron(one, _real_basis(J2))

        def real(m):
            m = sp.csr_matrix(m)
            return _clean(U.conj().T @ m @ U, 1e-11 * max(1.0, abs(m).max()))
        ops = {k: real(m) for k, m in ops.items()} | (_electronic(J2) if orbital else {})
        return _Pattern([ops.get(c.name, zero) for c in SymmetricTopE.constants]
                        + [real(m) for m in (sp.kron(one, n2), sp.kron(one, a2), project)], extra=3)

    def _job(self, J2, c):
        p = self._pattern(J2, int(c[0]))
        return p.size, p.at, p.values(np.append(c, np.zeros(3))), p.at, p.extra

    def _label(self, J2, energy, v, expect):
        n2, ka2, full = expect
        # degenerate pairs of E levels mix freely, but never with A levels: G is conserved
        sym = (full < 0.5).astype(int)
        N = np.empty(len(energy), int)
        top, orbitals = (J2 + 1) // 2, len(energy) // (2 * J2 + 2)
        order = np.argsort(-n2, kind="stable")
        cut = orbitals * (2 * top + 1)
        N[order[:cut]], N[order[cut:]] = top, top - 1
        K = np.minimum(np.round(np.sqrt(np.maximum(ka2, 0))).astype(int), N)
        order = np.lexsort((energy, sym, K, -N))
        key = np.column_stack([N, K, sym])[order]
        new = np.append(True, (key[1:] != key[:-1]).any(1))
        start = np.flatnonzero(new)[np.cumsum(new) - 1]
        rank = np.arange(len(order)) - start + 1
        qn = np.column_stack([key, rank, np.full(len(order), J2)])
        return qn, energy[order], v[:, order]

    def _slopes(self, J2, v):
        return self._pattern(J2, int(len(v) > 2 * J2 + 2)).expectations(v)[:, :-3]

    def spin_class(self, levels):
        return levels.qn[:, 2]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """Between E and A1, mu_b belongs to |x> and, by symmetry, the same mu_c to |y>. Between
        states of the same kind only the component mu_a along the axis is used."""
        J2, K2 = 2 * b_lo + 1, 2 * b_up + 1
        n, m = 2 * J2 + 2, 2 * K2 + 2
        e = len(lower.vectors[b_lo]) > n, len(upper.vectors[b_up]) > m
        a, b, c = _dipole(J2, K2)
        if e[0] == e[1]:
            out = [(dipole[0], a, i * n, i * m, 0) for i in range(1 + e[0])]
        else:
            out = [(dipole[1], b, 0, 0, 0), (dipole[1], c, n * e[0], m * e[1], 0)]
        return [t for t in out if t[0]]

    def format_qn(self, qn):
        return f"N={qn[0]} K={qn[1]} {'E' if qn[2] else 'A'}{qn[3]} J={qn[4]}/2"
