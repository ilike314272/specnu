"""Interacting electronic states of a linear molecule: the classic perturbation problem.

Up to three states, each with its own S, Lambda and the Hamiltonian of :class:`.multiplet.LinearMultiplet`,
are diagonalised together in the basis |i; Lambda; S Sigma; J Omega>. Two states i < j can have

    W_ij + WN_ij N^2            homogeneous (electrostatic), equal S and Lambda
    SO_ij                       spin-orbit: Delta Omega = 0, Delta S = 0, +-1, Delta Lambda = 0, +-1
    -LU_ij (N+ l- + N- l+)      L-uncoupling: equal S, Delta Lambda = +-1, N = J - S

The spin-orbit elements between different Sigma follow from the Wigner-Eckart theorem,

    <Lambda+q; S' Sigma-q|H_SO|Lambda; S Sigma> = SO <S Sigma; 1 -q|S' Sigma-q> / largest of these,

positive for all Sigma except with Delta S = Delta Lambda = 0, where they are SO Sigma/S for Lambda > 0. So SO is
the largest matrix element between two functions of definite Lambda and Sigma. In the same way LU
is B <Lambda+1|l+|Lambda>: the element of -LU N- between Omega and Omega+1 is -LU sqrt[J(J+1) - Omega(Omega+1)], and its
spin part +LU sqrt[S(S+1) - Sigma(Sigma-1)] has Delta Omega = 0 like the spin-orbit coupling. In a p shell
(pure precession) LU = sqrt(2) B and, for a doublet, SO = A/sqrt(2).

The elements between the functions with -Lambda follow from the reflection symmetry, which keeps e and
f apart. Sigma+ and Sigma- states differ in it, so the selection rules between them come out right.

Blocks: one per J and e/f. Labels: the state, N, e/f and 2J of the level without interactions that has
the largest share. Between one state on one side and several on the other, every state has its own
transition moment: mu_a (Delta Lambda = 0) or mu_b (+-1) for state 1, and m2 and m3, of the same
kind, for the others. The amplitudes add up. Between two sets, state i goes to state i.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np

from ..core.blocks import real_csr
from ..core.simulate import SimulationError
from .angular import cg2
from .base import Constant
from .hyperfine import _half
from .multiplet import LinearMultiplet, _linear_basis, _linear_dipole, _linear_operators, _up
from .operator_blocks import BlockModel

PAIRS = ((1, 2), (1, 3), (2, 3))
_PLAIN = ("B", "D", "H", "gamma", "lambda", "lambdaD", "Aso", "o", "p", "q")


def term_symbol(N, s, J2):
    """(2S, Lambda, 1 if Sigma-) of a state from the labels N, e/f and 2J of all its levels."""
    S2, lam = int((2 * N - J2).max()), int(N.min())
    if not ((s != s[0]) & (N == N[0]) & (J2 == J2[0])).any():       # a Sigma state has each N once per J
        return S2, 0, int((N[0] + J2[0] // 2 + (s[0] < 0)) % 2)
    return S2, lam, 0


@lru_cache(4096)
def _spin_orbit(S2, T2, q):
    """{2 Sigma: element from Sigma to Sigma - q}, scaled to a largest element of 1."""
    out = {s: cg2(S2, s, 2, -2 * q, T2, s - 2 * q) for s in range(-S2, S2 + 1, 2)}
    top = max(map(abs, out.values()))
    if not top:
        return {}
    sign = 1.0 if out[max(out, key=lambda s: (abs(out[s]), s))] > 0 else -1.0
    return {s: sign * v / top for s, v in out.items() if v}


@lru_cache(8192)
def _couplings(J2, first, second):
    """{name: matrix} of the interactions with the symmetrised functions of `first` as rows and those of
    `second` as columns."""
    if first[1] > second[1]:
        return {k: m.T for k, m in _couplings(J2, second, first).items()}
    (S2, lam, minus), (T2, mu, neg) = first, second
    low, U, _ = _linear_basis(J2, *first)
    high, V, _ = _linear_basis(J2, *second)
    if not len(low) or not len(high) or mu - lam > 1:
        return {}
    out = {}
    if first == second:
        out["W"], out["WN"] = np.eye(len(low)), _linear_operators(J2, *first)[0]
    mirror = (-1) ** (S2 // 2 + minus + T2 // 2 + neg)      # e of one state is e of the other
    at = {x: k for k, x in enumerate(high)}
    so, lu = np.zeros((len(low), len(high))), np.zeros((len(low), len(high)))

    def put(m, l, s, k, t, v):
        """<k t|m|l s> = v and its mirror image. Between two Sigma states both are in the list already."""
        if (k, t) not in at or abs(2 * l + s) > J2:
            return
        m[low.index((l, s)), at[k, t]] = v
        if k:
            m[low.index((-l, -s)), at[-k, -t]] = mirror * v
    q = mu - lam
    for s in range(-S2, S2 + 1, 2):
        if abs(S2 - T2) <= 2:
            v = _spin_orbit(S2, T2, q).get(s)
            if v:
                put(so, lam, s, mu, s - 2 * q, v)
        if q and S2 == T2:
            put(lu, lam, s, mu, s, -_up(J2, 2 * lam + s))
            if s > -S2:
                put(lu, lam, s, mu, s - 2, _up(S2, s - 2))
    if mu == 0:             # both Sigma: the operator must have the symmetry of the two states
        flip = np.zeros_like(so)
        for (_, s), row in zip(low, so):
            flip[low.index((0, -s))] = [row[at[0, -t]] for _, t in high]
        so = (so + mirror * flip) / 2
    if so.any():
        out["SO"] = so
    if lu.any():
        out["LU"] = lu
    return {k: m if k[0] == "W" else U.T @ m @ V for k, m in out.items()}


@lru_cache(256)
def _layout(key, jmax):
    """[(2J, +1 for e or -1 for f, [(state from 0, rows in its basis, start)], size)]."""
    out = []
    odd = next(k[0] for k in key if k) % 2
    for J2 in range(odd, 2 * jmax + 2, 2):
        sym = [_linear_basis(J2, *k)[2] if k else np.empty(0, int) for k in key]
        for s in (1, -1):
            members, n = [], 0
            for i, x in enumerate(sym):
                rows = np.flatnonzero(x == s)
                if len(rows):
                    members.append((i, rows, n))
                    n += len(rows)
            if n:
                out.append((J2, s, members, n))
    return out


@lru_cache(16384)
def _transition(kl, jl, bl, ku, ju, bu):
    """[(number of the moment, whether perpendicular, matrix)] between two blocks, rows lower."""
    J2, _, lo, n = _layout(kl, jl)[bl]
    K2, _, up, m = _layout(ku, ju)[bu]
    single, out = min(len(kl), len(ku)) == 1, {}
    for i, rows, a in lo:
        for j, cols, b in up:
            first, second = kl[i], ku[j]
            q = abs(first[1] - second[1])
            if first[0] != second[0] or q > 1 or (i != j and not single):
                continue
            d = _linear_dipole(J2, K2, *first, *second[1:])[q].toarray()[np.ix_(rows, cols)]
            k = max(i, j) if single else 0
            out.setdefault((k, q), np.zeros((n, m)))[a:a + len(rows), b:b + len(cols)] = d
    return [(k, q, real_csr(d)) for (k, q), d in sorted(out.items()) if d.any()]


def _state_constants(i):
    mult, lam, T = {1: (2, 1, 0.0), 2: (2, 0, 50.0), 3: (4, 0, 100.0)}[i]
    s = f"state {i}"
    return (
        Constant(f"mult{i}", mult, f"Multiplicity 2S+1 of {s}", excited=2 if i == 1 else None, kind="count", lo=1, hi=9),
        Constant(f"Lambda{i}", 0 if i == 1 else lam, f"Lambda of {s}: 0 Sigma, 1 Pi, 2 Delta",
                 excited=lam, kind="count", lo=0, hi=9),
        Constant(f"minus{i}", 0, f"1 if {s} is a Sigma- state, else 0", kind="count", lo=0, hi=1),
        Constant(f"T{i}", T, f"Term value of {s}"),
        Constant(f"B{i}", 1.9 if i == 1 else 1.8, f"Rotational constant of {s}", excited=1.7 if i == 1 else None),
        Constant(f"D{i}", 0.0, f"Centrifugal distortion of {s}"),
        Constant(f"H{i}", 0.0, f"Centrifugal distortion, sixth order, of {s}"),
        Constant(f"gamma{i}", 0.0, f"Spin-rotation coupling of {s}"),
        Constant(f"lambda{i}", 0.0, f"Spin-spin coupling of {s}"),
        Constant(f"lambdaD{i}", 0.0, f"Spin-spin coupling of {s}, change with N"),
        Constant(f"Aso{i}", 0.0, f"Spin-orbit coupling of {s}", excited=-50.0 if i == 1 else None),
        Constant(f"o{i}", 0.0, f"Lambda doubling of {s} (Pi only), from triplets on"),
        Constant(f"p{i}", 0.0, f"Lambda doubling of {s} (Pi only), from doublets on"),
        Constant(f"q{i}", 0.0, f"Lambda doubling of {s} (Pi only)"),
    )


def _pair_constants(i, j):
    p, s = f"{i}{j}", f"states {i} and {j}"
    return (
        Constant(f"SO{p}", 0.0, f"Spin-orbit interaction of {s}: the largest matrix element",
                 excited=10.0 if p == "12" else None),
        Constant(f"LU{p}", 0.0, f"L-uncoupling of {s}, B <l+> (equal spin, Lambda differs by 1)",
                 excited=1.0 if p == "12" else None),
        Constant(f"W{p}", 0.0, f"Homogeneous interaction of {s} (equal spin and Lambda)"),
        Constant(f"WN{p}", 0.0, f"Homogeneous interaction of {s}, times N^2"),
    )


class LinearCoupled(BlockModel):
    """Linear molecule, interacting electronic states (model "linear-coupled")."""
    name = "linear-coupled"
    title = "Linear molecule, interacting electronic states"
    qn_names = ("State", "N", "e/f", "2J")
    spin_classes = ("Parity +", "Parity -")
    constants = (
        Constant("states", 1, "Number of electronic states, 1 to 3", excited=2, kind="count", lo=1, hi=3),
    ) + sum((_state_constants(i) for i in (1, 2, 3)), ()) + sum((_pair_constants(*p) for p in PAIRS), ()) + tuple(
        Constant(f"m{i}", 0.0, f"Transition dipole of state {i} in debye, parallel or perpendicular as Lambda asks",
                 kind="dipole") for i in (2, 3))

    def _key(self, c):
        key = []
        for i in range(1, self._count(c, "states") + 1):
            lam = self._count(c, f"Lambda{i}")
            key.append((self._count(c, f"mult{i}") - 1, lam, self._count(c, f"minus{i}") * (lam == 0)))
        if len({k[0] % 2 for k in key}) > 1:
            raise SimulationError("The states of one molecule have either all even or all odd multiplicities.")
        return tuple(key)

    def _key_of(self, levels):
        state, N, s, J2 = levels.qn.T
        return tuple(term_symbol(N[at], s[at], J2[at]) if at.any() else None
                     for at in (state == i for i in range(1, state.max() + 1))), int(J2.max() // 2)

    def _blocks(self, key, jmax):
        if 2 * jmax + 1 < max(k[0] for k in key):
            raise SimulationError("J max must be at least the largest S.")
        return [b[0] for b in _layout(key, jmax)]

    def _operators_of(self, key, jmax, b):
        J2, _, members, size = _layout(key, jmax)[b]
        out = {}

        def put(name, r, rows, c, cols, m):
            out.setdefault(name, np.zeros((size, size)))[r:r + len(rows), c:c + len(cols)] = m[np.ix_(rows, cols)]
        for i, rows, a in members:
            put(f"T{i + 1}", a, rows, a, rows, np.eye(rows.max() + 1))
            for name, m in zip(_PLAIN, _linear_operators(J2, *key[i])):
                put(f"{name}{i + 1}", a, rows, a, rows, m)
            for j, cols, k in members:
                if j > i:
                    for name, m in _couplings(J2, key[i], key[j]).items():
                        put(f"{name}{i + 1}{j + 1}", a, rows, k, cols, m)
                        put(f"{name}{i + 1}{j + 1}", k, cols, a, rows, m.T)
        return out

    def _references(self, c, key, jmax):
        """The levels of every state by itself."""
        plain = []
        for i, k in enumerate(key, 1):
            own = [c[self._names.index(f"{n}{i}")] for n in _PLAIN]
            try:
                plain.append(LinearMultiplet().levels(np.array([k[0] + 1, *k[1:], *own]), jmax))
            except ValueError:          # no levels up to J max
                plain.append(None)
        for J2, s, members, size in _layout(key, jmax):
            R, labels = np.zeros((size, size)), []
            for i, rows, a in members:
                lv = plain[i]
                start = lv.offset[J2 // 2]
                R[a:a + len(rows), a:a + len(rows)] = lv.vectors[J2 // 2][np.ix_(rows, rows)]
                labels.append(np.column_stack([np.full(len(rows), i + 1), lv.qn[start + rows]]))
            yield R, np.concatenate(labels)

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 3].max() // 2)

    def spin_class(self, levels):
        return ((levels.qn[:, 3] // 2) % 2) ^ (levels.qn[:, 2] < 0)

    def dipole(self, dipole, lower, upper):
        """(mu_a, mu_b, mu_c, m2, m3), the last two from the side with more states."""
        many = lower if lower[0] > 1 else upper
        i = self._names.index("m2")
        return tuple(dipole) + tuple(float(x) for x in many[i:i + 2])

    def operators(self, lower, b_lo, upper, b_up, dipole):
        kl, ku = self._known(lower), self._known(upper)
        out = []
        for k, q, m in _transition(*kl, b_lo, *ku, b_up):
            mu = dipole[q] if k == 0 else dipole[2 + k] if len(dipole) > 3 else 0.0
            if mu:
                out.append((mu, m, 0, 0, 0))
        return out

    def format_qn(self, qn):
        return f"[{qn[0]}] N={qn[1]}{'e' if qn[2] > 0 else 'f'} J={_half(int(qn[3]))}"
