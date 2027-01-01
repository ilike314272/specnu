"""Tetrahedral (Td) spherical tops, XY4: the ground state and an F2 fundamental (nu3 or nu4).

Rotational energy of the ground state, X = J(J+1):

    E = B X - D X^2 + H X^3 + Dt T4 + H4t X T4 + H6t T6

with the cubic operators T4 = O4/20 = Jx^4 + Jy^4 + Jz^4 - X(3X - 1)/5 and T6 = O6/1848
(specnu.models.tensorial). In the triply degenerate F2 vibrational state the same terms act on the
total angular momentum J, and the vibration adds

    - 2 (B zeta) J.l + etaJ X J.l + T_E sum_a L_aa J_aa + T_F sum_(a != b) L_ab J_ab

where l is the vibrational angular momentum (l = 1) and L_ab, J_ab are the symmetric traceless
rank-2 tensors built from l and J. The vibrational band origin is the band's Te.

Basis and blocks. The Hamiltonian is built in |v m> |J k> (m = -1, 0, 1 in the F2 state), the
projectors of the cube group pick out one component of each species C = A1, A2, E, F1, F2
(tensorial.COMPONENT), and each (J, C) is one block of size n_C. Only that one component is kept:
a level J C n stands for all d_C of its degenerate components. The nuclear-spin weights of the
session (classes A, E, F) are weights per level, as in the literature (CH4: 5, 2, 3), so they
already count the components; the partition function is sum g_C (2J+1) exp(-E/kT), and the line
strength of a level is that of its one component. With weights 1, 2, 3 every rotational state
counts once.

Transitions. The space-fixed dipole is of species A2; it connects C'' to C'' x A2
(A1 <-> A2, E <-> E, F1 <-> F2) with Delta J = 0, +-1. mu_b is the transition moment of one
component of the F2 fundamental, <v3=1, z|mu_z|0>; mu_a is the centrifugal-distortion dipole
theta of the pure rotational spectrum, mu_Z = theta sum_a lambda_Za {J_b, J_c} (a, b, c cyclic).
Both are computed from direction-cosine matrix elements, not taken from tables.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..core.blas import one_thread
from ..core.blocks import real_csr, strengths
from ..core.types import Levels
from . import tensorial as tn
from .asymmetric_top import _cg
from .base import Constant

#: raw operators and the factor of their constant: X, X^2, X^3, T4, X T4, T6, J.l, X J.l, TE, TF
_FACTOR = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -2.0, 1.0, 1.0, 1.0])
_N_OPS = len(_FACTOR)
_JL = 6
_SQ2 = np.sqrt(2.0)


# ---- bases and operator blocks -------------------------------------------------------------

class _Product:
    """T(g) = U_vib(g) x D(g) of the F2 state. The projectors need only sums over g, which are
    formed per vibrational component, so the 24 large matrices are never built."""

    def __init__(self, J):
        self.D = tn.rotation_matrices(J)
        self.U = tn.vibration_matrices()

    def __getitem__(self, g):
        return np.kron(self.U[g], self.D[g])

    def weighted(self, w):
        """sum_g w_g U(g) x D(g)."""
        n = self.D.shape[1]
        return np.einsum("g,gab,gij->aibj", w, self.U, self.D, optimize=True).reshape(3 * n, 3 * n)


def _tensor2(a):
    """Symmetric traceless rank-2 tensor {a_i, a_j}/2 - delta_ij a.a/3 of a vector operator."""
    sq = sum(x @ x for x in a)
    n = len(a[0])
    return [[(a[i] @ a[j] + a[j] @ a[i]) / 2 - (i == j) * sq / 3 for j in range(3)]
            for i in range(3)] if n else None


@lru_cache(4)          # large; only needed while a state is set up
def _full_ops(J, v):
    """The raw operators in the full basis (|J k>, or |m> x |J k> for v = 1); None if absent."""
    n = 2 * J + 1
    X = J * (J + 1.0)
    o4, o6 = tn.stevens(J)
    T4, T6 = o4 * tn.T4_SCALE, o6 * tn.T6_SCALE
    I = np.eye(n)
    rot = [X * I, X * X * I, X ** 3 * I, T4, X * T4, T6]
    if v == 0:
        return rot + [None] * 4
    I3 = np.eye(3)
    ops = [np.kron(I3, r) for r in rot]
    J3, l3 = tn.jmat(J), tn.spin_matrices(1)
    jl = sum(np.kron(l3[a], J3[a]) for a in range(3))
    Lt, Jt = _tensor2(l3), _tensor2(J3)
    te = sum(np.kron(Lt[a][a], Jt[a][a]) for a in range(3))
    tf = sum(np.kron(Lt[a][b], Jt[a][b]) for a in range(3) for b in range(3) if a != b)
    out = ops + [jl, X * jl, te, tf]
    for k in range(6, 10):
        if np.abs(out[k].imag).max() > 1e-9:
            raise RuntimeError("An F2-state operator came out complex.")
        out[k] = np.ascontiguousarray(out[k].real)
    return out


@lru_cache(512)
@one_thread()
def _state(J, v):
    """{C: (basis of the kept component, {component: basis}, [block matrix of every operator])}
    for every species present in J of vibrational state v (0 ground, 1 F2)."""
    T = tn.rotation_matrices(J) if v == 0 else _Product(J)
    ops = _full_ops(J, v)
    out = {}
    for C in range(5):
        keep = tn.COMPONENT[C]
        P = tn.projector(T, C, keep, keep)
        if np.trace(P) < 0.5:
            continue
        B = tn.adapted_basis(T, C, keep)
        bases = {keep: B}
        if tn.DIM[C] == 2:             # the other E component: the transfer operator keeps H
            other = 1 - keep
            bases[other] = tn.projector(T, C, other, keep) @ B
        blocks = [None if o is None else B.T @ o @ B for o in ops]
        blocks = [None if b is None else (b + b.T) / 2 for b in blocks]
        out[C] = (B, bases, blocks)
    return out


@lru_cache(2048)
def _lam(J, J2):
    """Direction cosines <J2 k'|lambda_q|J k> for q = -1, 0, 1, summed over M in the usual way:
    sqrt(2J+1) <J n 1 q|J2 n'> in the basis |n> = (-1)^n |k = -n> that is standard for N = -J."""
    k = np.arange(-J, J + 1)
    out = {}
    for q in (-1, 0, 1):
        M = np.zeros((2 * J2 + 1, 2 * J + 1))
        n = -k
        c = _cg(J, n, q, J2) if J + J2 > 0 else np.zeros(len(k))
        n2 = n + q
        ok = (np.abs(n2) <= J2) & (c != 0)
        k2 = -n2[ok]
        M[k2 + J2, k[ok] + J] = np.sqrt(2 * J + 1.0) * c[ok] * (-1.0) ** (n[ok] + n2[ok])
        out[q] = M
    return out


@lru_cache(2048)
def _amplitude(J, v, J2, v2):
    """<J2 v2|mu_Z|J v> in the full bases, for (v, J) <= (v2, J2), without the dipole constant."""
    lam = _lam(J, J2)
    if v == 0 and v2 == 1:                  # F2 fundamental: sum_q (-1)^q lambda_-q Q_q
        return np.vstack([(-1.0) ** m * lam[-m] for m in (-1, 0, 1)])
    if v == 0 and v2 == 0:                  # distortion dipole: sum_a lambda_a {J_b, J_c}
        cart = ((lam[-1] - lam[1]) / _SQ2, 1j * (lam[-1] + lam[1]) / _SQ2, lam[0].astype(complex))
        j1, j2 = tn.jmat(J), tn.jmat(J2)
        A = 0
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            r1 = j1[b] @ j1[c] + j1[c] @ j1[b]
            r2 = j2[b] @ j2[c] + j2[c] @ j2[b]
            A = A + (cart[a] @ r1 + r2 @ cart[a]) / 2
        re, im = A.real, A.imag                     # one of them is zero: drop the phase
        if min(np.abs(re).max(initial=0), np.abs(im).max(initial=0)) > 1e-9:
            raise RuntimeError("The distortion dipole has no common phase.")
        return im if np.abs(im).max(initial=0) > np.abs(re).max(initial=0) else re
    return None


@lru_cache(8192)
@one_thread()
def _block_dipole(Jl, Cl, vl, Ju, Cu, vu):
    """The dipole between the kept component of the lower block and the component of the upper
    block that an A2 operator carries it to, as a real CSR matrix (lower rows, upper columns)."""
    if (vl, Jl) <= (vu, Ju):
        A = _amplitude(Jl, vl, Ju, vu)              # <upper|mu|lower>
        A = None if A is None else A.T               # <lower|mu|upper>
    else:
        A = _amplitude(Ju, vu, Jl, vl)
    if A is None:
        return None
    Bl = _state(Jl, vl)[Cl][0]
    Bu = _state(Ju, vu)[Cu][1][tn.PARTNER[Cl]]
    m = Bl.T @ A @ Bu
    return real_csr(m)


# ---- the models ----------------------------------------------------------------------------

_SCALAR = (
    Constant("B", 5.2410, "Rotational constant B"),
    Constant("D", 1.11e-4, "Quartic centrifugal distortion D, times -J^2(J+1)^2"),
    Constant("H", 0.0, "Sextic centrifugal distortion H, times J^3(J+1)^3"),
    Constant("Dt", 0.0, "Quartic tensor constant, times T4 = Jx^4 + Jy^4 + Jz^4 - J^2(3J^2 - 1)/5"),
    Constant("H4t", 0.0, "Sextic tensor constant, times J(J+1) T4"),
    Constant("H6t", 0.0, "Sextic tensor constant, times T6 = O6/1848"),
)
_VIBRATION = (
    Constant("Bzeta", 0.0, "Coriolis constant B zeta of the F2 state; the levels move by "
             "-2 B zeta J.l", excited=0.288),
    Constant("etaJ", 0.0, "Coriolis distortion, times J(J+1) J.l"),
    Constant("T_E", 0.0, "Rank-2 vibration-rotation tensor, E part: sum_a L_aa J_aa"),
    Constant("T_F", 0.0, "Rank-2 vibration-rotation tensor, F2 part: sum_(a != b) L_ab J_ab"),
    Constant("F2 state", 0.0, "1 for the triply degenerate F2 vibrational state, 0 for the "
             "ground state", excited=1.0, kind="count", lo=0, hi=1),
)
_SPIN = Constant("2I", 1.0, "Twice the nuclear spin of the Y atoms (1 for H or F, 2 for D); "
                 "used by spin_weights_for", kind="count", lo=0, hi=20)


class SphericalTopF2:
    """Td spherical top in its ground state or in a triply degenerate F2 fundamental."""
    name = "spherical-top-f2"
    title = "Spherical top (Td), ground state and F2 fundamental"
    qn_names = ("J", "C", "n", "v")
    exact_labels = True
    spin_classes = ("A", "E", "F")
    # One component stands for each E and F level, so the weights carry the degeneracy d_C:
    # 1 : 2 : 3 is no spin statistics, and the default is CH4 (ligand spin 1/2).
    default_spin_weights = (5.0, 2.0, 3.0)
    constants = _SCALAR + _VIBRATION + (_SPIN,)
    #: operator of every constant (None for whole numbers)
    _ops = tuple(range(10)) + (None, None)
    _vib_index = 10

    # -- helpers
    def _vib(self, c):
        return int(round(c[self._vib_index])) if self._vib_index is not None else 0

    def _coefficients(self, c):
        out = np.zeros(_N_OPS)
        for k, op in enumerate(self._ops):
            if op is not None:
                out[op] = c[k] * _FACTOR[op]
        return out

    def spin_weights_for(self, constants):
        """Nuclear-spin weights (A, E, F) per level for the ligand spin of the constant 2I."""
        g = tn.spin_weights_td(int(round(constants[len(self.constants) - 1])))
        return np.array([g[0], g[2], g[3]], float)

    # -- the contract
    @one_thread()
    def levels(self, constants, jmax):
        """One block for every J and species C, with one component of each degenerate species."""
        c = np.asarray(constants, float)
        v = self._vib(c)
        w = self._coefficients(c)
        qn, energy, vectors = [], [], []
        for J in range(int(jmax) + 1):
            for C, (_, _, ops) in _state(J, v).items():
                H = sum(w[k] * o for k, o in enumerate(ops) if o is not None and w[k])
                n = ops[0].shape[0]
                if np.isscalar(H):
                    e, vec = np.zeros(n), np.eye(n)
                else:
                    e, vec = np.linalg.eigh(H)
                qn.append(np.column_stack([np.full(n, J), np.full(n, self._swap(C, v)),
                                           np.arange(1, n + 1),
                                           np.full(n, v)]))
                energy.append(e)
                vectors.append(vec)
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(qn[:, 0].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    @staticmethod
    def _swap(C, v):
        """The species label of a block from its Td species, and back (Oh models differ)."""
        return C

    def _blocks(self, levels):
        """(J, Td species, v) of every block."""
        first = levels.qn[levels.offset[:-1]]
        return first[:, 0], self._swap(first[:, 1], first[:, 3]), first[:, 3]

    def block_pairs(self, lower, upper):
        Jl, Cl, vl = self._blocks(lower)
        Ju, Cu, vu = self._blocks(upper)
        want = np.array(tn.TIMES_A2)
        out = []
        for a in range(len(Jl)):
            ok = ((np.abs(Ju - Jl[a]) <= 1) & (Ju + Jl[a] > 0) & (Cu == want[Cl[a]])
                  & ~((vu == 1) & (vl[a] == 1)))    # not within the F2 state
            out += [(a, int(b)) for b in np.flatnonzero(ok)]
        return out

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_b drives the F2 fundamental, mu_a the distortion-induced pure rotation."""
        Jl, Cl, vl = (int(x[b_lo]) for x in self._blocks(lower))
        Ju, Cu, vu = (int(x[b_up]) for x in self._blocks(upper))
        if Cu != tn.TIMES_A2[Cl] or abs(Ju - Jl) > 1 or (vl == 1 and vu == 1):
            return []
        mu = dipole[0] if vl == vu else dipole[1] if len(dipole) > 1 else 0.0
        if not mu:
            return []
        m = _block_dipole(Jl, Cl, vl, Ju, Cu, vu)
        return [] if m is None or not m.nnz else [(mu, m, 0, 0, 0)]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """dE/dc = <psi|O_c|psi> (Hellmann-Feynman; H is linear in the constants)."""
        index = np.asarray(index)
        out = np.zeros((len(index), len(self.constants)))
        blocks, where = np.searchsorted(levels.offset, index, side="right") - 1, self._blocks(levels)
        for b in np.unique(blocks):
            at = np.flatnonzero(blocks == b)
            J, C, v = (int(x[b]) for x in where)
            ops = _state(J, v)[C][2]
            vec = levels.vectors[b][:, index[at] - levels.offset[b]]
            for k, op in enumerate(self._ops):
                if op is not None and ops[op] is not None:
                    out[at, k] = _FACTOR[op] * np.einsum("ij,ik,kj->j", vec, ops[op], vec)
        return out

    def spin_class(self, levels):
        """0 for A1 and A2, 1 for E, 2 for F1 and F2."""
        return np.array([0, 0, 1, 2, 2])[levels.qn[:, 1]]

    def format_qn(self, qn):
        J, C, n = (int(x) for x in qn[:3])
        v = int(qn[3]) if len(qn) > 3 else 0
        return f"{J} {tn.SPECIES[C]} {n}" + (" (F2)" if v else "")

    def sublevel(self, levels):
        """R of every level of the F2 state, from <J.l> = (J(J+1) + 2 - R(R+1))/2, rounded;
        R = J-1, J, J+1 are the F+, F0, F- sublevels. -1 for ground-state levels."""
        out = np.full(len(levels), -1)
        for b, (J, C, v) in enumerate(zip(*(x.tolist() for x in self._blocks(levels)))):
            if v != 1:
                continue
            vec = levels.vectors[b]
            jl = np.einsum("ij,ik,kj->j", vec, _state(J, v)[C][2][_JL], vec)
            rr = J * (J + 1.0) + 2 - 2 * jl
            out[levels.offset[b]:levels.offset[b + 1]] = np.rint((-1 + np.sqrt(1 + 4 * rr)) / 2)
        return out


class SphericalTopGround(SphericalTopF2):
    """Td spherical top in its ground state: the pure rotational spectrum induced by
    centrifugal distortion (mu_a is the distortion dipole theta)."""
    name = "spherical-top"
    title = "Spherical top (Td), ground state"
    constants = _SCALAR + (_SPIN,)
    _ops = tuple(range(6)) + (None,)
    _vib_index = None


def s_reduced_constants(B, D=0.0, Dt=0.0, H=0.0, H4t=0.0):
    """The constants of the model "asymmetric-top-s" that give the same levels as these constants of a
    spherical top, {name: value}. Its a axis is a C4 (S4) axis of the cube. They follow from

        T4 = [35 Jz^4 - 30 X Jz^2 + 25 Jz^2 + 3 X^2 - 6 X]/20 + (J+^4 + J-^4)/8 .

    T6 has no such counterpart, because {Jz^2, J+^4 + J-^4} is not in the S reduction."""
    bc = B - 0.3 * Dt
    return {"A": bc + 1.25 * Dt, "B": bc, "C": bc,
            "DJ": D - 0.15 * Dt + 0.3 * H4t, "DJK": 1.5 * Dt - 1.25 * H4t, "DK": -1.75 * Dt, "d2": Dt / 8,
            "HJ": H + 0.15 * H4t, "HJK": -1.5 * H4t, "HKJ": 1.75 * H4t, "h2": H4t / 8}


def trigonal_constants(Dt):
    """First-order contributions of Dt T4 to the constants of a symmetric top whose axis is a C3 axis of
    the cube, {name: value}. The rest of T4, sqrt 2/6 [Jz, J+^3 + J-^3]_+ up to a phase, couples k with
    k +- 3 and has no place in "symmetric-top"."""
    return {"B": 0.2 * Dt, "A": (0.2 - 5 / 6) * Dt, "DJ": 0.1 * Dt, "DJK": -Dt, "DK": 7 / 6 * Dt}


__all__ = ["SphericalTopF2", "SphericalTopGround", "s_reduced_constants", "trigonal_constants"]
