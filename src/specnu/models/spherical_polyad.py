"""Spherical tops (Td and Oh) with several interacting vibrational states, such as the
nu2(E)/nu4(F2) dyad of CH4.

State i has the species s_i = A1, A2, E, F1 or F2 and its own constants. Within a state, X = J(J+1),

    <i|H|i> = G + B X - D X^2 + H X^3 + Dt T4 + H4t X T4 + H6t T6                     all states
              - 2 Bzeta J.l + etaJ X J.l + T_E sum_a L_aa J_aa + T_F sum_(a != b) L_ab J_ab    F1, F2
              + T_E sum_s S_s (E) J_s (E) + T_3 S(A2) Q_xyz                                 E

with the operators of :mod:`.spherical_top`, so an F state has exactly the constants of that model. Two
states i and j are connected by

    <i|H|j> = (W + WJ X) delta                                        Fermi, the same species
              + X i sum_s V_s(F1) J_s                                 Coriolis, first order
              + ZE sum_s V_s(E) J_s(E) + ZF sum_s V_s(F2) J_s(F2)     second order

V_s(C) is the vibrational operator |i a><j b| coupled to component s of species C, with the coupling
coefficients of the cube group computed here. Each V_s has the norm sum_ab |<a|V_s|b>|^2 = 1, averaged
over s, and its first nonzero element is positive. A coupling whose species does not occur in
s_i x s_j has no effect. The rotational operators are

    J_s(F1) = J_x, J_y, J_z       J_s(F2) = (J_y J_z + J_z J_y)/sqrt 2, and cyclic
    J_s(E)  = (2 J_z^2 - J_x^2 - J_y^2)/sqrt 6, (J_x^2 - J_y^2)/sqrt 2
    Q_xyz   = J_x J_y J_z + J_z J_y J_x + cyclic (six terms, divided by 6)

The sign of a coupling constant is the relative phase of two states: reversing it changes no energy
unless three states couple in a ring.

Basis and blocks. As in :mod:`.spherical_top`, one component of every species C is kept, and each
(J, C) is one block that holds the functions of all states. The Hamiltonian is invariant under
time reversal, so with the phase i for the F components every matrix is real.

Labels: J, C, the rank n by energy within (J, C), and the vibrational state with the largest share.
States are attributed one to one, so each gets as many levels as it has without the couplings.

Transitions: from a single state to every state i with mu_Z = m_i sum_s lambda_Zs V_s, where V_s has the
species of the dipole (F2 in Td, F1u in Oh) and m_1 = mu_b. For an A1 ground state m_i is the moment
of one component, and the amplitudes of all states add, which gives the intensity borrowing.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.types import Levels
from . import tensorial as tn
from .base import Constant
from .spherical_top import _SPIN, _full_ops, _lam

A1, A2, E, F1, F2 = range(5)
_NONE = np.empty(0, np.int64)
_SQ2 = sqrt(2.0)
#: columns x, y, z of a vector in the basis m = -1, 0, 1, times i so that time reversal acts alike on all
_CART = 1j * np.array([[1 / _SQ2, 1j / _SQ2, 0], [0, 0, 1], [-1 / _SQ2, 1j / _SQ2, 0]])


# ---- vibrational operators -----------------------------------------------------------------

def _frame(s):
    """Columns: the real components of species s (as in tensorial.irreps) in the basis used here."""
    return _CART if s >= F1 else np.eye(tn.DIM[s], dtype=complex)


@lru_cache(128)
def coupling(a, b, c):
    """The matrices V_s, s over the components of species c, of |a><b| coupled to c: real, in the real
    components of a (rows) and b (columns). None if c does not occur in a x b."""
    G = tn.irreps()
    n = tn.DIM[a] * tn.DIM[b]
    T = np.einsum("gij,gkl->gikjl", G[a], G[b]).reshape(24, n, n)
    P = tn.DIM[c] / 24 * np.einsum("gs,gij->sij", G[c][:, :, 0], T)     # transfer from component 0
    if np.trace(P[0]) < 0.5:
        return None
    w, v = np.linalg.eigh((P[0] + P[0].T) / 2)
    seed = v[:, -1]
    V = np.array([p @ seed for p in P])
    V[np.abs(V) < 1e-14] = 0.0
    first = V[np.abs(V) > 1e-9][0]
    return (V * np.sign(first)).reshape(-1, tn.DIM[a], tn.DIM[b])


@lru_cache(64)
def _rotational(J, c):
    """J_s of species c = F1 (J itself), E, F2 (rank 2) or A2 (cubic), complex in |J k>."""
    x, y, z = tn.jmat(J)
    if c == F1:
        return x, y, z
    if c == E:
        return (2 * z @ z - x @ x - y @ y) / sqrt(6), (x @ x - y @ y) / _SQ2
    if c == F2:
        return tuple((p @ q + q @ p) / _SQ2 for p, q in ((y, z), (z, x), (x, y)))
    return (sum(p @ q @ r + r @ q @ p for p, q, r in ((x, y, z), (y, z, x), (z, x, y))) / 6,)


def _real(m, what):
    if np.abs(m.imag).max(initial=0) > 1e-9 * max(1.0, np.abs(m).max(initial=0)):
        raise RuntimeError(f"{what} came out complex.")
    return np.ascontiguousarray(m.real)


@lru_cache(256)
def _product(a, b, J, c, odd):
    """sum_s V_s x J_s(c) between the product bases of two states, times i if `odd` under time
    reversal; None if the species forbid it."""
    V = coupling(a, b, c)
    if V is None:
        return None
    U, W = _frame(a), _frame(b).conj().T
    m = sum(np.kron(U @ v @ W, r) for v, r in zip(V, _rotational(J, c)))
    return _real(1j * m if odd else m, "A coupling of two vibrational states")


# ---- symmetry-adapted bases ----------------------------------------------------------------

class _Rep:
    """U(g) x D(g); only sums over the group are formed."""

    def __init__(self, s, J):
        U = tn.irreps()[s]
        F = _frame(s)
        self.U, self.D = F @ U @ F.conj().T, tn.rotation_matrices(J)

    def weighted(self, w):
        n = self.U.shape[1] * self.D.shape[1]
        return np.einsum("g,gab,gij->aibj", w, self.U, self.D, optimize=True).reshape(n, n)


@lru_cache(1024)
@one_thread()
def _adapted(s, J):
    """{C: {component: basis}} of a state of species s, the kept component first."""
    T, out = _Rep(s, J), {}
    for C in range(5):
        keep = tn.COMPONENT[C]
        G = tn.irreps()[C][:, keep, keep]
        if tn.DIM[C] * abs(np.einsum("g,gaa,gii->", G, T.U, T.D)) / 24 < 0.5:
            continue
        B = tn.adapted_basis(T, C, keep)
        out[C] = {keep: B}
        if C == E:
            out[C][1 - keep] = tn.projector(T, C, 1 - keep, keep) @ B
    return out


@lru_cache(4)
def _diagonal(s, J):
    """{name: matrix} of the constants of one state in its product basis."""
    names = ("B", "D", "H", "Dt", "H4t", "H6t")
    one = np.eye(tn.DIM[s])
    out = {"G": np.eye(tn.DIM[s] * (2 * J + 1))}
    for name, o in zip(names, _full_ops(J, 0)):
        out[name] = np.kron(one, o) * (-1.0 if name == "D" else 1.0)
    if s >= F1:
        for name, f, o in zip(("Bzeta", "etaJ", "T_E", "T_F"), (-2.0, 1.0, 1.0, 1.0), _full_ops(J, 1)[6:]):
            out[name] = f * o
    if s == E:
        out["T_E"] = _product(E, E, J, E, False)
        out["T_3"] = _product(E, E, J, A2, True)
    return out


def _pair(a, b, J):
    """{name: matrix} of the couplings of two states."""
    X = J * (J + 1.0)
    out = {}
    if a == b:
        out["W"] = np.eye(tn.DIM[a] * (2 * J + 1))
        out["WJ"] = X * out["W"]
    for name, c, odd in (("X", F1, True), ("ZE", E, False), ("ZF", F2, False)):
        m = _product(a, b, J, c, odd)
        if m is not None:
            out[name] = m
    return out


@lru_cache(2048)
@one_thread()
def _reduced(a, J):
    """{C: {name: matrix}} of the constants of one state."""
    ops = _diagonal(a, J)
    return {C: {k: (m + m.T) / 2 for k, m in ((k, B.T @ o @ B) for k, o in ops.items())}
            for C, B in ((C, next(iter(bases.values()))) for C, bases in _adapted(a, J).items())}


@lru_cache(4096)
@one_thread()
def _reduced_pair(a, b, J):
    """{C: {name: matrix}} of the couplings of two states."""
    left, right, ops = _adapted(a, J), _adapted(b, J), _pair(a, b, J)
    return {C: {k: next(iter(left[C].values())).T @ o @ next(iter(right[C].values())) for k, o in ops.items()}
            for C in left if C in right}


@lru_cache(512)
def _layout(states, jmax):
    """[(J, C, [(state, size)])] of the blocks."""
    out = []
    for J in range(jmax + 1):
        sizes = [{C: next(iter(b.values())).shape[1] for C, b in _adapted(s, J).items()} for s in states]
        for C in range(5):
            members = [(i, z[C]) for i, z in enumerate(sizes) if C in z]
            if members:
                out.append((J, C, members))
    return tuple(out)


@lru_cache(8192)
def _block(states, J, C, members):
    """(size, positions in the matrix, {constant name: elements there}) of one block."""
    at = np.cumsum([0] + [n for _, n in members])
    size = int(at[-1])
    ops = {}

    def put(name, r, c, m):
        full = ops.setdefault(name, np.zeros((size, size)))
        full[at[r]:at[r + 1], at[c]:at[c + 1]] = m
        full[at[c]:at[c + 1], at[r]:at[r + 1]] = m.T
    for r, (i, _) in enumerate(members):
        for name, m in _reduced(states[i], J)[C].items():
            put(f"{name}{i + 1}", r, r, m)
        for c, (j, _) in enumerate(members[r + 1:], r + 1):
            for name, m in _reduced_pair(states[i], states[j], J)[C].items():
                put(f"{name}{i + 1}{j + 1}", r, c, m)
    used = np.zeros(size * size, bool)
    for name, m in ops.items():
        m[np.abs(m) < 1e-13 * max(1.0, np.abs(m).max())] = 0.0
        used |= m.ravel() != 0
    where = np.flatnonzero(used)
    return size, where, {k: m.ravel()[where] for k, m in ops.items()}


@lru_cache(8192)
@one_thread()
def _dipole(vector, sl, Jl, Cl, su, Ju, Cu):
    """sum_s lambda_Zs V_s between the kept component of a lower block and the component of the upper
    block that it reaches; rows lower, columns upper. None if the species forbid it."""
    V = coupling(su, sl, vector)
    if V is None:
        return None
    lam = _lam(Jl, Ju)
    cart = ((lam[-1] - lam[1]) / _SQ2, 1j * (lam[-1] + lam[1]) / _SQ2, lam[0].astype(complex))
    U, W = _frame(su), _frame(sl).conj().T
    full = sum(np.kron(U @ v @ W, r) for v, r in zip(V, cart))
    # time reversal leaves one phase for the whole block: 1 or i, depending on Delta J
    full = _real(full if np.abs(full.real).max() > np.abs(full.imag).max() else -1j * full, "The dipole")
    keep = tn.COMPONENT[Cl]
    other = tn.PARTNER[Cl] if vector == F2 else keep
    return _adapted(sl, Jl)[Cl][keep].T @ full.T @ _adapted(su, Ju)[Cu][other]


# ---- the model -----------------------------------------------------------------------------

_STATE = (
    ("sym", 0.0, "Species of state {}: 0 = A1, 1 = A2, 2 = E, 3 = F1, 4 = F2"),
    ("G", 0.0, "Vibrational term value of state {}"),
    ("B", 5.2410, "Rotational constant B of state {}"),
    ("D", 1.11e-4, "Quartic distortion D of state {}, times -J^2(J+1)^2"),
    ("H", 0.0, "Sextic distortion H of state {}, times J^3(J+1)^3"),
    ("Dt", 0.0, "Quartic tensor constant of state {}, times T4"),
    ("H4t", 0.0, "Sextic tensor constant of state {}, times J(J+1) T4"),
    ("H6t", 0.0, "Sextic tensor constant of state {}, times T6"),
    ("Bzeta", 0.0, "Coriolis constant B zeta of state {} (F1 and F2): -2 B zeta J.l"),
    ("etaJ", 0.0, "Coriolis distortion of state {} (F1 and F2), times J(J+1) J.l"),
    ("T_E", 0.0, "Rank-2 tensor of state {} (E, F1 and F2), E part"),
    ("T_F", 0.0, "Rank-2 tensor of state {} (F1 and F2), F2 part"),
    ("T_3", 0.0, "Cubic term of state {} (E only), species A2"),
)
_PAIR = (
    ("W", "Fermi interaction of states {} and {} (same species)"),
    ("WJ", "Fermi interaction of states {} and {}, times J(J+1)"),
    ("X", "First-order Coriolis interaction of states {} and {}"),
    ("ZE", "Second-order interaction of states {} and {}, E tensor"),
    ("ZF", "Second-order interaction of states {} and {}, F2 tensor"),
)


def _polyad_constants(count, scale, excited):
    """The constants for up to `count` states. `excited` gives the defaults of the upper polyad."""
    default = {"B": 5.2410 * scale, "D": 1.11e-4 if scale == 1 else 0.0, "Dt": 0.0 if scale == 1 else 1e-8}

    def make(name, text, value=0.0, **kw):
        return Constant(name, value, text, excited=excited.get(name), **kw)
    out = [make("states", f"Number of vibrational states, 1 to {count}", 1, kind="count", lo=1, hi=count)]
    for i in range(1, count + 1):
        out += [make(f"{n}{i}", h.format(i), default.get(n, v),
                     **({"kind": "count", "lo": 0, "hi": 4} if n == "sym" else {})) for n, v, h in _STATE]
    for i in range(1, count + 1):
        for j in range(i + 1, count + 1):
            out += [make(f"{n}{i}{j}", h.format(i, j)) for n, h in _PAIR]
    out += [make(f"m{i}", f"Transition moment of state {i} in debye (that of state 1 is mu_b)", kind="dipole")
            for i in range(2, count + 1)]
    return tuple(out) + (_SPIN,)


class SphericalTopPolyad:
    """Spherical top, interacting vibrational states (model "spherical-top-polyad").

    `SphericalTopPolyad(n, name)` makes a version for up to n <= 9 states, for example 9 for the
    pentad of CH4; register it with specnu.register_model."""
    name = "spherical-top-polyad"
    title = "Spherical top (Td), interacting vibrational states"
    qn_names = ("J", "C", "n", "State")
    exact_labels = False
    spin_classes = ("A", "E", "F")
    default_spin_weights = (5.0, 2.0, 3.0)
    _vector, _scale = F2, 1.0
    #: a dyad like nu4 and nu2 of CH4, counted from nu4. X12 is illustrative, not a measured value
    _excited = {"states": 2, "sym1": 4, "sym2": 2, "G2": 222.6, "Bzeta1": 2.33, "X12": 8.0}

    def __init__(self, count=4, name=None):
        if not 1 <= count <= 9:
            raise ValueError("This model takes 1 to 9 vibrational states.")
        self.count = count
        if name:
            self.name = name
        self.constants = _polyad_constants(count, self._scale, self._excited)
        self._names = [c.name for c in self.constants]
        self.groups = {f"{n}{i}": f"State {i}" for i in range(1, count + 1) for n, _, _ in _STATE} \
            | {f"m{i}": "Transition moments" for i in range(2, count + 1)}

    # -- helpers
    def _states(self, c):
        n = int(round(float(c[0])))
        return tuple(int(round(float(c[self._names.index(f"sym{i}")]))) for i in range(1, n + 1))

    @staticmethod
    def _states_of(levels):
        """The species of every state: at J = 0 a state has one level, of its own species."""
        at = levels.J == 0
        return tuple(int(C) for _, C in sorted(zip(levels.qn[at, 3].tolist(), levels.qn[at, 1].tolist())))

    def spin_weights_for(self, constants):
        """Nuclear-spin weights of the spin classes for the ligand spin of the constant 2I."""
        g = tn.spin_weights_td(int(round(constants[self._names.index("2I")])))
        return np.array([g[0], g[2], g[3]], float)

    # -- the contract
    @one_thread()
    def levels(self, constants, jmax):
        """One block for every J and species C, with one component of each degenerate species."""
        c = np.asarray(constants, float)
        states = self._states(c)
        value = dict(zip(self._names, c.tolist()))
        layout = _layout(states, int(jmax))
        jobs = []
        for J, C, members in layout:
            size, at, ops = _block(states, J, C, tuple(members))
            H = np.zeros(len(at))
            for name, m in ops.items():
                if value[name]:
                    H += value[name] * m
            jobs.append((size, at, H, _NONE, np.empty((0, 0))))
        qn, energy, vectors = [], [], []
        for (J, C, members), (e, v, _) in zip(layout, solve_blocks(jobs)):
            order = np.argsort(e, kind="stable")
            e, v = e[order], v[:, order]
            n = len(e)
            qn.append(np.column_stack([np.full(n, J), np.full(n, C), np.arange(1, n + 1),
                                       _dominant(v, members)]))
            energy.append(e), vectors.append(v)
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(qn[:, 0].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    @staticmethod
    def _blocks(levels):
        first = levels.qn[levels.offset[:-1]]
        return first[:, 0], first[:, 1]

    def block_pairs(self, lower, upper):
        (Jl, Cl), (Ju, Cu) = self._blocks(lower), self._blocks(upper)
        want = np.array(tn.TIMES_A2) if self._vector == F2 else np.arange(5)
        return [(a, b) for a in range(len(Jl))
                for b in np.flatnonzero((np.abs(Ju - Jl[a]) <= 1) & (Ju + Jl[a] > 0) & (Cu == want[Cl[a]])).tolist()]

    def dipole(self, dipole, lower, upper):
        """(mu_b, m_2, m_3, ...): the moments of the upper states."""
        return (float(dipole[1]),) + tuple(float(upper[self._names.index(f"m{i}")])
                                           for i in range(2, self.count + 1))

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """Each upper state adds its own amplitude. Only a lower side with one state has a spectrum."""
        sl, su = self._states_of(lower), self._states_of(upper)
        (Jl, Cl), (Ju, Cu) = ([int(x[b]) for x in self._blocks(k)] for k, b in ((lower, b_lo), (upper, b_up)))
        if len(sl) > 1:
            return []
        out, col = [], 0
        for i, s in enumerate(su):
            bases = _adapted(s, Ju).get(Cu)
            if bases is None:
                continue
            mu = dipole[i]
            m = _sparse_dipole(self._vector, sl[0], Jl, Cl, s, Ju, Cu) if mu else None
            if m is not None and m.nnz:
                out.append((mu, m, 0, col, 0))
            col += next(iter(bases.values())).shape[1]
        return out

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """dE/dc = <psi|O_c|psi> (Hellmann-Feynman; H is linear in the constants)."""
        index = np.asarray(index)
        states = self._states_of(levels)
        layout = _layout(states, int(levels.J.max()))
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, side="right") - 1
        for b in np.unique(block).tolist():
            rows = np.flatnonzero(block == b)
            J, C, members = layout[b]
            size, at, ops = _block(states, J, C, tuple(members))
            v = levels.vectors[b][:, index[rows] - levels.offset[b]]
            d = v[at // size] * v[at % size]
            for name, m in ops.items():
                out[rows, self._names.index(name)] = m @ d
        return out

    def spin_class(self, levels):
        """0 for A1 and A2, 1 for E, 2 for F1 and F2."""
        return np.array([0, 0, 1, 2, 2])[levels.qn[:, 1]]

    def shares(self, levels):
        """The share of every vibrational state in every level, shape (levels, states)."""
        states = self._states_of(levels)
        out = np.zeros((len(levels), len(states)))
        for b, (_, _, members) in enumerate(_layout(states, int(levels.J.max()))):
            at = 0
            for i, n in members:
                out[levels.offset[b]:levels.offset[b + 1], i] = (levels.vectors[b][at:at + n] ** 2).sum(0)
                at += n
        return out

    def format_qn(self, qn):
        J, C, n, state = (int(x) for x in qn[:4])
        return f"{J} {tn.SPECIES[C]} {n} [{state}]"


@lru_cache(8192)
def _sparse_dipole(*key):
    m = _dipole(*key)
    return None if m is None else real_csr(m)


def _dominant(v, members):
    """The state (from 1) of every column: the largest total share, one to one."""
    sizes = [n for _, n in members]
    names = np.array([i + 1 for i, _ in members])
    if len(sizes) == 1:
        return np.full(sizes[0], names[0])
    share = np.add.reduceat(v * v, np.cumsum([0] + sizes[:-1]), axis=0)
    best = share.argmax(0)
    if (np.bincount(best, minlength=len(sizes)) != sizes).any():
        rows, cols = linear_sum_assignment(-np.repeat(share, sizes, axis=0))
        best[cols] = np.repeat(np.arange(len(sizes)), sizes)[rows]
    return names[best]


class SphericalTopOhPolyad(SphericalTopPolyad):
    """The same for octahedral molecules. All states of a polyad have one parity (the rotational
    functions are gerade, so g and u states never interact); the dipole joins g and u levels of the
    same species C."""
    name = "spherical-top-oh-polyad"
    title = "Spherical top (Oh), interacting vibrational states"
    spin_classes = ("A1", "A2", "E", "F")
    default_spin_weights = (2.0, 10.0, 8.0, 6.0)
    _vector, _scale = F1, 0.0911 / 5.2410
    _excited = {"states": 2, "sym1": 3, "sym2": 4, "G2": 20.0, "Bzeta1": 0.063, "X12": 0.1}

    def spin_weights_for(self, constants):
        return np.array(tn.spin_weights_oh(int(round(constants[self._names.index("2I")])))[:4], float)

    def spin_class(self, levels):
        """0 for A1, 1 for A2, 2 for E, 3 for F1 and F2."""
        return np.minimum(levels.qn[:, 1], 3)


__all__ = ["SphericalTopOhPolyad", "SphericalTopPolyad", "coupling"]
