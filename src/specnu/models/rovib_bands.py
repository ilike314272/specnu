"""Rovibrational bands with interacting vibrational states (polyads).

One side of a band (the lower or the upper "state" of the app) holds up to three vibrational
states, diagonalised together. Each state i has its own term value G_i and rotational constants; the
states interact through Fermi and Coriolis terms. Transitions connect every lower to every upper
state with the moment mu w_i(lower) w_j(upper) times a Herman-Wallis factor, so intensity borrowing
between mixed states follows from the eigenvectors.

`LinearPolyad`: linear molecules, vibrational angular momentum l_i = 0 (Sigma+), 1 (Pi), 2 (Delta).
With x = J(J+1) and y = x - l_i^2,

    <i|H|i>  = G_i + B_i y - D_i y^2 + H_i y^3  +- (q_i x + qJ_i x^2)/2      (+ for e, - for f, l_i = 1)
    <i|H|j>  = W_ij + WJ_ij x                                  Fermi,    l_i = l_j
    <i|H|j>  = X_ij sqrt(x - l(l+1)) (times sqrt 2 if l = 0)   Coriolis, l = min(l_i, l_j), |l_i - l_j| = 1

The Coriolis term is the l-uncoupling element <l+1|X (J- l+ + J+ l-)|l> between the parity-adapted
functions (|l> +- |-l>)/sqrt 2, so a Sigma+ state couples only to the e levels of a Pi state.

Blocks: one per J and e/f parity. Labels: the state with the largest share, J and e/f.
Transition moments: Delta l = 0 bands (parallel) use mu_a, Delta l = +-1 (perpendicular) mu_b;
the Hoenl-London factors come from the Clebsch-Gordan coefficients <J l; 1 Delta l|J' l'>. The
Herman-Wallis factor multiplies the amplitude:

    P and R lines (m = -J'' or J'' + 1):  1 + HW1 m + HW2 m^2
    Q lines:                              1 + HWQ J''(J''+1)

so a line strength scales with (1 + HW1 m + HW2 m^2)^2, the F factor of Herman and Wallis (1955).
The Herman-Wallis constants and the weights w_i are taken from the upper state of the band (the
lower state's w_i weight its own vibrational states).

`SymmetricTopPolyad`: symmetric tops with non-degenerate (A, l = 0) and degenerate (E, l = +-1)
vibrational states, in the basis |i; J k l> with signed k:

    <i k l|H|i k l>        = G_i + B_i x + (A_i - B_i) k^2 - DJ_i x^2 - DJK_i x k^2 - DK_i k^4 - 2 Azeta_i k l
    <i k+2 l+2|H|i k l>    = q_i/2 sqrt([x - k(k+1)][x - (k+1)(k+2)])         l-type doubling (q22), E
    <j k l|H|i k l>        = W_ij                                             Fermi, same type
    <e k+-1 +-1|H|a k 0>   = X_ae sqrt(x - k(k+-1))                           x-y Coriolis, A with E

Every term keeps g = k - l, and all of them are symmetric under (k, l) -> (-k, -l). The blocks are
therefore one per J and g > 0, one per J and g < 0 (the degenerate partners), and two per J for
g = 0: the sum and the difference of each function and its mirror image (p = +1, -1). Levels are
labelled by the state, J, k and l of the largest component (k >= 0 for g = 0) and p (0 if g != 0).
Parallel bands (same type, Delta k = Delta l = 0) use mu_a, perpendicular bands (A with E,
Delta k = Delta l = +-1) mu_b, with the Clebsch-Gordan coefficients of :mod:`.symmetric_top`.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.blas import one_thread
from ..core.blocks import real_csr, strengths
from ..core.types import Levels
from .base import Constant
from .angular import cg2
from .linear import _singlet_dipole

STATES = 3
_PAIRS = ((1, 2), (1, 3), (2, 3))


def _state_constants(i):
    e = {1: None, 2: 3.0, 3: None}[i]
    return (
        Constant(f"G{i}", 0.0 if i == 1 else 10.0 * (i - 1), f"Vibrational term value of state {i}",
                 excited=None if i == 1 else e),
        Constant(f"B{i}", 0.39, f"Rotational constant of state {i}", excited=0.387 if i == 1 else 0.385),
        Constant(f"D{i}", 0.0, f"Centrifugal distortion of state {i}"),
        Constant(f"H{i}", 0.0, f"Centrifugal distortion, sixth order, of state {i}"),
        Constant(f"l{i}", 0, f"Vibrational angular momentum l of state {i}: 0 (Sigma+), 1 (Pi), 2 (Delta)",
                 kind="count", lo=0, hi=2),
        Constant(f"q{i}", 0.0, f"l-type doubling of state {i} (Pi only): e and f split by q J(J+1)"),
        Constant(f"qJ{i}", 0.0, f"l-type doubling of state {i}, times J^2(J+1)^2"),
        Constant(f"w{i}", 1.0 if i == 1 else 0.0, f"Relative transition moment of state {i}", kind="dipole"),
    )


class LinearPolyad:
    """Linear molecule, interacting vibrational states (model "linear-polyad")."""
    name = "linear-polyad"
    title = "Linear molecule, interacting vibrational states"
    qn_names = ("State", "J", "e/f")
    exact_labels = False
    spin_classes = ("Parity +", "Parity -")
    constants = (
        Constant("states", 1, "Number of vibrational states, 1 to 3", excited=2, kind="count", lo=1, hi=3),
    ) + sum((_state_constants(i) for i in (1, 2, 3)), ()) + tuple(
        Constant(f"W{i}{j}", 0.0, f"Fermi interaction between states {i} and {j} (same l)",
                 excited=0.5 if (i, j) == (1, 2) else None) for i, j in _PAIRS
    ) + tuple(
        Constant(f"WJ{i}{j}", 0.0, f"Fermi interaction of states {i} and {j}, times J(J+1)") for i, j in _PAIRS
    ) + tuple(
        Constant(f"X{i}{j}", 0.0, f"Coriolis (l-uncoupling) interaction of states {i} and {j} (l differs by 1)")
        for i, j in _PAIRS
    ) + (
        Constant("HW1", 0.0, "Herman-Wallis coefficient of m in the P and R branches", kind="dipole"),
        Constant("HW2", 0.0, "Herman-Wallis coefficient of m^2 in the P and R branches", kind="dipole"),
        Constant("HWQ", 0.0, "Herman-Wallis coefficient of J(J+1) in the Q branch", kind="dipole"),
    )
    _names = [c.name for c in constants]

    def _at(self, name):
        return self._names.index(name)

    def _key(self, c):
        n = int(round(float(c[0])))
        return n, tuple(int(round(float(c[self._at(f"l{i}")]))) for i in range(1, n + 1))

    # ---- structure ------------------------------------------------------------------------------

    @staticmethod
    @lru_cache(256)
    def _layout(jmax, n, ls):
        """[(J, parity, [state indices 0..n-1])] of the non-empty blocks."""
        out = []
        for J in range(jmax + 1):
            for s in (1, -1):
                members = [i for i in range(n) if ls[i] <= J and (ls[i] > 0 or s == 1)]
                if members:
                    out.append((J, s, members))
        return out

    @lru_cache(1024)
    def _terms(self, jmax, n, ls, b):
        """{constant index: matrix} of block b."""
        J, s, members = self._layout(jmax, n, ls)[b]
        x = J * (J + 1.0)
        size = len(members)
        out = {}

        def put(name, r, c, v):
            k = self._at(name)
            m = out.setdefault(k, np.zeros((size, size)))
            m[r, c] += v
            if r != c:
                m[c, r] += v
        for r, i in enumerate(members):
            l = ls[i]
            y = x - l * l
            k = i + 1
            put(f"G{k}", r, r, 1.0)
            put(f"B{k}", r, r, y)
            put(f"D{k}", r, r, -y * y)
            put(f"H{k}", r, r, y ** 3)
            if l == 1:
                put(f"q{k}", r, r, s * x / 2)
                put(f"qJ{k}", r, r, s * x * x / 2)
        for r, i in enumerate(members):
            for c, j in enumerate(members):
                if j <= i:
                    continue
                name = f"{i + 1}{j + 1}"
                if ls[i] == ls[j]:
                    put(f"W{name}", r, c, 1.0)
                    put(f"WJ{name}", r, c, x)
                elif abs(ls[i] - ls[j]) == 1:
                    lo = min(ls[i], ls[j])
                    put(f"X{name}", r, c, sqrt(max(x - lo * (lo + 1), 0.0)) * (sqrt(2) if lo == 0 else 1))
        return out

    # ---- the model contract ------------------------------------------------------------------------

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        n, ls = self._key(c)
        layout = self._layout(int(jmax), n, ls)
        energy, vectors, qn = [], [], []
        for b, (J, s, members) in enumerate(layout):
            H = np.zeros((len(members), len(members)))
            for k, m in self._terms(int(jmax), n, ls, b).items():
                H += c[k] * m
            w, v = np.linalg.eigh(H)
            rows, cols = linear_sum_assignment(-v ** 2)
            state = np.empty(len(members), int)
            state[cols] = np.array(members)[rows] + 1
            v = v * np.where(v[rows[np.argsort(cols)], np.arange(len(w))] < 0, -1.0, 1.0)
            energy.append(w)
            vectors.append(v)
            qn.append(np.column_stack([state, np.full(len(w), J), np.full(len(w), s)]))
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(qn[:, 1].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 1].max())

    def spin_class(self, levels):
        """Parity (-1)^J for e levels, the opposite for f."""
        return (levels.qn[:, 1] % 2) ^ (levels.qn[:, 2] < 0)

    @staticmethod
    def _blocks(levels):
        first = levels.qn[levels.offset[:-1]]
        return first[:, 1], first[:, 2]

    def block_pairs(self, lower, upper):
        (Jl, _), (Ju, _) = self._blocks(lower), self._blocks(upper)
        return [(a, b) for a in range(len(Jl))
                for b in np.flatnonzero((np.abs(Ju - Jl[a]) <= 1) & (Ju + Jl[a] > 0)).tolist()]

    def dipole(self, dipole, lower, upper):
        """(mu_a, mu_b, 0, weights of the lower states, weights of the upper states, HW1, HW2, HWQ,
        number of states and l of each on both sides)."""
        w = [self._at(f"w{i}") for i in (1, 2, 3)]
        hw = [self._at(n) for n in ("HW1", "HW2", "HWQ")]
        nl, ll = self._key(lower)
        nu, lu = self._key(upper)
        pad = (0,) * STATES
        return (float(dipole[0]), float(dipole[1]), 0.0) + tuple(float(lower[i]) for i in w) \
            + tuple(float(upper[i]) for i in w) + tuple(float(upper[i]) for i in hw) \
            + (float(nl),) + tuple(float(x) for x in (ll + pad)[:STATES]) \
            + (float(nu),) + tuple(float(x) for x in (lu + pad)[:STATES])

    # No public operators(): the weights w_i and the Herman-Wallis constants multiply each other and
    # mu, which the linear scheme of the compiled batch path cannot represent. The line list is then
    # calculated with strengths(), which is exact.
    def _operators(self, lower, b_lo, upper, b_up, dipole):
        if len(dipole) < 20:
            raise ValueError("Call dipole() first: this model needs the states and their weights.")
        d = tuple(float(x) for x in dipole)
        wl, wu, hw = d[3:6], d[6:9], d[9:12]
        nl, nu = int(d[12]), int(d[16])
        ll, lu = tuple(int(x) for x in d[13:13 + nl]), tuple(int(x) for x in d[17:17 + nu])
        jl, ju = int(lower.qn[:, 1].max()), int(upper.qn[:, 1].max())
        par, perp = _polyad_dipole(jl, nl, ll, b_lo, ju, nu, lu, b_up, wl, wu, hw)
        return [(mu, m, 0, 0, 0) for mu, m in ((d[0], par), (d[1], perp)) if mu and m.nnz]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self._operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        index = np.asarray(index)
        lam = self._lambda_of(levels)
        n, ls = len(lam), lam
        jmax = int(levels.qn[:, 1].max())
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, "right") - 1
        for b in np.unique(block).tolist():
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            for k, m in self._terms(jmax, n, ls, b).items():
                out[at, k] = (v * (m @ v)).sum(0)
        return out

    @staticmethod
    def _lambda_of(levels):
        """l of every state: the lowest J at which the state appears, and whether it has f levels."""
        states = sorted(set(levels.qn[:, 0].tolist()))
        out = []
        for s in states:
            at = levels.qn[:, 0] == s
            out.append(int(levels.qn[at, 1].min()) if (levels.qn[at, 2] < 0).any() else 0)
        return tuple(out)

    def format_qn(self, qn):
        return f"[{qn[0]}] J={qn[1]}{'e' if qn[2] > 0 else 'f'}"


@lru_cache(8192)
def _polyad_dipole(jl, nl, ll, bl, ju, nu, lu, bu, wl, wu, hw):
    """(parallel, perpendicular) matrices between two blocks, rows lower."""
    J, s, lo = LinearPolyad._layout(jl, nl, ll)[bl]
    J2, s2, up = LinearPolyad._layout(ju, nu, lu)[bu]
    if J2 == J + 1:
        f = 1 + hw[0] * (J + 1) + hw[1] * (J + 1) ** 2
    elif J2 == J - 1:
        f = 1 - hw[0] * J + hw[1] * J * J
    else:
        f = 1 + hw[2] * J * (J + 1)
    out = [np.zeros((len(lo), len(up))) for _ in range(2)]
    for r, a in enumerate(lo):
        for c, b in enumerate(up):
            w = wl[a] * wu[b] * f
            if not w or abs(ll[a] - lu[b]) > 1:
                continue
            mats = _singlet_dipole(J, J2, ll[a], 0, lu[b], 0)
            i = 0 if s == 1 else 1
            k = 0 if s2 == 1 else 1
            kind = min(abs(ll[a] - lu[b]), 1)
            m = mats[kind].toarray()
            if i < m.shape[0] and k < m.shape[1]:
                out[kind][r, c] = w * m[i, k]
    return real_csr(out[0]), real_csr(out[1])

def _top_constants(i):
    return (
        Constant(f"G{i}", 0.0 if i == 1 else 10.0 * (i - 1), f"Vibrational term value of state {i}",
                 excited=None if i != 2 else 3.0),
        Constant(f"B{i}", 0.85, f"Rotational constant B of state {i}", excited=0.849 if i == 1 else 0.848),
        Constant(f"A{i}", 5.1, f"Rotational constant about the symmetry axis (C for an oblate top) of state {i}"),
        Constant(f"DJ{i}", 0.0, f"Quartic distortion D_J of state {i}"),
        Constant(f"DJK{i}", 0.0, f"Quartic distortion D_JK of state {i}"),
        Constant(f"DK{i}", 0.0, f"Quartic distortion D_K of state {i}"),
        Constant(f"E{i}", 0, f"1 if state {i} is degenerate (E, l = +-1), 0 if not (A)", kind="count", lo=0, hi=1),
        Constant(f"Azeta{i}", 0.0, f"Coriolis coupling A zeta of state {i} (E only): -2 A zeta k l"),
        Constant(f"q{i}", 0.0, f"l-type doubling q22 of state {i} (E only)"),
        Constant(f"w{i}", 1.0 if i == 1 else 0.0, f"Relative transition moment of state {i}", kind="dipole"),
    )


class SymmetricTopPolyad:
    """Symmetric top, interacting vibrational states (model "symmetric-top-polyad")."""
    name = "symmetric-top-polyad"
    title = "Symmetric top, interacting vibrational states"
    qn_names = ("State", "J", "k", "l", "p")
    exact_labels = False
    spin_classes = ()
    constants = (
        Constant("states", 1, "Number of vibrational states, 1 to 3", excited=2, kind="count", lo=1, hi=3),
    ) + sum((_top_constants(i) for i in (1, 2, 3)), ()) + tuple(
        Constant(f"W{i}{j}", 0.0, f"Fermi interaction of states {i} and {j} (same type)",
                 excited=0.5 if (i, j) == (1, 2) else None) for i, j in _PAIRS
    ) + tuple(
        Constant(f"X{i}{j}", 0.0, f"x-y Coriolis interaction of states {i} and {j} (one A, one E)")
        for i, j in _PAIRS
    )
    _names = [c.name for c in constants]

    def _at(self, name):
        return self._names.index(name)

    def _key(self, c):
        n = int(round(float(c[0])))
        return n, tuple(int(round(float(c[self._at(f"E{i}")]))) for i in range(1, n + 1))

    @staticmethod
    @lru_cache(512)
    def _raw(J, n, types):
        """The basis (i, k, l) of one J and {constant name: matrix} in it."""
        basis = [(i, k, l) for i in range(n) for k in range(-J, J + 1) for l in ((1, -1) if types[i] else (0,))]
        where = {b: r for r, b in enumerate(basis)}
        x = J * (J + 1.0)
        size = len(basis)
        out = {}

        def put(name, r, c, v):
            m = out.setdefault(name, np.zeros((size, size)))
            m[r, c] += v
            if r != c:
                m[c, r] += v
        for r, (i, k, l) in enumerate(basis):
            s = i + 1
            put(f"G{s}", r, r, 1.0)
            put(f"B{s}", r, r, x - k * k)
            put(f"A{s}", r, r, k * k)
            put(f"DJ{s}", r, r, -x * x)
            put(f"DJK{s}", r, r, -x * k * k)
            put(f"DK{s}", r, r, -k ** 4)
            if l:
                put(f"Azeta{s}", r, r, -2.0 * k * l)
                c = where.get((i, k + 2, l + 2))
                if c is not None:
                    put(f"q{s}", r, c, 0.5 * sqrt(max((x - k * (k + 1)) * (x - (k + 1) * (k + 2)), 0.0)))
            for j in range(i + 1, n):
                name = f"{i + 1}{j + 1}"
                if types[i] == types[j]:
                    c = where.get((j, k, l))
                    if c is not None:
                        put(f"W{name}", r, c, 1.0)
                elif l == 0:                      # i is A, j is E
                    for d in (1, -1):
                        c = where.get((j, k + d, d))
                        if c is not None:
                            put(f"X{name}", r, c, sqrt(max(x - k * (k + d), 0.0)))
                else:                             # i is E, j is A: the same element seen from j
                    c = where.get((j, k - l, 0))
                    if c is not None:
                        put(f"X{name}", r, c, sqrt(max(x - (k - l) * k, 0.0)))
        return basis, out

    @staticmethod
    @lru_cache(256)
    def _layout(jmax, n, types):
        """[(J, g, p, T, labels)]: T maps the raw basis of J to the functions of the block."""
        out = []
        for J in range(jmax + 1):
            basis, _ = SymmetricTopPolyad._raw(J, n, types)
            where = {b: r for r, b in enumerate(basis)}
            for g in range(-J - 1, J + 2):
                rows = [r for r, (i, k, l) in enumerate(basis) if k - l == g]
                if not rows:
                    continue
                if g:
                    T = np.zeros((len(basis), len(rows)))
                    T[rows, np.arange(len(rows))] = 1.0
                    labels = [(basis[r][0] + 1, J, basis[r][1], basis[r][2], 0) for r in rows]
                    out.append((J, g, 0, T, labels))
                    continue
                reps = [r for r in rows if basis[r][1] > 0 or (basis[r][1] == 0 and basis[r][2] >= 0)]
                for p in (1, -1):
                    cols, labels = [], []
                    for r in reps:
                        i, k, l = basis[r]
                        m = where[(i, -k, -l)]
                        v = np.zeros(len(basis))
                        v[r] += 1.0
                        v[m] += p
                        if np.any(v):
                            cols.append(v / np.linalg.norm(v))
                            labels.append((i + 1, J, k, l, p))
                    if cols:
                        out.append((J, 0, p, np.column_stack(cols), labels))
        return out

    @lru_cache(1024)
    def _terms(self, jmax, n, types, b):
        J, g, p, T, _ = self._layout(jmax, n, types)[b]
        _, raw = self._raw(J, n, types)
        return {self._at(name): T.T @ m @ T for name, m in raw.items()}

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        n, types = self._key(c)
        layout = self._layout(int(jmax), n, types)
        energy, vectors, qn = [], [], []
        for b, (J, g, p, T, labels) in enumerate(layout):
            H = np.zeros((T.shape[1], T.shape[1]))
            for k, m in self._terms(int(jmax), n, types, b).items():
                H += c[k] * m
            w, v = np.linalg.eigh(H)
            rows, cols = linear_sum_assignment(-v ** 2)
            lab = np.empty((len(w), 5), int)
            lab[cols] = np.array(labels)[rows]
            energy.append(w)
            vectors.append(v)
            qn.append(lab)
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(qn[:, 1].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 1].max())

    @staticmethod
    def _shape_of(levels):
        """(number of states, type of each) from the labels."""
        n = int(levels.qn[:, 0].max())
        return n, tuple(int((levels.qn[levels.qn[:, 0] == s, 3] != 0).any()) for s in range(1, n + 1))

    def _block_keys(self, levels):
        n, types = self._shape_of(levels)
        return [(J, g, p) for J, g, p, _, _ in self._layout(int(levels.qn[:, 1].max()), n, types)]

    def block_pairs(self, lower, upper):
        kl, ku = self._block_keys(lower), self._block_keys(upper)
        return [(a, b) for a, (J, g, p) in enumerate(kl) for b, (J2, g2, p2) in enumerate(ku)
                if g == g2 and abs(J2 - J) <= 1 and J + J2 > 0]

    def dipole(self, dipole, lower, upper):
        """(mu_a, mu_b, 0, weights of the lower states, of the upper states, n and types of both)."""
        w = [self._at(f"w{i}") for i in (1, 2, 3)]
        nl, tl = self._key(lower)
        nu, tu = self._key(upper)
        pad = (0,) * STATES
        return (float(dipole[0]), float(dipole[1]), 0.0) + tuple(float(lower[i]) for i in w) \
            + tuple(float(upper[i]) for i in w) + (float(nl),) + tuple(float(x) for x in (tl + pad)[:STATES]) \
            + (float(nu),) + tuple(float(x) for x in (tu + pad)[:STATES])

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Exact strengths; as for :class:`LinearPolyad` there is no operators() because the weights
        multiply each other."""
        if len(dipole) < 17:
            raise ValueError("Call dipole() first: this model needs the states and their weights.")
        d = tuple(float(x) for x in dipole)
        nl, nu = int(d[9]), int(d[13])
        tl, tu = tuple(int(x) for x in d[10:10 + nl]), tuple(int(x) for x in d[14:14 + nu])
        par, perp = _top_dipole(int(lower.qn[:, 1].max()), nl, tl, b_lo, int(upper.qn[:, 1].max()), nu, tu,
                                b_up, d[3:6], d[6:9])
        terms = [(mu, real_csr(m), 0, 0, 0) for mu, m in ((d[0], par), (d[1], perp)) if mu and np.any(m)]
        return strengths(terms, lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        index = np.asarray(index)
        n, types = self._shape_of(levels)
        jmax = int(levels.qn[:, 1].max())
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, "right") - 1
        for b in np.unique(block).tolist():
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            for k, m in self._terms(jmax, n, types, b).items():
                out[at, k] = (v * (m @ v)).sum(0)
        return out

    def format_qn(self, qn):
        s, J, k, l, p = (int(x) for x in qn[:5])
        tail = "" if not p else ("+" if p > 0 else "-")
        return f"[{s}] J={J} k={k}" + (f" l={l:+d}" if l else "") + tail


@lru_cache(8192)
def _top_dipole(jl, nl, tl, bl, ju, nu, tu, bu, wl, wu):
    """(parallel, perpendicular) dense matrices between two blocks, rows lower."""
    J, g, p, Tl, _ = SymmetricTopPolyad._layout(jl, nl, tl)[bl]
    J2, g2, p2, Tu, _ = SymmetricTopPolyad._layout(ju, nu, tu)[bu]
    lo, _ = SymmetricTopPolyad._raw(J, nl, tl)
    up, _ = SymmetricTopPolyad._raw(J2, nu, tu)
    where = {b: r for r, b in enumerate(up)}
    out = [np.zeros((len(lo), len(up))) for _ in range(2)]
    f = sqrt(2 * J + 1.0)
    for r, (a, k, l) in enumerate(lo):
        for b in range(nu):
            w = wl[a] * wu[b]
            if not w:
                continue
            if tl[a] == tu[b]:
                steps, kind = [(0, l)], 0
            elif l == 0:
                steps, kind = [(1, 1), (-1, -1)], 1
            else:
                steps, kind = [(-l, 0)], 1
            for q, l2 in steps:
                c = where.get((b, k + q, l2))
                if c is not None:
                    out[kind][r, c] += w * f * cg2(2 * J, 2 * k, 2, 2 * q, 2 * J2, 2 * (k + q))
    return Tl.T @ out[0] @ Tu, Tl.T @ out[1] @ Tu
