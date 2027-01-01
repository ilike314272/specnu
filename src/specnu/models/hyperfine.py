"""Hyperfine structure from up to three nuclei, for asymmetric tops and linear molecules.

Coupling scheme (sequential): F1 = J + I1, F2 = F1 + I2, F = F2 + I3. Every nucleus n can have

    electric quadrupole   H_Q(n)  = T^2(field gradient at n) . T^2(Q_n)
                          chi_aa, chi_bb - chi_cc and chi_ab (eQq for a linear molecule)
    nuclear spin-rotation H_SR(n) = sum_g C_gg(n) I_n,g J_g          (C for a linear molecule)

and every pair the scalar spin-spin coupling J_ij I_i . I_j. The Hamiltonian is the rotational one
plus these terms, built as a full matrix in the coupled basis |J tau; F1 F2 F> for each F. Matrix
elements come from the reduced matrix elements of each operator and Racah algebra:

    <j1' j2; J|T^k(1).U^k(2)|j1 j2; J> = (-1)^(j1+j2+J) {J j2 j1'; k j1 j2} <j1'||T||j1> <j2||U||j2>
    <j1' j2; J'||T^k(1)||j1 j2; J> = (-1)^(j1'+j2+J+k) [J,J']^(1/2) {j1' J' j2; J j1 k} <j1'||T||j1>
    <j1 j2'; J'||U^k(2)||j1 j2; J> = (-1)^(j1+j2+J'+k) [J,J']^(1/2) {j2' J' j1; J j2 k} <j2'||U||j2>

(Zare eqs. 5.72-5.74), applied level by level through the F_i. The quadrupole also couples J to
J +- 1 and J +- 2; those elements are included unless the model is made with ``cross_j=False``,
which gives the usual first-order treatment within each J. Spin-rotation is kept within J.

Blocks: one per F and per parity of Kc, which every term conserves (chi_ab too: it is symmetric under
the C2 rotation about c). Levels are labelled J, Ka, Kc, F1, F2, F by the largest overlap with the
states without hyperfine structure, one label per level. ``Levels.J`` holds F, so the partition
function counts 2F + 1 states for each level, and the band keeps its total intensity.

Line strengths: S = |<upper||mu||lower>|^2 with the reduced matrix element carried through the
coupling levels; the F components of one rotational line add up to (2I1+1)(2I2+1)(2I3+1) S(J'<-J).
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment

from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.simulate import SimulationError
from ..core.types import Levels
from .angular import (cg2, quadrupole_reduced, rotor_tensor, sixj2, spin_reduced,
                      tensor_components)
from .asymmetric_top import QUARTIC, SEXTIC, _dipole, _job, _wang
from .base import Constant

NUCLEI = 3


def _sign(x2):
    """(-1)^(x2/2) for an even whole number x2."""
    return -1.0 if (x2 // 2) % 2 else 1.0


# ---- rotational parts -------------------------------------------------------------------------

class _AsymmetricRotor:
    """Watson A-reduced asymmetric top (I^r) in the Wang basis of :mod:`.asymmetric_top`."""
    key = "asymmetric"
    n_constants = 15

    @staticmethod
    @lru_cache(512)
    def info(J):
        """(U, Kc parity of every Wang function, [(start, stop, ranks) of each Wang block]).
        U is dense and maps Wang functions to signed K: v_K = U v_wang."""
        *_, U, ranks = _wang(J)
        blocks, start = [], 0
        for parity in (0, 1):
            for sign in (1, -1):
                K = np.arange(parity if parity or sign > 0 else 2, J + 1, 2)
                if len(K):
                    blocks.append((start, start + len(K), ranks[len(blocks)]))
                    start += len(K)
        sigma = np.empty(2 * J + 1, int)
        for a, b, r in blocks:
            sigma[a:b] = ((2 * J - int(r[0]) + 1) // 2) % 2       # Kc of the rank
        return U.toarray(), sigma, blocks

    @staticmethod
    @lru_cache(512)
    def ops(J):
        """H in the Wang basis of J for each constant set to 1 alone, shape (15, n, n)."""
        n = 2 * J + 1
        out = np.zeros((15, n, n))
        for k in range(15):
            c = np.zeros(15)
            c[k] = 1.0
            _, at, values, _, _ = _job(J, c)
            L = np.bincount(at, values, n * n).reshape(n, n)
            out[k] = L + L.T - np.diag(np.diag(L))
        return out

    def sigma(self, J):
        return self.info(J)[1]

    def reference(self, J, c):
        """Eigenvectors (columns, Wang basis) of the rotor without hyperfine structure and their
        (Ka, Kc) labels."""
        H = np.tensordot(c[:15], self.ops(J), 1)
        n = 2 * J + 1
        V, labels = np.zeros((n, n)), np.zeros((n, 2), int)
        for a, b, ranks in self.info(J)[2]:
            e, v = np.linalg.eigh(H[a:b, a:b])
            order = np.argsort(e, kind="stable")
            V[a:b, a:b] = v[:, order]
            r = np.asarray(ranks)
            labels[a:b] = np.column_stack([(r + 1) // 2, (2 * J - r + 1) // 2])
        return V, labels

    @staticmethod
    @lru_cache(4096)
    def tensor(J2, J, k, comps):
        """<J2||T^k||J> in the Wang bases, rows J2 (bra)."""
        U2, U = _AsymmetricRotor.info(J2)[0], _AsymmetricRotor.info(J)[0]
        return U2.T @ rotor_tensor(J, J2, k, dict(comps)) @ U

    def squares(self, J):
        """J_a^2, J_b^2, J_c^2 in the Wang basis."""
        return self.ops(J)[:3]

    @staticmethod
    @lru_cache(4096)
    def dipole(J, J2):
        """(a, b, c) dipole matrices, rows J (lower), columns J2 (upper), Wang bases; c without
        its factor i."""
        U, U2 = _AsymmetricRotor.info(J)[0], _AsymmetricRotor.info(J2)[0]
        return tuple(U.T @ (m.toarray() @ U2) for m in _dipole(J, J2))


class _LinearRotor:
    """Closed-shell linear molecule: one function |J, K = 0> per J."""
    key = "linear"
    n_constants = 3

    @staticmethod
    def sigma(J):
        return np.array([J % 2])

    @staticmethod
    def ops(J):
        x = J * (J + 1.0)
        return np.array([[[x]], [[-x * x]], [[x ** 3]]])

    @staticmethod
    def reference(J, c):
        return np.ones((1, 1)), np.array([[0, J]])

    @staticmethod
    @lru_cache(4096)
    def tensor(J2, J, k, comps):
        return rotor_tensor(J, J2, k, {q: t for q, t in comps if q == 0}, [0], [0])

    @staticmethod
    def squares(J):
        x = J * (J + 1.0)
        return np.array([[[0.0]], [[x / 2]], [[x / 2]]])

    @staticmethod
    @lru_cache(4096)
    def dipole(J, J2):
        a = np.array([[sqrt(2 * J + 1.0) * cg2(2 * J, 0, 2, 0, 2 * J2, 0)]])
        return a, np.zeros((1, 1)), np.zeros((1, 1))


ROTORS = {"asymmetric": _AsymmetricRotor(), "linear": _LinearRotor()}


# ---- coupled basis ------------------------------------------------------------------------------

def _chains(J, spins):
    """All (2F1, 2F2, ...) reachable from J with the given doubled spins."""
    out = [()]
    last = [2 * J]
    for I2 in spins:
        new, new_last = [], []
        for chain, F in zip(out, last):
            for G in range(abs(F - I2), F + I2 + 1, 2):
                new.append(chain + (G,))
                new_last.append(G)
        out, last = new, new_last
    return out


def _rot_nucleus(n, k2, bra, ket, spins):
    """Recoupling factor of T^k(rotation) . U^k(nucleus n) between chains (2J, 2F1, ...)."""
    if bra[n:] != ket[n:]:
        return 0.0
    I = spins[n - 1]
    f = _sign(ket[n - 1] + I + ket[n]) * sixj2(ket[n], I, bra[n - 1], k2, ket[n - 1], I)
    for m in range(n - 1, 0, -1):
        if not f:
            return 0.0
        Im = spins[m - 1]
        f *= _sign(bra[m - 1] + Im + ket[m] + k2) * sqrt((ket[m] + 1.0) * (bra[m] + 1)) \
            * sixj2(bra[m - 1], bra[m], Im, ket[m], ket[m - 1], k2)
    return f


def _spin_spin(i, j, bra, ket, spins):
    """Recoupling factor of I_i . I_j (i < j) between chains (2J, 2F1, ...), with the reduced
    matrix elements of both spins."""
    if bra[j:] != ket[j:] or bra[:i] != ket[:i]:
        return 0.0
    Ii, Ij = spins[i - 1], spins[j - 1]
    f = _sign(ket[i - 1] + Ii + bra[i] + 2) * sqrt((ket[i] + 1.0) * (bra[i] + 1)) \
        * sixj2(Ii, bra[i], ket[i - 1], ket[i], Ii, 2) * spin_reduced(Ii)
    for m in range(i + 1, j):
        Im = spins[m - 1]
        f *= _sign(bra[m - 1] + Im + ket[m] + 2) * sqrt((ket[m] + 1.0) * (bra[m] + 1)) \
            * sixj2(bra[m - 1], bra[m], Im, ket[m], ket[m - 1], 2)
    f *= _sign(ket[j - 1] + Ij + ket[j]) * sixj2(ket[j], Ij, bra[j - 1], 2, ket[j - 1], Ij) \
        * spin_reduced(Ij)
    return f


def _dipole_factor(upper, lower, spins):
    """Recoupling factor of a rotational vector operator from the rotation to F."""
    f = 1.0
    for m in range(len(spins), 0, -1):
        Im = spins[m - 1]
        f *= _sign(upper[m - 1] + Im + lower[m] + 2) * sqrt((lower[m] + 1.0) * (upper[m] + 1)) \
            * sixj2(upper[m - 1], upper[m], Im, lower[m], lower[m - 1], 2)
        if not f:
            return 0.0
    return f


_QUAD = {"aa": ((0, 0.5),), "bb-cc": tuple(sorted(tensor_components(xx_yy=1.0).items())),
         "ab": tuple(sorted(tensor_components(xz=1.0).items()))}
_AXES = ("aa", "bb", "cc")


class _Block:
    __slots__ = ("F2", "sigma", "groups", "size", "ops")


@lru_cache(32)
def _structure(rotor_key, jmax, spins, cross):
    """The basis and the operator of every term for each (F, Kc parity) block; the operators do
    not depend on the constants. Returns a list of _Block sorted by (2F, parity)."""
    out = []
    for F2, s, groups, size in _basis(rotor_key, jmax, spins):
        b = _Block()
        b.F2, b.sigma, b.groups, b.size = F2, s, groups, size
        b.ops = _operators(ROTORS[rotor_key], b, spins, cross)
        out.append(b)
    return out


@lru_cache(32)
def _basis(rotor_key, jmax, spins):
    """[(2F, Kc parity, [(J, chain, Wang indices, start)], size)] sorted by (2F, parity)."""
    rotor = ROTORS[rotor_key]
    groups = {}                      # (2F, sigma) -> [(J, chain, wang indices)]
    for J in range(jmax + 1):
        sig = rotor.sigma(J)
        for chain in _chains(J, spins):
            for s in (0, 1):
                idx = np.flatnonzero(sig == s)
                if len(idx):
                    groups.setdefault((chain[-1] if chain else 2 * J, s), []).append((J, chain, idx))
    out = []
    for (F2, s), members in sorted(groups.items()):
        starts = np.cumsum([0] + [len(m[2]) for m in members])
        out.append((F2, s, [(J, chain, idx, int(a)) for (J, chain, idx), a in zip(members, starts)],
                    int(starts[-1])))
    return out


def _operators(rotor, block, spins, cross):
    """{key: csr matrix} for every term that has elements in this block."""
    n, acc = block.size, {}

    def add(key, r0, c0, m):
        if np.any(m):
            acc.setdefault(key, np.zeros((n, n)))[r0:r0 + m.shape[0], c0:c0 + m.shape[1]] += m

    for J, chain, idx, a in block.groups:
        ops = rotor.ops(J)
        for r in range(len(ops)):
            add(("rot", r), a, a, ops[r][np.ix_(idx, idx)])
    for Jb, cb, ib, ab in block.groups:
        bra = (2 * Jb,) + cb
        for Jk, ck, ik, ak in block.groups:
            ket = (2 * Jk,) + ck
            dJ = abs(Jb - Jk)
            for n_ in range(1, len(spins) + 1):
                I2 = spins[n_ - 1]
                q = quadrupole_reduced(I2)
                if q and dJ <= (2 if cross else 0):
                    f = _rot_nucleus(n_, 4, bra, ket, spins)
                    if f:
                        for comp, comps in _QUAD.items():
                            t = rotor.tensor(Jb, Jk, 2, comps)[np.ix_(ib, ik)]
                            add(("chi", n_, comp), ab, ak, f * q * t)
                if dJ == 0 and Jk > 0:
                    f = _rot_nucleus(n_, 2, bra, ket, spins)
                    if f:
                        f *= spin_reduced(I2) * sqrt((2 * Jk + 1.0) / (Jk * (Jk + 1.0)))
                        for g, m in zip(_AXES, rotor.squares(Jk)):
                            add(("C", n_, g), ab, ak, f * m[np.ix_(ib, ik)])
            if Jb == Jk:
                for i in range(1, len(spins) + 1):
                    for j in range(i + 1, len(spins) + 1):
                        f = _spin_spin(i, j, bra, ket, spins)
                        if f:
                            add(("J", i, j), ab, ak, f * np.eye(len(ib)))
    return {k: sp.csr_matrix(v) for k, v in acc.items()}


def _spins_of(levels):
    """The doubled spins, recovered from the labels of the J = 0 levels."""
    at = levels.qn[:, 0] == 0
    I1 = int(levels.qn[at, 3].max())
    I2 = int(levels.qn[at, 4].max()) - I1
    I3 = int(levels.qn[at, 5].max()) - int(levels.qn[at, 4].max())
    return tuple(x for x in (I1, I2, I3) if x)


@lru_cache(8192)
def _block_dipole(rotor_key, jl, ju, spins, bl, bu):
    rotor = ROTORS[rotor_key]
    lo, up = _basis(rotor_key, jl, spins)[bl], _basis(rotor_key, ju, spins)[bu]
    out = [np.zeros((lo[3], up[3])) for _ in range(3)]
    for Jl, cl, il, al in lo[2]:
        for Ju, cu, iu, au in up[2]:
            if abs(Ju - Jl) > 1 or Ju + Jl == 0:
                continue
            f = _dipole_factor((2 * Ju,) + cu, (2 * Jl,) + cl, spins)
            if not f:
                continue
            for d, m in zip(out, rotor.dipole(Jl, Ju)):
                d[al:al + len(il), au:au + len(iu)] = f * m[np.ix_(il, iu)]
    return tuple(real_csr(d) for d in out)


class _HyperfineModel:
    """What the asymmetric-top and the linear model share. Subclasses set `rotor`, `constants`,
    `_keys` (term key -> constant index) and `_spin_index` (constant index of each 2I)."""
    exact_labels = False

    def __init__(self, cross_j=True):
        self.cross = bool(cross_j)
        if not self.cross:
            self.name = self.name + "-first-order"
            self.title = self.title + " (within J)"

    def _spins(self, c):
        spins = [int(round(float(c[i]))) for i in self._spin_index]
        if any(s < 0 for s in spins):
            raise SimulationError("Nuclear spins cannot be negative.")
        present = [s for s in spins if s]
        if spins[:len(present)] != present:
            raise SimulationError("Give the nuclei in order: a nucleus with spin 0 cannot come "
                                  "before one with a spin.")
        return tuple(present)

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        rotor, spins = ROTORS[self.rotor], self._spins(c)
        blocks = _structure(self.rotor, int(jmax), spins, self.cross)
        jobs = []
        for b in blocks:
            H = sp.csr_matrix((b.size, b.size))
            for key, op in b.ops.items():
                w = c[self._keys[key]]
                if w:
                    H = H + w * op
            H = H.toarray()
            jobs.append((b.size, np.arange(b.size * b.size), H.ravel(), np.empty(0, np.int64),
                         np.empty((0, 0))))
        solved = solve_blocks(jobs)
        refs = {J: rotor.reference(J, c) for J in range(int(jmax) + 1)}
        energy, vectors, qn, F = [], [], [], []
        for b, (w, v, _) in zip(blocks, solved):
            order = np.argsort(w, kind="stable")
            w, v = w[order], v[:, order]
            R, labels = np.zeros((b.size, b.size)), []
            for J, chain, idx, a in b.groups:
                V, lab = refs[J]
                cols = np.flatnonzero(rotor.sigma(J) == b.sigma)
                R[a:a + len(idx), a:a + len(cols)] = V[np.ix_(idx, cols)]
                full = tuple(chain) + (chain[-1] if chain else 2 * J,) * (NUCLEI - len(chain))
                labels += [(J, *lab[k], *full) for k in cols.tolist()]
            rows, cols = linear_sum_assignment(-(R.T @ v) ** 2)
            lab = np.empty((b.size, 6), int)
            lab[cols] = np.array(labels)[rows]
            energy.append(w)
            vectors.append(v)
            qn.append(lab)
            F.append(np.full(b.size, b.F2 / 2))
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(np.concatenate(F), np.concatenate(qn).astype(np.int32),
                      np.concatenate(energy), offset, tuple(vectors))

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 0].max())

    @staticmethod
    def _blocks(levels):
        first = levels.qn[levels.offset[:-1]]
        return first[:, 5], first[:, 2] % 2

    def block_pairs(self, lower, upper):
        (Fl, _), (Fu, _) = self._blocks(lower), self._blocks(upper)
        if _spins_of(lower) != _spins_of(upper):
            raise SimulationError("Both states must have the same nuclei.")
        return [(a, b) for a in range(len(Fl))
                for b in np.flatnonzero((np.abs(Fu - Fl[a]) <= 2) & (Fu + Fl[a] > 0)).tolist()]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        spins = _spins_of(lower)
        mats = _block_dipole(self.rotor, int(lower.qn[:, 0].max()), int(upper.qn[:, 0].max()), spins,
                             b_lo, b_up)
        return [(mu, m, 0, 0, g) for mu, m, g in zip(dipole, mats, (0, 0, 1)) if mu and m.nnz]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman: every term is linear in its constant."""
        index = np.asarray(index)
        blocks = _structure(self.rotor, int(levels.qn[:, 0].max()), _spins_of(levels), self.cross)
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, "right") - 1
        for b in np.unique(block).tolist():
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            for key, op in blocks[b].ops.items():
                out[at, self._keys[key]] += (v * (op @ v)).sum(0)
        return out


def _nucleus_constants(n, linear):
    spin = Constant(f"2I_{n}", 2 if n == 1 else 0,
                    f"Twice the spin of nucleus {n} (2 for 14N, 3 for 35Cl, 1 for 1H); 0 if there "
                    "is no such nucleus", kind="count", lo=0, hi=9)
    if linear:
        return (spin, Constant(f"eQq_{n}", 0.0, f"Quadrupole coupling eQq of nucleus {n}"),
                Constant(f"C_{n}", 0.0, f"Nuclear spin-rotation coupling of nucleus {n}"))
    return (spin,
            Constant(f"chi_aa_{n}", 0.0, f"Quadrupole coupling chi_aa of nucleus {n}"),
            Constant(f"chi_bb-cc_{n}", 0.0, f"Quadrupole coupling chi_bb - chi_cc of nucleus {n}"),
            Constant(f"chi_ab_{n}", 0.0, f"Quadrupole coupling chi_ab of nucleus {n}"),
            Constant(f"C_aa_{n}", 0.0, f"Nuclear spin-rotation C_aa of nucleus {n}"),
            Constant(f"C_bb_{n}", 0.0, f"Nuclear spin-rotation C_bb of nucleus {n}"),
            Constant(f"C_cc_{n}", 0.0, f"Nuclear spin-rotation C_cc of nucleus {n}"))


_SPIN_SPIN = tuple(Constant(f"J{i}{j}", 0.0, f"Scalar spin-spin coupling J I{i}.I{j} of nuclei {i} and {j}")
                   for i, j in ((1, 2), (1, 3), (2, 3)))


class HyperfineTop(_HyperfineModel):
    """Asymmetric top, hyperfine structure of up to 3 nuclei (model "asymmetric-top-hyperfine")."""
    name = "asymmetric-top-hyperfine"
    title = "Asymmetric top, hyperfine structure of up to 3 nuclei"
    qn_names = ("J", "Ka", "Kc", "2F1", "2F2", "2F")
    rotor = "asymmetric"
    spin_classes = ("Ka even, Kc even", "Ka even, Kc odd", "Ka odd, Kc even", "Ka odd, Kc odd")
    constants = QUARTIC + SEXTIC + sum((_nucleus_constants(n, False) for n in (1, 2, 3)), ()) \
        + _SPIN_SPIN

    def __init__(self, cross_j=True):
        super().__init__(cross_j)
        names = [c.name for c in self.constants]
        keys = {("rot", r): r for r in range(15)}
        for n in (1, 2, 3):
            keys |= {("chi", n, "aa"): names.index(f"chi_aa_{n}"),
                     ("chi", n, "bb-cc"): names.index(f"chi_bb-cc_{n}"),
                     ("chi", n, "ab"): names.index(f"chi_ab_{n}")}
            keys |= {("C", n, g): names.index(f"C_{g}_{n}") for g in _AXES}
        keys |= {("J", i, j): names.index(f"J{i}{j}") for i, j in ((1, 2), (1, 3), (2, 3))}
        self._keys = keys
        self._spin_index = [names.index(f"2I_{n}") for n in (1, 2, 3)]

    def spin_class(self, levels):
        return 2 * (levels.qn[:, 1] % 2) + levels.qn[:, 2] % 2

    def format_qn(self, qn):
        J, Ka, Kc, F1, F2, F = (int(x) for x in qn[:6])
        return f"{J}({Ka},{Kc}) " + _f_text(F1, F2, F)


class HyperfineLinear(_HyperfineModel):
    """Linear molecule, hyperfine structure of up to 3 nuclei (model "linear-hyperfine")."""
    name = "linear-hyperfine"
    title = "Linear molecule, hyperfine structure of up to 3 nuclei"
    qn_names = ("J", "Ka", "Kc", "2F1", "2F2", "2F")
    rotor = "linear"
    spin_classes = ("J even", "J odd")
    constants = (Constant("B", 1.4, "Rotational constant"),
                 Constant("D", 0.0, "Centrifugal distortion"),
                 Constant("H", 0.0, "Centrifugal distortion, sixth order")) \
        + sum((_nucleus_constants(n, True) for n in (1, 2, 3)), ()) + _SPIN_SPIN

    def __init__(self, cross_j=True):
        super().__init__(cross_j)
        names = [c.name for c in self.constants]
        keys = {("rot", r): r for r in range(3)}
        for n in (1, 2, 3):
            keys[("chi", n, "aa")] = names.index(f"eQq_{n}")
            for g in _AXES[1:]:
                keys[("C", n, g)] = names.index(f"C_{n}")
        keys |= {("J", i, j): names.index(f"J{i}{j}") for i, j in ((1, 2), (1, 3), (2, 3))}
        self._keys = keys
        self._spin_index = [names.index(f"2I_{n}") for n in (1, 2, 3)]

    def spin_class(self, levels):
        return levels.qn[:, 0] % 2

    def format_qn(self, qn):
        return f"J={int(qn[0])} " + _f_text(*(int(x) for x in qn[3:6]))


def _half(x2):
    return str(x2 // 2) if x2 % 2 == 0 else f"{x2}/2"


def _f_text(F1, F2, F):
    parts = [F1] + ([F2] if F2 != F1 or F != F2 else []) + ([F] if F != F2 else [])
    names = ["F1", "F2", "F"][:len(parts) - 1] + ["F"]
    return " ".join(f"{n}={_half(x)}" for n, x in zip(names, parts))
