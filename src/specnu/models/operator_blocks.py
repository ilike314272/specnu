"""What the models with several states or an open shell and hyperfine structure share.

The Hamiltonian of every block is a sum of constant times matrix, kept as one sparse pattern
(:class:`.doublet._Pattern`), and the levels are named after the states of a simpler Hamiltonian that
they overlap most with. A subclass says what its blocks, matrices and reference states are:

    _key(c)                     the whole numbers that decide the basis
    _key_of(levels)             (key, jmax) from the labels
    _blocks(key, jmax)          2F, or 2J, of every block
    _operators_of(key, jmax, b) {constant name: matrix} of block b
    _references(c, key, jmax)   (vectors, labels) of every block, the vectors as columns
"""
from __future__ import annotations

import weakref
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment

from ..core.blas import one_thread
from ..core.blocks import solve_blocks, strengths
from ..core.simulate import SimulationError
from ..core.types import Levels
from .asymmetric_top import _cg
from .doublet import _Pattern

_NONE = np.empty(0, np.int64)


@lru_cache(1024)
def _pattern(model, key, jmax, b):
    ops = model._operators_of(key, jmax, b)
    n = next(iter(ops.values())).shape[0]
    zero = sp.csr_matrix((n, n))
    unknown = set(ops) - set(model._names)
    if unknown:
        raise KeyError(f"No such constants: {unknown}")
    return _Pattern([ops.get(name, zero) for name in model._names] + [zero])


def rotor_reduced(J2, K2, k, q):
    """sqrt(2J+1) <J P; k q|J' P+q> for 2J = `J2`, 2J' = `K2` and all P: rows P' (bra), columns P
    (ket), from -J up. Times T_q, these are the reduced matrix elements <J'P'||T^k||J P> of a tensor
    with molecule-fixed components T_q, for whole and half-integer J."""
    out = np.zeros((K2 + 1, J2 + 1))
    if k == 1:
        P = np.arange(J2 + 1) - J2 / 2
        ok = np.abs(P + q) <= K2 / 2
        if abs(J2 - K2) <= 2 and J2 + K2:
            at = np.flatnonzero(ok)
            out[(P[ok] + q + K2 / 2).astype(int), at] = np.sqrt(J2 + 1.0) * _cg(J2 / 2, P[ok], q, K2 / 2)
        return out
    from .angular import cg2
    for i in range(J2 + 1):
        m = 2 * i - J2
        r = m + 2 * q + K2
        if 0 <= r <= 2 * K2:
            out[r // 2, i] = np.sqrt(J2 + 1.0) * cg2(J2, m, 2 * k, 2 * q, K2, m + 2 * q)
    return out


class BlockModel:
    """The model contract on top of the methods listed above."""
    exact_labels = False
    _recent = ()

    def _known(self, levels):
        """_key_of(levels), remembered for the last few levels: it is needed for every pair of blocks."""
        for ref, result in self._recent:
            if ref() is levels:
                return result
        result = self._key_of(levels)
        self._recent = ((weakref.ref(levels), result),) + self._recent[:3]
        return result

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if hasattr(cls, "constants"):
            cls._names = [c.name for c in cls.constants]

    def _count(self, c, name):
        return int(round(float(c[self._names.index(name)])))

    @one_thread()
    def levels(self, constants, jmax):
        c, jmax = np.asarray(constants, float), int(jmax)
        key = self._key(c)
        degeneracy = self._blocks(key, jmax)
        if not len(degeneracy):
            raise SimulationError("J max is too low: this state has no levels up to it.")
        full, jobs = np.append(c, 0.0), []
        for b in range(len(degeneracy)):
            p = _pattern(self, key, jmax, b)
            jobs.append((p.size, p.at, p.values(full), _NONE, np.empty((0, 0))))
        energy, vectors, qn = [], [], []
        for (w, v, _), (R, labels) in zip(solve_blocks(jobs), self._references(c, key, jmax)):
            order = np.argsort(w, kind="stable")
            w, v = w[order], v[:, order]
            share = np.abs(R.T @ v)
            rows, cols = linear_sum_assignment(-share ** 2)
            names = np.empty(labels.shape, int)
            names[cols] = labels[rows]
            v = v * np.where(v[np.abs(v).argmax(0), np.arange(len(w))] < 0, -1.0, 1.0)
            energy.append(w), vectors.append(v), qn.append(names)
        offset = np.cumsum([0] + [len(e) for e in energy], dtype=np.int64)
        J = np.repeat(np.asarray(degeneracy) / 2, np.diff(offset))
        return Levels(J, np.concatenate(qn).astype(np.int32), np.concatenate(energy), offset, tuple(vectors))

    def block_pairs(self, lower, upper):
        """Blocks with |Delta F| <= 1, not 0 - 0."""
        a, b = lower.J[lower.offset[:-1]], upper.J[upper.offset[:-1]]
        return [(i, k) for i in range(len(a))
                for k in np.flatnonzero((np.abs(b - a[i]) <= 1) & (b + a[i] > 0)
                                        & ((2 * (b - a[i])) % 2 == 0)).tolist()]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2, summed over the M components."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        key, jmax = self._known(levels)
        out = np.empty((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, "right") - 1
        for b in np.unique(block).tolist():
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            out[at] = _pattern(self, key, jmax, b).expectations(v)[:, :-1]
        return out
