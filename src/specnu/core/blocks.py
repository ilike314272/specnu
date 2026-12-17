"""Many small Hermitian eigenvalue problems at once, and sparse operators between their vectors.

Both have a native version (specnu.native, AVX2 on the P-cores) that the rest of the package
uses when it is there, and a numpy version that gives the same numbers.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .. import native
from .blas import one_thread

pool = ThreadPoolExecutor(min(8, os.cpu_count() or 1), thread_name_prefix="specnu-block")


def real_csr(m, tol=1e-12):
    """`m` as the real CSR matrix with 32-bit indices that the native code reads, without the
    elements that are only rounding noise."""
    m = sp.csr_matrix(m, dtype=float, copy=True)
    if m.nnz:
        m.data[np.abs(m.data) < tol * max(1.0, np.abs(m.data).max())] = 0
        m.eliminate_zeros()
    m.sort_indices()
    m.indices, m.indptr = m.indices.astype(np.int32), m.indptr.astype(np.int32)
    return m


def _solve(job):
    n, at, values, e_at, e_values = job
    H = np.bincount(at, values.real, n * n).astype(float)       # integers if `at` is empty
    if values.dtype.kind == "c":
        H = H + 1j * np.bincount(at, values.imag, n * n)
    H = H.reshape(n, n)
    parts, part = connected_components(sp.csr_matrix(H != 0), directed=False)
    energy, vec, start = np.empty(n), np.zeros_like(H), 0
    for p in range(parts):
        rows = np.flatnonzero(part == p)
        cols = np.arange(start, start + len(rows))
        energy[cols], vec[np.ix_(rows, cols)] = np.linalg.eigh(H[np.ix_(rows, rows)])
        start += len(rows)
    expect = np.empty((len(e_values), n))
    for i, e in enumerate(e_values):
        E = sp.csr_matrix((e, (e_at // max(n, 1), e_at % max(n, 1))), (n, n))
        expect[i] = (vec.conj() * (E @ vec)).sum(0).real
    return energy, vec, expect


@one_thread()
def solve_blocks(jobs) -> list:
    """[(energies, eigenvectors, expectation values), ...].

    A job is (n, at, values, e_at, e_values): H.flat[at] += values with at least the lower
    triangle, and one row of `e_values` for each matrix E with E.flat[e_at] = row whose
    expectation values are wanted. Columns are sorted by energy only within each part of H that
    nonzero elements connect; the parts come in the order of their lowest row.
    """
    if native.available():
        return native.eigh_blocks(jobs)
    return list((map if sum(j[0] for j in jobs) < 400 else pool.map)(_solve, jobs))


def strengths(terms, left, right) -> np.ndarray:
    """Sum over groups of |left^H D right|^2, D = sum of weight * matrix at (row, column).

    `terms` is a list of (weight, matrix, row, column, group).
    """
    out = np.zeros((left.shape[1], right.shape[1]))
    for group in sorted({t[4] for t in terms}):
        acted = np.zeros((len(left), right.shape[1]), right.dtype)
        for w, m, r, c, g in terms:
            if g == group:
                acted[r:r + m.shape[0]] += w * (m @ right[c:c + m.shape[1]])
        a = left.conj().T @ acted
        out += a.real ** 2 + a.imag ** 2
    return out
