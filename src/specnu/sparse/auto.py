"""Choose between a dense solve, scipy's ARPACK and the Jacobi-Davidson solver.

Measured with 8 threads and single-threaded BLAS (as specnu sets it up), 10 pairs:

- Up to a few hundred rows a dense solve wins and is exact.
- If A - s can be factorised cheaply (banded and block matrices, so most spectroscopic ones),
  shift-invert ARPACK wins for interior targets and for both ends: 1 to 4 s for 100 000 rows,
  where the other methods took 3 s to several minutes. For an end of the spectrum the shift is
  a Gershgorin bound.
- Interior targets without a factorisation are slow with any method and may not converge; a
  dense solve is better up to a few thousand rows.
- Ends without a factorisation: ARPACK, unless the diagonal dominates. Then the diagonal
  preconditioner makes Jacobi-Davidson need up to a hundred times fewer products.
- On disk each product is a pass over the file, so blocks win: Jacobi-Davidson.

ARPACK is used with two precautions. Its start vector is multiplied by A, which removes the
null space, so plain eigsh(A, which="SA") never finds an eigenvalue that is exactly 0 in an
uncoupled block (the J = 0 level of a rotor); A is shifted to avoid that. And after it finishes,
a second run on the deflated matrix looks for copies it missed.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh, splu

from .solver import (EPS, EigResult, MemCSR, Operator, _Cancelled, _check_k, _herm, _inner,
                     _orthonormalise, _parse_which, _times, _pick, check_hermitian,
                     eigh_dense, eigsh_jd, finalise)
from .storage import DiskCSR

DENSE_END = 500                 # dense below this for the ends of the spectrum
DENSE_INTERIOR = 400            # the same if shift-invert is the alternative
DENSE_NO_FACTOR = 3000          # the same without a factorisation
DOMINANT = 0.05                 # row coupling / diagonal spread below which JD is preferred
FACTOR_BYTES = 2 << 30          # largest estimated factorisation
FACTOR_ROW = 16 << 10           # the same per row, for the ends, which have good alternatives


class _Unusable(RuntimeError):
    """ARPACK cannot be applied to this matrix."""


def fill_bytes(A):
    """Estimated size of the LU factors of A - s, from the bandwidth after reordering."""
    n = A.shape[0]
    P = reverse_cuthill_mckee(sp.csr_matrix(A), symmetric_mode=True)
    at = np.empty(n, np.int64)
    at[P] = np.arange(n)
    C = sp.coo_array(A)
    band = int(np.abs(at[C.coords[0]] - at[C.coords[1]]).max(initial=0))
    return min(n * (3 * band + 1), n * n) * (A.dtype.itemsize + 4)


def coupling(A):
    """Typical off-diagonal row norm over the spread of the diagonal (0: diagonal matrix)."""
    d = A.diagonal().real
    off = np.asarray(abs(A).power(2).sum(axis=1)).ravel() - d ** 2
    spread = np.std(d)
    return float(np.sqrt(max(off.mean(), 0.0)) / spread) if spread > 0 else np.inf


def outside(A, which):
    """A Gershgorin bound just below (SA) or above (LA) the whole spectrum."""
    d = A.diagonal().real
    radius = np.asarray(abs(A).sum(axis=1)).ravel() - np.abs(d)
    pad = 1e-6 * (np.abs(d) + radius).max()
    return float((d - radius).min() - pad if which == "SA" else (d + radius).max() + pad)


def choose(A, k, which="SA"):
    """Name of the method eigh_auto would use: dense, shift-invert, arpack or jd."""
    return _choose(A if isinstance(A, Operator) else Operator(A), k, which)


def _choose(op, k, which):
    n, A, interior = op.n, op.A, not isinstance(which, str)
    if n <= (DENSE_INTERIOR if interior else DENSE_END) or isinstance(A, np.ndarray) \
            or (k > n // 10 and n <= 20_000):
        return "dense"
    if interior:
        if isinstance(A, MemCSR) and fill_bytes(A.A) <= FACTOR_BYTES:
            return "shift-invert"
        return "dense" if n <= DENSE_NO_FACTOR else "jd"
    if isinstance(A, MemCSR):
        if fill_bytes(A.A) <= min(FACTOR_BYTES, n * FACTOR_ROW):
            return "shift-invert"
        if coupling(A.A) > DOMINANT:
            return "arpack"
    if isinstance(A, (MemCSR, DiskCSR)):
        return "jd"
    return "arpack"                             # an operator without a known diagonal


def eigh_auto(A, k=6, *, which="SA", tol=1e-10, verify=True, method=None, v0=None, seed=0,
              progress=None, cancel=None, **jd):
    """k eigenpairs of a Hermitian matrix by the method that suits it; returns EigResult.

    Arguments as in :func:`eigsh_jd`; `method` forces "dense", "shift-invert", "arpack" or
    "jd". Extra keywords go to eigsh_jd if that is used. If ARPACK fails, eigsh_jd takes over.
    """
    op = Operator(A, cancel)
    k = _check_k(k, op.n)
    _parse_which(which)
    if not tol >= 0:
        raise ValueError("tol must not be negative")
    interior = not isinstance(which, str)
    method = method or _choose(op, k, which)
    if method not in ("dense", "shift-invert", "arpack", "jd"):
        raise ValueError(f"unknown method {method!r}")
    if method == "shift-invert" and not isinstance(op.A, MemCSR):
        raise ValueError("shift-invert needs a sparse matrix in memory")
    if method == "arpack" and interior:
        raise ValueError("ARPACK without a factorisation cannot do interior targets")
    if method == "dense":
        return eigh_dense(op, k, which, tol=tol)
    note = ""
    if method != "jd":
        try:
            # the pairs nearest to a point outside the spectrum are those at its end
            target = which if interior or method == "arpack" else outside(op.A.A, which)
            return _arpack(op, k, target, tol, verify, seed, v0, method)
        except _Cancelled:
            empty = np.empty(0)
            return EigResult(empty, np.empty((op.n, 0), op.dtype), empty, empty.astype(bool),
                             matvecs=op.matvecs, passes=op.passes, method=method,
                             message="cancelled", tol=tol, cancelled=True)
        except (ArpackError, _Unusable, MemoryError) as e:
            note = f"{method} failed ({e}), used jd"
    out = eigsh_jd(A, k, which=which, tol=tol, verify=verify, seed=seed, v0=v0,
                   progress=progress, cancel=cancel, **jd)
    out.message = "; ".join(filter(None, (note, out.message)))
    return out


def _arpack(op, k, which, tol, verify, seed, v0, method):
    n = op.n
    rng = np.random.default_rng(seed)

    def start():
        x = rng.standard_normal(n)
        return x + 1j * rng.standard_normal(n) if op.dtype.kind == "c" else x

    def product(x):
        return op(x.reshape(n, -1)).reshape(x.shape)

    # tolerances and the shift need the size of A; 1 % is enough
    plain = LinearOperator((n, n), matvec=product, dtype=op.dtype)
    check_hermitian(op, np.column_stack([start(), start()]))
    norm = float(np.abs(eigsh(plain, 1, which="LM", tol=1e-2, v0=start(),
                              return_eigenvectors=False))[0])
    if not norm:
        raise _Unusable("the matrix seems to be zero")
    first = start() if v0 is None else np.asarray(v0, op.dtype).reshape(n, -1).sum(1)
    if method == "arpack":
        sign = 1.0 if which == "SA" else -1.0
        return _collect(op, k, which, tol, verify, norm, start, first, method, "SA", tol * 0.1,
                        # found vectors are moved to the far end
                        lambda x, X: sign * product(x) + 1.5 * norm * x
                        + X @ (4 * norm * (X.conj().T @ x)), lambda w: sign * w, 0.0)

    # With the target on an eigenvalue, A - target is singular, or so near to it that the
    # other pairs come out inaccurate. Then move the shift a little and allow for it.
    C, out = sp.csc_array(op.A.A), None
    for nudge in (0.0, 1e-6, 1e-4, 1e-2):
        shift = which + nudge * norm
        try:
            lu = splu(C - shift * sp.eye_array(n, format="csc"))
        except RuntimeError:
            continue

        def solve(x, X):
            op.check_cancel()
            x = lu.solve(x - X @ (X.conj().T @ x))
            return x - X @ (X.conj().T @ x)
        out = _collect(op, k, which, tol, verify, norm, start, first, method, "LM", tol * 1e-3,
                       solve, lambda w: np.abs(w - shift), nudge * norm)
        if out.all_converged:
            break
    if out is None:
        raise _Unusable("the shifted matrix is singular")
    return out


def _collect(op, k, which, tol, verify, norm, start, first, method, mode, arpack_tol, run, key,
             margin):
    """k pairs from ARPACK on run(x, X), where X holds the vectors found so far.

    Then look for missed ones: the best pair orthogonal to X must not beat the k-th of X.
    `key` orders values as ARPACK sees them, at most `margin` away from the wanted order.
    """
    n = op.n
    X = np.empty((n, 0), op.dtype)
    work = LinearOperator((n, n), dtype=op.dtype, matvec=lambda x: run(
        np.asarray(x, op.dtype).reshape(-1), X))
    exact = max(arpack_tol, EPS)
    _, X = eigsh(work, k, which=mode, tol=exact, v0=first)
    slack, verified = 4 * max(tol, 20 * EPS) * norm, False
    for _ in range(k + 50):
        X, _, _ = _orthonormalise(np.array(X, op.dtype, order="F"), [])
        w, Z = np.linalg.eigh(_herm(_inner(X, op(X))))
        X = _times(X, Z)
        if not verify:
            break
        _, y = eigsh(work, 1, which=mode, tol=1e-6, v0=start())
        theta = np.vdot(y, op(y)).real
        if key(theta) >= np.sort(key(w))[k - 1] + 2 * margin - slack:
            verified = True
            break
        _, y = eigsh(work, 1, which=mode, tol=exact, v0=y[:, 0])
        X = np.hstack([X, y])
    at = _pick(w, k, which)
    out = finalise(op, w[at], X[:, at], max(tol, 20 * EPS), norm, method=method,
                   verified=verified)
    if not out.all_converged:
        out.message = "the residuals stopped above the tolerance"
    elif verify and not verified:
        out.message = "the check for missed pairs did not finish"
    return out
