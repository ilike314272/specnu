"""Block Jacobi-Davidson eigensolver for large sparse Hermitian matrices.

Each step:
1. Extract candidates from the whole subspace V. For the ends of the spectrum this is
   Rayleigh-Ritz on V^H A V. Near an interior target plain Ritz values are unreliable, so V is
   first cut down to its smallest singular directions of (A - target) V, which obey a min-max
   principle for the distance to the target, and Rayleigh-Ritz is done inside that cut.
2. Lock candidates whose true residual ||A x - theta x|| is below the tolerance.
3. Solve (I - QQ^H)(A - s)(I - QQ^H) t = -r for the others, Q = [locked, candidates], with a
   few steps of symmetric QMR. The sign and the right-hand side matter: solving
   (A - theta) t = r without the projections returns the candidate itself.
4. Orthogonalise t twice against everything and append it to V. A full V is restarted with the
   best Ritz vectors plus the previous candidates (locally optimal, as in LOBPCG).

When k pairs are locked, random vectors are added and the search goes on until the best
remaining candidates are clearly worse. Copies of degenerate levels and symmetry blocks that
the start vectors missed are found this way. It is a strong check, not a proof: no iterative
method can exclude an eigenvector that it never saw. Finally A is applied afresh to the result
and the residuals are measured again.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from ..core.blas import one_thread
from .packed import PackedCSR
from .storage import DiskCSR, MemCSR, _Product, run_blocks

EPS = np.finfo(float).eps
SWITCH = 0.1                    # residual over distance to the target at which to shift to theta
CLEAR = 0.01                    # residual over distance at which a candidate is clearly worse
IDLE = 2                        # searches that end in a pair no better than the k-th
DENSE_N = 400                   # below this a dense solve is always faster and exact


@dataclass
class EigResult:
    """Eigenpairs, ascending. `residuals` are true norms ||A x - lambda x||, absolute.

    A pair counts as converged if its residual is at most `tol * norm`, where `norm` estimates
    ||A||_2. `matvecs` counts single vectors, `passes` counts products with A (each
    one sweep over the matrix, whatever the block size).
    """
    values: np.ndarray
    vectors: np.ndarray
    residuals: np.ndarray
    converged: np.ndarray
    iterations: int = 0
    matvecs: int = 0
    passes: int = 0
    norm: float = 0.0
    method: str = ""
    message: str = ""
    tol: float = 0.0
    verified: bool = False          # the search for missed, better eigenvalues was completed
    cancelled: bool = False
    storage: str = ""               # set by solve(): ram, compressed, disk or caller
    reason: str = ""                # set by solve(): why that storage and method

    @property
    def all_converged(self):
        return bool(np.all(self.converged))


class _Cancelled(Exception):
    pass


class Operator:
    """Any supported matrix behind one counting interface."""

    def __init__(self, A, cancel=None):
        if isinstance(A, _Product):
            pass
        elif sp.issparse(A) or isinstance(A, np.ndarray):
            if A.ndim != 2:
                raise ValueError("the matrix must be two-dimensional")
            if sp.issparse(A):
                A = MemCSR(A)
        elif not (hasattr(A, "shape") and (hasattr(A, "matmat") or hasattr(A, "matvec"))):
            raise TypeError("A must be a scipy sparse matrix, an array, a DiskCSR or have "
                            "shape and matvec or matmat")
        if len(A.shape) != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 1:
            raise ValueError(f"the matrix must be square and not empty, got {A.shape}")
        self.A, self.n, self.cancel = A, int(A.shape[0]), cancel
        self.matvecs = self.passes = 0
        dtype = getattr(A, "dtype", None)
        if dtype is None:                       # ask the operator
            dtype = self._raw(np.ones((self.n, 1))).dtype
        self.dtype = np.dtype(complex if np.dtype(dtype).kind == "c" else float)

    def check_cancel(self):
        c = self.cancel
        if c is not None and (c.is_set() if hasattr(c, "is_set") else c()):
            raise _Cancelled

    def _raw(self, X):
        A = self.A
        if isinstance(A, np.ndarray):
            return A @ X
        if hasattr(A, "matmat"):
            return np.asarray(A.matmat(X))
        return np.column_stack([np.asarray(A.matvec(x)).reshape(-1) for x in X.T])

    def __call__(self, X):
        self.check_cancel()
        if not X.shape[1]:
            return np.empty(X.shape, X.dtype, order="F")
        Y = self._raw(X)
        self.matvecs += X.shape[1]
        self.passes += 1
        if Y.shape != X.shape:
            raise ValueError(f"the operator returned shape {Y.shape}, expected {X.shape}")
        if Y.dtype.kind == "c" and X.dtype.kind != "c":
            raise ValueError("the operator declares a real dtype but returns complex values")
        return np.asfortranarray(Y, X.dtype)

    def diagonal(self):
        A = self.A
        if hasattr(A, "diagonal"):
            return np.real(np.asarray(A.diagonal())).astype(float)
        return None

    def toarray(self):
        A = self.A
        if isinstance(A, np.ndarray):
            return A.astype(self.dtype)
        if isinstance(A, _Product):
            return A.toarray()
        return np.asarray(self(np.eye(self.n, dtype=self.dtype)))


# -- dense kernels, threaded over rows --------------------------------------------------------
_ROWS = 16384


def _spans(n):
    return [(a, min(a + _ROWS, n)) for a in range(0, n, _ROWS)]


def _by_rows(n, fn):
    """fn(slice) for blocks of the n rows, on the pool. For arithmetic element by element; the blocks also
    keep what belongs together in the cache."""
    run_blocks(lambda s: fn(slice(*s)), _spans(n))


def _inner(U, B):
    """U^H B."""
    if not (U.shape[1] and B.shape[1]):
        return np.zeros((U.shape[1], B.shape[1]), U.dtype)
    return sum(run_blocks(lambda s: U[s[0]:s[1]].conj().T @ B[s[0]:s[1]], _spans(len(U))))


def _subtract(B, U, C):
    """B -= U C."""
    if U.shape[1] and B.shape[1]:
        def work(s):
            B[s[0]:s[1]] -= U[s[0]:s[1]] @ C
        run_blocks(work, _spans(len(U)))


def _times(U, Y):
    """U Y."""
    out = np.empty((len(U), Y.shape[1]), U.dtype, order="F")

    def work(s):
        out[s[0]:s[1]] = U[s[0]:s[1]] @ Y
    run_blocks(work, _spans(len(U)))
    return out


def _rotate(U, m, Y):
    """U[:, :p] = U[:, :m] Y in place, without a second copy of U."""
    def work(s):
        U[s[0]:s[1], :Y.shape[1]] = U[s[0]:s[1], :m] @ Y
    run_blocks(work, _spans(len(U)))


def _dots(A, B):
    """Column-wise A^H B."""
    return sum(run_blocks(lambda s: np.einsum("ij,ij->j", A[s[0]:s[1]].conj(), B[s[0]:s[1]]),
                          _spans(len(A))))


def _norms(B):
    return np.sqrt(_dots(B, B).real)


def _herm(H):
    return 0.5 * (H + H.conj().T)


def _qr(B):
    """Tall QR with the row blocks factorised in parallel."""
    spans = _spans(len(B))
    if len(spans) > 1 and len(B) - spans[-1][0] < B.shape[1]:
        spans[-2:] = [(spans[-2][0], len(B))]
    parts = run_blocks(lambda s: np.linalg.qr(B[s[0]:s[1]]), spans)
    if len(parts) == 1:
        return np.asfortranarray(parts[0][0]), parts[0][1]
    q, R = np.linalg.qr(np.vstack([p[1] for p in parts]))
    k = B.shape[1]

    def work(i):
        a, b = spans[i]
        B[a:b] = parts[i][0] @ q[i * k:(i + 1) * k]
    run_blocks(work, range(len(spans)))
    return B, R


def _orthonormalise(B, bases):
    """(Q, coefficients, R) with B = sum(base @ c) + Q R and Q orthogonal to all bases.

    Gram-Schmidt at least twice, until a pass loses nothing. No column is ever dropped: a
    dependent one leaves a tiny diagonal in R and becomes an arbitrary new direction.
    B is overwritten.
    """
    k = B.shape[1]
    coef = [np.zeros((U.shape[1], k), B.dtype) for U in bases]
    R = np.eye(k, dtype=B.dtype)
    for sweep in range(8):
        for U, c in zip(bases, coef):
            d = _inner(U, B)
            _subtract(B, U, d)
            c += d @ R
        B, r = _qr(B)
        R = r @ R
        if sweep and np.abs(np.diag(r)).min(initial=1.0) > 0.7:
            break
    return B, coef, R


class _Preconditioner:
    """K^-1 ~ (A - s)^-1: the user's M, or the diagonal of A, or nothing."""

    def __init__(self, op, M, sign):
        self.M, self.sign, self.strikes, self.note, self.diag = M, sign, 0, "", None
        self.mark, self.stalled = (0, np.inf), 0
        if M is None:
            self._use_diagonal(op)
        elif not callable(M) and not hasattr(M, "matmat") and not hasattr(M, "__matmul__"):
            raise TypeError("M must be callable, or support M @ X")
        self.op = op

    def _use_diagonal(self, op):
        d = op.diagonal()
        if d is not None and np.isfinite(d).all() and np.ptp(d) > 0:
            self.diag = self.sign * d

    @property
    def active(self):
        return self.M is not None or self.diag is not None

    def __call__(self, R, shift, floor):
        if self.M is None:
            out = np.empty_like(R)

            def work(rows):
                d = self.diag[rows]
                for j, (s, f) in enumerate(zip(shift, floor)):
                    out[rows, j] = R[rows, j] / np.maximum(np.abs(d - s), f)
            _by_rows(len(R), work)
            return out
        Z = self.M(R) if callable(self.M) and not hasattr(self.M, "matmat") else self.M @ R
        Z = np.asarray(Z)
        if Z.shape != R.shape:
            raise ValueError(f"the preconditioner returned shape {Z.shape}, expected {R.shape}")
        if Z.dtype.kind == "c" and R.dtype.kind != "c":
            raise ValueError("the preconditioner returned complex values for a real problem")
        if not np.isfinite(Z).all():
            self.drop("returned values that are not finite")
            return self(R, shift, floor) if self.active else R.copy(order="F")
        return np.asfortranarray(Z, R.dtype)

    def drop(self, why):
        self.M = None
        self.note = f"the preconditioner {why} and was not used further"
        self._use_diagonal(self.op)

    def judge(self, reduction, residual, locked):
        """Give up on a user preconditioner that gets nowhere, in the inner or outer loop."""
        if self.M is None:
            return
        self.strikes = self.strikes + 1 if reduction > 0.9 else 0
        if locked != self.mark[0] or residual < 0.5 * self.mark[1]:
            self.mark, self.stalled = (locked, residual), 0
        self.stalled += 1
        if self.strikes >= 3 or self.stalled > 12:
            self.drop("did not reduce the residual")


def _correction(apply, X, U, r, theta, shift, res, prec, steps, goal):
    """Approximately solve (I-QQ^H)(A-s)(I-QQ^H) t = -r for each column, Q = [X, U].

    Simultaneous symmetric QMR. A column stops when the eigenvalue residual it would give
    stops being limited by the linear residual (Notay's estimate), or reaches `goal`.
    """
    def project(B):
        for Q in (X, U):
            _subtract(B, Q, _inner(Q, B))
        return B

    n, b = U.shape
    T = np.zeros((n, b), U.dtype, order="F")
    use = prec.active
    floor = np.maximum(res, 1e-300)
    if use:
        KU = prec(U, shift, floor)
        uKu = _dots(U, KU)

    def columns(B, at):
        return B if len(at) == B.shape[1] else B[:, at]     # `at` is increasing

    def precondition(G, at):
        if not use:
            return G
        Z = prec(G, shift[at], floor[at])
        den = np.where(uKu[at] == 0, 1.0, uKu[at])
        f, ku = _dots(columns(U, at), Z) / den, columns(KU, at)

        def skew(s):                                    # keeps u out of K^-1 g (skew projector)
            Z[s] -= ku[s] * f
        _by_rows(n, skew)
        return project(Z)

    at = np.arange(b)
    G = project(-r)
    start = quasi = _norms(G)
    Z = precondition(G, at)
    D = Z.copy(order="F")
    rho = _dots(G, Z).real
    ang = np.zeros(b)
    S = np.zeros_like(D)
    best = np.full(b, np.inf)
    final = np.ones(b)
    for step in range(steps):
        W = apply(D)

        def shifted(s):
            W[s] -= D[s] * shift[at]
        _by_rows(n, shifted)
        W = project(W)
        s = _dots(D, W).real
        ok = np.isfinite(s) & np.isfinite(rho) & (s != 0) & (rho != 0)
        alpha = np.where(ok, rho / np.where(ok, s, 1.0), 0.0)

        def residual(s):
            G[s] -= W[s] * alpha
        _by_rows(n, residual)
        old = ang
        ang = _norms(G) / np.where(quasi > 0, quasi, 1.0)
        c2 = 1.0 / (1.0 + ang * ang)
        quasi = quasi * ang * np.sqrt(c2)

        def direction(s):
            S[s] = S[s] * (c2 * old * old) + D[s] * (c2 * alpha)
        _by_rows(n, direction)
        ok &= np.isfinite(_dots(S, S).real)

        def solution(s):
            for i in np.flatnonzero(ok):
                T[s, at[i]] += S[s, i]
        _by_rows(n, solution)
        # residual norm of the Rayleigh quotient of u + t
        t = columns(T, at)
        tt = 1.0 + _dots(t, t).real
        a = theta[at] - shift[at] + _dots(columns(r, at), t)
        eig = np.sqrt(np.maximum(((np.abs(a) ** 2 + quasi ** 2) - np.abs(a) ** 2 / tt) / tt, 0))
        final[at] = quasi / np.where(start[at] > 0, start[at], 1.0)
        lin = quasi / np.sqrt(tt)
        go = ok & (eig > goal) & (lin > 0.5 * eig) & (eig < 1.5 * best[at]) & (quasi > 0)
        best[at] = np.minimum(best[at], eig)
        if not go.any() or step == steps - 1:
            break
        if not go.all():
            G, at, quasi, ang, S, D, rho = G[:, go], at[go], quasi[go], ang[go], S[:, go], D[:, go], rho[go]
        Z = precondition(G, at)
        new = _dots(G, Z).real
        beta = new / np.where(rho == 0, 1.0, rho)

        def search(s):
            D[s] = Z[s] + D[s] * beta
        _by_rows(n, search)
        rho = new
    return T, final


class _Subspace:
    """Orthonormal V with A V, its projection H, and for interior targets a QR of (A - s) V."""

    def __init__(self, n, size, dtype, target):
        self.V = np.empty((n, size), dtype, order="F")
        self.W = np.empty((n, size), dtype, order="F")  # A V, or Q of the QR
        self.H = np.zeros((size, size), dtype)
        self.R = None if target is None else np.zeros((size, size), dtype)
        self.target, self.m = target, 0
        self.prev = None

    def append(self, B, X, apply):
        V, W, H, m = self.V, self.W, self.H, self.m
        B, _, _ = _orthonormalise(B, [X, V[:, :m]])
        e = m + B.shape[1]
        V[:, m:e] = B
        AB = apply(B)
        if not np.isfinite(AB).all():
            raise ValueError("the matrix or operator produced values that are not finite")
        self.last = AB
        C = _inner(V[:, :e], AB)
        H[:e, m:e], H[m:e, :e] = C, C.conj().T
        H[m:e, m:e] = _herm(C[m:])
        if self.target is None:
            W[:, m:e] = AB
        else:
            Q, (c,), r = _orthonormalise(AB - self.target * B, [W[:, :m]])
            W[:, m:e] = Q
            self.R[:m, m:e], self.R[m:e, m:e], self.R[m:e, :m] = c, r, 0
        self.m = e

    def extract(self, want):
        """Coefficients S (all of V, best first) and Ritz values of the leading ones."""
        m = self.m
        H = self.H[:m, :m]
        if self.target is None:
            w, S = la.eigh(H)
            return w, S
        _, s, Yh = la.svd(self.R[:m, :m])
        Y, s = Yh[::-1].conj().T, s[::-1]
        p = min(m, want + 4)
        while p < m and s[p] <= s[p - 1] * 1.001:       # do not cut through a +-d pair
            p += 1
        w, Z = la.eigh(_herm(Y[:, :p].conj().T @ H @ Y[:, :p]))
        Z = Y[:, :p] @ Z
        order = np.argsort(np.linalg.norm(self.R[:m, :m] @ Z, axis=0))
        return w[order], np.hstack([Z[:, order], Y[:, p:]])

    def image(self, S, U):
        """A U for U = V S."""
        m = self.m
        if self.target is None:
            return _times(self.W[:, :m], S)
        return _times(self.W[:, :m], self.R[:m, :m] @ S) + self.target * U

    def shrink(self, Y):
        """V <- V Y for orthonormal Y."""
        m, p = self.m, Y.shape[1]
        _rotate(self.V, m, Y)
        self.H[:p, :p] = _herm(Y.conj().T @ self.H[:m, :m] @ Y)
        if self.target is None:
            _rotate(self.W, m, Y)
        else:
            q, r = np.linalg.qr(self.R[:m, :m] @ Y)
            _rotate(self.W, m, q)
            self.R[:p, :p] = r
        self.m = p


def _parse_which(which):
    """(sign, target): SA and LA are the low end of +A and -A."""
    if isinstance(which, str):
        if which not in ("SA", "LA"):
            raise ValueError('which must be "SA", "LA" or a target value')
        return (1.0 if which == "SA" else -1.0), None
    target = float(which)
    if not np.isfinite(target):
        raise ValueError("the target must be finite")
    return 1.0, target


def check_hermitian(op, B):
    """Compare y^H A x with (A y)^H x for the two random columns of B."""
    AB = op(B)
    if not np.isfinite(AB).all():
        raise ValueError("the matrix or operator produced values that are not finite")
    C = B.conj().T @ AB
    if abs(C[0, 1] - C[1, 0].conj()) > 1e-9 * np.prod(_norms(np.hstack([AB, B]))) ** 0.5:
        raise ValueError("the matrix is not Hermitian")


def _check_k(k, n):
    if int(k) != k or not 1 <= k <= n:
        raise ValueError(f"k must be an integer from 1 to {n}")
    return int(k)


def _pick(values, k, which):
    """Indices of the k wanted values, in ascending order of value."""
    key = {"SA": values, "LA": -values}[which] if isinstance(which, str) else \
        np.abs(values - which)
    at = np.argsort(key, kind="stable")[:k]
    return at[np.argsort(values[at], kind="stable")]


def finalise(op, values, vectors, tol, norm, **info):
    """Measure the residuals with a fresh product and build the result."""
    cancel, op.cancel = op.cancel, None
    AX = op(np.asfortranarray(vectors))
    op.cancel = cancel
    res = _norms(AX - vectors * values)
    norm = max(norm, np.abs(values).max(initial=0.0))
    return EigResult(values, vectors, res, res <= tol * norm, matvecs=op.matvecs,
                     passes=op.passes, norm=norm, tol=tol, **info)


@one_thread()                   # shared setting: callers may be on several threads
def eigh_dense(A, k, which="SA", *, tol=1e-10):
    """All-dense solve; exact, O(N^2) memory."""
    op = A if isinstance(A, Operator) else Operator(A)
    _parse_which(which)
    k = _check_k(k, op.n)
    H = op.toarray()
    if not np.isfinite(H).all():
        raise ValueError("the matrix has values that are not finite")
    norm = float(np.sqrt(np.abs(H).sum(0).max() * np.abs(H).sum(1).max())) if op.n else 0.0
    if np.abs(H - H.conj().T).max() > 1e-8 * norm:
        raise ValueError("the matrix is not Hermitian")
    n = op.n
    if isinstance(which, str) and k <= n // 4:
        w, v = la.eigh(H, subset_by_index=[0, k - 1] if which == "SA" else [n - k, n - 1])
        top = norm
    else:
        w, v = la.eigh(H, driver="evd")
        top = np.abs(w).max()
        at = _pick(w, k, which)
        w, v = w[at], np.asfortranarray(v[:, at])
    op.A = H
    return finalise(op, w, v, max(tol, 20 * EPS), min(norm, top), method="dense", verified=True)


def jd_sizes(n, k, interior, slow_passes, block=None, max_dim=None):
    """(block, search space, whether eigsh_jd solves this densely instead)."""
    b = int(block) if block else (min(max(k, 4), 8) if slow_passes else min(k, 4))
    # narrow blocks lock onto one of several levels about equally far from an interior target
    # and miss the others (measured: up to 8 wrong results in 8 with block 1, none with 4)
    b = max(b, 4 if interior else 1)
    size = int(max_dim) if max_dim else max(
        6 * b + 34 if interior else 4 * b + 12, min(k, 40) + 3 * b)
    size = max(size, 3 * b + 2)
    return b, size, n <= DENSE_N or k + 2 * b + size > n // 2


@one_thread()                   # _inner, _times, _qr ... call BLAS from the pool
def eigsh_jd(A, k=6, *, which="SA", tol=1e-10, v0=None, M=None, block=None, max_iter=1000,
             max_dim=None, inner=None, verify=True, seed=0, progress=None, cancel=None):
    """k eigenpairs of a real symmetric or complex Hermitian matrix.

    A         scipy sparse matrix, ndarray, DiskCSR, or any object with shape and matmat/matvec.
    which     "SA" lowest, "LA" highest, or a number: the k eigenvalues nearest to it.
    tol       a pair is converged when ||A x - lambda x|| <= tol ||A||_2.
    v0        start vector(s), (n,) or (n, any). Random vectors fill up the block.
    M         preconditioner, M @ R ~ (A - target)^-1 R (array, LinearOperator or callable on
              blocks). Default: the diagonal of A, if A has diagonal().
    block     vectors per product; default min(k, 4), or min(max(k, 4), 8) on disk and packed,
              where one sweep over the matrix costs nearly the same for many vectors as for one.
              At least 4 for interior targets.
    max_dim   largest search space; memory is about 2 max_dim + k + 12 block vectors.
    inner     largest number of inner solver steps per correction.
    verify    after k pairs converged, search on from new random vectors for missed ones.
    progress  called with a dict (iteration, matvecs, converged, wanted, residual).
    cancel    callable or Event; the best pairs so far are returned, `cancelled` is set.

    Matrices up to n = 400, and requests for a large part of the spectrum, are solved densely.
    If the iteration limit is reached the result still has the best pairs found, and
    `converged` says per pair whether the measured residual meets the tolerance.
    """
    op = Operator(A, cancel)
    n = op.n
    k = _check_k(k, n)
    sign, target = _parse_which(which)
    if not tol >= 0:
        raise ValueError("tol must not be negative")
    if max_iter < 0:
        raise ValueError("max_iter must not be negative")
    tol = max(float(tol), 20 * EPS)
    b, size, dense = jd_sizes(n, k, target is not None, isinstance(op.A, (DiskCSR, PackedCSR)),
                              block, max_dim)
    if dense:
        if n > 20_000:
            raise ValueError(f"k = {k} with max_dim = {size} is too much for n = {n}")
        return eigh_dense(op, k, which, tol=tol)

    dtype = op.dtype
    rng = np.random.default_rng(seed)

    def random(c):
        B = rng.standard_normal((n, c))
        if dtype.kind == "c":
            B = B + 1j * rng.standard_normal((n, c))
        return np.asfortranarray(B, dtype)

    start = random(0)
    if v0 is not None:
        start = np.asarray(v0)
        start = start.reshape(n, -1) if start.ndim == 1 else start
        if start.ndim != 2 or start.shape[0] != n or not np.isfinite(start).all():
            raise ValueError(f"v0 must be finite with {n} rows")
        if start.dtype.kind == "c" and dtype.kind != "c":
            raise ValueError("complex v0 for a real matrix")
        start = np.asfortranarray(start, dtype)[:, :size - 2 * b]
    prec = _Preconditioner(op, M, sign)
    steps = int(inner) if inner else (40 if target is None else 150)
    return _Run(op, k, which, sign, target, tol, b, size, steps, prec, random, start,
                verify, progress).solve(max_iter)


class _Run:
    def __init__(self, op, k, which, sign, target, tol, b, size, steps, prec, random, start,
                 verify, progress):
        self.__dict__.update({key: v for key, v in locals().items() if key != "self"})
        self.X = random(0)                      # locked vectors
        self.values = np.empty(0)
        self.norm = 0.0
        self.iterations = 0
        self.space = _Subspace(op.n, size, op.dtype, target)

    def apply(self, B):
        Y = self.op(B)
        if self.sign < 0:
            np.negative(Y, out=Y)
        return Y

    def key(self, values):
        return values if self.target is None else np.abs(values - self.target)

    def begin(self, B):
        """Start from block B and a few Krylov steps, which also estimate ||A||."""
        sp_, b = self.space, self.b
        sp_.m, sp_.prev = 0, None
        short = b - B.shape[1]
        if short > 0:
            B = np.hstack([B, self.random(short)])
        sp_.append(np.array(B, order="F"), self.X, self.apply)
        while sp_.m + 2 * b <= self.size and sp_.m < 12 + b:
            sp_.append(np.array(sp_.last[:, -b:], order="F"), self.X, self.apply)
        w = la.eigvalsh(sp_.H[:sp_.m, :sp_.m])
        self.norm = max(self.norm, np.abs(w).max())

    def solve(self, max_iter):
        lock_tol, message, cancelled, verified = 0.5 * self.tol, "", False, False
        try:
            check_hermitian(self.op, self.random(2))
            self.begin(self.start)
            self.checking = False
            while True:
                done = self.step(lock_tol)
                if len(self.values) >= self.k and not self.checking:
                    if not self.verify:
                        done = True
                    else:
                        self.checking, self.idle, done = True, 0, False
                        if self.iterations < max_iter:
                            self.begin(self.random(0))
                            continue
                if done:
                    out = self.result(method="jd", verified=self.verify)
                    if out.all_converged or lock_tol < 4 * EPS:
                        verified = self.verify
                        break
                    # locking errors added up: put everything back and tighten
                    lock_tol *= 0.25
                    X, self.X, self.values = self.X, self.random(0), np.empty(0)
                    self.checking = False
                    self.begin(X[:, :self.size - 2 * self.b])
                    continue
                if self.iterations >= max_iter:
                    message = f"stopped at the limit of {max_iter} iterations"
                    break
                self.expand(lock_tol)
                self.iterations += 1
        except _Cancelled:
            message, cancelled = "cancelled", True
        out = self.result(method="jd", verified=verified)
        out.cancelled = cancelled
        if not message and not out.all_converged:
            message = "the residuals stopped above the tolerance"
        elif message and out.all_converged and self.verify and not verified:
            message += "; all pairs converged but the check for missed ones did not finish"
        out.message = "; ".join(filter(None, (message, self.prec.note)))
        return out

    def step(self, lock_tol):
        """Extract candidates and lock converged ones. True when the search is complete."""
        sp_, b = self.space, self.b
        theta, S = sp_.extract(b)
        self.norm = max(self.norm, np.abs(theta).max())
        b = min(b, sp_.m)
        U = _times(sp_.V[:, :sp_.m], S[:, :b])
        r = sp_.image(S[:, :b], U) - U * theta[:b]
        _subtract(r, self.X, _inner(self.X, r))
        res = _norms(r)
        if self.progress:
            self.progress({"iteration": self.iterations, "matvecs": self.op.matvecs,
                           "converged": min(len(self.values), self.k), "wanted": self.k,
                           "residual": float(res[0])})
        goal = lock_tol * self.norm
        hit = res <= goal
        complete = better = False
        if self.checking:
            # Finished when the next candidate is clearly beyond the k-th pair, or when this
            # search has only turned up pairs that are no better (copies of the k-th level).
            worst = np.sort(self.key(self.values))[self.k - 1]
            slack = 4 * self.tol * self.norm
            need = 1 if self.target is None else 2      # interior: both sides compete
            clear = res[:need] < CLEAR * (self.key(theta[:need]) - worst)
            complete = clear.all() or self.idle >= IDLE * need
            found = self.key(theta[:b][hit])
            better = (found < worst - slack).any()
            self.idle += len(found)
        self.theta, self.U, self.r, self.res, self.S = theta[:b], U, r, res, S
        if hit.any() and not complete:
            self.X = np.asfortranarray(np.hstack([self.X, U[:, hit]]))
            self.values = np.append(self.values, theta[:b][hit])
            if better:
                # the old subspace is poor in whatever else was missed: search afresh
                self.idle = 0
                self.begin(self.random(0))
                return self.step(lock_tol)
            rest = np.r_[np.flatnonzero(~hit), np.arange(b, sp_.m)]
            keep = rest[:max(self.size - 2 * b, 1)]
            if len(keep):
                sp_.shrink(S[:, keep])
            else:
                sp_.m = 0
            sp_.prev = None
            # a new random direction, so that further copies and other symmetry blocks appear
            sp_.append(self.random(1), self.X, self.apply)
            if len(self.values) < self.k or self.checking:
                return self.step(lock_tol)
        return complete

    def expand(self, lock_tol):
        sp_, S, theta, res = self.space, self.S, self.theta, self.res
        if self.target is None:
            shift = theta - res
        else:
            # a shift at theta polishes whatever is there; when checking, the point is to
            # amplify what is nearer to the target
            near = res < (0 if self.checking else SWITCH) * np.abs(theta - self.target)
            shift = np.where(near, theta, self.target)
        T, reduction = _correction(self.apply, self.X, self.U, self.r, theta, shift, res,
                                   self.prec, self.steps, 0.5 * lock_tol * self.norm)
        self.prec.judge(reduction.min(), res[0], len(self.values))
        bad = ~np.isfinite(T).all(0) | (_norms(T) == 0)
        T[:, bad] = self.r[:, bad]
        b, m = T.shape[1], sp_.m
        T /= np.maximum(_norms(T), 1e-300)
        if m + b > self.size:
            p = min(max(self.b + 2, self.size // 3), self.size - 2 * b)
            Y = S[:, :p]
            if sp_.prev is not None:
                old = np.zeros((m, sp_.prev.shape[1]), S.dtype)
                old[:len(sp_.prev)] = sp_.prev
                Y = np.linalg.qr(np.hstack([Y, old]))[0]
            sp_.shrink(Y)
            sp_.prev = np.eye(sp_.m, b, dtype=S.dtype)
        else:
            sp_.prev = S[:, :b]
        sp_.append(T, self.X, self.apply)

    def result(self, **info):
        """Rayleigh-Ritz over the locked vectors (and candidates if there are too few)."""
        X, sp_, op = self.X, self.space, self.op
        missing = self.k - X.shape[1]
        if missing > 0 and sp_.m:
            S = sp_.extract(missing)[1][:, :missing]
            X = np.hstack([X, _times(sp_.V[:, :sp_.m], S)])
        cancel, op.cancel = op.cancel, None
        X, _, _ = _orthonormalise(np.array(X, order="F"), [])
        w, Z = la.eigh(_herm(_inner(X, op(X))))
        op.cancel = cancel
        at = _pick(w, self.k, self.which)
        out = finalise(op, w[at], _times(X, Z[:, at]), self.tol, self.norm, **info)
        out.iterations = self.iterations
        return out
