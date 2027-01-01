"""Optional compiled kernels (AVX2/FMA, Windows x64). Without them specnu uses numpy.

Build with ``python -m specnu.native.build``. Set ``SPECNU_NATIVE=0`` to disable.
"""
from __future__ import annotations

import ctypes
import math
import os
import pathlib
import sys
import threading
import weakref

import numpy as np

_DLL = pathlib.Path(__file__).with_name("specnu_native.dll")
_ABI = 4
_CPP, _ASM = 1, 2               # force the C++ or the MASM leaf kernels; 0 = the faster one
_LARGE_MIN = 16 << 20           # bytes; smaller outputs gain nothing from large pages
_BAD_ARGUMENT, _NO_AVX2, _NO_MEMORY, _NOT_SORTED, _NOT_FINITE, _TOO_MANY, _DIVERGED = range(1, 8)

_lock = threading.Lock()
_state: tuple | None = None     # (dll or None, reason), set on first use


def _open(path) -> tuple:
    if os.environ.get("SPECNU_NATIVE", "").strip() == "0":
        return None, "disabled by SPECNU_NATIVE=0"
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, "only built for Windows x64"
    if not path.is_file():
        return None, "not built; run: python -m specnu.native.build"
    kernel32 = ctypes.WinDLL("kernel32")
    old = ctypes.c_uint32()
    kernel32.SetThreadErrorMode(0x8001, ctypes.byref(old))     # no dialog box for a bad file
    try:
        dll = ctypes.CDLL(str(path))
        dll.specnu_abi.restype = ctypes.c_int
        if dll.specnu_abi() != _ABI:
            return None, "the DLL is from another version; run: python -m specnu.native.build"
        i64, f64, ptr, i32 = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p, ctypes.c_int
        for name, res, args in [
                ("cpu_ok", i32, []), ("shutdown", None, []),
                ("voigt_sum", i32, [f64, f64, i64, ptr, ptr, i64, f64, f64, ptr, i32, i32]),
                ("voigt_lines", i32, [f64, f64, i64, ptr, ptr, ptr, i64, f64, ptr, i32, i32]),
                ("minmax", i32, [ptr, i64, i64, ptr, ptr, i32, i32]),
                ("lines", i32, [ptr, ptr, ptr, i64, ptr, f64, f64, f64, f64, i64, i32, i32,
                                ptr, ptr, ptr]),
                ("lines_copy", None, [ptr] * 6), ("lines_free", None, [ptr]),
                ("blocks", i32, [ptr, i64, ptr, ptr, i32]),
                ("sinkhorn", i32, [ptr, i64, ptr, i64, f64, i32, i32, f64, ptr, i32]),
                ("batch", i32, [ptr, ptr, ptr, i64, ptr, ptr, i64, ptr, i64, i64, f64, f64, f64, i64,
                                f64, f64, i64, ptr, ptr, ptr, ptr, ptr, ptr, i32]),
                ("alloc", ptr, [ctypes.c_size_t, ctypes.POINTER(i32)]), ("free", None, [ptr]),
                ("info", None, [ctypes.c_char_p, ctypes.c_size_t])]:
            fn = getattr(dll, "specnu_" + name)
            fn.restype, fn.argtypes = res, args
        if not dll.specnu_cpu_ok():
            return None, "the CPU or the operating system does not support AVX2 and FMA"
    except (OSError, AttributeError) as e:
        return None, f"the DLL cannot be used: {e}"
    finally:
        kernel32.SetThreadErrorMode(old, None)
    return dll, "ok"


def _load():
    global _state
    if _state is None:
        with _lock:
            if _state is None:
                _state = _open(_DLL)
    return _state[0]


def _need():
    dll = _load()
    if dll is None:
        raise RuntimeError(f"The native kernels are not available: {_state[1]}")
    return dll


def available() -> bool:
    """True if the DLL is present and usable on this CPU."""
    return _load() is not None


def info() -> dict:
    """Compiler, threads, CPU features and large pages. `reason` says why it is unavailable."""
    dll = _load()
    out = {"available": dll is not None, "reason": _state[1], "compiler": None, "threads": 0,
           "cpu_features": [], "large_pages": False, "large_pages_reason": "not loaded"}
    if dll is not None:
        text = ctypes.create_string_buffer(1024)
        dll.specnu_info(text, len(text))
        for line in text.value.decode().splitlines():
            key, value = line.split("=", 1)
            out[key] = int(value) if value.isdigit() else value
        out["large_pages"] = bool(out["large_pages"])
        out["cpu_features"] = ["avx2", "fma"]
    return out


def _limit(threads):
    """The number of threads for a call: 0 means all, or the share that map_tasks gave to this task."""
    from ..core.parallel import budget
    return threads or budget()


def _vector(a, name) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 1 or a.dtype.kind not in "fiub":
        raise ValueError(f"{name} must be a one-dimensional array of real numbers.")
    return np.require(a, np.float64, "CA")


def _ptr(a):
    return a.ctypes.data


def _zeros(dll, n) -> np.ndarray:
    """np.zeros, or large pages for a big result if this process may use them."""
    if n * 8 < _LARGE_MIN or not info()["large_pages"]:
        return np.zeros(n)
    large = ctypes.c_int()
    p = dll.specnu_alloc(n * 8, ctypes.byref(large))
    if not p:
        raise MemoryError(f"Cannot allocate {n} points.")
    block = (ctypes.c_double * n).from_address(p)      # the array keeps `block` alive
    weakref.finalize(block, dll.specnu_free, p).atexit = False
    return np.frombuffer(block, np.float64)


def voigt_sum(x0, dx, n, freq, intensity, doppler, lorentz, *, _threads=0, _options=0) -> np.ndarray:
    """Sum of unit-area Voigt profiles times `intensity` at x0 + i*dx, i < n. Widths are HWHM;
    `lorentz` may be an array with one for every line."""
    dll = _need()
    x0, dx, n, doppler = float(x0), float(dx), int(n), float(doppler)
    freq, intensity = _vector(freq, "freq"), _vector(intensity, "intensity")
    each = None
    if np.ndim(lorentz):
        each = _vector(lorentz, "lorentz")
        if len(each) != len(freq):
            raise ValueError("freq and lorentz must have the same length.")
        if not (each >= 0).all() or doppler == 0 and not (each > 0).all():
            raise ValueError("Every line needs a width greater than 0, and none may be negative.")
        lorentz = each.max(initial=0.0) if len(each) else 1.0
    lorentz = float(lorentz)
    if len(freq) != len(intensity):
        raise ValueError("freq and intensity must have the same length.")
    if n < 0:
        raise ValueError("The number of points must not be negative.")
    if not (math.isfinite(x0) and math.isfinite(dx) and math.isfinite(x0 + dx * n)):
        raise ValueError("The grid must be finite.")
    if not (0 <= doppler < math.inf and 0 <= lorentz < math.inf and doppler + lorentz > 0):
        raise ValueError("At least one line width must be greater than 0, and both must be "
                         "finite and not negative.")
    out = _zeros(dll, n)
    width, scale = max(doppler, lorentz), 1.0
    if not 1e-6 <= width <= 1e6:        # keep high powers of the width in range; exact
        scale = math.ldexp(1.0, max(-1000, min(1000, -math.frexp(width)[1])))
        x0, dx, freq = x0 * scale, dx * scale, freq * scale
        doppler, lorentz = doppler * scale, lorentz * scale
        each = None if each is None else each * scale
    for _ in range(2):
        if each is None:
            status = dll.specnu_voigt_sum(x0, dx, n, _ptr(freq), _ptr(intensity), len(freq), doppler,
                                          lorentz, _ptr(out), _limit(_threads), _options)
        else:
            status = dll.specnu_voigt_lines(x0, dx, n, _ptr(freq), _ptr(intensity), _ptr(each),
                                            len(freq), doppler, _ptr(out), _limit(_threads), _options)
        if status != _NOT_SORTED:
            break
        order = np.argsort(freq, kind="stable")
        freq, intensity = freq[order], intensity[order]
        each = None if each is None else each[order]
        out[:] = 0
    if status == _NO_MEMORY:
        raise MemoryError("Not enough memory for the line profile.")
    if status:
        raise ValueError("freq and intensity must be finite." if status == _NOT_FINITE else
                         "The grid is too far from 0 for this line width.")
    if scale != 1:
        out *= scale
    return out


def minmax(y, bins, *, _threads=0, _options=0) -> tuple[np.ndarray, np.ndarray]:
    """Minimum and maximum of each of `bins` slices; slice b starts at int(len(y)*b/bins).

    A slice without samples (bins > len(y)) gives the sample at its start, and a NaN in a slice
    gives NaN, both as numpy's reduceat does.
    """
    dll = _need()
    y, bins = _vector(y, "y"), int(bins)
    if bins < 0 or (bins and not len(y)):
        raise ValueError("bins must not be negative, and y must not be empty.")
    lo, hi = np.empty(bins), np.empty(bins)
    if bins and dll.specnu_minmax(_ptr(y), len(y), bins, _ptr(lo), _ptr(hi), _limit(_threads), _options):
        raise ValueError("Bad arguments for minmax.")
    return lo, hi


# ---- line list and eigenvalues: structs of kernels.h ------------------------------------------

_i, _p, _d = np.int64, np.uintp, np.float64
_VECTORS = np.dtype([("v", _p), ("rows", _i), ("cols", _i), ("row_step", _i), ("col_step", _i),
                     ("imag", _i), ("energy", _p), ("weight", _p)])
_TERM = np.dtype([("weight", _d), ("indptr", _p), ("indices", _p), ("data", _p), ("rows", _i),
                  ("row0", _i), ("col0", _i), ("group", _i)])
_BLOCK = np.dtype([("n", _i), ("count", _i), ("at", _p), ("re", _p), ("im", _p), ("e_count", _i),
                   ("e_sets", _i), ("e_at", _p), ("e_re", _p), ("e_im", _p), ("energy", _p),
                   ("vectors", _p), ("expect", _p)])


_BATCH_BLOCK = np.dtype([("n", _i), ("count", _i), ("at", _p), ("re", _p), ("im", _p),
                         ("degeneracy", _d), ("g_count", _i), ("g_sets", _i), ("g_at", _p), ("g_re", _p), ("g_im", _p)])


class TooManyLines(ValueError):
    pass


def _vectors(levels, weight=None):
    rows = []
    e = levels.energy
    for b, v in enumerate(levels.vectors):
        at = 8 * int(levels.offset[b])
        if v.dtype not in (np.float64, np.complex128) or v.ndim != 2:
            raise ValueError("Eigenvectors must be float64 or complex128 matrices.")
        rows.append((_ptr(v), *v.shape, v.strides[0] // 8, v.strides[1] // 8,
                     int(v.dtype.kind == "c"), _ptr(e) + at,
                     _ptr(weight) + at if weight is not None else 0))
    return np.array(rows, _VECTORS)


def line_list(lower, upper, pairs, terms, *, weight, origin, kt, cutoff, noise, max_lines,
              _threads=0, _options=0):
    """Lines of all block pairs: (freq, intensity, pair, lower column, upper column, strongest).

    `pairs` is an int64 array of rows (lower block, upper block, first term, number of terms) and
    `terms` a list of (weight, csr matrix, row, column, group). The intensity is
    weight[lower level] * S * nu * (1 - exp(-nu/kt)). Lines at or below `cutoff` times the
    strongest may or may not be among the result.
    """
    dll = _need()
    weight = np.require(weight, np.float64, "C")
    low, up = _vectors(lower, weight), _vectors(upper)
    pairs = np.require(pairs, np.int64, "C").reshape(-1, 4)
    table = np.array([(w, *_pointers(m), m.shape[0], r, c, g) for w, m, r, c, g in terms], _TERM)
    if len(pairs) and not ((pairs[:, :2] >= 0).all() and pairs[:, 0].max() < len(low)
                           and pairs[:, 1].max() < len(up)
                           and (pairs[:, 2] >= 0).all() and (pairs[:, 2:].sum(1) <= len(table)).all()):
        raise ValueError("A pair refers to a block or term that does not exist.")
    for (i, j, first, n) in pairs.tolist():     # a wrong operator must not read out of bounds
        for _, m, r, c, _ in terms[first:first + n]:
            if r + m.shape[0] > low["rows"][i] or c + m.shape[1] > up["rows"][j]:
                raise ValueError("The dipole operator does not fit the eigenvectors.")
    handle, count, best = ctypes.c_void_p(), ctypes.c_int64(), ctypes.c_double()
    status = dll.specnu_lines(_ptr(low), _ptr(up), _ptr(pairs), len(pairs), _ptr(table), origin, kt,
                              cutoff, noise, max_lines, _limit(_threads), _options, ctypes.byref(handle),
                              ctypes.byref(count), ctypes.byref(best))
    if status == _TOO_MANY:
        raise TooManyLines
    if status == _NO_MEMORY:
        raise MemoryError("Not enough memory for the line list.")
    if status:
        raise ValueError("Bad arguments for the line list.")
    try:
        n = count.value
        freq, intensity = np.empty(n), np.empty(n)
        pair, i, j = (np.empty(n, np.int32) for _ in range(3))
        dll.specnu_lines_copy(handle, *map(_ptr, (freq, intensity, pair, i, j)))
    finally:
        dll.specnu_lines_free(handle)
    return freq, intensity, pair, i, j, best.value


def _pointers(m):
    """Addresses of the three arrays of a CSR matrix with 32-bit indices."""
    found = getattr(m, "_specnu", None)
    if found is None:
        if m.format != "csr" or m.indices.dtype != np.int32 or m.indptr.dtype != np.int32 \
                or m.data.dtype != np.float64:
            raise ValueError("Dipole operators must be real CSR matrices with 32-bit indices.")
        m.check_format(full_check=True)
        found = m._specnu = _ptr(m.indptr), _ptr(m.indices), _ptr(m.data)
    return found


def sinkhorn(a, b, r, k, iterations, tol, *, _threads=0) -> np.ndarray:
    """See :func:`specnu.core.transport.sinkhorn`; in units of rho + eps/2. Rows have unit sum."""
    dll = _need()
    a, b = np.require(a, np.float64, "C"), _vector(b, "b")
    if a.ndim != 2 or a.shape[1] != len(b):
        raise ValueError("The spectra must have the same number of points.")
    loss = np.empty(len(a))
    status = dll.specnu_sinkhorn(_ptr(a), len(a), _ptr(b), len(b), r, k, iterations, tol, _ptr(loss),
                                 _limit(_threads))
    if status == _NO_MEMORY:
        raise MemoryError("Not enough memory for the transport loss.")
    if status:
        raise ValueError("Bad arguments for the transport loss.")
    return loss


_lapack_at: dict = {}


def _lapack():
    """Addresses of dsyevd and zheevd in the LAPACK that scipy uses."""
    if not _lapack_at:
        from scipy.linalg import cython_lapack
        name, get = ctypes.pythonapi.PyCapsule_GetName, ctypes.pythonapi.PyCapsule_GetPointer
        name.restype, name.argtypes = ctypes.c_char_p, [ctypes.py_object]
        get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
        for f in ("dsyevd", "zheevd"):
            capsule = cython_lapack.__pyx_capi__[f]
            _lapack_at[f] = get(capsule, name(capsule))
    return _lapack_at["dsyevd"], _lapack_at["zheevd"]


def eigh_blocks(jobs, *, _threads=0):
    """Eigenvalues, eigenvectors and expectation values of many Hermitian matrices.

    Each job is (n, at, values, e_at, e_values): H.flat[at] += values, with at least the lower
    triangle, and e_values of shape (matrices, len(e_at)) for the expectation values. The caller
    has to limit the BLAS to one thread.
    """
    dll = _need()
    rows, out, keep = [], [], []
    for n, at, values, e_at, e_values in jobs:
        cplx = values.dtype.kind == "c"
        at, e_at = np.require(at, np.int64, "C"), np.require(e_at, np.int64, "C")
        re = np.require(values.real, np.float64, "C")
        im = np.require(values.imag, np.float64, "C") if cplx else None
        e_re = np.require(e_values.real, np.float64, "C")
        e_im = np.require(e_values.imag, np.float64, "C") if e_values.dtype.kind == "c" else None
        for a, v in ((at, re), (e_at, e_re)):
            if v.shape[-1] != len(a) or len(a) and not 0 <= a.min() <= a.max() < n * n:
                raise ValueError("An element lies outside the matrix.")
        if e_im is not None and not cplx:
            e_im = None         # the expectation value of an imaginary part vanishes
        w, v, e = np.empty(n), np.empty((n, n), complex if cplx else float), np.empty((len(e_re), n))
        keep.append((at, re, im, e_at, e_re, e_im))
        out.append((w, v, e))
        rows.append((n, len(at), _ptr(at), _ptr(re), 0 if im is None else _ptr(im), len(e_at),
                     len(e_re), _ptr(e_at), _ptr(e_re), 0 if e_im is None else _ptr(e_im),
                     _ptr(w), _ptr(v), _ptr(e)))
    table = np.array(rows, _BLOCK)
    table = table[np.argsort(-table["n"], kind="stable")]       # large ones first, to end together
    status = dll.specnu_blocks(_ptr(table), len(table), *_lapack(), _limit(_threads))
    if status == _NO_MEMORY:
        raise MemoryError("Not enough memory for the levels.")
    if status:
        raise np.linalg.LinAlgError("Eigenvalues did not converge")
    return out


class BatchModel:
    """The matrices of one or two states and the dipole operators between them, for batch.cpp.

    `states` has a list of (n, at, coefficients [elements, constants], degeneracy) per state, `spin` the
    projectors on the nuclear-spin classes for the lower blocks, [classes, n, n] each, or None. `weight`
    gives the weight of each term as a constant part and one part for each of six dipole components: mu
    and the columns `second` of a trial (-1 if there are none).
    """

    def __init__(self, states, spin, pairs, terms, weight, second=(-1, -1, -1)):
        self._keep, self._states = [], []
        self.constants = states[0][0][2].shape[1]
        for s, blocks in enumerate(states):
            rows = []
            for b, (n, at, c, degeneracy) in enumerate(blocks):
                at = self._hold(at, np.int64)
                if c.shape != (len(at), self.constants) or len(at) and not 0 <= at.min() <= at.max() < n * n:
                    raise ValueError("An element lies outside the matrix.")
                g = (0, 0, 0, 0, 0)
                if spin is not None and s == 0:
                    G = np.asarray(spin[b])
                    if G.ndim != 3 or G.shape[1:] != (n, n) or not 0 < len(G) <= 4:
                        raise ValueError("A weight matrix has the wrong size.")
                    k = np.arange(n * n, dtype=np.int64)
                    g = (n * n, len(G), _ptr(self._hold(k, np.int64)), _ptr(self._hold(G.real.ravel())),
                         _ptr(self._hold(G.imag.ravel())) if G.dtype.kind == "c" and c.dtype.kind == "c" else 0)
                rows.append((n, len(at), _ptr(at), _ptr(self._hold(c.real)),
                             _ptr(self._hold(c.imag)) if c.dtype.kind == "c" else 0, degeneracy, *g))
            table = self._hold(np.array(rows, _BATCH_BLOCK), None)
            self._states.append(self._hold(np.array([len(rows), self.constants, _ptr(table)], np.int64)
                                           , np.int64))
        self.pairs = self._hold(np.reshape(pairs, (-1, 4)), np.int64)
        size = [[b[0] for b in blocks] for blocks in (states[0], states[-1])]
        for i, j, first, n in self.pairs.tolist():
            for _, m, r, c, _ in terms[first:first + n]:
                if r + m.shape[0] > size[0][i] or c + m.shape[1] > size[1][j]:
                    raise ValueError("The dipole operator does not fit the matrices.")
        self._terms = terms
        self.table = np.array([(w, *_pointers(m), m.shape[0], r, c, g) for w, m, r, c, g in terms], _TERM)
        self.weight = self._hold(np.reshape(weight, (-1, 7)))
        if len(self.weight) != len(terms):
            raise ValueError("Every term needs its weights.")
        self._second = self._hold(second, np.int64)
        if self._second.shape != (3,) or self._second.max() >= self.constants * len(self._states):
            raise ValueError("The columns of the second dipole are wrong.")

    def _hold(self, a, dtype=np.float64):
        a = np.require(a, dtype, "C")
        self._keep.append(a)
        return a

    def run(self, trials, *, strength, cutoff, noise, max_lines, x0, dx, n, _threads=0):
        """(spectra, status, logarithms of the partition functions); status 0 means that the spectrum
        is valid."""
        dll = _need()
        trials = np.require(trials, np.float64, "C")
        if trials.ndim != 2 or trials.shape[1] != self.constants * len(self._states) + 14:
            raise ValueError("The trials have the wrong shape.")
        out, status = np.empty((len(trials), n)), np.empty(len(trials), np.int32)
        log_q = np.empty(len(trials))
        failed = dll.specnu_batch(
            _ptr(self._states[0]), _ptr(self._states[-1]), _ptr(self.pairs), len(self.pairs),
            _ptr(self.table), _ptr(self.weight), len(self.table), _ptr(trials), len(trials),
            trials.shape[1], strength, cutoff, noise, max_lines, x0, dx, n, _ptr(self._second), *_lapack(),
            _ptr(out), _ptr(status), _ptr(log_q), _limit(_threads))
        if failed:
            raise ValueError("Bad arguments for a batch of spectra.")
        return out, status, log_q
