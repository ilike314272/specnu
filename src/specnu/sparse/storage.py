"""CSR matrices in memory-mapped files, for matrices larger than memory.

A matrix is a directory:

    header.json   format, version, shape, nnz, dtypes
    indptr.bin    <i8, rows + 1
    indices.bin   <i4 (or <i8 above 2^31 columns), nnz
    data.bin      <f8 or <c16, nnz

The builder writes row chunks into a sibling ".partial" directory and renames it at the very
end, so an interrupted build never looks like a matrix. Files are untrusted: the compiled
kernels do no bounds checks, so `DiskCSR` checks sizes, indptr and every column index on open.

A product maps one block of rows per thread and unmaps it afterwards. That bounds the resident
part of the matrix on every system without platform calls. Measured on Windows 11 with an NVMe
disk, 3 GB, 8 threads: 1.9 GB/s cold and 10 GB/s from the file cache. FILE_FLAG_SEQUENTIAL_SCAN
made no difference to mappings, PrefetchVirtualMemory gained nothing at 8 threads, and one
persistent map trimmed with VirtualUnlock was slower (1.3 and 8.5 GB/s), so none are used.
"""
from __future__ import annotations

import json
import mmap
import os
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse import _sparsetools

FORMAT, VERSION = "specnu-csr", 1
DEFAULT_BUDGET = 1 << 30
MIN_BUDGET = 8 << 20
_FILES = ("indptr.bin", "indices.bin", "data.bin")
_HEADER = "header.json"
_MAX_HEADER = 1 << 16
_BLOCK = 16 << 20                               # larger blocks gain nothing
_GRAIN = mmap.ALLOCATIONGRANULARITY

WORKERS = min(8, os.cpu_count() or 1)
# scipy's CSR kernels release the GIL (measured: 8 right-hand sides, 96 ms on 1 thread,
# 18 ms on 8), so plain threads over row blocks are enough.
_pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="specnu-sparse")


class FormatError(ValueError):
    """The directory is not a valid specnu CSR matrix."""


def run_blocks(fn, blocks):
    """Run fn over blocks in order on the shared pool; returns the list of results."""
    if len(blocks) < 2:
        return [fn(b) for b in blocks]
    futures = [_pool.submit(fn, b) for b in blocks]
    try:
        return [f.result() for f in futures]
    except BaseException:
        for f in futures:
            f.cancel()
        for f in futures:                       # nothing may still use the maps on return
            if not f.cancelled():
                f.exception()
        raise


def _kernel(cols, indptr, indices, data, X, Y):
    """Y += A X for C-contiguous 2-D X and Y of the same dtype as data."""
    rows, b = Y.shape
    if b == 1:
        _sparsetools.csr_matvec(rows, cols, indptr, indices, data, X.reshape(-1), Y.reshape(-1))
    else:
        _sparsetools.csr_matvecs(rows, cols, b, indptr, indices, data,
                                 X.reshape(-1), Y.reshape(-1))


class _Product:
    """matvec, matmat and @ on top of _add(X, Y), which does Y += A X."""

    def matmat(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[0] != self.shape[1]:
            raise ValueError(f"shape mismatch: {self.shape} @ {X.shape}")
        dtype = np.result_type(self.dtype, X.dtype, np.float64)
        X = np.ascontiguousarray(X, dtype)
        Y = np.zeros((self.shape[0], X.shape[1]), dtype)
        if X.shape[1]:
            if dtype.kind == "c" and self.dtype.kind == "f":    # two real columns per complex
                self._add(X.view(np.float64), Y.view(np.float64))
            else:
                self._add(X, Y)
        return Y

    def matvec(self, x):
        x = np.asarray(x)
        y = self.matmat(x.reshape(-1, 1))
        return y.reshape(-1) if x.ndim == 1 else y

    def __matmul__(self, x):
        return self.matvec(x) if np.ndim(x) == 1 else self.matmat(x)

    # Subclasses have _visit(fn): fn(row0, row1, indptr, indices, data) over blocks of rows,
    # on the pool. Arrays are only valid during the call; a long row may come in pieces, in
    # order and on one thread.
    def _add(self, X, Y):
        self._visit(lambda a, b, p, i, d: _kernel(self.shape[1], p, i, d, X, Y[a:b]))

    def diagonal(self):
        out = np.zeros(min(self.shape), self.dtype)

        def diag(a, b, p, i, d):
            n = min(b, len(out)) - a
            if n > 0:
                part = np.zeros(n, self.dtype)
                _sparsetools.csr_diagonal(a, b - a, self.shape[1], p, i, d, part)
                out[a:a + n] += part
        self._visit(diag)
        return out

    def toarray(self):
        """Dense array, filled block by block."""
        out = np.zeros(self.shape, self.dtype)
        self._visit(lambda a, b, p, i, d: _sparsetools.csr_todense(
            b - a, self.shape[1], p, i, d, out[a:b]))
        return out


class MemCSR(_Product):
    """Threaded products with an in-memory scipy matrix (shares its arrays when it can)."""

    def __init__(self, A):
        A = sp.csr_array(A)
        if A.dtype not in (np.float64, np.complex128):
            A = A.astype(np.complex128 if A.dtype.kind == "c" else np.float64)
        self.A, self.shape, self.dtype, self.nnz = A, A.shape, A.dtype, A.nnz
        parts = min(4 * WORKERS, self.nnz // 20_000 + 1)
        cuts = np.searchsorted(A.indptr, np.linspace(0, A.nnz, parts + 1)[1:-1])
        cuts = np.unique(np.r_[0, cuts, A.shape[0]])
        self._blocks = list(zip(cuts[:-1].tolist(), cuts[1:].tolist()))

    def _visit(self, fn):
        A = self.A

        def work(block):
            a, b = block
            lo, hi = A.indptr[a], A.indptr[b]
            fn(a, b, A.indptr[a:b + 1] - lo, A.indices[lo:hi], A.data[lo:hi])
        run_blocks(work, self._blocks)


class CSRBuilder:
    """Write a matrix in row chunks. Use as a context manager, or call finish() or abort().

        with CSRBuilder(path, (n, n), complex) as b:
            for rows in chunks:
                b.append(rows)          # scipy sparse or dense, (any, n), next rows in order
        A = DiskCSR(path)
    """

    def __init__(self, path, shape, dtype=np.float64, *, overwrite=False):
        self.path = Path(path).absolute()
        self.shape = tuple(int(s) for s in shape)
        if len(self.shape) != 2 or min(self.shape) < 0:
            raise ValueError("shape must be two non-negative integers")
        self.dtype = np.dtype("<c16" if np.dtype(dtype).kind == "c" else "<f8")
        self.index_dtype = np.dtype("<i4" if self.shape[1] <= 2 ** 31 - 1 else "<i8")
        self.overwrite = overwrite
        if self.path.exists():
            self._check_replaceable()
        self._tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex[:8]}.partial")
        self._tmp.mkdir(parents=True)
        self._files = [open(self._tmp / n, "wb") for n in _FILES]
        self._files[0].write(np.zeros(1, "<i8"))
        self.rows = self.nnz = 0
        self._open, self.finished = True, False

    def _check_replaceable(self):
        if not self.overwrite:
            raise FileExistsError(f"{self.path} already exists")
        names = {p.name for p in self.path.iterdir()} if self.path.is_dir() else {"?"}
        if _HEADER not in names or names - {_HEADER, *_FILES}:
            raise FileExistsError(f"{self.path} is not a CSR matrix; not overwriting it")

    def append(self, chunk):
        if not self._open:
            raise ValueError("the builder is closed")
        C = sp.csr_array(chunk, copy=True)      # sum_duplicates works in place
        if C.ndim != 2 or C.shape[1] != self.shape[1]:
            raise ValueError(f"chunk has shape {C.shape}, expected (rows, {self.shape[1]})")
        if self.rows + C.shape[0] > self.shape[0]:
            raise ValueError("more rows than the declared shape")
        if C.dtype.kind == "c" and self.dtype.kind != "c":
            raise ValueError("complex chunk in a real matrix")
        C.sum_duplicates()
        if not np.isfinite(C.data).all():
            raise ValueError("matrix values must be finite")
        self._files[0].write(np.ascontiguousarray(C.indptr[1:].astype("<i8") + self.nnz))
        self._files[1].write(np.ascontiguousarray(C.indices[:C.nnz], self.index_dtype))
        self._files[2].write(np.ascontiguousarray(C.data[:C.nnz], self.dtype))
        self.rows += C.shape[0]
        self.nnz += int(C.nnz)

    def finish(self):
        """Flush to disk, then make the matrix visible under its path in one rename."""
        if not self._open:
            raise ValueError("the builder is closed")
        if self.rows != self.shape[0]:
            raise ValueError(f"got {self.rows} rows, expected {self.shape[0]}")
        header = {"format": FORMAT, "version": VERSION, "shape": list(self.shape),
                  "nnz": self.nnz, "dtype": self.dtype.str, "index_dtype": self.index_dtype.str}
        self._files.append(open(self._tmp / _HEADER, "wb"))
        self._files[-1].write(json.dumps(header, indent=1).encode())
        for f in self._files:
            f.flush()
            os.fsync(f.fileno())
            f.close()
        old = None
        if self.path.exists():
            self._check_replaceable()
            old = self._tmp.with_suffix(".old")
            os.rename(self.path, old)
        try:
            os.rename(self._tmp, self.path)
        except OSError:
            if old:
                os.rename(old, self.path)
            raise
        self._open, self.finished = False, True
        if old:
            _remove(old)

    def abort(self):
        """Discard everything written so far."""
        if self._open:
            self._open = False
            for f in self._files:
                f.close()
            _remove(self._tmp)

    def __enter__(self):
        return self

    def __exit__(self, kind, *exc):
        try:
            if kind is None and self._open:
                self.finish()
        finally:
            self.abort()


def _remove(directory):
    for name in (_HEADER, *_FILES):
        (directory / name).unlink(missing_ok=True)
    directory.rmdir()


def save_csr(path, A, *, chunk_rows=65536, overwrite=False):
    """Write a scipy sparse or dense matrix to `path`."""
    A = sp.csr_array(A)
    with CSRBuilder(path, A.shape, A.dtype, overwrite=overwrite) as b:
        for r in range(0, A.shape[0], chunk_rows):
            b.append(A[r:r + chunk_rows])


def _read_header(path):
    try:
        with open(path / _HEADER, "rb") as f:
            raw = f.read(_MAX_HEADER + 1)
        if len(raw) > _MAX_HEADER:
            raise FormatError("header is too large")
        h = json.loads(raw)
    except FileNotFoundError:
        raise FormatError(f"{path} is not a CSR matrix (no {_HEADER})") from None
    except (ValueError, RecursionError) as e:
        raise FormatError(f"unreadable header: {e}") from None
    if not isinstance(h, dict) or h.get("format") != FORMAT:
        raise FormatError("not a specnu CSR matrix")
    if type(h.get("version")) is not int or h["version"] != VERSION:
        raise FormatError(f"unsupported version {h.get('version')!r}")

    def size(v):
        return type(v) is int and 0 <= v < 2 ** 48
    shape = h.get("shape")
    if not (isinstance(shape, list) and len(shape) == 2 and all(map(size, shape))
            and size(h.get("nnz"))):
        raise FormatError("bad shape or nnz")
    if h.get("dtype") not in ("<f8", "<c16") or h.get("index_dtype") not in ("<i4", "<i8"):
        raise FormatError("bad dtype")
    return tuple(shape), h["nnz"], np.dtype(h["dtype"]), np.dtype(h["index_dtype"])


class DiskCSR(_Product):
    """A CSR matrix on disk with threaded products and bounded resident memory.

    `memory_budget` (bytes) limits the mapped part of the matrix. Vectors are the caller's.
    A matrix that fits in the budget stays mapped between products. Opening reads indptr and
    indices once to validate them. Products on one instance are serialised by a lock.

    Close it (or use `with`) before deleting the files: Windows refuses to delete them while
    they are open. Do not modify the files while the matrix is open.
    """

    def __init__(self, path, *, memory_budget=DEFAULT_BUDGET):
        self.path = Path(path).absolute()
        self._files, self._whole, self._lock = [], None, threading.RLock()
        self.shape, self.nnz, dtype, self._itype = _read_header(self.path)
        self.dtype = dtype.newbyteorder("=")
        self._dtypes = (np.dtype("<i8"), self._itype, dtype)
        counts = (self.shape[0] + 1, self.nnz, self.nnz)
        try:
            for name, dt, count in zip(_FILES, self._dtypes, counts):
                try:
                    self._files.append(open(self.path / name, "rb", buffering=0))
                except OSError as e:
                    raise FormatError(f"cannot open {name}: {e}") from None
                if os.fstat(self._files[-1].fileno()).st_size != dt.itemsize * count:
                    raise FormatError(f"{name} has the wrong size (truncated or corrupt)")
            self.set_budget(memory_budget)
            run_blocks(self._check_indices, self._blocks)
        except BaseException:
            self.close()
            raise

    def set_budget(self, memory_budget):
        """Change the budget; cheap, because the column indices are not checked again."""
        if memory_budget < MIN_BUDGET:
            raise ValueError(f"memory_budget must be at least {MIN_BUDGET} bytes")
        with self._lock:
            for m in self._whole or ():
                _close_map(m)
            self._whole, self.memory_budget = None, int(memory_budget)
            # each thread holds one block: its pages, the rebased indptr and alignment slack
            limit = min(_BLOCK, self.memory_budget // WORKERS - 6 * _GRAIN)
            self._max_nnz = limit // (self._itype.itemsize + self._dtypes[2].itemsize)
            self._blocks = self._partition(limit)
            total = sum(os.fstat(f.fileno()).st_size for f in self._files)
            if total + limit <= self.memory_budget and self.nnz:
                self._whole = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                               for f in self._files]

    # -- mapped access --------------------------------------------------------------------
    def _map(self, which, start, stop):
        """Elements [start, stop) of one file, and the mapping to close (or None)."""
        dt = self._dtypes[which]
        if stop <= start:
            return np.empty(0, dt.newbyteorder("=")), None
        if self._whole:
            m, arr = None, np.frombuffer(self._whole[which], dt, stop - start,
                                         start * dt.itemsize)
        else:
            lo = start * dt.itemsize
            base = lo - lo % _GRAIN
            m = mmap.mmap(self._files[which].fileno(), stop * dt.itemsize - base,
                          access=mmap.ACCESS_READ, offset=base)
            arr = np.frombuffer(m, dt, stop - start, lo - base)
        return (arr if sys.byteorder == "little" else arr.astype(dt.newbyteorder("="))), m

    def _with(self, spans, fn):
        """fn(*arrays) for [(file, start, stop)], unmapping afterwards."""
        maps, arrays = [], []
        try:
            for span in spans:
                arr, m = self._map(*span)
                arrays.append(arr)
                maps.append(m)
                del arr
            return fn(*arrays)
        finally:
            arrays.clear()
            for m in maps:
                if m is not None:
                    _close_map(m)

    def _partition(self, limit):
        """Check indptr and cut the rows into blocks [(row0, row1, nnz0, nnz1)]."""
        item = self._itype.itemsize + self._dtypes[2].itemsize
        blocks, step, last, n = [], 1 << 17, 0, self.shape[0]

        def scan(ptr, r):
            if ptr[0] != last or (ptr[1:] < ptr[:-1]).any() or ptr[-1] > self.nnz:
                return None
            cost = (ptr - ptr[0]) * item + 16 * np.arange(len(ptr), dtype=np.int64)
            a = 0
            while a < len(ptr) - 1:
                b = int(np.searchsorted(cost, cost[a] + limit, "right")) - 1
                b = max(b, a + 1)               # a single huge row is split in _add
                blocks.append((r + a, r + b, int(ptr[a]), int(ptr[b])))
                a = b
            return int(ptr[-1])
        for r in range(0, n, step):
            last = self._with([(0, r, min(r + step, n) + 1)], lambda p, r=r: scan(p, r))
            if last is None:
                raise FormatError("indptr is not a valid row index")
        if n == 0:
            last = self._with([(0, 0, 1)], lambda p: int(p[0]))
        if last != self.nnz:
            raise FormatError("indptr does not end at nnz")
        return blocks

    def _pieces(self, lo, hi):
        step = max(self._max_nnz, 1)
        return [(s, min(s + step, hi)) for s in range(lo, hi, step)]

    def _check_indices(self, block):
        # checked outside the callback: a traceback into it would keep the map alive
        for lo, hi in self._pieces(*block[2:]):
            if not self._with([(1, lo, hi)],
                              lambda i: i.min() >= 0 and i.max() < self.shape[1]):
                raise FormatError("column index out of range")

    def _visit(self, fn):
        """fn(row0, row1, indptr, indices, data) over all blocks, threaded, in file order."""
        def work(block):
            a, b, lo, hi = block
            if hi == lo:
                return
            if hi - lo > self._max_nnz and b == a + 1:
                for s, e in self._pieces(lo, hi):
                    self._with([(1, s, e), (2, s, e)], lambda i, d: fn(
                        a, b, np.array([0, e - s], i.dtype), i, d))
            else:
                self._with([(0, a, b + 1), (1, lo, hi), (2, lo, hi)], lambda p, i, d: fn(
                    a, b, (p - lo).astype(i.dtype, copy=False), i, d))
        with self._lock:
            if not self._files:
                raise ValueError("the matrix is closed")
            run_blocks(work, self._blocks)

    def rows(self, start, stop):
        """Rows [start, stop) as an in-memory scipy csr_array."""
        start, stop, _ = slice(start, stop).indices(self.shape[0])
        stop = max(start, stop)
        with self._lock:
            if not self._files:
                raise ValueError("the matrix is closed")
            p = self._with([(0, start, stop + 1)], np.array)
            lo, hi = int(p[0]), int(p[-1])
            i, d = (self._with([(w, lo, hi)], np.array) for w in (1, 2))
        return sp.csr_array((d, i, p - lo), shape=(stop - start, self.shape[1]))

    def tocsr(self):
        """The whole matrix as a scipy csr_array, without keeping more than a block mapped."""
        wide = max(self.nnz, self.shape[1]) > 2 ** 31 - 1
        ptr = np.zeros(self.shape[0] + 1, np.int64 if wide else np.int32)
        ind, data = np.empty(self.nnz, ptr.dtype), np.empty(self.nnz, self.dtype)
        starts = {a: lo for a, _, lo, _ in self._blocks}
        seen = {}

        def copy(a, b, p, i, d):
            lo = starts[a] + seen.get(a, 0)         # a long row comes in pieces
            ind[lo:lo + len(i)], data[lo:lo + len(i)] = i, d
            seen[a] = seen.get(a, 0) + len(i)
            ptr[a + 1:b + 1] = np.diff(p) if b > a + 1 else seen[a]
        self._visit(copy)
        np.cumsum(ptr, out=ptr)
        return sp.csr_array((data, ind, ptr), shape=self.shape, copy=False)

    # -- lifetime -------------------------------------------------------------------------
    def close(self):
        """Release the maps and files. Waits for a running product. Safe to call twice."""
        with self._lock:
            for m in self._whole or ():
                _close_map(m)
            self._whole = None
            for f in self._files:
                f.close()
            self._files = []

    @property
    def closed(self):
        return not self._files

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return (f"<DiskCSR {self.shape[0]}x{self.shape[1]} {self.dtype}, nnz={self.nnz}, "
                f"{'closed' if self.closed else self.path}>")


def _close_map(m):
    try:
        m.close()
    except BufferError:                         # an exception's traceback still holds a view;
        pass                                    # the map goes away with the last reference
