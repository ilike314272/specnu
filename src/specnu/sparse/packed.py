"""CSR matrices compressed in RAM, unpacked block by block during products.

Windows has a counterpart of zram and zswap, Memory Compression: it compresses private pages
that it trims from working sets (Xpress) and keeps them in RAM, in the "Memory Compression"
process, before it writes any to the page file. A program can neither command it nor rely on
it, and every access to such a page is a fault. So the matrix is compressed here explicitly.
The result is ordinary private memory: if the PC runs short of RAM, Windows may still trim it,
but packed data hardly compresses a second time. `solve` therefore leaves a margin of free RAM.

Each block of about 65 000 elements is stored by structure, always bit-exactly:

- columns as uint16 relative to the first column of the block, if they span less than 65536,
  else as codes into a table of the distinct column - row, if those are few;
- values as 1- or 2-byte codes into the block's table of distinct values, if that is smaller.

Measured with 8 threads, in GB/s of plain CSR per product: plain 7 to 40, packed 5 to 26, the
file 7 to 10 from the OS cache and 2 from the disk. General codecs
after a byte shuffle (zlib 1, zstd, and Windows' own Xpress and Xpress Huffman from cabinet.dll)
reached only 1.6 to 4. Their ratio was lower on spectroscopic matrices with repeated values and
higher (1.4 to 1.7 against 1.2) where all values differ, so they are not used.
"""
from __future__ import annotations

import threading

import numpy as np
from scipy.sparse import _sparsetools

from .storage import WORKERS, _Product, run_blocks

BLOCK = 1 << 16                                 # elements; unpacked it stays in the L2 cache


class DoesNotFit(MemoryError):
    """The compressed matrix is larger than the limit."""


def _table(codes_of):
    """(distinct values, codes) of an int64 array, or None if a table does not pay."""
    table, codes = np.unique(codes_of, return_inverse=True)
    width = np.uint8 if len(table) <= 256 else np.uint16
    if len(table) > 65536 or len(table) * 8 + codes.size * width().itemsize > codes.size * 7:
        return None
    return table, codes.astype(width)


def _pack_data(d):
    """[(table, codes)] or [(None, values)]: one entry, or two for real and imaginary part."""
    if d.dtype.kind != "c":
        # distinct bit patterns, not values: keeps -0.0 and NaN payloads
        t = _table(d.view(np.int64))
        return [(None, d.copy()) if t is None else (t[0].view(np.float64), t[1])]
    parts = [_table(x) for x in d.view(np.int64).reshape(-1, 2).T]
    if None not in parts:
        (re, i), (im, j) = parts
        t = _table(i.astype(np.int64) * len(im) + j)    # one table of complex values
        if t is not None:
            z = np.empty(len(t[0]), np.complex128)
            z.real = re.view(np.float64)[t[0] // len(im)]
            z.imag = im.view(np.float64)[t[0] % len(im)]
            return [(z, t[1])]
    return [(None, x.copy()) if t is None else (t[0].view(np.float64), t[1])
            for x, t in zip((d.real, d.imag), parts)]


class _Block:
    __slots__ = ("a", "b", "ptr", "base", "offsets", "ind", "data", "nbytes")

    def __init__(self, a, b, p, i, d):
        self.a, self.b, lo, hi = a, b, int(i.min()), int(i.max())
        self.ptr = p.astype(np.uint32)
        narrow = hi - lo < 65536
        self.base, self.offsets = lo if narrow else 0, None
        self.ind = (i - lo).astype(np.uint16) if narrow else i.copy()
        if not narrow:
            table, codes = np.unique(i - self._rows(i.dtype), return_inverse=True)
            if len(table) <= 4096:
                self.offsets = table
                self.ind = codes.astype(np.uint8 if len(table) <= 256 else np.uint16)
        self.data = _pack_data(d)
        self.nbytes = self.ptr.nbytes + self.ind.nbytes + 600 + sum(
            c.nbytes + (0 if t is None else t.nbytes) for t, c in self.data)
        if self.offsets is not None:
            self.nbytes += self.offsets.nbytes

    def _rows(self, dtype, out=None):
        """Row of each element, counted from the first row of the block."""
        out = np.empty(len(self.ind), dtype) if out is None else out
        _sparsetools.expandptr(self.b - self.a, self.ptr.astype(dtype), out)
        return out

    def unpack(self, buffers):
        n, itype = len(self.ind), self.ind.dtype

        def look_up(table, codes, out):
            # take() would allocate these indices itself, which is slow from many threads
            at = buffers.codes[:n]
            at[:] = codes
            return np.take(table, at, out=out, mode="clip")
        if self.offsets is not None:
            i = look_up(self.offsets, self.ind, buffers.ind[:n])
            i += self._rows(i.dtype, buffers.rows[:n])
        elif itype == np.uint16:
            i = buffers.ind[:n]
            i[:] = self.ind
            if self.base:
                i += self.base
        else:
            i = self.ind
        if len(self.data) == 1:
            table, c = self.data[0]
            d = c if table is None else look_up(table, c, buffers.data[:n])
        else:
            d = buffers.data[:n]
            for part, (table, c) in zip((d.real, d.imag), self.data):
                part[:] = c if table is None else look_up(table, c, buffers.part[:n])
        return self.ptr.astype(i.dtype), i, d


class PackedCSR(_Product):
    """Compressed copy of a MemCSR or DiskCSR, for products.

    `limit` (bytes) bounds the compressed size; DoesNotFit is raised as soon as it is passed.
    `nbytes` is the compressed size, `raw_bytes` that of the plain CSR arrays.
    """

    def __init__(self, source, *, limit=None, cancelled=None):
        self.shape, self.nnz, self.dtype = source.shape, source.nnz, source.dtype
        self._buffers, lock = threading.local(), threading.Lock()
        tasks, state = {}, {"size": 0, "stop": None}
        index = 8 if self.shape[1] > 2 ** 31 - 1 else 4
        self._wide = np.int64 if index == 8 else np.int32
        self.raw_bytes = self.nnz * (self.dtype.itemsize + index) + (self.shape[0] + 1) * index

        def pack(a, b, p, i, d):
            # flags instead of exceptions: a traceback would keep the source's maps alive
            cuts = [0]
            while cuts[-1] < b - a:
                c = int(np.searchsorted(p, p[cuts[-1]] + BLOCK, "right")) - 1
                cuts.append(max(c, cuts[-1] + 1))
            for r, s in zip(cuts[:-1], cuts[1:]):
                for lo in range(int(p[r]), int(p[s]), BLOCK if s == r + 1 else max(self.nnz, 1)):
                    hi = min(lo + BLOCK, int(p[s])) if s == r + 1 else int(p[s])
                    if state["stop"] or (cancelled and cancelled()):
                        state["stop"] = state["stop"] or "cancel"
                        return
                    q = np.array([0, hi - lo]) if s == r + 1 else p[r:s + 1] - lo
                    block = _Block(a + r, a + s, q, i[lo:hi], d[lo:hi])
                    with lock:
                        tasks.setdefault(a + r, []).append(block)
                        state["size"] += block.nbytes
                        if limit is not None and state["size"] > limit:
                            state["stop"] = "limit"
        source._visit(pack)
        if state["stop"] == "limit":
            raise DoesNotFit(f"the compressed matrix is larger than {limit} bytes")
        self.incomplete = state["stop"] == "cancel"
        self.nbytes = state["size"]
        self._blocks = [tasks[a] for a in sorted(tasks)]    # pieces of one row stay together

    def _visit(self, fn):
        def work(task):
            buffers = self._buffers
            if not hasattr(buffers, "ind"):
                buffers.ind = np.empty(BLOCK, self._wide)
                buffers.rows = np.empty(BLOCK, self._wide)
                buffers.data = np.empty(BLOCK, self.dtype)
                buffers.part = np.empty(BLOCK)
                buffers.codes = np.empty(BLOCK, np.intp)
            for block in task:
                fn(block.a, block.b, *block.unpack(buffers))
        _run(work, self._blocks)

    def __repr__(self):
        return (f"<PackedCSR {self.shape[0]}x{self.shape[1]} {self.dtype}, nnz={self.nnz}, "
                f"{self.raw_bytes / max(self.nbytes, 1):.2f}:1>")


def _run(work, tasks):
    """run_blocks with several small blocks per job, so that the pool is not the bottleneck."""
    step = max(1, min(8, len(tasks) // (4 * WORKERS)))
    run_blocks(lambda j: [work(t) for t in tasks[j:j + step]], range(0, len(tasks), step))


def scratch_bytes(dtype):
    """Unpacking buffers of all threads, with room for temporary copies."""
    return WORKERS * BLOCK * (2 * np.dtype(dtype).itemsize + 40)


def estimate(source, samples=24):
    """Compressed size of a DiskCSR from a few blocks of rows spread over the matrix."""
    size = count = 0
    blocks = [b for b in source._blocks if b[3] > b[2]]
    for j in np.unique(np.linspace(0, len(blocks) - 1, samples).astype(int)) if blocks else ():
        a, b, lo, hi = blocks[j]
        rows = max(1, min(b - a, (b - a) * BLOCK // (hi - lo)))
        a += (j % 3) * (b - a - rows) // 2              # start, middle and end of blocks
        C = source.rows(a, a + rows)
        if 0 < C.nnz:
            end = min(C.nnz, 4 * BLOCK)
            if rows == 1:
                p = np.array([0, end])
            else:
                p, end = C.indptr, C.nnz
            size += _Block(0, rows, p, C.indices[:end], C.data[:end]).nbytes
            count += end
    return int(size / count * source.nnz) if count else 0
