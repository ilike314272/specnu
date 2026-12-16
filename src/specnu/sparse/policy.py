"""Decide where the matrix lives during a solve: RAM, compressed RAM, or disk.

The order follows from the cost of one product (2.2 GB matrix, 8 threads): plain RAM is
fastest, the packed form is close to it, and a file that does not fit in the OS cache is read
again from the disk in every product. So:

1. If the matrix and the workspace of a solver fit in free RAM, load it and use eigh_auto.
2. If only the packed matrix fits, hold that. Shift-invert needs the plain matrix twice and
   its factors, and a dense solve several dense arrays, so neither can fit when the plain
   matrix does not, except that a dense one may for a nearly full matrix. That leaves methods
   that only use products, and Jacobi-Davidson needs fewer passes than ARPACK.
3. Otherwise Jacobi-Davidson from the file, with a bounded part of it mapped.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

from .auto import _choose, cancelled_result, eigh_auto, workspace
from .packed import PackedCSR, estimate, scratch_bytes
from .solver import Operator, _Cancelled, _check_k, _parse_which, jd_sizes
from .storage import DEFAULT_BUDGET, MIN_BUDGET, CSRBuilder, DiskCSR

MB, GB = 1 << 20, 1 << 30
LOADING = 32 * MB                               # file pages mapped while loading or packing


def free_ram():
    """(free, total) physical memory in bytes, or (None, None) if the system does not tell."""
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (f, ctypes.c_uint64) for f in ("total", "free", "total_commit", "free_commit",
                                               "total_virtual", "free_virtual", "extended")]
        s = Status(length=ctypes.sizeof(Status))
        if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(s)):
            return None, None
        return min(s.free, s.free_commit), s.total
    try:
        with open("/proc/meminfo") as f:
            info = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in f}
        return info["MemAvailable"], info["MemTotal"]
    except (OSError, KeyError, ValueError, IndexError):
        pass
    try:
        page, total = os.sysconf("SC_PAGE_SIZE"), os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None, None
    try:
        return page * os.sysconf("SC_AVPHYS_PAGES"), page * total
    except (OSError, ValueError):               # macOS: be careful, take a quarter
        return page * total // 4, page * total


def usable_ram(memory=None):
    """Bytes a solve may allocate: free RAM less a margin, and at most `memory`.

    The margin is 10 % of the installed RAM, at least 1 GB, so that other programs can grow
    during the solve without pushing the PC into paging. A quarter of the free RAM, up to
    256 MB, is usable in any case: small solves should not fail on a busy PC.
    """
    if memory is not None and not memory > 0:
        raise ValueError("memory must be positive")
    free, total = free_ram()
    if free is None:
        return int(memory) if memory is not None else 2 * GB
    room = max(free - max(total // 10, GB), min(free // 4, 256 * MB))
    return int(room if memory is None else min(room, memory))


def _size(b):
    return f"{b / GB:.1f} GB" if b >= GB else f"{b / MB:.0f} MB"


def solve(A, k=6, *, which="SA", tol=1e-10, memory=None, verify=True, v0=None, seed=0,
          progress=None, cancel=None, **jd):
    """k eigenpairs of a Hermitian matrix, with the matrix in RAM, packed in RAM, or on disk.

    A        a path or finished CSRBuilder (opened and closed here), a DiskCSR, or anything
             eigh_auto accepts. A matrix that the caller already holds in RAM stays as it is:
             packing it or writing it to disk would not free the caller's copy.
    memory   limit in bytes for everything allocated here (matrix, workspace, mapped file
             pages). The default is the free RAM less a margin; a larger value than that has
             no effect, because the PC would start paging.

    Other arguments as in eigh_auto and eigsh_jd. The result's `storage` is "ram",
    "compressed", "disk" or "caller", and `reason` explains the choice. Raises MemoryError if
    not even the vectors fit. Workspaces are estimates (upper ones, checked by the tests), not
    enforced limits.
    """
    room = usable_ram(memory)
    common = dict(which=which, tol=tol, verify=verify, v0=v0, seed=seed, progress=progress,
                  cancel=cancel)
    if isinstance(A, CSRBuilder):
        if not A.finished:
            raise ValueError("the builder is not finished")
        A = A.path
    if not isinstance(A, (str, Path, DiskCSR)):
        op = Operator(A, cancel)
        k = _check_k(k, op.n)
        interior = _interior(which)
        method = _choose(op, k, which, room)
        args = _fit(op.n, k, op.dtype, interior, False, room, jd) if method == "jd" else jd
        out = eigh_auto(A, k, method=method, **common, **args)
        out.storage = "caller"
        out.reason = f"the matrix is already in memory; {_size(room)} usable for {method}"
        return out
    if isinstance(A, DiskCSR) and A.closed:
        raise ValueError("the matrix is closed")
    # opened afresh even for a DiskCSR: its memory budget has to follow from the limit here
    path = A.path if isinstance(A, DiskCSR) else A
    with DiskCSR(path, memory_budget=max(MIN_BUDGET, min(LOADING, room // 8))) as D:
        return _from_disk(D, k, room, common, jd)


def _interior(which):
    _parse_which(which)
    return not isinstance(which, str)


def _fit(n, k, dtype, interior, slow_passes, room, jd, matrix=0):
    """Jacobi-Davidson sizes that fit in `room` beside `matrix` bytes, the default if possible."""
    tries = [jd]
    if not jd.get("block") and not jd.get("max_dim"):
        # smaller spaces and blocks converge in more passes
        tries += [dict(jd, block=b, max_dim=3 * b + 6) for b in (4, 2, 1)
                  if b >= (4 if interior else 1)]
    for args in tries:
        need = _vectors(n, k, dtype, interior, slow_passes, args)
        if need + matrix <= room:
            return args
    raise MemoryError(f"the solve needs at least {_size(need + matrix)}, {_size(need)} of it for "
                      f"vectors, but only {_size(room)} is usable")


def _from_disk(D, k, room, common, jd):
    n, dtype, cancel = D.shape[0], D.dtype, common["cancel"]
    op = Operator(D, cancel)
    k = _check_k(k, n)
    which, tol = common["which"], common["tol"]
    interior = _interior(which)

    def stopped():
        try:
            op.check_cancel()
        except _Cancelled:
            return True
        return False

    def run(A, method, storage, reason, args=jd):
        out = eigh_auto(A, k, method=method, **common, **args)
        out.storage, out.reason = storage, f"{reason}; {_size(room)} usable"
        return out

    if stopped():
        return cancelled_result(n, dtype, tol)
    index = 8 if max(D.nnz, n) > 2 ** 31 - 1 else 4
    plain = D.nnz * (dtype.itemsize + index) + (n + 1) * index
    products = _vectors(n, k, dtype, interior, False, jd)
    if plain + D.memory_budget + products <= room:
        A = D.tocsr()
        if stopped():
            return cancelled_result(n, dtype, tol)
        method = _choose(Operator(A), k, which, room - plain)
        return run(A, method, "ram", f"the matrix ({_size(plain)}) and {method} fit in RAM")
    if _choose(op, k, which, room - D.memory_budget) == "dense" or jd_sizes(
            n, k, interior, True)[2]:
        need = workspace("dense", n, k, dtype)
        if need + D.memory_budget > room:
            raise MemoryError(f"a dense solve needs about {_size(need)}, "
                              f"only {_size(room)} is usable")
        return run(D, "dense", "ram", f"a dense solve fits in RAM ({_size(need)})")

    guess = estimate(D)
    held = guess + scratch_bytes(dtype) + D.memory_budget
    why = f"plain CSR ({_size(plain)}) does not fit beside {_size(products)} of vectors"
    try:
        # even with the smallest blocks: a pass over the file costs several over packed RAM
        args = _fit(n, k, dtype, interior, True, room, jd, held)
        spare = room - held - _vectors(n, k, dtype, interior, True, args)
        P = PackedCSR(D, limit=guess + spare, cancelled=stopped)
    except MemoryError:                         # DoesNotFit included
        pass
    else:
        if P.incomplete:
            return cancelled_result(n, dtype, tol)
        return run(P, "jd", "compressed", f"{why}, but packed {plain / P.nbytes:.1f}:1 to "
                                          f"{_size(P.nbytes)} it does", args)
    args = _fit(n, k, dtype, interior, True, room, jd, MIN_BUDGET)
    rest = room - _vectors(n, k, dtype, interior, True, args)
    D.set_budget(int(min(DEFAULT_BUDGET, rest)))
    return run(D, "jd", "disk", f"{why}, nor does it packed (about {_size(guess)}, "
                                f"{plain / max(guess, 1):.1f}:1)", args)


def _vectors(n, k, dtype, interior, slow_passes, jd):
    return workspace("jd", n, k, dtype, interior, slow_passes=slow_passes,
                     **{name: jd.get(name) for name in ("block", "max_dim")})
