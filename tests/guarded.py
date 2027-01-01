"""Arrays that end at a page without access, so that a kernel that reads or writes too far fails at once."""
import ctypes
import weakref
from contextlib import contextmanager
from unittest import mock

import numpy as np

_PAGE = 4096


def _allocate(shape, dtype):
    dtype = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    k = ctypes.WinDLL("kernel32")
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p]
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    pages = -(-size // _PAGE)
    at = k.VirtualAlloc(None, (pages + 1) * _PAGE, 0x3000, 0x04)            # commit, read and write
    if not at:
        raise MemoryError("VirtualAlloc failed")
    if not k.VirtualProtect(at + pages * _PAGE, _PAGE, 0x01, ctypes.byref(ctypes.c_uint32())):      # no access
        raise OSError("VirtualProtect failed")
    block = (ctypes.c_char * size).from_address(at + pages * _PAGE - size)
    weakref.finalize(block, k.VirtualFree, at, 0, 0x8000).atexit = False
    return np.frombuffer(block, dtype).reshape(shape)


def guarded(a):
    """A copy of `a` whose last byte is the last one before the page without access."""
    a = np.ascontiguousarray(a)
    out = _allocate(a.shape, a.dtype)
    out[...] = a
    return out


@contextmanager
def guarded_results():
    """Let np.empty and np.zeros give such arrays too. What np.empty returns is full of NaN."""
    def empty(shape, dtype=float, *args, **kw):
        out = _allocate(np.atleast_1d(shape), dtype)
        if out.dtype.kind == "f":
            out[...] = np.nan
        return out

    def zeros(shape, dtype=float, *args, **kw):
        return _allocate(np.atleast_1d(shape), dtype)
    with mock.patch.object(np, "empty", empty), mock.patch.object(np, "zeros", zeros):
        yield
