"""Optional compiled kernel for the ab initio code (Windows x64, AVX2).

Build it with ``python -m specnu.abinitio.native.build``. Without it, the numpy code in
``specnu.abinitio.integrals`` computes the same numbers, more slowly.

Set ``SPECNU_ABINITIO_NATIVE=0`` (or ``SPECNU_NATIVE=0``, which also switches off the rest of
specnu's compiled code) to disable it. ``SPECNU_ABINITIO_THREADS`` sets the number of threads
(default: all logical processors).
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys
import threading

import numpy as np

_DLL = pathlib.Path(__file__).with_name("specnu_abinitio.dll")
_ABI = 1
_SCREEN = 1e-15
_lock = threading.Lock()
_state: tuple | None = None


def _open():
    for var in ("SPECNU_ABINITIO_NATIVE", "SPECNU_NATIVE"):
        if os.environ.get(var, "").strip() == "0":
            return None, f"disabled by {var}=0"
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, "only built for Windows x64"
    if not _DLL.is_file():
        return None, "not built; run: python -m specnu.abinitio.native.build"
    kernel32 = ctypes.WinDLL("kernel32")
    old = ctypes.c_uint32()
    kernel32.SetThreadErrorMode(0x8001, ctypes.byref(old))
    try:
        dll = ctypes.CDLL(str(_DLL))
        dll.ab_abi.restype = ctypes.c_int
        if dll.ab_abi() != _ABI:
            return None, "the DLL is from another version; run: python -m specnu.abinitio.native.build"
        dll.ab_cpu_ok.restype = ctypes.c_int
        if not dll.ab_cpu_ok():
            return None, "the CPU or the operating system does not support AVX2 and FMA"
        p, i32, f64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        dll.ab_eri_tensor.restype = i32
        dll.ab_eri_tensor.argtypes = [i32] + [p] * 8 + [p, f64, i32]
        dll.ab_eri_gradient.restype = i32
        dll.ab_eri_gradient.argtypes = [i32] + [p] * 8 + [p, i32, p, p, p, f64, p, i32]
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
                _state = _open()
    return _state[0]


def available() -> bool:
    """True if the compiled kernel is present and usable."""
    return _load() is not None


def reason() -> str:
    """Why the kernel is (not) in use."""
    _load()
    return _state[1]


def threads() -> int:
    v = os.environ.get("SPECNU_ABINITIO_THREADS", "").strip()
    return max(1, int(v)) if v.isdigit() else (os.cpu_count() or 1)


def _pack(basis):
    """Flat arrays of the Cartesian shells of a basis (kept alive by the returned tuple)."""
    from ..basis import cart_norms
    sh = basis.shells
    l = np.array([s.l for s in sh], np.int32)
    nprim = np.array([s.exps.size for s in sh], np.int32)
    prim_off = np.concatenate([[0], np.cumsum(nprim)]).astype(np.int64)
    exps = np.concatenate([s.exps for s in sh]).astype(np.float64)
    coefs = np.concatenate([s.coefs for s in sh]).astype(np.float64)
    centers = np.ascontiguousarray([s.center for s in sh], np.float64)
    scales = np.concatenate([cart_norms(s.l) for s in sh]).astype(np.float64)
    cart_off = np.asarray(basis.shell_offsets, np.int64)
    arrays = (l, nprim, prim_off, exps, coefs, centers, scales, cart_off)
    return arrays, [a.ctypes.data for a in arrays]


def eri_tensor(basis) -> np.ndarray:
    """(ab|cd) over the Cartesian functions of the basis."""
    dll = _load()
    n = basis.ncart
    out = np.zeros((n, n, n, n))
    keep, ptrs = _pack(basis)
    err = dll.ab_eri_tensor(len(basis.shells), *ptrs, out.ctypes.data, _SCREEN, threads())
    if err:
        raise RuntimeError("The compiled kernel does not support this angular momentum.")
    return out


def eri_gradient(basis, molecule, P, Pa, Pb, kx) -> np.ndarray:
    dll = _load()
    keep, ptrs = _pack(basis)
    atom = np.array([s.atom for s in basis.shells], np.int32)
    P, Pa, Pb = (np.ascontiguousarray(x, np.float64) for x in (P, Pa, Pb))
    g = np.zeros((molecule.natom, 3))
    err = dll.ab_eri_gradient(len(basis.shells), *ptrs, atom.ctypes.data, molecule.natom,
                              P.ctypes.data, Pa.ctypes.data, Pb.ctypes.data, float(kx),
                              g.ctypes.data, threads())
    if err:
        raise RuntimeError("The compiled kernel does not support this angular momentum.")
    return g
