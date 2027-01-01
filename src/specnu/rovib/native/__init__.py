"""Optional compiled kernels of the rovibrational package (Windows x64, AVX2).

Build with ``python -m specnu.rovib.native.build``. Set ``SPECNU_NATIVE=0`` to disable them; every
kernel has a numpy or Python twin that gives the same numbers.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys
import threading

import numpy as np

_DLL = pathlib.Path(__file__).with_name("specnu_rovib.dll")
_ABI = 2
_lock = threading.Lock()
_state: tuple | None = None


def _open(path) -> tuple:
    if os.environ.get("SPECNU_NATIVE", "").strip() == "0":
        return None, "disabled by SPECNU_NATIVE=0"
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, "only built for Windows x64"
    if not path.is_file():
        return None, "not built; run: python -m specnu.rovib.native.build"
    kernel32 = ctypes.WinDLL("kernel32")
    old = ctypes.c_uint32()
    kernel32.SetThreadErrorMode(0x8001, ctypes.byref(old))
    try:
        dll = ctypes.CDLL(str(path))
        dll.rovib_abi.restype = ctypes.c_int
        if dll.rovib_abi() != _ABI:
            return None, "the DLL is from another version; run: python -m specnu.rovib.native.build"
        i64, f64, ptr, i32 = ctypes.c_int64, ctypes.c_double, ctypes.c_void_p, ctypes.c_int
        for name, res, args in [
                ("cpu_ok", i32, []),
                ("numerov_sweep", i32, [ptr, i64, f64, i64, i64, i64, ptr]),
                ("sinc_kinetic", None, [i64, f64, ptr]),
                ("dvr3_product", i32, [i64, i64, i64, ptr, ptr, ptr, ptr, ptr, ptr, i64, i32]),
                ("shutdown", None, [])]:
            fn = getattr(dll, "rovib_" + name)
            fn.restype, fn.argtypes = res, args
        if not dll.rovib_cpu_ok():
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


def available() -> bool:
    """True if the DLL is present and usable on this CPU."""
    return _load() is not None


def info() -> dict:
    _load()
    return {"available": _state[0] is not None, "reason": _state[1], "path": str(_DLL)}


def _f64(a) -> np.ndarray:
    return np.require(np.asarray(a, np.float64), np.float64, "CA")


def numerov_sweep(q, h2: float, start: int, stop: int, step: int) -> np.ndarray:
    """The compiled twin of specnu.rovib.numerov._sweep_py."""
    dll = _load()
    q = _f64(q)
    out = np.zeros(len(q))
    if dll.rovib_numerov_sweep(q.ctypes.data, len(q), float(h2), int(start), int(stop), int(step),
                               out.ctypes.data):
        raise ValueError("Bad arguments for the Numerov sweep.")
    return out


def sinc_kinetic(n: int, dx: float) -> np.ndarray:
    """The compiled twin of specnu.rovib.dvr.sinc_kinetic."""
    out = np.empty((int(n), int(n)))
    _load().rovib_sinc_kinetic(int(n), float(dx), out.ctypes.data)
    return out


def dvr3_apply(t1, t2, t3, diag, x, out=None, *, _threads=0) -> np.ndarray:
    """y = (T1 x I x I + I x T2 x I + I x I x T3 + diag) x for a block of vectors x, shape
    (n1 n2 n3, k), with symmetric T: the compiled twin of specnu.rovib.triatomic.product_apply. Runs on the
    P-cores; the result does not depend on the number of threads."""
    from ...core.parallel import budget
    t1, t2, t3, diag = _f64(t1), _f64(t2), _f64(t3), _f64(diag)
    n1, n2, n3 = len(t1), len(t2), len(t3)
    if (t1.shape, t2.shape, t3.shape) != ((n1, n1), (n2, n2), (n3, n3)) or diag.shape != (n1 * n2 * n3,):
        raise ValueError("The matrices, the diagonal and the grid do not fit together.")
    x = np.require(np.asarray(x, np.float64).reshape(n1 * n2 * n3, -1), np.float64, "CA")
    y = np.empty_like(x) if out is None else out
    if y.shape != x.shape or y.dtype != np.float64 or not y.flags.c_contiguous or np.shares_memory(x, y):
        raise ValueError("`out` must be a C-contiguous float64 array of the shape of x, and not x itself.")
    if _load().rovib_dvr3_product(n1, n2, n3, t1.ctypes.data, t2.ctypes.data, t3.ctypes.data, diag.ctypes.data,
                                  x.ctypes.data, y.ctypes.data, x.shape[1], _threads or budget()):
        raise MemoryError("Not enough memory for the product.")
    return y
