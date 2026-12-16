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
_ABI = 1
_CPP, _ASM = 1, 2               # force the C++ or the MASM leaf kernels; 0 = the faster one
_LARGE_MIN = 16 << 20           # bytes; smaller outputs gain nothing from large pages
_BAD_ARGUMENT, _NO_AVX2, _NO_MEMORY, _NOT_SORTED, _NOT_FINITE = range(1, 6)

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
                ("minmax", i32, [ptr, i64, i64, ptr, ptr, i32, i32]),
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
    """Sum of unit-area Voigt profiles times `intensity` at x0 + i*dx, i < n. Widths are HWHM."""
    dll = _need()
    x0, dx, n, doppler, lorentz = float(x0), float(dx), int(n), float(doppler), float(lorentz)
    freq, intensity = _vector(freq, "freq"), _vector(intensity, "intensity")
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
    for _ in range(2):
        status = dll.specnu_voigt_sum(x0, dx, n, _ptr(freq), _ptr(intensity), len(freq), doppler,
                                      lorentz, _ptr(out), _threads, _options)
        if status != _NOT_SORTED:
            break
        order = np.argsort(freq, kind="stable")
        freq, intensity = freq[order], intensity[order]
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
    if bins and dll.specnu_minmax(_ptr(y), len(y), bins, _ptr(lo), _ptr(hi), _threads, _options):
        raise ValueError("Bad arguments for minmax.")
    return lo, hi
