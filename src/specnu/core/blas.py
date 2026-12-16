"""Keep OpenBLAS on one thread while specnu calculates.

specnu spreads small matrices over its own threads. If OpenBLAS starts threads as well, that is
slower, and it crashed the process on Windows (numpy 2.4: access violations in `eigh` called
from eight threads). Environment variables are too late when numpy was imported before specnu,
as in most notebooks, so the limit is set through the library itself and lifted afterwards.

MKL and Accelerate are left alone; they support calls from several threads.
"""
from __future__ import annotations

import ctypes
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy
import scipy

_lock = threading.Lock()
_users = 0
_saved: list = []


@lru_cache(1)
def _libraries():
    """(get, set) thread-count functions of the OpenBLAS copies inside numpy and scipy."""
    found = []
    for module in (numpy, scipy):
        home = Path(module.__file__).parent
        for folder in (home.with_name(home.name + ".libs"), home / ".dylibs"):
            for path in sorted(folder.glob("*openblas*")) if folder.is_dir() else ():
                try:
                    lib = ctypes.CDLL(str(path))
                except OSError:
                    continue
                for prefix in ("scipy_openblas", "openblas"):
                    for suffix in ("64_", ""):
                        get = getattr(lib, f"{prefix}_get_num_threads{suffix}", None)
                        put = getattr(lib, f"{prefix}_set_num_threads{suffix}", None)
                        if get and put:
                            get.restype, get.argtypes = ctypes.c_int, ()
                            put.restype, put.argtypes = None, (ctypes.c_int,)
                            found.append((get, put))
    return found


@contextmanager
def one_thread():
    """Use as ``with one_thread():`` or ``@one_thread()``. May be nested and shared by threads;
    the earlier setting comes back when the last user is done."""
    global _users
    with _lock:
        if _users == 0:
            for get, put in _libraries():
                n = get()
                if n > 1:
                    put(1)
                    _saved.append((put, n))
        _users += 1
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if _users == 0:
                while _saved:
                    put, n = _saved.pop()
                    put(n)
