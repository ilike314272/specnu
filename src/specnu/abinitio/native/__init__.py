"""Optional compiled kernels for the ab initio code (Windows x64, AVX2): integrals, their derivatives,
Coulomb and exchange matrices, and the basis functions on the DFT grid.

Build them with ``python -m specnu.abinitio.native.build``. Without them, the numpy code in
``specnu.abinitio`` computes the same numbers, more slowly.

Set ``SPECNU_ABINITIO_NATIVE=0`` (or ``SPECNU_NATIVE=0``, which also switches off the rest of
specnu's compiled code) to disable them. ``SPECNU_ABINITIO_THREADS`` sets the number of threads
(default: all logical processors); inside :func:`specnu.core.parallel.map_tasks` each task has its share.
The results do not depend on the number of threads.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import sys
import threading

import numpy as np

_DLL = pathlib.Path(__file__).with_name("specnu_abinitio.dll")
_ABI = 2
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
        p, i32, i64, f64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_double
        cart, final = [i32] + [p] * 8, [i32] + [p] * 8       # the shells, see _pack and _pack_final
        for name, res, args in [
                ("eri_tensor", i32, cart + [p, f64, i32]),
                ("eri_final", i32, final + [p, f64, i32]),
                ("eri_gradient", i32, cart + [p, i32, p, p, p, f64, p, i32]),
                ("one_electron", i32, cart + [i32, i32, i32, p, p, p, p, i32]),
                ("attraction_gradient", i32, cart + [p, i32, p, p, p, p, i32]),
                ("jk", i32, [i64, p, i32, p, i32, p, p, i32]),
                ("ao_values", i32, final + [i64, p, i32, p, i32]),
                ("becke", i32, [i64, p, p, p, i32, p, p, p, i32]),
                ("functional", i32, [i64, p, p, i32, p, p]),
                ("xc", i32, final + [i64, p, p, p, i32, p, p, p, p, p, i32]),
                ("xc_gradient", i32, final + [i64, p, p, p, p, p, i32, p, p, i32, p, p, p, i32]),
                ("boys", i32, [i32, i64, p, p]),
                ("leaf", i32, [i32, i64, p, p, p, p, i64, i64, p]), ("shutdown", None, [])]:
            fn = getattr(dll, "ab_" + name)
            fn.restype, fn.argtypes = res, args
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
    """Threads for the next call: SPECNU_ABINITIO_THREADS or all logical processors, but not more than
    the limit of specnu.core.parallel."""
    from ...core.parallel import budget
    v = os.environ.get("SPECNU_ABINITIO_THREADS", "").strip()
    n = max(1, int(v)) if v.isdigit() else (os.cpu_count() or 1)
    return min(n, budget() or n)


def _check(status):
    if status == 2:
        raise MemoryError("Not enough memory for the integrals.")
    if status:
        raise RuntimeError("The compiled kernel does not support this angular momentum.")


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


def _pack_final(basis):
    """The same for the final (Cartesian or pure) functions, with the matrix [functions, monomials] of
    every shell instead of the normalisation factors."""
    from ..basis import cart_norms
    arrays, _ = _pack(basis)
    nf = np.array([s.nfunc for s in basis.shells], np.int32)
    rows = [(basis.c2p[o:o + s.ncart, f:f + s.nfunc].T * cart_norms(s.l)).ravel()
            for s, o, f in zip(basis.shells, basis.shell_offsets, basis.func_offsets)]
    arrays = (*arrays[:6], nf, np.concatenate(rows).astype(np.float64))
    return arrays, [a.ctypes.data for a in arrays]


def eri_tensor(basis) -> np.ndarray:
    """(ab|cd) over the Cartesian functions of the basis."""
    n = basis.ncart
    out = np.zeros((n, n, n, n))
    keep, ptrs = _pack(basis)
    _check(_load().ab_eri_tensor(len(basis.shells), *ptrs, out.ctypes.data, _SCREEN, threads()))
    return out


def eri_final(basis) -> np.ndarray:
    """(ij|kl) over the final functions of the basis."""
    n = basis.nbf
    out = np.zeros((n, n, n, n))
    keep, ptrs = _pack_final(basis)
    _check(_load().ab_eri_final(len(basis.shells), *ptrs, out.ctypes.data, _SCREEN, threads()))
    return out


def _f64(a) -> np.ndarray:
    return np.require(np.asarray(a, np.float64), np.float64, "CA")


def eri_gradient(basis, molecule, P, Pa, Pb, kx) -> np.ndarray:
    """The twin of specnu.abinitio.integrals.eri_gradient. Contributions whose bound is below 1e-14
    Eh/bohr are left out."""
    keep, ptrs = _pack(basis)
    atom = np.array([s.atom for s in basis.shells], np.int32)
    P, Pa, Pb = _f64(P), _f64(Pa), _f64(Pb)
    if not P.shape == Pa.shape == Pb.shape == (basis.ncart, basis.ncart):
        raise ValueError("The density matrices have the wrong size.")
    g = np.zeros((molecule.natom, 3))
    _check(_load().ab_eri_gradient(len(basis.shells), *ptrs, atom.ctypes.data, molecule.natom,
                                   P.ctypes.data, Pa.ctypes.data, Pb.ctypes.data, float(kx),
                                   g.ctypes.data, threads()))
    return g


_KINDS = {"S": 0, "T": 1, "V": 2, "D": 3}


def one_electron(basis, kind, molecule=None, origin=None, *, _deriv=0) -> np.ndarray:
    """The twin of specnu.abinitio.integrals.one_electron."""
    n, k = basis.ncart, _KINDS[kind]
    out = np.empty((3, n, n) if _deriv or kind == "D" else (n, n))
    keep, ptrs = _pack(basis)
    z, r = (_f64(molecule.numbers), _f64(molecule.coords)) if kind == "V" else (np.zeros(1), np.zeros(3))
    o = _f64(np.zeros(3) if origin is None else origin)
    if o.shape != (3,) or r.size != 3 * len(z):
        raise ValueError("A position needs three coordinates.")
    _check(_load().ab_one_electron(len(basis.shells), *ptrs, k, _deriv, len(z), z.ctypes.data, r.ctypes.data,
                                   o.ctypes.data, out.ctypes.data, threads()))
    return out


def one_electron_derivatives(basis, molecule, kind) -> np.ndarray:
    """The twin of specnu.abinitio.integrals.one_electron_derivatives."""
    return one_electron(basis, kind, _deriv=1)


def nuclear_derivative_gradient(basis, molecule, P) -> np.ndarray:
    """The twin of specnu.abinitio.integrals.nuclear_derivative_gradient."""
    keep, ptrs = _pack(basis)
    atom = np.array([s.atom for s in basis.shells], np.int32)
    P, z, r = _f64(P), _f64(molecule.numbers), _f64(molecule.coords)
    if P.shape != (basis.ncart, basis.ncart):
        raise ValueError("The density matrix has the wrong size.")
    g = np.empty((molecule.natom, 3))
    _check(_load().ab_attraction_gradient(len(basis.shells), *ptrs, atom.ctypes.data, molecule.natom, z.ctypes.data,
                                          r.ctypes.data, P.ctypes.data, g.ctypes.data, threads()))
    return g


def jk(eri, dms, want_k=True):
    """Coulomb and exchange matrices (J, K), each [matrix, n, n], of the densities `dms`, from all
    (ij|kl) of a real basis. The densities need not be symmetric."""
    eri, d = _f64(eri), _f64(dms)
    n = eri.shape[0]
    if eri.shape != (n,) * 4 or d.ndim != 3 or d.shape[1:] != (n, n):
        raise ValueError("The integrals and the densities do not fit together.")
    j, k = np.empty(d.shape), np.empty(d.shape if want_k else (0, n, n))
    _check(_load().ab_jk(n, eri.ctypes.data, len(d), d.ctypes.data, int(want_k), j.ctypes.data, k.ctypes.data,
                         threads()))
    return j, k


def ao_values(basis, points, deriv=1) -> np.ndarray:
    """The twin of specnu.abinitio.dft.ao_values."""
    points = _f64(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("The points must have the shape (number, 3).")
    out = np.empty(((1, 4, 10)[deriv], len(points), basis.nbf))
    keep, ptrs = _pack_final(basis)
    _check(_load().ab_ao_values(len(basis.shells), *ptrs, len(points), points.ctypes.data, deriv, out.ctypes.data,
                                threads()))
    return out


def becke(points, owner, w0, coords, derivatives):
    """Partition weights and, if `derivatives`, their derivatives, as from
    specnu.abinitio.dft.becke_weight_derivatives; `owner` may be one atom for all points."""
    points, coords = _f64(points), _f64(coords)
    m, n = len(points), len(coords)
    owner = np.require(np.broadcast_to(owner, m), np.int32, "C")
    w0 = np.require(np.broadcast_to(w0, m), np.float64, "C")
    if points.shape != (m, 3) or coords.shape != (n, 3) or m and not 0 <= owner.min() <= owner.max() < n:
        raise ValueError("The points and atoms do not fit together.")
    w, dw = np.empty(m), np.empty((m, n, 3)) if derivatives else None
    _check(_load().ab_becke(m, points.ctypes.data, owner.ctypes.data, w0.ctypes.data, n, coords.ctypes.data,
                            w.ctypes.data, dw.ctypes.data if derivatives else None, threads()))
    return w, dw


def term_weights(terms):
    """Weights of the compiled functionals, in the order of grid.cpp, for the terms of a functional of
    functionals.py; None if one of them is not compiled."""
    from .. import functionals as F
    known = (F.slater, F.b88_correction, F.vwn5, F.vwn_rpa, F.lyp)
    out = np.zeros(len(known))
    for weight, fn, _ in terms:
        if fn not in known:
            return None
        out[known.index(fn)] += weight
    return out


def functional(weights, x, closed):
    """(f, derivatives [point, 5]) for the densities and squared gradients x [point, 5]; see
    specnu.abinitio.functionals.evaluate."""
    x, weights = _f64(x), _f64(weights)
    f, d = np.empty(len(x)), np.empty((len(x), 5))
    if x.shape != d.shape or weights.shape != (5,):
        raise ValueError("The functional needs five numbers for each point.")
    _check(_load().ab_functional(len(x), x.ctypes.data, weights.ctypes.data, int(closed), f.ctypes.data,
                                 d.ctypes.data))
    return f, d


def _densities(basis, Da, Db):
    Da, Db = _f64(Da), _f64(Db)
    if not Da.shape == Db.shape == (basis.nbf, basis.nbf):
        raise ValueError("The density matrix has the wrong size.")
    return Da, Db


def xc(basis, grid, weights, Da, Db, closed):
    """(energy, V_alpha, V_beta) of exchange and correlation; if `closed`, Db is taken to equal Da."""
    Da, Db = _densities(basis, Da, Db)
    points, w = _f64(grid.points), _f64(grid.weights)
    energy, va = np.empty(1), np.empty((basis.nbf, basis.nbf))
    vb = va if closed else np.empty_like(va)
    keep, ptrs = _pack_final(basis)
    _check(_load().ab_xc(len(basis.shells), *ptrs, len(w), points.ctypes.data, w.ctypes.data, weights.ctypes.data,
                         int(closed), Da.ctypes.data, Db.ctypes.data, energy.ctypes.data, va.ctypes.data,
                         vb.ctypes.data, threads()))
    return float(energy[0]), va, vb


def xc_gradient(basis, grid, weights, Da, Db, closed) -> np.ndarray:
    """Derivative of the energy of :func:`xc` by the nuclear positions."""
    Da, Db = _densities(basis, Da, Db)
    points, w, w0, r = _f64(grid.points), _f64(grid.weights), _f64(grid.raw_weights), _f64(grid.coords)
    owner, atom = (np.require(a, np.int32, "C") for a in (grid.atom, basis.ao_atom))
    if len(atom) and not 0 <= atom.min() <= atom.max() < len(r):
        raise ValueError("The basis and the grid do not belong to the same molecule.")
    g = np.empty((len(r), 3))
    keep, ptrs = _pack_final(basis)
    _check(_load().ab_xc_gradient(len(basis.shells), *ptrs, len(w), points.ctypes.data, w.ctypes.data,
                                  w0.ctypes.data, owner.ctypes.data, atom.ctypes.data, len(r), r.ctypes.data,
                                  weights.ctypes.data, int(closed), Da.ctypes.data, Db.ctypes.data, g.ctypes.data,
                                  threads()))
    return g


def boys(nmax, t) -> np.ndarray:
    """F_n(t), n <= nmax, as the kernels calculate it: [n, argument]."""
    t = _f64(t).ravel()
    out = np.empty((nmax + 1, len(t)))
    _check(_load().ab_boys(nmax, len(t), t.ctypes.data, out.ctypes.data))
    return out
