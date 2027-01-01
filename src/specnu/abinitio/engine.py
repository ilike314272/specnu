"""Integrals of one geometry: one-electron matrices, the two-electron tensor, and the choice
between the compiled kernel (``specnu.abinitio.native``) and the numpy code.

All matrices returned by :class:`Integrals` are over the final basis functions (pure or
Cartesian as the basis set says). The two-electron tensor is kept in memory, so the size of the
basis is limited by memory: ``n**4 * 8`` bytes (about 0.8 GB for 100 functions).
"""
from __future__ import annotations

import os

import numpy as np

from . import integrals as I
from .elements import InputError

MAX_MEMORY = float(os.environ.get("SPECNU_ABINITIO_MEMORY_GB", "4")) * 1e9


def _native():
    from . import native
    return native if native.available() else None


def use_native() -> bool:
    """True if the compiled kernel will be used."""
    return _native() is not None


def compiled(native: bool | None = None):
    """The module with the compiled kernels, or None for numpy (not built, switched off, or `native` False)."""
    return None if native is False else _native()


def eri_cartesian(basis, *, native: bool | None = None) -> np.ndarray:
    """(ab|cd) over the Cartesian functions."""
    n = basis.ncart
    if n ** 4 * 8 > MAX_MEMORY:
        raise InputError(f"The basis has {n} Cartesian functions; the two-electron integrals "
                         f"would need {n ** 4 * 8 / 1e9:.1f} GB. Use a smaller basis set or "
                         "raise SPECNU_ABINITIO_MEMORY_GB.")
    lib = _native() if native in (None, True) else None
    if native and lib is None:
        from . import native as nat
        raise RuntimeError(f"The compiled ab initio kernel is not available: {nat.reason()}")
    if lib is not None:
        return lib.eri_tensor(basis)
    return I.eri_tensor(basis)


def eri_gradient(basis, molecule, P, Pa, Pb, kx, *, native: bool | None = None):
    lib = _native() if native in (None, True) else None
    if lib is not None:
        return lib.eri_gradient(basis, molecule, P, Pa, Pb, kx)
    return I.eri_gradient(basis, molecule, P, Pa, Pb, kx)


def eri_final(basis, *, native: bool | None = None) -> np.ndarray:
    """(ij|kl) over the final (Cartesian or pure) functions."""
    if basis.ncart ** 4 * 8 <= MAX_MEMORY and (lib := compiled(native)) is not None:
        return lib.eri_final(basis)
    e = eri_cartesian(basis, native=native)
    return np.ascontiguousarray(e if basis.is_identity else transform4(e, basis.c2p))


def one_electron(basis, kind: str, molecule=None, origin=None, *, native: bool | None = None) -> np.ndarray:
    """:func:`integrals.one_electron`, compiled if possible."""
    code = compiled(native) or I
    return code.one_electron(basis, kind, molecule, origin)


def one_electron_derivatives(basis, molecule, kind: str, *, native: bool | None = None) -> np.ndarray:
    """:func:`integrals.one_electron_derivatives`, compiled if possible."""
    code = compiled(native) or I
    return code.one_electron_derivatives(basis, molecule, kind)


def nuclear_derivative_gradient(basis, molecule, P, *, native: bool | None = None) -> np.ndarray:
    """:func:`integrals.nuclear_derivative_gradient`, compiled if possible."""
    code = compiled(native) or I
    return code.nuclear_derivative_gradient(basis, molecule, P)


def transform4(eri: np.ndarray, c: np.ndarray) -> np.ndarray:
    """(ij|kl) in the basis given by the columns of c: sum c_ai c_bj c_ck c_dl (ab|cd)."""
    out = np.tensordot(eri, c, axes=([3], [0]))
    out = np.tensordot(out, c, axes=([2], [0])).transpose(0, 1, 3, 2)
    out = np.tensordot(c, out, axes=([0], [1]))            # j a k l  (index b -> j)
    out = np.tensordot(c, out, axes=([0], [1]))            # i j k l
    return out


class Integrals:
    """Everything the SCF needs for one geometry."""

    def __init__(self, molecule, basis, *, native: bool | None = None):
        self.molecule = molecule
        self.basis = basis
        self.native = native
        b = basis
        self.S = b.to_final(one_electron(b, "S", native=native))
        self.T = b.to_final(one_electron(b, "T", native=native))
        self.V = b.to_final(one_electron(b, "V", molecule, native=native))
        self.H = self.T + self.V
        self._eri = None

    @property
    def eri(self) -> np.ndarray:
        if self._eri is None:
            self._eri = eri_final(self.basis, native=self.native)
        return self._eri

    def dipole_matrices(self, origin) -> np.ndarray:
        return self.basis.to_final(one_electron(self.basis, "D", origin=np.asarray(origin),
                                                native=self.native))

    def jk(self, dms, want_k=True):
        """Coulomb and exchange matrices J(D), K(D) for a list of densities."""
        eri = self.eri
        n = eri.shape[0]
        if len(dms) and (lib := compiled(self.native)) is not None:
            js, ks = lib.jk(eri, dms, want_k)
            return list(js), list(ks)
        flat = eri.reshape(n * n, n * n)
        js, ks = [], []
        for d in dms:
            js.append((flat @ d.ravel()).reshape(n, n))
            if want_k:
                # K_ij = sum_kl (ik|jl) D_kl
                k = np.matmul(eri, d[None, :, :, None])[..., 0].sum(axis=1)
                ks.append(k)
        return js, ks
