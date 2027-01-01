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
        self.S = b.to_final(I.one_electron(b, "S"))
        self.T = b.to_final(I.one_electron(b, "T"))
        self.V = b.to_final(I.one_electron(b, "V", molecule))
        self.H = self.T + self.V
        self._eri = None

    @property
    def eri(self) -> np.ndarray:
        if self._eri is None:
            e = eri_cartesian(self.basis, native=self.native)
            if not self.basis.is_identity:
                e = transform4(e, self.basis.c2p)
            self._eri = np.ascontiguousarray(e)
        return self._eri

    def dipole_matrices(self, origin) -> np.ndarray:
        return self.basis.to_final(I.one_electron(self.basis, "D", origin=np.asarray(origin)))

    def jk(self, dms, want_k=True):
        """Coulomb and exchange matrices J(D), K(D) for a list of densities."""
        eri = self.eri
        n = eri.shape[0]
        flat = eri.reshape(n * n, n * n)
        js, ks = [], []
        for d in dms:
            js.append((flat @ d.ravel()).reshape(n, n))
            if want_k:
                # K_ij = sum_kl (ik|jl) D_kl
                k = np.matmul(eri, d[None, :, :, None])[..., 0].sum(axis=1)
                ks.append(k)
        return js, ks
