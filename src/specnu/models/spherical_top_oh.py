"""Octahedral (Oh) spherical tops, XY6: the ground state and an F1u fundamental (nu3 or nu4).

The rotation group O of the octahedron is isomorphic to Td, and the cubic operators T4 and T6 are the
same, so these models use the Hamiltonian, the constants and the symmetry-adapted bases of
:mod:`.spherical_top`. What differs:

- Labels are those of Oh. The rotational functions are all gerade, so the parity of a level is the
  parity of its vibrational state: g in the ground state, u in an F1u state. Every block of an F1u
  state is the block of the Td model whose species is multiplied by A2, because the vibrational
  coordinates transform as F1 = F2 x A2 under the rotations O. The energies are the same.
- The space-fixed dipole is invariant under O and changes parity (A1u). It connects C_g with C_u of
  the same C, Delta J = 0, +-1, in place of C with C x A2. A gerade state has no dipole, not even one
  induced by centrifugal distortion, so XY6 has no pure rotational spectrum.
- C4 and C2' are odd permutations of the six ligands. The nuclear-spin weights of A1 and A2 differ
  (tensorial.spin_weights_oh): 2, 10, 8, 6, 6 for A1, A2, E, F1, F2 with ligand spin 1/2.

An A1g -> A1g band (nu1, Raman) is included: the isotropic polarisability mu_a gives a Q branch with
Delta J = 0 and the strength (2J + 1) mu_a^2, as in :mod:`.raman` for parallel polarisations.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..core.blocks import real_csr
from . import tensorial as tn
from .spherical_top import _SCALAR, _SPIN, _VIBRATION, SphericalTopF2

_A2 = np.array(tn.TIMES_A2)


def _constants(constants):
    """The Td constants with defaults near 32SF6 and Oh wording."""
    for c in constants:
        if c.name == "B":
            c = replace(c, default=0.0911)
        elif c.name == "D":
            c = replace(c, default=0.0)
        elif c.name == "Dt":        # small, but enough to keep levels of one J and species apart
            c = replace(c, default=1e-8)
        elif c.name == "Bzeta":
            c = replace(c, excited=0.063, help=c.help.replace("F2 state", "F1u state"))
        elif c.name == "F2 state":
            c = replace(c, name="F1u state", help="1 for the triply degenerate F1u vibrational state, "
                        "0 for the ground state")
        yield c


@lru_cache(4096)
def _isotropic(J, n):
    return real_csr(np.sqrt(2 * J + 1.0) * np.eye(n))


class SphericalTopF1u(SphericalTopF2):
    """Oh spherical top in its ground state or in a triply degenerate F1u fundamental."""
    name = "spherical-top-oh-f1u"
    title = "Spherical top (Oh), ground state and F1u fundamental"
    spin_classes = ("A1", "A2", "E", "F")
    default_spin_weights = (2.0, 10.0, 8.0, 6.0)        # SF6, ligand spin 1/2
    constants = tuple(_constants(_SCALAR + _VIBRATION)) + (_SPIN,)

    @staticmethod
    def _swap(C, v):
        """Species in Oh of the block with species C in the Td model; its own inverse."""
        return np.where(v, _A2[C], C)

    def spin_weights_for(self, constants):
        """Nuclear-spin weights (A1, A2, E, F) per level for the ligand spin of the constant 2I."""
        return np.array(tn.spin_weights_oh(int(round(constants[len(self.constants) - 1])))[:4], float)

    def block_pairs(self, lower, upper):
        Jl, Cl, vl = self._blocks(lower)
        Ju, Cu, vu = self._blocks(upper)
        out = []
        for a in range(len(Jl)):
            band = (vu != vl[a]) & (np.abs(Ju - Jl[a]) <= 1) & (Ju + Jl[a] > 0) & (Cu == _A2[Cl[a]])
            raman = (vu == 0) & (vl[a] == 0) & (Ju == Jl[a]) & (Cu == Cl[a])
            out += [(a, int(b)) for b in np.flatnonzero(band | raman)]
        return out

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_b drives the F1u fundamental, mu_a the isotropic Raman band between gerade states."""
        Jl, Cl, vl = (int(x[b_lo]) for x in self._blocks(lower))
        Ju, Cu, vu = (int(x[b_up]) for x in self._blocks(upper))
        if vl != vu:
            return super().operators(lower, b_lo, upper, b_up, (0.0, *dipole[1:]))
        if vl or not dipole[0] or Jl != Ju or Cl != Cu:
            return []
        return [(dipole[0], _isotropic(Jl, len(lower.vectors[b_lo])), 0, 0, 0)]

    def spin_class(self, levels):
        """0 for A1, 1 for A2, 2 for E, 3 for F1 and F2."""
        return np.minimum(levels.qn[:, 1], 3)

    def format_qn(self, qn):
        J, C, n = (int(x) for x in qn[:3])
        u = len(qn) > 3 and int(qn[3])
        return f"{J} {tn.SPECIES[C]}{'u' if u else 'g'} {n}"


class SphericalTopOh(SphericalTopF1u):
    """Oh spherical top in its ground state or another A1g state: levels, and the Raman band."""
    name = "spherical-top-oh"
    title = "Spherical top (Oh), ground state"
    constants = tuple(_constants(_SCALAR)) + (_SPIN,)
    _ops = tuple(range(6)) + (None,)
    _vib_index = None


__all__ = ["SphericalTopF1u", "SphericalTopOh"]
