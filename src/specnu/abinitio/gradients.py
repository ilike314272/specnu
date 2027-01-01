"""Nuclear gradients of the energy, dE/dR in Eh/bohr, shape (natom, 3).

**Analytic (Hartree-Fock and Kohn-Sham).** For a converged SCF the orbital response drops
out and
$$ \\frac{dE}{dR} = \\frac{dE_{nn}}{dR} + \\sum_{\\mu\\nu} D_{\\mu\\nu}\\frac{\\partial h_{\\mu\\nu}}{\\partial R}
 - \\sum_{\\mu\\nu} W_{\\mu\\nu}\\frac{\\partial S_{\\mu\\nu}}{\\partial R}
 + \\sum \\Gamma_{\\mu\\nu\\lambda\\sigma}\\frac{\\partial(\\mu\\nu|\\lambda\\sigma)}{\\partial R}
 + \\frac{\\partial E_{xc}}{\\partial R}, $$
with the energy-weighted density $W = \\sum_i n_i \\varepsilon_i C_i C_i^T$ and the two-particle
density $\\Gamma = \\frac12 D D - \\frac{a_x}{2}\\sum_\\sigma D^\\sigma D^\\sigma$ (exchange ordering).
The derivative integrals come from shells with $l \\pm 1$ (see ``integrals.py``).
The exchange-correlation term includes the motion of the basis functions, of the grid
points (which belong to atoms) and of the Becke partition weights, so it is the exact
derivative of the energy computed on the grid.

**Numerical (any method, e.g. MP2).** Central differences
$\\partial E/\\partial x \\approx [E(x+h) - E(x-h)]/2h$ with $h = 10^{-3}$ bohr; the error is
$O(h^2)$, about 1e-7 Eh/bohr, and each gradient costs $6N$ energies.
"""
from __future__ import annotations

import numpy as np

from .engine import eri_gradient, nuclear_derivative_gradient, one_electron_derivatives
from .scf import energy_weighted_density


def _to_cart(basis, m):
    return basis.c2p @ m @ basis.c2p.T


def scf_gradient(res) -> np.ndarray:
    """Analytic gradient of an RHF, UHF, RKS or UKS result."""
    mol, basis = res.molecule, res.basis
    off = basis.shell_offsets
    da, db = res.density
    P = _to_cart(basis, da + db)
    Pa, Pb = _to_cart(basis, da), _to_cart(basis, db)
    W = _to_cart(basis, energy_weighted_density(res))
    g = mol.nuclear_repulsion_gradient()
    native = res.ints.native
    dS = one_electron_derivatives(basis, mol, "S", native=native)
    dT = one_electron_derivatives(basis, mol, "T", native=native)
    for i, s in enumerate(basis.shells):
        sl = slice(off[i], off[i + 1])
        g[s.atom] += 2.0 * np.einsum("kab,ab->k", dT[:, sl], P[sl])
        g[s.atom] -= 2.0 * np.einsum("kab,ab->k", dS[:, sl], W[sl])
    g += nuclear_derivative_gradient(basis, mol, P, native=native)
    kx = res.xc.exact_exchange if res.xc is not None else 1.0
    g += eri_gradient(basis, mol, P, Pa, Pb, kx, native=native)
    if res.xc is not None:
        g += res.xc.gradient(da, db)
    return g


def numeric_gradient(energy_fn, molecule, step: float = 1e-3) -> np.ndarray:
    """Central-difference gradient of energy_fn(molecule) -> float."""
    g = np.zeros((molecule.natom, 3))
    for a in range(molecule.natom):
        for k in range(3):
            e = []
            for s in (step, -step):
                c = molecule.coords.copy()
                c[a, k] += s
                e.append(energy_fn(molecule.copy(coords=c)))
            g[a, k] = (e[0] - e[1]) / (2 * step)
    return g
