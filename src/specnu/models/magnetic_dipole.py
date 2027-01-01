"""Magnetic dipole spectra of linear molecules with electron spin, such as O2.

The levels are those of :class:`.multiplet.LinearMultiplet`. The transitions are those of the magnetic moment
-mu_B (L + g_S S) of the state itself, which keeps the parity: e - e and f - f for Delta J = 0, e - f for Delta J = +-1.
In the case (a) basis its molecule-fixed components are Lambda + g_S S_z along the axis and g_S S_(+-1) across,

    <J' Sigma'||m||J Sigma> = sqrt(2J+1) <J Omega; 1 q|J' Omega'> <Sigma'|Lambda delta_q0 + g_S S_q|Sigma>

Line strengths are in D^2 like those of electric dipole lines: 1 mu_B = 0.00927401 D. In Hund's case (b) the lines
J = N to N + 1 and to N - 1 of a 3-Sigma state within one N have the strengths g_S^2 mu_B^2 N(2N+3)/(N+1) and
g_S^2 mu_B^2 (N+1)(2N-1)/N.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..core.blocks import real_csr
from .linear_open import G_S, MAGNETON_DEBYE, _tensors
from .multiplet import LinearMultiplet


@lru_cache(4096)
def _moment(J2, K2, S2, lam, minus):
    """The moment in debye between two J, rows J2 (lower), columns K2 (upper)."""
    t = _tensors(J2, K2, S2, lam, minus) if J2 + K2 and abs(J2 - K2) <= 2 else {}
    parts = [f * t[k] for k, f in (("a", 1.0), ("bF", G_S)) if k in t]
    return real_csr(MAGNETON_DEBYE * sum(parts).T) if parts else None


class LinearMagneticDipole(LinearMultiplet):
    """Linear molecule, any spin, magnetic dipole transitions (model "linear-multiplet-m1")."""
    name = "linear-multiplet-m1"
    title = "Linear molecule, any spin, magnetic dipole transitions"
    #: O2 to start with, and the same kind of state on both sides
    constants = tuple(replace(k, excited=None, default={"minus": 1, "B": 1.43768, "D": 4.84e-6, "gamma": -.008425,
                                                        "lambda": 1.984752, "lambdaD": 1.95e-6}.get(k.name, k.default))
                      for k in LinearMultiplet.constants)

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """`mu_a` scales the moment L + g_S S: 1 for its full strength."""
        first, second = (tuple(int(x) for x in dipole[k:k + 3]) for k in (3, 6))
        if first != second or not dipole[0]:
            return []
        odd = (first[0] - 1) % 2
        m = _moment(2 * b_lo + odd, 2 * b_up + odd, first[0] - 1, *first[1:])
        return [(dipole[0], m, 0, 0, 0)] if m is not None and np.any(m.data) else []
