"""Angular-momentum coupling coefficients shared by the hyperfine, field and Raman models.

All functions take *doubled* arguments (2j, 2m), so that half-integer momenta are whole numbers,
and evaluate Racah's formulas in exact rational arithmetic before one final square root. Results
are cached, because the same coefficients are needed for every block of every calculation.

Conventions (Edmonds; Zare, *Angular Momentum*, ch. 2 and 5):

- ``cg2(j1, m1, j2, m2, J, M)`` is the Clebsch-Gordan coefficient <j1 m1; j2 m2 | J M>.
- ``threej2`` is the Wigner 3j symbol.
- ``sixj2`` is the Wigner 6j symbol (from :mod:`.quadrupole`).
- A reduced matrix element <j'||T^k||j> is defined by the Wigner-Eckart theorem
  <j' m'|T^k_p|j m> = (-1)^(j'-m') (j' k j; -m' p m) <j'||T^k||j>
                    = <j m; k p|j' m'> <j'||T^k||j> / sqrt(2j'+1).

For a rotating molecule with wavefunctions sqrt((2J+1)/8pi^2) D^J*_MK and a tensor with
molecule-fixed spherical components T_q, the lab components are T_p = sum_q D^k*_pq T_q, and

    <J' K'||T^k||J K> = sqrt(2J+1) sum_q <J K; k q|J' K'> T_q,

which for k = 1 is the matrix that :func:`.asymmetric_top._dipole` builds.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, sqrt

import numpy as np

from .quadrupole import sixj2

__all__ = ["cg2", "threej2", "sixj2", "rotor_tensor", "tensor_components", "spin_reduced",
           "quadrupole_reduced"]


@lru_cache(262144)
def cg2(j1, m1, j2, m2, J, M):
    """<j1 m1; j2 m2 | J M> from doubled arguments; 0 if any selection rule fails."""
    if m1 + m2 != M or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    if (j1 + m1) % 2 or (j2 + m2) % 2 or (J + M) % 2 or (j1 + j2 + J) % 2:
        return 0.0
    if J > j1 + j2 or J < abs(j1 - j2):
        return 0.0
    f = factorial
    a, b, c = (J + j1 - j2) // 2, (J - j1 + j2) // 2, (j1 + j2 - J) // 2
    square = Fraction((J + 1) * f(a) * f(b) * f(c), f((j1 + j2 + J) // 2 + 1))
    square *= f((J + M) // 2) * f((J - M) // 2) * f((j1 - m1) // 2) * f((j1 + m1) // 2) \
        * f((j2 - m2) // 2) * f((j2 + m2) // 2)
    total = Fraction(0)
    for k in range(0, c + 1):
        d = [k, c - k, (j1 - m1) // 2 - k, (j2 + m2) // 2 - k, (J - j2 + m1) // 2 + k,
             (J - j1 - m2) // 2 + k]
        if min(d) < 0:
            continue
        den = 1
        for x in d:
            den *= f(x)
        total += Fraction((-1) ** k, den)
    if total == 0:
        return 0.0
    return (1.0 if total > 0 else -1.0) * sqrt(float(square * total * total))


@lru_cache(262144)
def threej2(j1, j2, j3, m1, m2, m3):
    """The 3j symbol (j1 j2 j3; m1 m2 m3) from doubled arguments."""
    if m1 + m2 + m3 != 0:
        return 0.0
    c = cg2(j1, m1, j2, m2, j3, -m3)
    if not c:
        return 0.0
    sign = -1.0 if ((j1 - j2 - m3) // 2) % 2 else 1.0
    return sign * c / sqrt(j3 + 1.0)


def spin_reduced(I2):
    """<I||I||I> = sqrt(I(I+1)(2I+1)) for a spin with 2I = `I2`."""
    i = I2 / 2
    return sqrt(i * (i + 1) * (2 * i + 1))


def quadrupole_reduced(I2):
    """<I||Q||I> for the nuclear quadrupole operator whose scalar product with the field-gradient
    tensor of :func:`tensor_components` gives chi = eQq: (1/2) / (I 2 I; -I 0 I). Zero for I < 1."""
    if I2 < 2:
        return 0.0
    return 0.5 / threej2(I2, 4, I2, -I2, 0, I2)


def tensor_components(zz=0.0, xx_yy=0.0, xz=0.0):
    """Molecule-fixed spherical components {q: T_q} of a traceless symmetric Cartesian tensor with
    T_zz = `zz`, T_xx - T_yy = `xx_yy` and T_xz = `xz` (T_xy = T_yz = 0, which keeps every matrix
    real). The normalisation is T_0 = zz/2, as for the quadrupole field gradient (Gordy and Cook)."""
    out = {}
    if zz:
        out[0] = 0.5 * zz
    if xx_yy:
        out[2] = out[-2] = xx_yy / (2 * sqrt(6.0))
    if xz:
        out[1], out[-1] = -xz / sqrt(6.0), xz / sqrt(6.0)
    return out


def rotor_tensor(J, J2, k, components, Ks=None, Ks2=None):
    """<J2 K'||T^k||J K> = sqrt(2J+1) sum_q <J K; k q|J2 K'> T_q for whole J and J2.

    Returns the matrix with rows K' of J2 (bra) and columns K of J (ket), for K from -J to J, or
    for the projections `Ks` (ket) and `Ks2` (bra) if they are given (K = Lambda or Omega of a
    linear molecule). `components` maps q to T_q."""
    Ks = np.arange(-J, J + 1) if Ks is None else np.asarray(Ks)
    Ks2 = np.arange(-J2, J2 + 1) if Ks2 is None else np.asarray(Ks2)
    out = np.zeros((len(Ks2), len(Ks)))
    f = sqrt(2 * J + 1.0)
    for col, K in enumerate(Ks.tolist()):
        for row, K2 in enumerate(Ks2.tolist()):
            t = components.get(K2 - K)
            if t:
                out[row, col] = f * t * cg2(2 * J, 2 * K, 2 * k, 2 * (K2 - K), 2 * J2, 2 * K2)
    return out
