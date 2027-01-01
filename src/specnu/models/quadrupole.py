"""Asymmetric top with the electric quadrupole hyperfine structure of one nucleus.

The rotational Hamiltonian is the one of :mod:`.asymmetric_top`. The nucleus has spin I >= 1 and
couples to the rotation: F = J + I. Within one J the quadrupole energy is

    H_Q = Y(J, I, F) / [J(J+1)] * [chi_aa (3 Ja^2 - J^2) + (chi_bb - chi_cc)(Jb^2 - Jc^2)]

    Y = [3/4 C(C+1) - I(I+1) J(J+1)] / [2I(2I-1)(2J-1)(2J+3)],  C = F(F+1) - I(I+1) - J(J+1)

which for a symmetric top is the familiar chi_aa [3K^2/(J(J+1)) - 1] Y. H_Q has the same form as the
rigid rotor, so each (J, F) is an asymmetric top with shifted A, B and C, solved exactly. Elements
between different J (second order in chi over the spacing of the J levels) and chi_ab are left out.

Line strengths: S(J F -> J' F') = (2F+1)(2F'+1) {J F I; F' J' 1}^2 S(J -> J'). They add up to
(2I+1) S(J -> J'), and the partition function counts every level 2F+1 times, so the band has the
same total intensity as without the nucleus.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial, sqrt

import numpy as np

from ..core.blas import one_thread
from ..core.blocks import solve_blocks, strengths
from ..core.types import Levels
from .asymmetric_top import QUARTIC, SEXTIC, A, B, C, _dipole, _job, _order, expectations
from .base import Constant

CHI_AA, CHI_BBCC, SPIN = 15, 16, 17


def _triangle(a, b, c):
    """Delta(abc)^2 with doubled arguments, or None if the triangle is not closed."""
    if (a + b + c) % 2 or c > a + b or c < abs(a - b):
        return None
    return Fraction(factorial((a + b - c) // 2) * factorial((a - b + c) // 2)
                    * factorial((-a + b + c) // 2), factorial((a + b + c) // 2 + 1))


@lru_cache(65536)
def sixj2(a, b, c, d, e, f):
    """The 6j symbol {a b c; d e f} from doubled arguments (2j), with Racah's formula in exact
    rational arithmetic."""
    deltas = [_triangle(*t) for t in ((a, b, c), (a, e, f), (d, b, f), (d, e, c))]
    if any(x is None for x in deltas):
        return 0.0
    s1, s2, s3, s4 = (a + b + c) // 2, (a + e + f) // 2, (d + b + f) // 2, (d + e + c) // 2
    t1, t2, t3 = (a + b + d + e) // 2, (a + c + d + f) // 2, (b + c + e + f) // 2
    total = Fraction(0)
    for t in range(max(s1, s2, s3, s4), min(t1, t2, t3) + 1):
        total += Fraction((-1) ** t * factorial(t + 1),
                          factorial(t - s1) * factorial(t - s2) * factorial(t - s3)
                          * factorial(t - s4) * factorial(t1 - t) * factorial(t2 - t)
                          * factorial(t3 - t))
    if total == 0:
        return 0.0
    square = deltas[0] * deltas[1] * deltas[2] * deltas[3] * total * total
    return (1.0 if total > 0 else -1.0) * sqrt(float(square))


def casimir(J, I2, F2):
    """Y(J, I, F) / [J(J+1)], the factor in front of the quadrupole operator; 0 for J = 0."""
    if J == 0:
        return 0.0
    x, I, F = J * (J + 1.0), I2 / 2, F2 / 2
    C = F * (F + 1) - I * (I + 1) - x
    return (0.75 * C * (C + 1) - I * (I + 1) * x) / (2 * I * (2 * I - 1) * (2 * J - 1) * (2 * J + 3) * x)


def _shifted(c, g):
    """Rotational constants of one (J, F) block: the rigid rotor plus g times the quadrupole."""
    out = c[:15].copy()
    out[A] += 2 * g * c[CHI_AA]
    out[B] += g * (c[CHI_BBCC] - c[CHI_AA])
    out[C] -= g * (c[CHI_BBCC] + c[CHI_AA])
    return out


class QuadrupoleTop:
    """Asymmetric top, quadrupole hyperfine (model "asymmetric-top-quadrupole")."""
    name = "asymmetric-top-quadrupole"
    title = "Asymmetric top, quadrupole hyperfine"
    qn_names = ("J", "Ka", "Kc", "2F")
    exact_labels = True
    spin_classes = ("Ka even, Kc even", "Ka even, Kc odd", "Ka odd, Kc even", "Ka odd, Kc odd")

    constants = QUARTIC + SEXTIC + (
        Constant("chi_aa", 0.0, "Quadrupole coupling chi_aa = eQq_aa"),
        Constant("chi_bb-cc", 0.0, "Quadrupole coupling chi_bb - chi_cc"),
        Constant("2I", 2.0, "Twice the spin of the nucleus, 2 to 9 (2 for 14N, 3 for 35Cl)",
                 kind="count", lo=2, hi=9),
    )

    @staticmethod
    def _spin(c):
        return int(round(float(c[SPIN])))

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        I2 = self._spin(c)
        blocks = [(J, F2) for J in range(int(jmax) + 1)
                  for F2 in range(abs(2 * J - I2), 2 * J + I2 + 1, 2)]
        solved = solve_blocks([_job(J, _shifted(c, casimir(J, I2, F2))) for J, F2 in blocks])
        energy, vectors, qn, F = [], [], [], []
        for (J, F2), (w, v, _) in zip(blocks, solved):
            e, v = _order(J, w, v)
            i = np.arange(2 * J + 1)
            energy.append(e)
            vectors.append(v)
            qn.append(np.column_stack([np.full(len(i), J), (i + 1) // 2, (2 * J - i + 1) // 2,
                                       np.full(len(i), F2)]))
            F.append(np.full(len(i), F2 / 2))
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        return Levels(np.concatenate(F), np.concatenate(qn).astype(np.int32),
                      np.concatenate(energy), offset, tuple(vectors))

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 0].max())

    def spin_class(self, levels):
        return 2 * (levels.qn[:, 1] % 2) + levels.qn[:, 2] % 2

    @staticmethod
    def _blocks(levels):
        """(J, 2F) of every block."""
        return levels.qn[levels.offset[:-1], 0], levels.qn[levels.offset[:-1], 3]

    @staticmethod
    def _spin_of(levels):
        """2I: the J = 0 block has F = I."""
        return int(levels.qn[0, 3])

    def block_pairs(self, lower, upper):
        (Jl, Fl), (Ju, Fu) = self._blocks(lower), self._blocks(upper)
        if self._spin_of(lower) != self._spin_of(upper):
            raise ValueError("Both states must have the same nuclear spin.")
        I2 = self._spin_of(lower)
        out = []
        for a in range(len(Jl)):
            for b in np.flatnonzero((np.abs(Ju - Jl[a]) <= 1) & (np.abs(Fu - Fl[a]) <= 2)
                                    & (Ju + Jl[a] > 0)).tolist():
                if sixj2(2 * int(Jl[a]), int(Fl[a]), I2, int(Fu[b]), 2 * int(Ju[b]), 2):
                    out.append((a, b))
        return out

    def operators(self, lower, b_lo, upper, b_up, dipole):
        (Jl, Fl), (Ju, Fu) = self._blocks(lower), self._blocks(upper)
        J, F2, J2, G2 = int(Jl[b_lo]), int(Fl[b_lo]), int(Ju[b_up]), int(Fu[b_up])
        w = sqrt((F2 + 1) * (G2 + 1)) * sixj2(2 * J, F2, self._spin_of(lower), G2, 2 * J2, 2)
        if not w:
            return []
        return [(w * mu, m, 0, 0, g) for mu, m, g in zip(dipole, _dipole(J, J2), (0, 0, 1)) if mu]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        index = np.asarray(index)
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, "right") - 1
        I2 = self._spin_of(levels)
        for b in np.unique(block).tolist():
            at = np.flatnonzero(block == b)
            J, F2 = int(levels.qn[levels.offset[b], 0]), int(levels.qn[levels.offset[b], 3])
            e = expectations(J, levels.vectors[b][:, index[at] - levels.offset[b]])
            g = casimir(J, I2, F2)
            out[at, :15] = e
            out[at, CHI_AA] = g * (3 * e[:, A] - J * (J + 1.0))
            out[at, CHI_BBCC] = g * (e[:, B] - e[:, C])
        return out

    def format_qn(self, qn):
        J, Ka, Kc, F2 = (int(x) for x in qn[:4])
        F = str(F2 // 2) if F2 % 2 == 0 else f"{F2}/2"
        return f"{J}({Ka},{Kc}) F={F}"
