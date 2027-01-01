"""Asymmetric-top radical with the hyperfine structure of one nucleus.

The Hamiltonian without the nucleus is that of :class:`.multiplet.AsymmetricMultiplet`: Watson's A reduction,
all six spin-rotation constants and, from triplets on, spin-spin coupling. The nucleus couples as F = J + I:

    H = aF I.S + sum_gh T_gh I_g S_h                            Fermi contact and dipolar coupling
        + 1/2 sum_g C_gg (I_g N_g + N_g I_g)                    nuclear spin-rotation
        + sum_gh chi_gh I_g I_h / [2I(2I-1)]                    quadrupole coupling

with traceless symmetric tensors T and chi, given by T_aa, T_bb - T_cc, T_ab, and g = a, b, c. Each term is
a scalar product of a tensor of the nucleus with one of the molecule whose molecule-fixed components V_q act on
Sigma in the case (a) basis |J P>|S Sigma>,

    <J' P' Sigma'||W||J P Sigma> = sqrt(2J+1) <J P; k q|J' P'> <Sigma'|V_q|Sigma>

All elements between different J are included. In the basis that is even under time reversal
(:mod:`.doublet`) every one of these terms is real, and the dipole imaginary throughout.

Blocks: one per F; H falls into smaller ones by itself if the molecule has a plane of symmetry. Labels: N, Ka,
Kc, 2J and 2F of the level without hyperfine structure that has the largest share.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
import scipy.sparse as sp

from ..core.blocks import real_csr
from ..core.simulate import SimulationError
from .angular import quadrupole_reduced, spin_reduced, tensor_components
from .base import Constant
from .doublet import _angular, _real_basis
from .hyperfine import _dipole_factor, _half, _rot_nucleus
from .linear_open import spin_vector
from .multiplet import AsymmetricMultiplet
from .operator_blocks import BlockModel, rotor_reduced

_SQ2 = sqrt(0.5)
#: {q: V_q} of the unit vectors along a, b and c (z, x and y).
_UNIT = {"a": {0: 1.0}, "b": {1: -_SQ2, -1: _SQ2}, "c": {1: -1j * _SQ2, -1: -1j * _SQ2}}
_RANK2 = {"chi_aa": tensor_components(zz=1.0), "chi_bb-cc": tensor_components(xx_yy=1.0),
          "chi_ab": tensor_components(xz=1.0)}


def _real(m, J2, K2, S2, phase=1.0):
    """The matrix <J'|m|J> in the real bases of both J."""
    m = phase * (_real_basis(K2, S2).conj().T @ sp.csr_matrix(m) @ _real_basis(J2, S2))
    m = m.toarray()
    if np.abs(m.imag).max(initial=0) > 1e-10 * (1 + np.abs(m).max(initial=0)):
        raise AssertionError("this operator is not real in the basis")
    return real_csr(m.real)


@lru_cache(4096)
def _tensors(J2, K2, S2):
    """{constant: reduced matrix elements <K2||..||J2>} in the real bases."""
    rotor = {(k, q): sp.csr_matrix(rotor_reduced(J2, K2, k, q)) for k in (1, 2) for q in range(-k, k + 1)}
    S, one, out = spin_vector(S2), np.eye(S2 + 1), {}
    zero = sp.csr_matrix(((S2 + 1) * (K2 + 1), (S2 + 1) * (J2 + 1)))

    def vector(parts):
        return sum((sp.kron(v, rotor[1, q]) for q, v in parts.items()), zero)
    if abs(J2 - K2) <= 2 and J2 + K2:
        if S2:
            spin = {"a": S[0], "b": (S[-1] - S[1]) * _SQ2, "c": 1j * (S[-1] + S[1]) * _SQ2}

            def tensor(elements):
                """V_g = sum_h T_gh S_h."""
                parts = {}
                for (g, h), t in elements.items():
                    for q, u in _UNIT[g].items():
                        parts[q] = parts.get(q, 0) + t * u * spin[h]
                return vector(parts)
            out["aF"] = vector(S)
            out["Taa"] = tensor({("a", "a"): 1.0, ("b", "b"): -.5, ("c", "c"): -.5})
            out["Tbb-cc"] = tensor({("b", "b"): .5, ("c", "c"): -.5})
            out["Tab"] = tensor({("a", "b"): 1.0, ("b", "a"): 1.0})
        N, M = _angular(J2, S2)[0], _angular(K2, S2)[0]
        for g, n, m in zip("abc", N, M):
            axis = vector({q: u * one for q, u in _UNIT[g].items()})
            out[f"C_{g}{g}"] = 0.5 * (axis @ n + m @ axis)
    for name, parts in _RANK2.items():
        out[name] = sum((sp.kron(t * one, rotor[2, q]) for q, t in parts.items()), zero)
    return {k: _real(m, J2, K2, S2) for k, m in out.items()}


@lru_cache(4096)
def _dipoles(J2, K2, S2):
    """(a, b, c) dipole matrices, rows J2 (lower), columns K2 (upper)."""
    one, out = np.eye(S2 + 1), []
    for g in "abc":
        m = sum(sp.kron(u * one, sp.csr_matrix(rotor_reduced(J2, K2, 1, q))) for q, u in _UNIT[g].items())
        out.append(_real(m, J2, K2, S2, 1j).T.tocsr())
    return out


@lru_cache(128)
def _layout(key, jmax):
    """[(2F, [(2J, size, start)], size)]."""
    S2, I2 = key
    groups = {}
    for J2 in range(S2 % 2, 2 * jmax + 2, 2):
        for F2 in range(abs(J2 - I2), J2 + I2 + 1, 2):
            members = groups.setdefault(F2, [])
            members.append((J2, (S2 + 1) * (J2 + 1), sum(members[-1][1:]) if members else 0))
    return [(F2, g, sum(g[-1][1:])) for F2, g in sorted(groups.items())]


@lru_cache(8192)
def _transition(key, jl, bl, ju, bu):
    (F2, lo, n), (G2, up, m) = _layout(key, jl)[bl], _layout(key, ju)[bu]
    S2, I2 = key
    blocks = [[None] * len(up) for _ in lo], [[None] * len(up) for _ in lo], [[None] * len(up) for _ in lo]
    for i, (J2, size, _) in enumerate(lo):
        for k, (K2, width, _) in enumerate(up):
            f = _dipole_factor((K2, G2), (J2, F2), (I2,)) if abs(J2 - K2) <= 2 and J2 + K2 else 0.0
            for b, d in zip(blocks, _dipoles(J2, K2, S2) if f else [sp.csr_matrix((size, width))] * 3):
                b[i][k] = f * d
    return tuple(real_csr(sp.bmat(b)) for b in blocks)


class RadicalHyperfine(BlockModel):
    """Asymmetric-top radical, hyperfine structure of one nucleus (model "asymmetric-top-radical-hyperfine")."""
    name = "asymmetric-top-radical-hyperfine"
    title = "Asymmetric-top radical, hyperfine structure of one nucleus"
    qn_names = ("N", "Ka", "Kc", "2J", "2F")
    spin_classes = ("Ka even, Kc even", "Ka even, Kc odd", "Ka odd, Kc even", "Ka odd, Kc odd")
    _plain = len(AsymmetricMultiplet.constants)
    constants = (Constant("mult", 2, AsymmetricMultiplet.constants[0].help, kind="count", lo=1, hi=5),) \
        + AsymmetricMultiplet.constants[1:] + (
        Constant("2I", 1, "Twice the nuclear spin (1 for 1H, 2 for 14N)", kind="count", lo=0, hi=9),
        Constant("aF", 0.002, "Fermi contact interaction, aF I.S"),
        Constant("Taa", 0.0, "Dipolar interaction, T_aa"),
        Constant("Tbb-cc", 0.0, "Dipolar interaction, T_bb - T_cc"),
        Constant("Tab", 0.0, "Dipolar interaction, T_ab"),
        Constant("chi_aa", 0.0, "Quadrupole coupling, chi_aa"),
        Constant("chi_bb-cc", 0.0, "Quadrupole coupling, chi_bb - chi_cc"),
        Constant("chi_ab", 0.0, "Quadrupole coupling, chi_ab"),
        Constant("C_aa", 0.0, "Nuclear spin-rotation, C_aa"),
        Constant("C_bb", 0.0, "Nuclear spin-rotation, C_bb"),
        Constant("C_cc", 0.0, "Nuclear spin-rotation, C_cc"),
    )

    def _key(self, c):
        return self._count(c, "mult") - 1, self._count(c, "2I")

    def _key_of(self, levels):
        N, _, _, J2, F2 = levels.qn.T
        return (int((2 * N - J2).max()), int(F2.max() - J2.max())), int(J2.max() // 2)

    def _blocks(self, key, jmax):
        return [b[0] for b in _layout(key, jmax)]

    def _operators_of(self, key, jmax, b):
        S2, I2 = key
        F2, members, _ = _layout(key, jmax)[b]
        size = [n for _, n, _ in members]
        found = {}              # name -> {(row, column): matrix}
        for i, (J2, _, _) in enumerate(members):
            p = AsymmetricMultiplet._pattern(J2, S2)
            for k, name in enumerate(self._names[1:self._plain], 1):
                v = p.re[:, k].toarray().ravel()
                found.setdefault(name, {})[i, i] = sp.csr_matrix((v, (p.row, p.col)), (p.size, p.size))
            for k, (K2, _, _) in enumerate(members):
                if abs(J2 - K2) > 4:
                    continue
                f = {1: _rot_nucleus(1, 2, (K2, F2), (J2, F2), (I2,)) * spin_reduced(I2),
                     2: _rot_nucleus(1, 4, (K2, F2), (J2, F2), (I2,)) * quadrupole_reduced(I2)}
                if not any(f.values()):
                    continue
                for name, m in _tensors(J2, K2, S2).items():
                    v = f[2 if name in _RANK2 else 1]
                    if v and m.nnz:
                        found.setdefault(name, {})[k, i] = v * m
        return {name: sp.bmat([[blocks.get((r, c), sp.csr_matrix((size[r], size[c])))
                                for c in range(len(size))] for r in range(len(size))], format="csr")
                for name, blocks in found.items()}

    def _references(self, c, key, jmax):
        plain = AsymmetricMultiplet().levels(c[:self._plain], jmax)
        for F2, members, size in _layout(key, jmax):
            R, labels = np.zeros((size, size)), []
            for J2, n, a in members:
                b = J2 // 2
                R[a:a + n, a:a + n] = plain.vectors[b]
                labels.append(np.column_stack([plain.qn[plain.offset[b]:plain.offset[b + 1]], np.full(n, F2)]))
            yield R, np.concatenate(labels)

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 3].max() // 2)

    def spin_class(self, levels):
        return 2 * (levels.qn[:, 1] % 2) + levels.qn[:, 2] % 2

    def operators(self, lower, b_lo, upper, b_up, dipole):
        (key, jl), (other, ju) = self._known(lower), self._known(upper)
        if key != other:
            raise SimulationError("Both states must have the same spins.")
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, _transition(key, jl, b_lo, ju, b_up)) if mu and m.nnz]

    def format_qn(self, qn):
        N, Ka, Kc, J2, F2 = (int(x) for x in qn)
        return f"{N}({Ka},{Kc}) J={_half(J2)} F={_half(F2)}"
