"""Linear molecule with electron spin and the hyperfine structure of one nucleus.

The Hamiltonian without the nucleus is that of :class:`.multiplet.LinearMultiplet`, a state of any
S and Lambda in the basis |Lambda; S Sigma; J Omega>. The nucleus couples as F = J + I:

    H = a I_z L_z + bF I.S + c/3 (3 I_z S_z - I.S) + d/2 (S+ I+ e^-2i(phi) + S- I- e^2i(phi))
        + cI I.N + eQq0 (3 I_z^2 - I^2) / [4I(2I-1)]
        + eQq2 (I+^2 e^-2i(phi) + I-^2 e^2i(phi)) / [8I(2I-1)]

(Frosch and Foley 1952; Brown and Carrington, ch. 8 and 9), with components along the molecular axes.
The terms with e^(+-2i phi) connect Lambda = 1 with -1. The Fermi contact constant bF is b + c/3.
Written as I.W with a vector W = sum_q D^1*_pq V_q whose molecule-fixed components V_q act on Lambda
and Sigma, every term has the reduced matrix elements

    <J' Lambda' Sigma'||W||J Lambda Sigma> = sqrt(2J+1) <J Omega; 1 q|J' Omega'> <Lambda' Sigma'|V_q|Lambda Sigma>

and the quadrupole terms the same with rank 2. The elements between different J are all included.

The phases are those of a p orbital: L+- has positive elements between Lambda = -1, 0 and 1, which gives the
Lambda doubling of :mod:`.multiplet` its signs, and e^(+-2i phi) is then -1 between Lambda = -1 and 1. So d is
positive where <sin^2(theta)/r^3> is, as in OH, and eQq2 = -6 eQq0 for one electron in a p orbital. The
levels with parity (-1)^(J-1/2), or (-1)^J for whole J, are called e.

Blocks: one per F and total parity. Labels: N, e/f, 2J and 2F of the state without hyperfine
structure that has the largest share. Transitions: electric dipole, mu_a for Delta Lambda = 0 and mu_b
for +-1; or, with M1 = 1, magnetic dipole with the operator mu_a (L + 2.00232 S) Bohr magnetons, the only
one that O2 has.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np

from ..core.blocks import real_csr
from ..core.simulate import SimulationError
from .angular import quadrupole_reduced, spin_reduced
from .base import Constant
from .fields import BOHR_MAGNETON, DEBYE
from .hyperfine import _dipole_factor, _half, _rot_nucleus
from .multiplet import LinearMultiplet, _linear_basis, _linear_dipole, _linear_operators, _up
from .operator_blocks import BlockModel, rotor_reduced

G_S = 2.00231930436256
#: The Bohr magneton as a dipole, in debye: magnetic and electric dipoles in the same Gaussian unit.
MAGNETON_DEBYE = BOHR_MAGNETON / 299792458.0 / DEBYE
_SQ2 = sqrt(0.5)


def spin_vector(S2):
    """{q: matrix} of the spherical components S_0 = S_z and S_(+-1) = -+S_(+-)/sqrt 2 in the basis
    Sigma = S..-S, rows bra."""
    m = S2 - 2 * np.arange(S2 + 1)
    up = np.diag([_up(S2, b) for b in m[1:].tolist()], 1)
    return {0: np.diag(m / 2), 1: -_SQ2 * up, -1: _SQ2 * up.T}


@lru_cache(8192)
def _tensors(J2, K2, S2, lam, minus):
    """{constant: reduced matrix elements <K2||..||J2>} between the symmetrised functions of two J."""
    ket, U, _ = _linear_basis(J2, S2, lam, minus)
    bra, W, _ = _linear_basis(K2, S2, lam, minus)
    S, parts = spin_vector(S2), {}
    rotor = {(k, q): rotor_reduced(J2, K2, k, q) for k in (1, 2) for q in range(-k, k + 1)}

    def put(name, k, i, j, v):
        """An element of V_q from ket j to bra i; q follows from Omega."""
        if not v:
            return
        (l, s), (m, t) = ket[j], bra[i]
        P, R = 2 * l + s, 2 * m + t
        value = v * rotor[k, (R - P) // 2][(R + K2) // 2, (P + J2) // 2]
        parts.setdefault(name, np.zeros((len(bra), len(ket))))[i, j] += value
    for j, (l, s) in enumerate(ket):
        for i, (m, t) in enumerate(bra):
            row, col = (S2 - t) // 2, (S2 - s) // 2
            if m == l:
                q = (t - s) // 2
                if abs(q) <= 1:
                    v = S[q][row, col]
                    # c/3 (3 Iz Sz - I.S) has the components 2/3 Sz and -1/3 S_(+-1)
                    put("bF", 1, i, j, v)
                    put("c", 1, i, j, v * (2 / 3 if q == 0 else -1 / 3))
                if q == 0:
                    put("a", 1, i, j, float(l))
                    put("eQq0", 2, i, j, 0.5)
            elif lam == 1:          # from Lambda = l to -l
                # d/2 S(+-) I(+-) e^(-+2i phi) = -I_(+-1) V_(-+1), so V_(-+1) = d S_(+-1) as e^(-+2i phi) = -1
                if t - s == 2 * l:
                    put("d", 1, i, j, S[l][row, col])
                if t == s:
                    put("eQq2", 2, i, j, -1 / (2 * sqrt(6.0)))
    if J2 == K2:                    # N = J - S
        J = J2 / 2
        parts["cI"] = sqrt(J * (J + 1) * (J2 + 1)) * np.eye(len(ket))
    if "bF" in parts:
        parts["cI"] = parts.get("cI", 0.0) - parts["bF"]
    return {k: W.T @ v @ U for k, v in parts.items()}


_RANK2 = ("eQq0", "eQq2")


@lru_cache(64)
def _layout(key, jmax):
    """[(2F, parity 0 or 1, [(2J, rows in the basis of J, start)], size)]."""
    S2, lam, minus, I2 = key
    groups = {}
    for J2 in range(S2 % 2, 2 * jmax + 2, 2):
        sym = _linear_basis(J2, S2, lam, minus)[2]
        parity = (J2 // 2 % 2) ^ (sym < 0)
        for F2 in range(abs(J2 - I2), J2 + I2 + 1, 2):
            for p in (0, 1):
                rows = np.flatnonzero(parity == p)
                if len(rows):
                    members = groups.setdefault((F2, p), [])
                    start = members[-1][2] + len(members[-1][1]) if members else 0
                    members.append((J2, rows, start))
    return [(F2, p, g, g[-1][2] + len(g[-1][1])) for (F2, p), g in sorted(groups.items())]


@lru_cache(16384)
def _transition(kl, jl, bl, ku, ju, bu, magnetic):
    """(parallel, perpendicular) dipole matrices between two blocks, rows lower."""
    lo, up = _layout(kl, jl)[bl], _layout(ku, ju)[bu]
    (S2, l1, s1, I2), (T2, l2, s2, I3) = kl, ku
    out = np.zeros((2, lo[3], up[3]))
    if S2 != T2 or I2 != I3 or (magnetic and (l1, s1) != (l2, s2)):
        return real_csr(out[0]), real_csr(out[1])
    for J2, rows, a in lo[2]:
        for K2, cols, b in up[2]:
            if abs(J2 - K2) > 2 or J2 + K2 == 0:
                continue
            f = _dipole_factor((K2, up[0]), (J2, lo[0]), (I2,))
            if not f:
                continue
            if magnetic:
                t = _tensors(J2, K2, S2, l1, s1)
                m = (G_S * t["bF"] if "bF" in t else 0.0) + (t["a"] if "a" in t else 0.0)
                mats = (MAGNETON_DEBYE * m.T,) if np.ndim(m) else ()
            else:
                mats = (d.toarray() for d in _linear_dipole(J2, K2, S2, l1, s1, l2, s2))
            for o, m in zip(out, mats):
                o[a:a + len(rows), b:b + len(cols)] = f * m[np.ix_(rows, cols)]
    return real_csr(out[0]), real_csr(out[1])


class LinearOpenHyperfine(BlockModel):
    """Linear molecule, any spin, hyperfine structure of one nucleus (model "linear-hyperfine-open")."""
    name = "linear-hyperfine-open"
    title = "Linear molecule, any spin, hyperfine structure of one nucleus"
    qn_names = ("N", "e/f", "2J", "2F")
    spin_classes = ("Parity +", "Parity -")
    constants = tuple(Constant(k.name, 2 if k.name == "mult" else k.default, k.help, k.excited, k.kind, k.lo, k.hi)
                      for k in LinearMultiplet.constants) + (
        Constant("2I", 1, "Twice the nuclear spin (1 for 1H, 2 for 14N, 5 for 17O)", kind="count", lo=0, hi=9),
        Constant("a", 0.0, "Nuclear spin and electron orbit, a I_z L_z"),
        Constant("bF", 0.002, "Fermi contact interaction, bF I.S; bF = b + c/3"),
        Constant("c", 0.0, "Dipolar interaction, c (I_z S_z - I.S/3)"),
        Constant("d", 0.0, "Dipolar interaction between Lambda = 1 and -1, Pi states only"),
        Constant("cI", 0.0, "Nuclear spin-rotation, cI I.N"),
        Constant("eQq0", 0.0, "Quadrupole coupling along the axis"),
        Constant("eQq2", 0.0, "Quadrupole coupling between Lambda = 1 and -1, Pi states only"),
        Constant("M1", 0, "1 for magnetic dipole transitions: mu_a then scales the moment L + g S in Bohr magnetons",
                 kind="count", lo=0, hi=1),
    )
    _plain = ("B", "D", "H", "gamma", "lambda", "lambdaD", "Aso", "o", "p", "q")

    def _key(self, c):
        return self._count(c, "mult") - 1, self._count(c, "Lambda"), self._count(c, "minus") * (
            self._count(c, "Lambda") == 0), self._count(c, "2I")

    def _key_of(self, levels):
        N, s, J2, F2 = levels.qn.T
        S2, lam = int((2 * N - J2).max()), int(N.min())
        # a Sigma state has each N once per J, the others twice
        if lam == 0 or not ((s[0] != s) & (N == N[0]) & (J2 == J2[0]) & (F2 == F2[0])).any():
            lam = 0
        minus = int((N[0] + J2[0] // 2 + (s[0] < 0)) % 2) if lam == 0 else 0
        return (S2, lam, minus, int(F2.max() - J2.max())), int(J2.max() // 2)

    def _blocks(self, key, jmax):
        if 2 * jmax + 1 < key[0]:
            raise SimulationError("J max must be at least S.")
        return [b[0] for b in _layout(key, jmax)]

    def _operators_of(self, key, jmax, b):
        S2, lam, minus, I2 = key
        F2, _, members, size = _layout(key, jmax)[b]
        out = {}
        for J2, rows, a in members:
            at = slice(a, a + len(rows))
            for name, m in zip(self._plain, _linear_operators(J2, S2, lam, minus)):
                out.setdefault(name, np.zeros((size, size)))[at, at] = m[np.ix_(rows, rows)]
            for K2, cols, k in members:
                if abs(J2 - K2) > 4:
                    continue
                f = {1: _rot_nucleus(1, 2, (K2, F2), (J2, F2), (I2,)) * spin_reduced(I2),
                     2: _rot_nucleus(1, 4, (K2, F2), (J2, F2), (I2,)) * quadrupole_reduced(I2)}
                for name, m in _tensors(J2, K2, S2, lam, minus).items():
                    v = f[2 if name in _RANK2 else 1]
                    if v:
                        out.setdefault(name, np.zeros((size, size)))[k:k + len(cols), at] += v * m[np.ix_(cols, rows)]
        return out

    def _references(self, c, key, jmax):
        S2, lam, minus, _ = key
        plain = LinearMultiplet().levels(np.concatenate([[S2 + 1, lam, minus], c[3:13]]), jmax)
        for F2, _, members, size in _layout(key, jmax):
            R, labels = np.zeros((size, size)), []
            for J2, rows, a in members:
                J = J2 // 2
                v = plain.vectors[J][rows]
                cols = np.flatnonzero((v ** 2).sum(0) > 0.5)        # the levels of this parity
                R[a:a + len(rows), a:a + len(rows)] = v[:, cols]
                qn = plain.qn[plain.offset[J] + cols]
                labels.append(np.column_stack([qn, np.full(len(qn), F2)]))
            yield R, np.concatenate(labels)

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 2].max() // 2)

    def spin_class(self, levels):
        return ((levels.qn[:, 2] // 2) % 2) ^ (levels.qn[:, 1] < 0)

    def dipole(self, dipole, lower, upper):
        """Adds the kind of transition, taken from the lower state, for `operators`."""
        return tuple(dipole) + (float(self._count(lower, "M1")), *map(float, self._key(lower)[:3]),
                                *map(float, self._key(upper)[:3]))

    def operators(self, lower, b_lo, upper, b_up, dipole):
        (kl, jl), (ku, ju) = self._known(lower), self._known(upper)
        magnetic = len(dipole) > 3 and int(dipole[3]) == 1
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, _transition(kl, jl, b_lo, ku, ju, b_up, magnetic))
                if mu and m.nnz]

    def format_qn(self, qn):
        N, s, J2, F2 = (int(x) for x in qn)
        return f"N={N}{'e' if s > 0 else 'f'} J={_half(J2)} F={_half(F2)}"
