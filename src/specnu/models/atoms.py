"""Atoms and atomic ions: terms in LS coupling with fine and hyperfine structure.

One side of a spectrum holds up to three terms 2S+1-L. The k-th level of a term, J = |L - S| + k - 1, has the energy

    E + A/2 [J(J+1) - L(L+1) - S(S+1)] + d_k                                        Lande's interval rule
      + a_k K/2 + b_k [3/4 K(K+1) - I(I+1) J(J+1)] / [2I(2I-1) J(2J-1)]             hyperfine structure

with K = F(F+1) - I(I+1) - J(J+1). The offsets d_3, d_4, d_5 free the levels of terms with more than two of them from
the interval rule. Every level has its own hyperfine constants.

Transitions: electric dipole between terms of opposite parity, Delta S = 0, Delta L = 0, +-1 (not 0 - 0), with the
reduced matrix element <L'||mu||L> in debye, mu_b for the first and m2, m3 for the other upper terms, so that
the strengths of a multiplet add up to (2S+1) <L'||mu||L>^2; and magnetic dipole between the levels of one term,
with mu_a (L + 2.00232 S) Bohr magnetons. These are the fine-structure lines of O, C+ and so on in the far infrared.

`AtomField` adds a magnetic field along Z, resolved by M, in the basis |J F M>:

    H_Z = gB_L L_Z + gB_S S_Z - gB_I I_Z,      gB_L = mu_B B,  gB_S = g_S mu_B B,  gB_I = g_I mu_N B

with the elements between different J and F of a term, so it covers the Zeeman effect, the Paschen-Back effect and
everything between them. Hyperfine elements between different J are left out.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np

from ..core.blocks import real_csr
from ..core.types import Levels
from .angular import sixj2, spin_reduced
from .base import Constant
from .fields import _PATTERN, _POLARISATION, _cgm
from .hyperfine import _dipole_factor, _half, _sign
from .linear_open import G_S, MAGNETON_DEBYE
from .operator_blocks import BlockModel

TERMS, LEVELS = 3, 5
LETTERS = "SPDFGHIKLM"


def _first(j1, j2, J, k1, K):
    """<k1 j2; K||T^1||j1 j2; J> / <k1||T^1||j1> of an operator on the first part, doubled arguments."""
    return _sign(k1 + j2 + J + 2) * sqrt((J + 1.0) * (K + 1)) * sixj2(k1, K, j2, J, j1, 2)


def _second(j1, j2, J, k2, K):
    """The same for an operator on the second part."""
    return _sign(j1 + j2 + K + 2) * sqrt((J + 1.0) * (K + 1)) * sixj2(k2, K, j1, J, j2, 2)


def _moments(L, S2, J2, K2):
    """(<K||L||J>, <K||S||J>) in the term with these L and S."""
    return (_first(2 * L, S2, J2, 2 * L, K2) * spin_reduced(2 * L),
            _second(2 * L, S2, J2, S2, K2) * spin_reduced(S2))


def _electric(first, J2, second, K2):
    """<K||mu||J> / <L'||mu||L> between two terms (L, 2S, odd); 0 if it is forbidden."""
    (L, S2, odd), (M, T2, even) = first, second
    if S2 != T2 or odd == even or abs(L - M) > 1 or L + M == 0:
        return 0.0
    return _first(2 * L, S2, J2, 2 * M, K2)


@lru_cache(256)
def _states(key):
    """[(term from 0, level from 1, 2J, 2F)] of all levels."""
    terms, I2 = key
    out = []
    for i, (L, S2, _) in enumerate(terms):
        for k, J2 in enumerate(range(abs(2 * L - S2), 2 * L + S2 + 1, 2), 1):
            out += [(i, k, J2, F2) for F2 in range(abs(J2 - I2), J2 + I2 + 1, 2)]
    return out


def _energies(key, state):
    """{constant name: dE/dC} of one level without a field."""
    terms, I2 = key
    i, k, J2, F2 = state
    L, S2, _ = terms[i]
    I, J, F, S = I2 / 2, J2 / 2, F2 / 2, S2 / 2
    n = i + 1
    out = {f"E{n}": 1.0, f"A{n}": (J * (J + 1) - L * (L + 1) - S * (S + 1)) / 2}
    if k > 2:
        out[f"d{n}_{k}"] = 1.0
    K = F * (F + 1) - I * (I + 1) - J * (J + 1)
    out[f"a{n}_{k}"] = K / 2
    if I2 > 1 and J2 > 1:
        out[f"b{n}_{k}"] = (.75 * K * (K + 1) - I * (I + 1) * J * (J + 1)) / (2 * I * (2 * I - 1) * J * (2 * J - 1))
    return {c: v for c, v in out.items() if k <= LEVELS or c[0] in "EA"}


def _reduced(kl, a, ku, b):
    """[(number of the moment, <b||..||a>)] between two levels: 0 for magnetic dipole, 1 to 3 for the electric
    dipole to upper term 1 to 3."""
    (i, _, J2, F2), (j, _, K2, G2) = a, b
    if abs(J2 - K2) > 2 or J2 + K2 == 0 or kl[1] != ku[1]:
        return []
    f = _dipole_factor((K2, G2), (J2, F2), (kl[1],))
    if not f:
        return []
    first, second, out = kl[0][i], ku[0][j], []
    e = _electric(first, J2, second, K2)
    if e:
        out.append((j + 1, f * e))
    if i == j and first == second:
        l, s = _moments(*first[:2], J2, K2)
        out.append((0, f * (l + G_S * s) * MAGNETON_DEBYE))
    return out


def _term_constants(i):
    name = f"term {i}"
    L, E = {1: (0, 0.0), 2: (1, 100.0), 3: (2, 200.0)}[i]
    out = (
        Constant(f"L{i}", L, f"Orbital angular momentum of {name}: 0 S, 1 P, 2 D, 3 F, ...", excited=1 if i == 1 else None,
                 kind="count", lo=0, hi=9),
        Constant(f"mult{i}", 2, f"Multiplicity 2S+1 of {name}", kind="count", lo=1, hi=9),
        Constant(f"odd{i}", 0, f"1 if {name} has odd parity, else 0", excited=1, kind="count", lo=0, hi=1),
        Constant(f"E{i}", E, f"Energy of {name}, the mean of its states for A = 0"),
        Constant(f"A{i}", 0.0, f"Spin-orbit coupling A L.S of {name}", excited=11.5 if i == 1 else None),
    )
    out += tuple(Constant(f"d{i}_{k}", 0.0, f"Shift of level {k} of {name} (in the order of J) from the interval rule")
                 for k in range(3, LEVELS + 1))
    return out + sum(((Constant(f"a{i}_{k}", 0.0, f"Magnetic hyperfine constant A of level {k} of {name}"),
                       Constant(f"b{i}_{k}", 0.0, f"Quadrupole hyperfine constant B of level {k} of {name}"))
                      for k in range(1, LEVELS + 1)), ())


_CONSTANTS = (
    Constant("terms", 1, "Number of terms, 1 to 3", kind="count", lo=1, hi=TERMS),
    Constant("2I", 0, "Twice the nuclear spin (3 for 23Na); 0 for no hyperfine structure", kind="count", lo=0, hi=12),
) + sum((_term_constants(i) for i in range(1, TERMS + 1)), ()) + tuple(
    Constant(f"m{i}", 0.0, f"Reduced matrix element <L'||mu||L> to term {i} of the upper state, in debye", kind="dipole")
    for i in range(2, TERMS + 1))


class Atom(BlockModel):
    """Atom, fine and hyperfine structure (model "atom")."""
    name = "atom"
    title = "Atom, fine and hyperfine structure"
    qn_names = ("Term", "L", "2S+1", "Odd", "2J", "2F")
    exact_labels = True
    complete = True             # the levels do not depend on J max
    constants = _CONSTANTS

    def _key(self, c):
        return tuple((self._count(c, f"L{i}"), self._count(c, f"mult{i}") - 1, self._count(c, f"odd{i}"))
                     for i in range(1, self._count(c, "terms") + 1)), self._count(c, "2I")

    def _key_of(self, levels):
        q = levels.qn
        terms = tuple((int(L), int(m) - 1, int(o)) for _, L, m, o in sorted({tuple(x) for x in q[:, :4].tolist()}))
        return (terms, int((q[:, 5] - q[:, 4]).max())), 0

    @staticmethod
    @lru_cache(256)
    def _layout(key):
        """[(2F, [levels])]."""
        groups = {}
        for s in _states(key):
            groups.setdefault(s[3], []).append(s)
        return sorted(groups.items())

    def _blocks(self, key, jmax):
        return [F2 for F2, _ in self._layout(key)]

    def _operators_of(self, key, jmax, b):
        states = self._layout(key)[b][1]
        out = {}
        for r, s in enumerate(states):
            for name, v in _energies(key, s).items():
                out.setdefault(name, np.zeros((len(states),) * 2))[r, r] = v
        return out

    def _labels(self, key, states):
        return np.array([(i + 1, key[0][i][0], key[0][i][1] + 1, key[0][i][2], J2, F2) for i, _, J2, F2 in states])

    def _references(self, c, key, jmax):
        for _, states in self._layout(key):
            yield np.eye(len(states)), self._labels(key, states)

    def jmax_for(self, qn):
        return 0

    def dipole(self, dipole, lower, upper):
        """(mu_a, mu_b, mu_c, m2, m3), the last two of the upper terms."""
        i = self._names.index("m2")
        return tuple(dipole) + tuple(float(x) for x in upper[i:i + TERMS - 1])

    @staticmethod
    def _scaled(matrices, dipole):
        """Terms of the dipole operator from {number of the moment: matrix}."""
        mu = dict(enumerate((dipole[0], dipole[1], *dipole[3:])))
        return [(mu[k], m, 0, 0, 0) for k, m in matrices if mu.get(k)]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        return self._scaled(_atom_transition(self._known(lower)[0], b_lo, self._known(upper)[0], b_up), dipole)

    def format_qn(self, qn):
        n, L, mult, odd, J2, F2 = (int(x) for x in qn[:6])
        term = f"[{n}] {mult}{LETTERS[L]}{'o' if odd else ''} J={_half(J2)}"
        return term if J2 == F2 else f"{term} F={_half(F2)}"


@lru_cache(4096)
def _atom_transition(kl, bl, ku, bu):
    lo, up = Atom._layout(kl)[bl][1], Atom._layout(ku)[bu][1]
    out = {}
    for r, a in enumerate(lo):
        for c, b in enumerate(up):
            for k, v in _reduced(kl, a, ku, b):
                out.setdefault(k, np.zeros((len(lo), len(up))))[r, c] = v
    return [(k, real_csr(m)) for k, m in sorted(out.items())]


class AtomField(Atom):
    """Atom in a magnetic field, resolved by M (model "atom-field")."""
    name = "atom-field"
    title = "Atom in a magnetic field (M resolved)"
    qn_names = Atom.qn_names + ("2M",)
    exact_labels = False
    m_resolved = True
    constants = _CONSTANTS[:-2] + (
        Constant("gB_L", 0.4669, "Zeeman energy mu_B B of the orbital moment (0.46686 cm-1 per tesla)"),
        Constant("gB_S", 0.9348, "Zeeman energy g_S mu_B B of the electron spin, g_S = 2.00232"),
        Constant("gB_I", 0.0, "Zeeman energy g_I mu_N B of the nucleus; levels move by -g_I mu_N B M_I"),
        _POLARISATION,
    ) + _CONSTANTS[-2:]

    @staticmethod
    @lru_cache(256)
    def _layout(key):
        """[(2M, [levels])]."""
        states = _states(key)
        top = max(s[3] for s in states)
        return [(M2, [s for s in states if s[3] >= abs(M2) and (s[3] - M2) % 2 == 0]) for M2 in range(-top, top + 1)
                if any(s[3] >= abs(M2) and (s[3] - M2) % 2 == 0 for s in states)]

    def _operators_of(self, key, jmax, b):
        out = super()._operators_of(key, jmax, b)
        M2, states = self._layout(key)[b]
        I2, n = key[1], len(states)
        zeeman = {name: np.zeros((n, n)) for name in ("gB_L", "gB_S", "gB_I")}
        for c, (i, _, J2, F2) in enumerate(states):
            L, S2, _ = key[0][i]
            for r, (j, _, K2, G2) in enumerate(states):
                if i != j or abs(J2 - K2) > 2 or abs(F2 - G2) > 2:
                    continue
                f = _cgm(F2, M2, 0, G2)
                l, s = _moments(L, S2, J2, K2)
                e = _first(J2, I2, F2, K2, G2) * f
                zeeman["gB_L"][r, c], zeeman["gB_S"][r, c] = e * l, e * s
                if J2 == K2:
                    zeeman["gB_I"][r, c] = -f * _second(J2, I2, F2, I2, G2) * spin_reduced(I2)
        return out | zeeman

    def _references(self, c, key, jmax):
        for M2, states in self._layout(key):
            labels = self._labels(key, states)
            yield np.eye(len(states)), np.column_stack([labels, np.full(len(labels), M2)])

    def levels(self, constants, jmax):
        lv = super().levels(constants, jmax)
        return Levels(np.zeros(len(lv), np.int32), lv.qn, lv.energy, lv.offset, lv.vectors, rotation=lv.qn[:, 4] / 2)

    def block_pairs(self, lower, upper):
        a, b = (x.qn[x.offset[:-1], 6] for x in (lower, upper))
        return [(i, k) for i in range(len(a)) for k in np.flatnonzero(np.isin(b - a[i], (-2, 0, 2))).tolist()]

    def dipole(self, dipole, lower, upper):
        """The same with the polarisation, taken from the lower state, at the end."""
        return super().dipole(dipole, lower, upper) + (float(self._count(lower, "polarisation")),)

    def operators(self, lower, b_lo, upper, b_up, dipole):
        p = int(upper.qn[upper.offset[b_up], 6] - lower.qn[lower.offset[b_lo], 6]) // 2
        allowed, factor = _PATTERN[int(dipole[-1])]
        if p not in allowed:
            return []
        found = _field_transition(self._known(lower)[0], b_lo, self._known(upper)[0], b_up, p)
        return [(sqrt(factor) * mu, *rest) for mu, *rest in self._scaled(found, dipole[:-1])]

    def format_qn(self, qn):
        return f"{super().format_qn(qn)} M={_half(int(qn[6]))}"


@lru_cache(8192)
def _field_transition(kl, bl, ku, bu, p):
    (M2, lo), (_, up) = AtomField._layout(kl)[bl], AtomField._layout(ku)[bu]
    out = {}
    for r, a in enumerate(lo):
        for c, b in enumerate(up):
            f = _cgm(a[3], M2, p, b[3]) if abs(a[3] - b[3]) <= 2 else 0.0
            for k, v in _reduced(kl, a, ku, b) if f else ():
                out.setdefault(k, np.zeros((len(lo), len(up))))[r, c] = f * v
    return [(k, real_csr(m)) for k, m in sorted(out.items())]
