"""Asymmetric top with up to three interacting vibrational states.

Each state i has its own term value G_i and Watson A-reduced Hamiltonian H_i (I^r, quartic
distortion). Two states i < j are connected by

    <i|H|j> = W + WJ J^2 + WK J_a^2 + Wbc (J_b^2 - J_c^2)                     Fermi, anharmonic
            + i Ga J_a + Fbc (J_b J_c + J_c J_b)                              Coriolis about a
            + i Gb J_b + Fac (J_a J_c + J_c J_a)                              Coriolis about b
            + i Gc J_c + Fab (J_a J_b + J_b J_a)                              Coriolis about c

(Mills 1972; Papousek and Aliev 1982). In terms of the Coriolis constants, Ga = -2 A zeta^a_ij Omega_ij and so
on. The components of J along the molecular axes obey [J_a, J_b] = -i J_c. By symmetry, two states
have either Fermi terms or those of one of the three axes, but the model accepts any combination.

H is even under time reversal, so it is real in the basis |K> + T|K>, i(|K> - T|K>) of
:mod:`.doublet`, here with spin 0. Blocks: one per J with the functions of all states.

Between one state on one side and several on the other, every state has its own transition moment: the
band's mu_a, mu_b, mu_c for state 1, and m2a ... m3c for the others. They add as amplitudes, so the
interference that redistributes the intensity of two bands follows by itself. Between two sets of
states, state i goes to state i with the band's dipole, as in a pure rotational spectrum.

Labels: the state, J, Ka, Kc of the uncoupled level with the largest share, and the symmetry class
in D2: that of (Ka, Kc), multiplied by the vibrational species of the state.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from ..core.blocks import solve_blocks
from .asymmetric_top import _job, _order
from .base import Constant
from .doublet import _angular, _dipole, _in_real_basis, _real_basis, _terms
from .operator_blocks import BlockModel

PAIRS = ((1, 2), (1, 3), (2, 3))
_STATE = ("A", "B", "C", "DJ", "DJK", "DK", "dJ", "dK")
#: The D2 class 2 (Ka odd) + (Kc odd) to which J_a, J_b and J_c take a level of class 0.
_SHIFT = (0, 1, 3, 2)


def _state_constants(i):
    ranks = ("A", "B", "C")
    default = (2.03, 0.344, 0.294)
    excited = {1: (2.01, 0.343, 0.293), 2: (2.05, 0.3435, 0.2935), 3: (2.02, 0.342, 0.2925)}[i]
    return (Constant(f"G{i}", 0.0 if i == 1 else 20.0 * (i - 1), f"Vibrational term value of state {i}"),) + tuple(
        Constant(f"{n}{i}", d, f"Rotational constant, {n.lower()} axis, of state {i}", excited=e)
        for n, d, e in zip(ranks, default, excited)) + tuple(
        Constant(f"{n}{i}", 0.0, f"Quartic distortion, {'Delta' if n[0] == 'D' else 'delta'}_{n[1:]}, of state {i}")
        for n in _STATE[3:]) + (
        Constant(f"sym{i}", 0, f"Species of state {i}: 0 totally symmetric, or 1, 2, 3 if it transforms like "
                 "J_a, J_b, J_c. Used for the nuclear-spin classes only", kind="count", lo=0, hi=3),)


def _pair_constants(i, j):
    p, s = f"{i}{j}", f"states {i} and {j}"
    return (
        Constant(f"W{p}", 0.0, f"Fermi (anharmonic) interaction of {s}", excited=1.0 if p == "12" else None),
        Constant(f"WJ{p}", 0.0, f"Fermi interaction of {s}, times J^2"),
        Constant(f"WK{p}", 0.0, f"Fermi interaction of {s}, times J_a^2"),
        Constant(f"Wbc{p}", 0.0, f"Fermi interaction of {s}, times J_b^2 - J_c^2"),
    ) + sum(((Constant(f"G{a}{p}", 0.0, f"Coriolis interaction of {s} about the {a} axis: i G J_{a}"),
              Constant(f"F{b}{c}{p}", 0.0, f"Second-order Coriolis interaction of {s} about the {a} axis: "
                       f"F (J_{b} J_{c} + J_{c} J_{b})")) for a, b, c in ("abc", "bac", "cab")), ())


@lru_cache(512)
def _couplings(J):
    """{name: real matrix M} of the terms between i and j in the real basis, <i|H|j> = M."""
    J2 = 2 * J
    N, _ = _angular(J2, 0)
    a, b, c = N
    one = sp.identity(J2 + 1, format="csr", dtype=complex)
    terms = {"W": one, "WJ": a @ a + b @ b + c @ c, "WK": a @ a, "Wbc": b @ b - c @ c,
             "Ga": 1j * a, "Gb": 1j * b, "Gc": 1j * c,
             "Fbc": b @ c + c @ b, "Fac": a @ c + c @ a, "Fab": a @ b + b @ a}
    return {k: _in_real_basis(m, J2, 0) for k, m in terms.items()}


def _place(blocks, n, size):
    """The matrix with {(i, j): block}."""
    return sp.bmat([[blocks.get((r, c), sp.csr_matrix((size, size)) if r == c else None)
                     for c in range(n)] for r in range(n)], format="csr")


class AsymmetricPolyad(BlockModel):
    """Asymmetric top, interacting vibrational states (model "asymmetric-top-polyad")."""
    name = "asymmetric-top-polyad"
    title = "Asymmetric top, interacting vibrational states"
    qn_names = ("State", "J", "Ka", "Kc", "Sym")
    spin_classes = ("ee levels", "eo levels", "oe levels", "oo levels")
    constants = (
        Constant("states", 1, "Number of vibrational states, 1 to 3", excited=2, kind="count", lo=1, hi=3),
    ) + sum((_state_constants(i) for i in (1, 2, 3)), ()) + sum((_pair_constants(*p) for p in PAIRS), ()) + tuple(
        Constant(f"m{i}{g}", 0.0, f"Transition dipole of state {i}, {g} component, in debye", kind="dipole")
        for i in (2, 3) for g in "abc")

    def _key(self, c):
        return self._count(c, "states")

    def _key_of(self, levels):
        return int(levels.qn[:, 0].max()), int(levels.qn[:, 1].max())

    def _blocks(self, n, jmax):
        return 2 * np.arange(jmax + 1)

    def _operators_of(self, n, jmax, J):
        size, out = 2 * J + 1, {}
        t, pair = _terms(2 * J, 0), _couplings(J)
        for i in range(n):
            out[f"G{i + 1}"] = _place({(i, i): sp.identity(size)}, n, size)
            for name in _STATE:
                out[f"{name}{i + 1}"] = _place({(i, i): t[name]}, n, size)
        for i, j in PAIRS:
            if j <= n:
                for name, m in pair.items():
                    out[f"{name}{i}{j}"] = _place({(i - 1, j - 1): m, (j - 1, i - 1): m.conj().T}, n, size)
        return out

    def _references(self, c, n, jmax):
        """The levels of every state by itself."""
        states = []
        for i in range(1, n + 1):
            own = np.zeros(15)
            own[:8] = [c[self._names.index(f"{k}{i}")] for k in _STATE]
            solved = solve_blocks([_job(J, own) for J in range(jmax + 1)])
            states.append([_order(J, w, v)[1] for J, (w, v, _) in enumerate(solved)])
        shift = [_SHIFT[self._count(c, f"sym{i}")] for i in range(1, n + 1)]
        for J in range(jmax + 1):
            size, rank = 2 * J + 1, np.arange(2 * J + 1)
            ka, kc = (rank + 1) // 2, (2 * J - rank + 1) // 2
            R, labels = np.zeros((n * size, n * size)), []
            for i in range(n):
                v = _real_basis(2 * J, 0).conj().T @ states[i][J]
                # every Wang function is real or imaginary here
                R[i * size:(i + 1) * size, i * size:(i + 1) * size] = v.real + v.imag
                labels.append(np.column_stack([np.full(size, i + 1), np.full(size, J), ka, kc,
                                               (2 * (ka % 2) + kc % 2) ^ shift[i]]))
            yield R, np.concatenate(labels)

    def spin_class(self, levels):
        return levels.qn[:, 4]

    def dipole(self, dipole, lower, upper):
        """The moments of states 1, 2 and 3, from the side with more states."""
        many = lower if lower[0] > 1 else upper
        i = self._names.index("m2a")
        return tuple(dipole) + tuple(float(x) for x in many[i:i + 6])

    def operators(self, lower, b_lo, upper, b_up, dipole):
        size, size2 = 2 * b_lo + 1, 2 * b_up + 1
        n, m = len(lower.vectors[b_lo]) // size, len(upper.vectors[b_up]) // size2
        if min(n, m) > 1:
            parts = [(dipole[:3], i * size, i * size2) for i in range(min(n, m))]
        else:
            parts = [(dipole[3 * k:3 * k + 3], k * size * (n > 1), k * size2 * (m > 1)) for k in range(max(n, m))]
        return [(mu, D, r, k, 0) for d, r, k in parts for mu, D in zip(d, _dipole(2 * b_lo, 2 * b_up, 0)) if mu]

    def format_qn(self, qn):
        return f"[{qn[0]}] {qn[1]}({qn[2]},{qn[3]})"
