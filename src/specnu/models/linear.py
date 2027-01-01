"""Linear molecules: closed-shell states, and doublets in any Hund's case (a)-(b).

`LinearSinglet` covers 1-Sigma, 1-Pi, 1-Delta, ..., and the bending levels of a linear molecule with
Lambda as the vibrational angular momentum l. With x = J(J + 1),

    E = B x - D x^2 + H x^3 +- (q x + qD x^2)/2             + for e, - for f, Lambda > 0 only

`LinearDoublet` covers 2-Sigma, 2-Pi, 2-Delta, ...:

    H = B N^2 - D N^4 + H N^6 + gamma N.S + Aso L_z S_z
        - (p + 2q)/2 (J+ S+ + J- S-) + q/2 (J+^2 + J-^2)       (2-Pi only: Lambda doubling)

with N = J - S, so N_z = Lambda. In the basis |Lambda, Sigma = 1/2>, |Lambda, Sigma = -1/2> of one
e/f symmetry, and with x = J + 1/2, J.S has the diagonal (Lambda + 1/2)/2, -(Lambda - 1/2)/2 and
the off-diagonal sqrt(x^2 - Lambda^2)/2; N^2 and N.S follow from it. Levels e have the parity
(-1)^(J - 1/2). With p + 2q > 0 the e level of 2-Pi(1/2) is the lower one, as in NO.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..core.blocks import real_csr, strengths
from ..core.types import Levels
from .asymmetric_top import _cg
from .base import Constant


def _operators(J2, lam):
    """Symmetry (+1 for e, -1 for f) and operators (B, D, H, gamma, Aso, p, q) of one J."""
    x = (J2 + 1) / 2
    if lam == 0:        # one function of each symmetry, (|Sigma = 1/2> +- |-1/2>)/sqrt 2
        js = np.diag([0.25 + x / 2, 0.25 - x / 2])
        sym, zero = np.array([1, -1]), np.zeros((2, 2))
        so = p = q = zero
    else:
        off = 0.5 * np.sqrt(max(x * x - lam * lam, 0.0))
        js = np.array([[(lam + 0.5) / 2, off], [off, -(lam - 0.5) / 2]])
        so, p, q = np.diag([lam / 2, -lam / 2]), np.zeros((2, 2)), np.zeros((2, 2))
        if lam == 1:
            p[1, 1], q[1, 1] = -x / 2, -x       # for e; the opposite for f
            q[0, 1] = q[1, 0] = x * off
        keep = [0, 1] if x > lam else [1] if x == lam else []   # Omega <= J
        cut = np.ix_(keep, keep)
        sym = np.repeat([1, -1], len(keep))
        js, so = (np.kron(np.eye(2), m[cut]) for m in (js, so))
        p, q = (np.kron(np.diag([1, -1]), m[cut]) for m in (p, q))
    one = np.eye(len(sym))
    n2 = (x * x - 0.25 + 0.75) * one - 2 * js
    return sym, np.array([n2, -n2 @ n2, n2 @ n2 @ n2, js - 0.75 * one, so, p, q])


def _functions(J2, lam):
    """The same basis in terms of |Lambda Sigma>: rows (Lambda, 2 Sigma), and the columns."""
    x = (J2 + 1) // 2
    if lam == 0:
        pairs = [(0, 1)]
    else:
        pairs = [(lam, 1), (lam, -1)] if x > lam else [(lam, -1)] if x == lam else []
    rows = pairs + [(-l, -s) for l, s in pairs]
    n = len(pairs)
    one = np.eye(n)
    U = np.block([[one, one], [one, -one]]) / np.sqrt(2)
    return rows, U


@lru_cache(4096)
def _singlet_dipole(J, K, lam1, minus1, lam2, minus2):
    """As :func:`_dipole`, for singlets, between (|Lambda> +- |-Lambda>)/sqrt 2: e first."""
    def basis(lam, minus):
        return ([lam, -lam], np.array([[1, 1], [1, -1]]) * np.sqrt(0.5)) if lam else ([0], np.eye(1))
    rows, U = basis(lam1, minus1)
    cols, W = basis(lam2, minus2)
    D = np.zeros((2, len(rows), len(cols)))
    parallel = not (lam1 == lam2 == 0 and minus1 != minus2)
    odd = minus1 if lam1 == 0 else minus2 if lam2 == 0 else 0
    for i, l in enumerate(rows):
        for k, m in enumerate(cols):
            q = m - l
            if abs(q) <= 1 and (q or parallel):
                D[abs(q), i, k] = np.sqrt(2 * J + 1.0) * _cg(float(J), np.array([float(l)]), q, float(K))[0] \
                    * (-1 if q and odd and min(l, m) < 0 else 1)
    return tuple(real_csr(U.T @ d @ W) for d in D)


@lru_cache(4096)
def _dipole(J2, lam1, minus1, K2, lam2, minus2):
    """<J|D|J'> for a dipole along the axis, and for <Lambda +- 1|mu_(+-1)|Lambda> = 1."""
    rows, U = _functions(J2, lam1)
    cols, W = _functions(K2, lam2)
    D = np.zeros((2, len(rows), len(cols)))
    # reflection changes the sign of the parallel moment between Sigma+ and Sigma-: forbidden
    parallel = not (lam1 == lam2 == 0 and minus1 != minus2)
    odd = minus1 if lam1 == 0 else minus2 if lam2 == 0 else 0
    for i, (l, s) in enumerate(rows):
        for k, (m, t) in enumerate(cols):
            q = m - l
            if s == t and abs(q) <= 1 and (q or parallel):
                cg = _cg(J2 / 2, np.array([l + s / 2]), q, K2 / 2)[0]
                D[abs(q), i, k] = np.sqrt(J2 + 1.0) * cg * (-1 if q and odd and min(l, m) < 0 else 1)
    return tuple(real_csr(U.T @ d @ W) for d in D)


class LinearSinglet:
    """Linear molecule, singlet states (model "linear-singlet")."""
    name = "linear-singlet"
    title = "Linear molecule, singlet states"
    qn_names = ("J", "e/f")
    exact_labels = True
    spin_classes = ("Parity +", "Parity -")
    constants = (
        Constant("Lambda", 0, "0 for a Sigma state, 1 for Pi, 2 for Delta; or the l of a bending level",
                 excited=1, kind="count", lo=0, hi=9),
        Constant("minus", 0, "1 for a Sigma- state, else 0", kind="count", lo=0, hi=1),
        Constant("B", 0.43, "Rotational constant"),
        Constant("D", 0.0, "Centrifugal distortion"),
        Constant("H", 0.0, "Centrifugal distortion, sixth order"),
        Constant("q", 0.0, "Splitting of e and f levels, times J(J + 1). Not for Sigma states"),
        Constant("qD", 0.0, "Splitting of e and f levels, times J^2 (J + 1)^2"),
    )

    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        lam, minus = int(c[0]), int(c[1])
        if jmax < lam:
            raise ValueError("J max is too low: this state has no levels up to it.")
        J = np.repeat(np.arange(lam, int(jmax) + 1), 2 if lam else 1)
        ef = np.tile([1, -1], len(J) // 2) if lam else np.full(len(J), -1 if minus else 1)
        energy = self._terms(J, ef, lam) @ c[2:]
        offset = np.arange(int(jmax) + 2) - lam
        offset = np.maximum(offset, 0).astype(np.int64) * (2 if lam else 1)
        one = np.eye(2 if lam else 1)
        return Levels(J.astype(np.int32), np.column_stack([J, ef]).astype(np.int32), energy, offset,
                      (np.empty((0, 0)),) * lam + (one,) * (int(jmax) + 1 - lam))

    @staticmethod
    def _terms(J, ef, lam):
        """The factor of every constant from B on; the Hamiltonian is diagonal."""
        x = J * (J + 1.0)
        s = 0.5 * ef * (lam > 0)
        return np.column_stack([x, -x * x, x ** 3, s * x, s * x * x])

    def spin_class(self, levels):
        """Parity (-1)^J for e, the opposite for f."""
        return (levels.qn[:, 0] % 2) ^ (levels.qn[:, 1] < 0)

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n and len(lower.vectors[j]) and len(upper.vectors[k])]

    def dipole(self, dipole, lower, upper):
        """Adds Lambda and the Sigma- flag of both states for `operators`."""
        return tuple(dipole) + tuple(float(v) for v in (*lower[:2], *upper[:2]))

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_a is the dipole for Delta Lambda = 0, mu_b = <Lambda +- 1|mu_(+-1)|Lambda> the one for
        Delta Lambda = +-1."""
        ops = _singlet_dipole(b_lo, b_up, *(int(x) for x in dipole[3:]))
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, ops) if mu]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        qn = levels.qn[np.asarray(index)]
        out = np.zeros((len(qn), len(self.constants)))
        out[:, 2:] = self._terms(qn[:, 0], qn[:, 1], int(levels.qn[0, 0]))
        return out

    def format_qn(self, qn):
        return f"J={qn[0]}{'e' if qn[1] > 0 else 'f'}"


class LinearDoublet:
    """Linear molecule, doublet states (model "linear-doublet")."""
    name = "linear-doublet"
    title = "Linear molecule, doublet states"
    qn_names = ("N", "e/f", "2J")
    exact_labels = True
    spin_classes = ("Parity +", "Parity -")
    constants = (
        Constant("Lambda", 0, "0 for a Sigma state, 1 for Pi, 2 for Delta", excited=1,
                 kind="count", lo=0, hi=9),
        Constant("minus", 0, "1 for a Sigma- state, else 0", kind="count", lo=0, hi=1),
        Constant("B", 1.9, "Rotational constant"),
        Constant("D", 6e-6, "Centrifugal distortion"),
        Constant("H", 0.0, "Centrifugal distortion, sixth order"),
        Constant("gamma", 0.0, "Spin-rotation"),
        Constant("Aso", 0.0, "Spin-orbit coupling", excited=50.0),
        Constant("p", 0.0, "Lambda doubling of a Pi state"),
        Constant("q", 0.0, "Lambda doubling of a Pi state"),
    )

    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        lam, minus = int(c[0]), int(c[1])
        energy, vectors, qn = [], [], []
        for J2 in range(1, 2 * int(jmax) + 2, 2):
            sym, ops = _operators(J2, lam)
            H = np.tensordot(c[2:], ops, 1)
            V, E = np.zeros_like(H), np.zeros(len(H))
            for s in (1, -1):
                at = np.flatnonzero(sym == s)
                if not len(at):
                    continue
                E[at], V[np.ix_(at, at)] = np.linalg.eigh(H[np.ix_(at, at)])
                first = J2 // 2 if lam == 0 and s == 1 else (J2 + 1) // 2 + 1 - len(at)
                flip = -1 if lam == 0 and minus else 1
                qn += [(first + i, s * flip, J2) for i in range(len(at))]
            if lam == 0 and minus:              # keep e before f
                E, V, qn[-2:] = E[::-1], V[:, ::-1], qn[:-3:-1]
            energy.append(E), vectors.append(V)
        qn = np.array(qn, np.int32).reshape(-1, 3)
        offset = np.cumsum([0] + [len(e) for e in energy], dtype=np.int64)
        return Levels(0.5 * qn[:, 2], qn, np.concatenate(energy), offset, tuple(vectors))

    def jmax_for(self, qn):
        return int((np.asarray(qn)[:, 2].max() - 1) // 2)

    def spin_class(self, levels):
        """Parity (-1)^(J - 1/2) for e, the opposite for f."""
        return ((levels.qn[:, 2] // 2) % 2) ^ (levels.qn[:, 1] < 0)

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in (j - 1, j, j + 1)
                if 0 <= k < n]

    def dipole(self, dipole, lower, upper):
        """Adds Lambda and the Sigma- flag of both states, which `strengths` needs."""
        return tuple(dipole) + tuple(float(v) for v in (*lower[:2], *upper[:2]))

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_a is the dipole for Delta Lambda = 0, and mu_b = <Lambda +- 1|mu_(+-1)|Lambda> the
        one for Delta Lambda = +-1. `dipole` comes from :meth:`dipole`."""
        states = [int(x) for x in dipole[3:]]
        ops = _dipole(2 * b_lo + 1, *states[:2], 2 * b_up + 1, *states[2:])
        return [(mu, m, 0, 0, 0) for mu, m in zip(dipole, ops) if mu]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        """Line strengths in D^2."""
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        index = np.asarray(index)
        block = np.searchsorted(levels.offset, index, "right") - 1
        out = np.zeros((len(index), len(self.constants)))
        # the states with N = J - 1/2 and J + 1/2 both exist from J = Lambda + 1/2 on
        full = np.diff(levels.offset)
        lam = 0 if full.max(initial=0) == 2 else int(np.flatnonzero(full)[0]) + 1
        for b in np.unique(block):
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            _, ops = _operators(2 * int(b) + 1, lam)
            out[at, 2:] = np.einsum("im,kij,jm->mk", v, ops, v)
        return out

    def format_qn(self, qn):
        return f"N={qn[0]}{'e' if qn[1] > 0 else 'f'} J={qn[2]}/2"
