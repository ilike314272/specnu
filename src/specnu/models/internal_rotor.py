"""Asymmetric top with one threefold internal rotor, such as a methyl group, in the rho-axis system.

    H = A Ja^2 + B Jb^2 + C Jc^2 + Dab (Ja Jb + Jb Ja)
        + (F + FJ J^2 + FK Ja^2) (p - rho Ja)^2
        + V3 (1 - cos 3a)/2 + V6 (1 - cos 6a)/2
        + (1 - cos 3a)/2 [V3J J^2 + V3K Ja^2 + V3bc (Jb^2 - Jc^2)]
        - DJ J^4 - DJK J^2 Ja^2 - DK Ja^4 - 1/2 [dJ J^2 + dK Ja^2, J+^2 + J-^2]_+

with the torsion angle a and p = -i d/da. The z axis lies along the vector rho of the rotor, so that the
coupling of torsion and rotation is diagonal in K; Dab is what this turn of the axes leaves over. The ab
plane is a plane of symmetry. A, B, C are constants of the frame-fixed axes that stay when the torsion
is frozen: for an infinite barrier the levels are those of a rigid rotor with A, B, C and Dab.
`specnu.rovib.large_amplitude.torsion_constants` derives A, B, C, Dab, F and rho from the structure.

Two steps (Herbst, Messer, De Lucia, Helminger 1984; Hougen, Kleiner, Godefroid 1994). First, for every K
and symmetry sigma, F (p - rho K)^2 + V3 + V6 terms are solved in exp(i m a), m = 3 j + sigma, |j| <= 10.
Then the whole H is solved for each J in the products |K> x |v, K, sigma> with the lowest `n_t`
torsional functions.

Symmetry: sigma = 0 gives the A levels and sigma = +-1 the E levels. The two values of sigma have the same
energies, and only sigma = +1 is calculated: an E level stands for both. The reflection in the ab
plane, |K, m> -> (-1)^K |-K, -m>, splits the A levels further. Blocks: for each J, A+, A- and E.

Vectors are stored in the basis |K> x |m>, where the operators do not depend on the constants, so the
dipole (fixed in the frame, sigma and m conserved) is a sparse matrix. Four rows at the end hold rho, F,
FJ and FK, scaled by 2^-600, for the derivatives.

Labels: vt, J, Ka, Kc and the symmetry. Every level is given to the product of a torsional function vt and
the pair of rigid-rotor functions with the same Ka that it overlaps most with, one to one; Kc follows from
the reflection symmetry (A) or from the energy order of the pair (E), as in the rigid rotor.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment

from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.simulate import SimulationError
from ..core.types import Levels
from .asymmetric_top import QUARTIC
from .asymmetric_top import _dipole as _rotor_dipole
from .base import Constant
from .doublet import _Pattern

SIZE = 10                       # j = -SIZE .. SIZE
_M = 2 * SIZE + 1
_TINY = 2.0 ** -600
_NONE = np.empty(0, np.int64)
#: the coefficients that H is linear in
_TERMS = ("A", "B", "C", "Dab", "DJ", "DJK", "DK", "dJ", "dK", "V3", "V6", "V3J", "V3K", "V3bc",
          "F", "F rho", "F rho2", "FJ", "FJ rho", "FJ rho2", "FK", "FK rho", "FK rho2")
_PLAIN = _TERMS[:14]


@lru_cache(8)
def _torsion(sigma):
    """m, and the matrices of (1 - cos 3a)/2 and (1 - cos 6a)/2."""
    m = 3.0 * np.arange(-SIZE, SIZE + 1) + sigma
    one = np.eye(_M)
    return m, one / 2 - (np.eye(_M, k=1) + np.eye(_M, k=-1)) / 4, one / 2 - (np.eye(_M, k=2) + np.eye(_M, k=-2)) / 4


@lru_cache(64)
def _pattern(J, sigma):
    """All operators of one J in |K> x |m>."""
    n, K, x = 2 * J + 1, np.arange(-J, J + 1.0), J * (J + 1.0)
    up = sp.diags(np.sqrt(x - K[:-1] * (K[:-1] + 1)), -1, (n, n), "csr") if J else sp.csr_matrix((1, 1))
    z, one = sp.diags(K, 0, (n, n), "csr"), sp.identity(n, format="csr")
    b, z2, p2 = (up + up.T) / 2, z @ z, up @ up + (up @ up).T
    b2, c2 = (x * one - z2) / 2 + p2 / 4, (x * one - z2) / 2 - p2 / 4
    m, v3, v6 = _torsion(sigma)
    free, p, pp = sp.identity(_M), sp.diags(m), sp.diags(m * m)
    rot = {"A": z2, "B": b2, "C": c2, "Dab": z @ b + b @ z, "DJ": -x * x * one, "DJK": -x * z2, "DK": -z2 @ z2,
           "dJ": -x * p2, "dK": -(z2 @ p2 + p2 @ z2) / 2}
    ops = {k: sp.kron(o, free) for k, o in rot.items()}
    ops |= {"V3": sp.kron(one, v3), "V6": sp.kron(one, v6), "V3J": sp.kron(x * one, v3),
            "V3K": sp.kron(z2, v3), "V3bc": sp.kron(b2 - c2, v3)}
    for name, o in (("F", one), ("FJ", x * one), ("FK", z2)):
        ops |= {name: sp.kron(o, pp), f"{name} rho": -2 * sp.kron(o @ z, p), f"{name} rho2": sp.kron(o @ z2, free)}
    return _Pattern([sp.csr_matrix(ops[k]) for k in _TERMS])


def _coefficients(value):
    """The coefficients of _TERMS and their derivatives {constant: {term: number}}."""
    rho = value["rho"]
    g = [value[k] for k in _PLAIN]
    slope = {k: {k: 1.0} for k in _PLAIN} | {"rho": {}}
    for k in ("F", "FJ", "FK"):
        g += [value[k], value[k] * rho, value[k] * rho * rho]
        slope[k] = {k: 1.0, f"{k} rho": rho, f"{k} rho2": rho * rho}
        slope["rho"] |= {f"{k} rho": value[k], f"{k} rho2": 2 * rho * value[k]}
    return np.array(g), slope


def _functions(value, jmax, sigma, count):
    """The torsional functions of step one, [K + jmax, m, v], with signs such that neighbours in K
    overlap positively. For sigma = 0 those of -K are the reflected ones of K."""
    m, v3, v6 = _torsion(sigma)
    V = value["V3"] * v3 + value["V6"] * v6
    K = np.arange(0 if sigma == 0 else -jmax, jmax + 1)
    H = V[None] + np.einsum("ki,ij->kij", value["F"] * (m - value["rho"] * K[:, None]) ** 2, np.eye(_M))
    _, U = np.linalg.eigh(H)
    U = U[:, :, :count]
    parity = None
    if sigma == 0:              # K = 0: even and odd functions apart
        even = np.zeros((_M, SIZE + 1))
        odd = np.zeros((_M, SIZE))
        even[SIZE, 0] = 1
        for j in range(1, SIZE + 1):
            even[SIZE + j, j] = even[SIZE - j, j] = np.sqrt(.5)
            odd[SIZE + j, j - 1], odd[SIZE - j, j - 1] = np.sqrt(.5), -np.sqrt(.5)
        first = np.empty((_M, count))
        parity = np.array([1 - 2 * (v % 2) for v in range(count)])
        for s, B in ((1, even), (-1, odd)):
            first[:, parity == s] = B @ np.linalg.eigh(B.T @ H[0] @ B)[1][:, :(parity == s).sum()]
        U[0] = first
    for i in range(1, len(U)):
        U[i] *= np.where((U[i] * U[i - 1]).sum(0) < 0, -1.0, 1.0)
    if sigma == 0:
        mirror = U[1:][::-1, ::-1, :] * parity      # overlaps with K = 0 stay positive
        U = np.concatenate([mirror, U])
    return U, parity


def _contraction(J, U, parity, kind):
    """(columns in |K> x |m>, [(v, K)]) of a block: kind 0 and 1 are A+ and A-, 2 is E."""
    jmax, count = len(U) // 2, U.shape[2]
    n = 2 * J + 1
    if kind == 2:
        out = np.zeros((n * _M, n * count))
        for i in range(n):
            out[i * _M:(i + 1) * _M, i * count:(i + 1) * count] = U[i - J + jmax]
        return out, [(v, i - J) for i in range(n) for v in range(count)]
    s = 1 - 2 * kind
    zero = np.flatnonzero(parity == s)
    out = np.zeros((n * _M, len(zero) + J * count))
    out[J * _M:(J + 1) * _M, :len(zero)] = U[jmax][:, zero]
    slots = [(int(v), 0) for v in zero]
    for K in range(1, J + 1):
        at = slice(len(zero) + (K - 1) * count, len(zero) + K * count)
        f = U[jmax + K] * np.sqrt(.5)
        out[(J + K) * _M:(J + K + 1) * _M, at] = f
        out[(J - K) * _M:(J - K + 1) * _M, at] = s * (-1) ** K * f[::-1]
        slots += [(v, K) for v in range(count)]
    return out, slots


@lru_cache(512)
def _reflection(J, J2):
    """+1 or -1 for the a, b and c dipole: how it changes under the reflection (-1)^K |-K>."""
    out = []
    for m in _rotor_dipole(J, J2):
        m = m.toarray()
        s = (-1.0) ** (np.arange(-J, J + 1)[:, None] + np.arange(-J2, J2 + 1))
        turned = s * m[::-1, ::-1]
        out.append(1 if np.abs(turned - m).max() < 1e-9 else -1)
    return out


@lru_cache(2048)
def _dipole(J, J2):
    return tuple(real_csr(sp.kron(m, sp.identity(_M))) for m in _rotor_dipole(J, J2))


class InternalRotor:
    """Asymmetric top with a methyl rotor (model "internal-rotor")."""
    name = "internal-rotor"
    title = "Asymmetric top with a methyl internal rotor"
    family = "Internal rotation"
    qn_names = ("vt", "J", "Ka", "Kc", "Sym")
    exact_labels = False
    spin_classes = ("A", "E")
    constants = (
        Constant("A", 1.885, "Rotational constant along the rho axis, without F rho^2"),
        Constant("B", 0.3487, "Rotational constant, b axis"),
        Constant("C", 0.3030, "Rotational constant, c axis"),
        Constant("Dab", -0.12, "Off-diagonal rotational constant, times Ja Jb + Jb Ja"),
        Constant("F", 7.6, "Internal rotation constant F, times (p - rho Ja)^2"),
        Constant("rho", 0.329, "Coupling constant rho of the rotor, between 0 and 1", kind="parameter",
                 lo=-1, hi=1),
        Constant("V3", 408.0, "Height of the threefold barrier"),
        Constant("V6", 0.0, "Sixfold term of the barrier"),
    ) + tuple(c for c in QUARTIC if c.name not in "ABC") + (
        Constant("FJ", 0.0, "Centrifugal change of F, times J(J+1)"),
        Constant("FK", 0.0, "Centrifugal change of F, times Ja^2"),
        Constant("V3J", 0.0, "Centrifugal change of V3, times J(J+1)"),
        Constant("V3K", 0.0, "Centrifugal change of V3, times Ja^2"),
        Constant("V3bc", 0.0, "Change of V3 with Jb^2 - Jc^2"),
        Constant("vt max", 0, "Highest torsional state", kind="count", lo=0, hi=4),
        Constant("n_t", 7, "Torsional functions for each K in the second step", kind="count", lo=5, hi=15),
    )
    _names = [c.name for c in constants]
    groups = {"Dab": "Rotation"} | {n: "Internal rotation" for n in ("F", "rho", "V3", "V6")} \
        | {n: "Torsion–rotation distortion" for n in ("FJ", "FK", "V3J", "V3K", "V3bc")}

    def levels(self, constants, jmax):
        """Blocks A+, A- and E for every J, with the levels vt <= vt max."""
        return self.solve(constants, jmax)

    @one_thread()
    def solve(self, constants, jmax, count=None):
        """:meth:`levels` with `count` torsional functions instead of n_t; 21 is the full product basis."""
        value = dict(zip(self._names, np.asarray(constants, float).tolist()))
        if not all(np.isfinite(v) for v in value.values()):
            raise SimulationError("Every constant must be a finite number.")
        jmax, top = int(jmax), int(round(value["vt max"]))
        count = max(int(round(value["n_t"])) if count is None else int(count), top + 2)
        g, _ = _coefficients(value)
        sets = {s: _functions(value, jmax, s, count) for s in (0, 1)}
        made, jobs = [], []
        for J in range(jmax + 1):
            for kind in range(3):
                sigma = int(kind == 2)
                C, slots = _contraction(J, *sets[sigma], kind)
                p = _pattern(J, sigma)
                H = C.T @ (sp.csr_matrix((p.values(g), (p.row, p.col)), (p.size, p.size)) @ C)
                made.append((J, kind, C, slots))
                jobs.append((len(H), np.arange(H.size), H.ravel(), _NONE, np.empty((0, 0))))
        qn, energy, vectors = [], [], []
        tail = np.array([value[k] for k in ("rho", "F", "FJ", "FK")]) * _TINY
        for (J, kind, C, slots), (e, c, _) in zip(made, solve_blocks(jobs)):
            order = np.argsort(e, kind="stable")
            e, c = e[order], c[:, order]
            use = sum(v <= top + 1 for v, _ in slots) + 2           # no others can belong to vt <= vt max
            rows, names = self._label(J, kind, value, C @ c[:, :max(use, 4 * len(slots) // count)],
                                      sets[int(kind == 2)][0], slots, top)
            v = C @ c[:, rows]
            v = v * np.where(v[np.abs(v).argmax(0), np.arange(v.shape[1])] < 0, -1.0, 1.0) if len(rows) else v
            energy.append(e[rows])
            vectors.append(np.vstack([v, np.tile(tail[:, None], (1, v.shape[1]))]))
            qn.append(names)
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(x) for x in energy])]).astype(np.int64)
        return Levels(qn[:, 1].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    @staticmethod
    def _label(J, kind, value, psi, U, slots, top):
        """(indices of the levels vt <= top in the order of energy, their labels)."""
        n, jmax = 2 * J + 1, len(U) // 2
        # coefficients on the torsional functions v <= top of every K, then on rigid-rotor functions
        c = np.einsum("kmv,kmi->vki", U[jmax - J:jmax + J + 1, :, :top + 1], psi.reshape(n, _M, -1))
        p = _pattern(J, 0)
        rigid = np.zeros(len(_TERMS))
        rigid[:4] = [value[k] for k in ("A", "B", "C", "Dab")]
        m0 = SIZE                                       # the m = 0 part of the operators is the rotor
        H = sp.csr_matrix((p.values(rigid), (p.row, p.col)), (p.size, p.size))[m0::_M, m0::_M].toarray()
        R = np.linalg.eigh(H)[1]
        if value["A"] < value["B"]:                     # a prolate order is meant; K is what there is
            R = np.eye(n)[:, np.argsort(np.abs(np.arange(-J, J + 1)), kind="stable")]
        Ka = (np.arange(n) + 1) // 2
        share = np.einsum("kj,vki->vji", R, c) ** 2
        by_ka = np.zeros((top + 1, J + 1, psi.shape[1]))
        np.add.at(by_ka.transpose(1, 0, 2), Ka, share.transpose(1, 0, 2))
        want = sorted({(v, abs(K)) for v, K in slots if v <= top})
        if kind == 2:
            want = [w for w in want for _ in range(1 + (w[1] > 0))]
        if not want:
            return np.empty(0, int), np.empty((0, 5), int)
        cost = np.array([by_ka[v, k] for v, k in want])
        row, level = linear_sum_assignment(-cost)
        zero = {v for v, K in slots if K == 0}          # the block with Kc = J of Ka = 0
        out, seen = [], set()
        for i, r in sorted(zip(level.tolist(), row.tolist())):
            v, k = want[r]
            high = (v in zero) == (k % 2 == 1) if kind != 2 else k > 0 and (v, k) not in seen
            seen.add((v, k))
            out.append((i, (v, J, k, J - k + int(high and k > 0), int(kind == 2))))
        return np.array([i for i, _ in out]), np.array([q for _, q in out])

    # -- the rest of the contract
    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 1].max())

    def block_pairs(self, lower, upper):
        nl, nu = (len(x.vectors) // 3 for x in (lower, upper))
        return [(3 * J + a, 3 * J2 + b) for J in range(nl) for J2 in (J - 1, J, J + 1)
                if 0 <= J2 < nu and J + J2 > 0 for a, b in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2))]

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """(mu_a, mu_b, mu_c) in the axes of the model; c adds as an intensity, as in
        :mod:`.asymmetric_top`."""
        (J, a), (J2, b) = divmod(b_lo, 3), divmod(b_up, 3)
        ops = _dipole(J, J2)
        want = 0 if a == 2 else 1 if a == b else -1
        return [(mu, ops[g], 0, 0, int(g == 2)) for g, (mu, s) in enumerate(zip(dipole, _reflection(J, J2)))
                if mu and ops[g].nnz and want in (0, s)]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives. They are exact in the full product basis; with n_t functions
        the error is of the size of the truncation error of the energies."""
        index = np.asarray(index)
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, side="right") - 1
        for b in np.unique(block).tolist():
            rows = np.flatnonzero(block == b)
            J, kind = divmod(b, 3)
            v = levels.vectors[b][:, index[rows] - levels.offset[b]]
            value = dict.fromkeys(self._names, 0.0) | dict(zip(("rho", "F", "FJ", "FK"), v[-4:, 0] / _TINY))
            expect = _pattern(J, int(kind == 2)).expectations(v[:-4])
            for name, terms in _coefficients(value)[1].items():
                out[rows, self._names.index(name)] = sum(f * expect[:, _TERMS.index(t)] for t, f in terms.items())
        return out

    def spin_class(self, levels):
        """0 for A, 1 for E. For a CH3 group both weigh the same, 4 per level."""
        return levels.qn[:, 4]

    def format_qn(self, qn):
        vt, J, Ka, Kc, e = (int(x) for x in qn[:5])
        return f"{J}({Ka},{Kc}) {'E' if e else 'A'}" + (f" vt={vt}" if vt else "")


__all__ = ["InternalRotor"]
