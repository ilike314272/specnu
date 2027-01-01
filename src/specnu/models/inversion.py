"""Symmetric tops with inversion, XY3 molecules such as NH3: every rotational level is a pair, s (0+)
and a (0-), split by tunnelling through the planar form.

With X = J(J+1), K = |k|, and t = +1 for a and -1 for s,

    E = B X + (C - B) K^2 - DJ X^2 - DJK X K^2 - DK K^4 + HJ X^3 + HJK X^2 K^2 + HKJ X K^4 + HK K^6
        + (-2 Czeta + etaJ X + etaK K^2) k l
        + t/2 [inv0 + invJ X + invK K^2 + invJJ X^2 + invJK X K^2 + invKK K^4
               + invJJJ X^3 + invJJK X^2 K^2 + invJKK X K^4 + invKKK K^6] ,

so the plain constants are the means of the two components and the bracket is the inversion splitting
a - s of the level (J, K). Off the diagonal,

    <k+6 l|H|k l>     = h3 sqrt(...)          h3 (J+^6 + J-^6): splits K = 3 into A1 and A2
    <k+2 l+2|H|k l>   = q/2 sqrt(...)         l-type interaction within an E state (l = -1 -> +1)

"C" is the constant about the axis. In a degenerate (E) vibrational state l = +-1, otherwise l = 0.

Blocks: J, s or a, |k - l| modulo 6 folded to 0..3, and p = +-1 of (|k l> + p |-k -l>)/sqrt 2. The two
partners of a degenerate level are in different blocks and keep exactly one energy.

Symmetry in D3h(M): the species under the permutations of the three Y nuclei is E if k - l is not a
multiple of 3, else A1 or A2 by the sign p (-1)^J, positive for A1. The sign is reversed in a levels and
again in an E state, because the turn about an axis in the plane that goes with an exchange of two
nuclei reverses the inversion coordinate, and takes Q_(+-1) to -Q_(-+1). With Y nuclei of
spin 1/2, A1 levels do not exist (K = 0: s levels with even J, a levels with odd J) and the
weights per component are 0 (A1), 4 (A2), 1 (E).

Transitions: mu_a lies along the axis and is odd under inversion. It joins s with a, Delta k = Delta l = 0:
the pure inversion and the rotation-inversion spectrum within one state (mu_a is then the permanent
dipole), and parallel bands. mu_b is the moment of a perpendicular band between an A and an E state: s-s and
a-a, Delta k = Delta l = +-1, with the convention of :mod:`.symmetric_top`.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.blas import one_thread
from ..core.blocks import real_csr, strengths
from ..core.types import Levels
from .base import Constant
from .symmetric_top import _basis, _dipole

_MEAN = ("B", "C", "DJ", "DJK", "DK", "HJ", "HJK", "HKJ", "HK")
_SPLIT = ("inv0", "invJ", "invK", "invJJ", "invJK", "invKK", "invJJJ", "invJJK", "invJKK", "invKKK")


@lru_cache(512)
def _raw(J, e):
    """{constant: matrix in |k l>} without the factor +-1/2 of the splitting terms."""
    k, l = _basis(J, e)
    x, K2, kl = J * (J + 1.0), k.astype(float) ** 2, (k * l).astype(float)
    one = np.ones_like(K2)
    diagonal = {"B": x - K2, "C": K2, "DJ": -x * x * one, "DJK": -x * K2, "DK": -K2 * K2,
                "HJ": x ** 3 * one, "HJK": x * x * K2, "HKJ": x * K2 * K2, "HK": K2 ** 3,
                "Czeta": -2 * kl, "etaJ": x * kl, "etaK": K2 * kl,
                "inv0": one, "invJ": x * one, "invK": K2, "invJJ": x * x * one, "invJK": x * K2,
                "invKK": K2 * K2, "invJJJ": x ** 3 * one, "invJJK": x * x * K2, "invJKK": x * K2 * K2,
                "invKKK": K2 ** 3}
    out = {n: np.diag(v) for n, v in diagonal.items()}
    where = {(a, b): i for i, (a, b) in enumerate(zip(k.tolist(), l.tolist()))}

    def ladder(a, n):       # <a+n|J^n|a>, the product of n steps up in k
        r = 1.0
        for i in range(a, a + n):
            r *= x - i * (i + 1)
        return sqrt(max(r, 0.0))
    out["h3"], out["q"] = np.zeros((len(k), len(k))), np.zeros((len(k), len(k)))
    for (a, b), i in where.items():
        j = where.get((a + 6, b))
        if j is not None:
            out["h3"][i, j] = out["h3"][j, i] = ladder(a, 6)
        j = where.get((a + 2, b + 2))
        if j is not None:
            out["q"][i, j] = out["q"][j, i] = ladder(a, 2) / 2
    return out


@lru_cache(512)
def _layout(J, e):
    """[(g, p, labels (K, l, p), T)]: T maps |k l> to the functions of each block."""
    k, l = _basis(J, e)
    where = {(a, b): i for i, (a, b) in enumerate(zip(k.tolist(), l.tolist()))}
    blocks = {}
    for K in range(J + 1):
        for ll in ((0,) if not e else (1,) if K == 0 else (1, -1)):
            g = (K - ll) % 6
            first, mirror = where[K, ll], where[-K, -ll]
            for p in ((1,) if first == mirror else (1, -1)):
                v = np.zeros(len(k))
                v[first] += 1.0
                v[mirror] += p
                labels, columns = blocks.setdefault((min(g, 6 - g), p), ([], []))
                labels.append((K, ll, p))
                columns.append(v / np.linalg.norm(v))
    return [(g, p, np.array(a), np.column_stack(c)) for (g, p), (a, c) in sorted(blocks.items())]


@lru_cache(4096)
def _block(J, e, at):
    """(labels, {constant: matrix}) of block `at` of _layout."""
    _, _, labels, T = _layout(J, e)[at]
    out = {}
    for name, m in _raw(J, e).items():
        m = T.T @ m @ T
        m[np.abs(m) < 1e-13 * max(1.0, np.abs(m).max())] = 0.0
        if m.any():
            out[name] = (m + m.T) / 2
    return labels, out


@lru_cache(8192)
def _block_dipole(J, e, at, J2, e2, at2):
    """(parallel, perpendicular) between two blocks."""
    left, right = _layout(J, e)[at][3], _layout(J2, e2)[at2][3]
    out = []
    for m in _dipole(J, J2, e, e2):
        d = left.T @ (m @ right)
        d[np.abs(d) < 1e-13 * (J + 1)] = 0.0
        out.append(real_csr(d))
    return tuple(out)


class SymmetricTopInversion:
    """XY3 symmetric top with inversion doubling (model "symmetric-top-inversion")."""
    name = "symmetric-top-inversion"
    title = "Symmetric top with inversion (NH3)"
    family = "Symmetric tops"
    qn_names = ("J", "K", "l", "p", "Inv")
    exact_labels = False
    spin_classes = ("A1", "A2", "E")
    default_spin_weights = (0.0, 4.0, 1.0)      # three nuclei of spin 1/2; E counts per component
    constants = (
        Constant("B", 9.9443, "Rotational constant perpendicular to the axis, mean of s and a"),
        Constant("C", 6.2285, "Rotational constant about the axis, mean of s and a"),
        Constant("DJ", 8.5e-4, "Quartic distortion, D_J"),
        Constant("DJK", -1.58e-3, "Quartic distortion, D_JK"),
        Constant("DK", 1.01e-3, "Quartic distortion, D_K"),
        Constant("HJ", 0.0, "Sextic distortion, H_J"),
        Constant("HJK", 0.0, "Sextic distortion, H_JK"),
        Constant("HKJ", 0.0, "Sextic distortion, H_KJ"),
        Constant("HK", 0.0, "Sextic distortion, H_K"),
        Constant("inv0", 0.793416, "Inversion splitting a - s at J = K = 0"),
        Constant("invJ", -5.0462e-3, "Inversion splitting, times J(J+1): B of a minus B of s"),
        Constant("invK", 7.0415e-3, "Inversion splitting, times K^2: C - B of a minus C - B of s"),
        Constant("invJJ", 1.55503e-5, "Inversion splitting, times J^2(J+1)^2"),
        Constant("invJK", -4.30638e-5, "Inversion splitting, times J(J+1) K^2"),
        Constant("invKK", 2.97010e-5, "Inversion splitting, times K^4"),
        Constant("invJJJ", 0.0, "Inversion splitting, times J^3(J+1)^3"),
        Constant("invJJK", 0.0, "Inversion splitting, times J^2(J+1)^2 K^2"),
        Constant("invJKK", 0.0, "Inversion splitting, times J(J+1) K^4"),
        Constant("invKKK", 0.0, "Inversion splitting, times K^6"),
        Constant("h3", 0.0, "Delta k = 6 term h3 (J+^6 + J-^6), which splits K = 3"),
        Constant("Czeta", 0.0, "Coriolis coupling C zeta of an E state: -2 C zeta k l",
                 excited=-1.0),
        Constant("etaJ", 0.0, "Coriolis distortion eta_J, times J(J+1) k l"),
        Constant("etaK", 0.0, "Coriolis distortion eta_K, times k^3 l"),
        Constant("q", 0.0, "l-type interaction of an E state"),
        Constant("E state", 0.0, "1 if the vibrational state is degenerate (E), 0 if not (A)",
                 excited=1.0, kind="count", lo=0, hi=1),
        Constant("2I", 1, "Twice the spin of the Y nuclei (1 for H, 2 for D); used by spin_weights_for",
                 kind="count", lo=0, hi=20),
    )
    _names = [c.name for c in constants]
    groups = {n: "Inversion splitting" for n in _SPLIT} | {"q": "Coriolis and Jahn–Teller coupling",
                                                           "Czeta": "Coriolis and Jahn–Teller coupling"}

    def spin_weights_for(self, constants):
        """Weights (A1, A2, E) per component for the spin 2I: the E value counts half a level."""
        two_i = int(round(constants[self._names.index("2I")]))
        n = two_i + 1.0
        # nuclear-spin functions under S3: (n^3, 2 x n, 3 x n^2); the total is A2 for fermions, else A1
        sign = -1 if two_i % 2 else 1
        a1, a2 = ((n ** 3 + 2 * n + s * 3 * n * n) / 6 for s in (sign, -sign))
        return np.array([a1, a2, (2 * n ** 3 - 2 * n) / 12])

    @one_thread()
    def levels(self, constants, jmax):
        """One block for every J, class of k - l, p, and s or a."""
        c = np.asarray(constants, float)
        e = bool(round(c[self._names.index("E state")]))
        value = dict(zip(self._names, c.tolist()))
        qn, energy, vectors = [], [], []
        for J in range(int(jmax) + 1):
            for at in range(len(_layout(J, e))):
                labels, ops = _block(J, e, at)
                n = len(labels)
                mean, split = np.zeros((n, n)), np.zeros((n, n))
                for name, m in ops.items():
                    if name in _SPLIT:
                        split += value[name] / 2 * m
                    else:
                        mean += value[name] * m
                for a in (0, 1):
                    H = mean + (split if a else -split)
                    if (H == np.diag(np.diag(H))).all():
                        w, v, names = np.diag(H).copy(), np.eye(n), labels
                    else:
                        w, v = np.linalg.eigh(H)
                        rows, cols = linear_sum_assignment(-v ** 2)
                        order = rows[np.argsort(cols)]
                        names, v = labels[order], v * np.where(v[order, np.arange(n)] < 0, -1.0, 1.0)
                    qn.append(np.column_stack([np.full(n, J), names, np.full(n, a)]))
                    energy.append(w)
                    vectors.append(v)
        qn = np.concatenate(qn).astype(np.int32)
        offset = np.concatenate([[0], np.cumsum([len(x) for x in energy])]).astype(np.int64)
        return Levels(qn[:, 0].copy(), qn, np.concatenate(energy), offset, tuple(vectors))

    @staticmethod
    def _blocks(levels):
        """(degenerate?, [(J, index in _layout, a?, g)])."""
        e = bool(levels.qn[:, 2].any())
        return e, _where(int(levels.J.max()), e)

    def block_pairs(self, lower, upper):
        (e, lo), (e2, up) = self._blocks(lower), self._blocks(upper)
        up = np.array(up).reshape(-1, 4)
        flip = e == e2              # the parallel moment changes s into a
        out = []
        for i, (J, _, a, g) in enumerate(lo):
            ok = ((np.abs(up[:, 0] - J) <= 1) & (up[:, 0] + J > 0) & (up[:, 3] == g)
                  & (up[:, 2] == (1 - a if flip else a)))
            out += [(i, j) for j in np.flatnonzero(ok).tolist()]
        return out

    def operators(self, lower, b_lo, upper, b_up, dipole):
        """mu_a for parallel transitions s-a, mu_b for perpendicular ones s-s and a-a."""
        (e, lo), (e2, up) = self._blocks(lower), self._blocks(upper)
        (J, at, a, _), (J2, at2, a2, _) = lo[b_lo], up[b_up]
        kind = int(e != e2)
        if (a == a2) != bool(kind) or not dipole[kind]:
            return []
        m = _block_dipole(J, e, at, J2, e2, at2)[kind]
        return [(dipole[kind], m, 0, 0, 0)] if m.nnz else []

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        """Hellmann-Feynman derivatives; exact because H is linear in the constants."""
        index = np.asarray(index)
        e, blocks = self._blocks(levels)
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, side="right") - 1
        for b in np.unique(block).tolist():
            rows = np.flatnonzero(block == b)
            J, at, a, _ = blocks[b]
            v = levels.vectors[b][:, index[rows] - levels.offset[b]]
            for name, m in _block(J, e, at)[1].items():
                f = (1 if a else -1) / 2 if name in _SPLIT else 1.0
                out[rows, self._names.index(name)] = f * (v * (m @ v)).sum(0)
        return out

    def spin_class(self, levels):
        """Species under the permutations of the Y nuclei: 0 A1, 1 A2, 2 E."""
        J, K, l, p, a = levels.qn.T
        sign = p * (1 - 2 * (J % 2)) * (1 - 2 * a) * np.where(l, -1, 1)
        return np.where((K - l) % 3 != 0, 2, np.where(sign > 0, 0, 1))

    def format_qn(self, qn):
        J, K, l, p, a = (int(x) for x in qn[:5])
        tail = "" if not K and not l else "+" if p > 0 else "-"
        return f"{J}({K}{f',l={l:+d}' if l else ''}){tail} {'a' if a else 's'}"


@lru_cache(64)
def _where(jmax, e):
    return [(J, at, a, g) for J in range(jmax + 1) for at, (g, _, _, _) in enumerate(_layout(J, e))
            for a in (0, 1)]


def split_constants(s: dict, a: dict) -> dict:
    """Constants of the model from separate sets for the s and the a levels, {name: value} with the
    names G (term value), B, C, DJ, DJK, DK, HJ, HJK, HKJ and HK. "G" in the result is the mean term value,
    to be added to the band origin Te."""
    def term(x, name):
        return float(x.get(name, 0.0))
    out = {n: (term(s, n) + term(a, n)) / 2 for n in ("G", *_MEAN)}
    d = {n: term(a, n) - term(s, n) for n in ("G", *_MEAN)}
    return out | {"inv0": d["G"], "invJ": d["B"], "invK": d["C"] - d["B"], "invJJ": -d["DJ"],
                  "invJK": -d["DJK"], "invKK": -d["DK"], "invJJJ": d["HJ"], "invJJK": d["HJK"],
                  "invJKK": d["HKJ"], "invKKK": d["HK"]}


__all__ = ["SymmetricTopInversion", "split_constants"]
