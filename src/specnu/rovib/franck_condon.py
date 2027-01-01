"""Franck-Condon factors between two electronic states with different geometries and normal modes.

Both states are harmonic. Their mass-weighted normal coordinates are related by the Duschinsky
transformation Q' = J Q'' + K (F. Duschinsky, Acta Physicochim. URSS 7, 551 (1937)),

    J = L'^T L'',      K = L'^T M^(1/2) (x''_e - x'_e),

after the two equilibrium geometries were laid over each other. With dimensionless coordinates this reads
y' = S y'' + d, where S = w'^(1/2) J w''^(-1/2) and d = (w'/2F)^(1/2) K. The overlap of the generating
functions sum_n t^n/sqrt(n!) |n> of both states is a Gaussian integral (T. E. Sharp and H. M. Rosenstock,
J. Chem. Phys. 41, 3453 (1964)). With W = 1 + S^T S and u = (t'', t'),

    G(u) = c exp(1/2 u.M.u + b.u),
    M = [[2 W^-1 - 1,  2 W^-1 S^T], [2 S W^-1,  2 S W^-1 S^T - 1]],
    b = sqrt(2) (-W^-1 S^T d,  d - S W^-1 S^T d),
    c = <0|0> = 2^(n/2) |det S|^(1/2) |W|^(-1/2) exp(-d.d/2 + d.S W^-1 S^T.d/2),

and comparing the powers of u gives the recursion for the overlaps <n'|n''> with N = (n'', n'):

    sqrt(N_i + 1) <N + 1_i> = b_i <N> + sum_j M_ij sqrt(N_j) <N - 1_j>.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import units
from .polyatomic import _label, _states


class FranckCondon:
    """Overlaps between the vibrational states of a lower and an upper electronic state.

    omega_lower, omega_upper: harmonic wavenumbers (cm-1); J: Duschinsky matrix (default: the same
    modes); K: displacement in u^(1/2) angstrom along the modes of the upper state.
    """

    def __init__(self, omega_lower, omega_upper, J=None, K=None):
        self.lower, self.upper = (np.atleast_1d(np.asarray(w, float)) for w in (omega_lower, omega_upper))
        n = len(self.lower)
        self.n = n
        self.J = np.eye(n) if J is None else np.asarray(J, float)
        self.K = np.zeros(n) if K is None else np.atleast_1d(np.asarray(K, float))
        if self.upper.shape != (n,) or self.J.shape != (n, n) or self.K.shape != (n,):
            raise ValueError("Both states need the same number of modes, J one row and column per mode.")
        if not ((self.lower > 0).all() and (self.upper > 0).all()):
            raise ValueError("All wavenumbers must be greater than 0.")
        if abs(np.linalg.det(self.J)) < 0.1:
            raise ValueError("The normal modes of the two states span different motions: are the atoms in "
                             "the same order?")
        S = np.sqrt(self.upper)[:, None] * self.J / np.sqrt(self.lower)
        d = np.sqrt(self.upper / (2 * units.F)) * self.K
        #: Displacement in dimensionless coordinates of the upper state; d^2/2 is the Huang-Rhys factor.
        self.displacement = d
        W = np.eye(n) + S.T @ S
        T = np.linalg.solve(W, S.T)                     # W^-1 S^T
        self._M = np.block([[2 * np.linalg.inv(W) - np.eye(n), 2 * T], [2 * T.T, 2 * S @ T - np.eye(n)]])
        self._b = math.sqrt(2) * np.concatenate([-T @ d, d - S @ (T @ d)])
        log = 0.5 * (n * math.log(2) + np.linalg.slogdet(S)[1] - np.linalg.slogdet(W)[1]
                     - d @ d + d @ S @ T @ d)
        self._cache = {(0,) * (2 * n): math.exp(log)}

    def overlap(self, upper, lower=None) -> float:
        """<v'|v''> for quantum numbers of the upper and lower state (default: lower ground state)."""
        lower = (0,) * self.n if lower is None else lower
        N = tuple(int(q) for q in (*np.atleast_1d(lower), *np.atleast_1d(upper)))
        if len(N) != 2 * self.n or min(N) < 0:
            raise ValueError(f"Each state needs {self.n} quantum numbers of 0 or more.")
        return self._overlap(N)

    def _overlap(self, N: tuple) -> float:
        cache, todo = self._cache, [N]
        while todo:                                     # a loop, so that high quanta need no deep recursion
            N1 = todo[-1]
            if N1 in cache:
                todo.pop()
                continue
            i = next(k for k, q in enumerate(N1) if q)
            less = lambda t, k: (*t[:k], t[k] - 1, *t[k + 1:])
            base = less(N1, i)
            need = [base] + [less(base, j) for j, q in enumerate(base) if q]
            missing = [t for t in need if t not in cache]
            if missing:
                todo += missing
                continue
            total = self._b[i] * cache[base]
            for j, q in enumerate(base):
                if q:
                    total += self._M[i, j] * math.sqrt(q) * cache[less(base, j)]
            cache[N1] = total / math.sqrt(N1[i])
        return cache[N]

    def factor(self, upper, lower=None) -> float:
        """The Franck-Condon factor |<v'|v''>|^2."""
        return self.overlap(upper, lower) ** 2

    def bands(self, origin: float = 0.0, *, quanta: int = 6, temperature: float = 0.0, hot_quanta: int = 2,
              threshold: float = 1e-4) -> Progression:
        """All bands with up to `quanta` quanta in the upper state, from the lower ground state and, if
        `temperature` (K) is not 0, from thermally excited levels with up to `hot_quanta`. `origin` is the
        position of the 0-0 band (cm-1). Bands weaker than `threshold` times the strongest are left out."""
        if temperature < 0 or quanta < 0 or hot_quanta < 0:
            raise ValueError("The temperature and the quanta must be 0 or more.")
        up = _states(self.n, quanta).astype(int)
        low = _states(self.n, hot_quanta if temperature > 0 else 0).astype(int)
        weight = np.ones(1)
        if temperature > 0:
            c2 = units.C2 / temperature
            weight = np.exp(-c2 * (low @ self.lower)) * np.prod(-np.expm1(-c2 * self.lower))
        fc = np.array([[self.factor(v, w) for v in up] for w in low])
        position = origin + (up @ self.upper)[None, :] - (low @ self.lower)[:, None]
        strength = weight[:, None] * fc
        i, j = np.nonzero(strength >= threshold * strength.max())
        order = np.argsort(position[i, j], kind="stable")
        i, j = i[order], j[order]
        return Progression(position[i, j], strength[i, j], low[i], up[j], float(strength.sum()))


@dataclass
class Progression:
    """Vibronic bands: positions (cm-1), intensity (Franck-Condon factor times population), quantum
    numbers of both states, and the part of the total intensity found (1 if `quanta` was enough)."""
    position: np.ndarray
    intensity: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    covered: float

    def labels(self) -> list[str]:
        """Names such as "2v1 <- ground"."""
        return [f"{_label(u)} <- {_label(v)}" for u, v in zip(self.upper, self.lower)]

    def spectrum(self, x, width: float = 50.0) -> np.ndarray:
        """Sum of Gaussians of full width `width` (cm-1) and unit area times the intensity."""
        x = np.asarray(x, float)
        s = width / (2 * math.sqrt(2 * math.log(2)))
        if not s > 0:
            raise ValueError("The width must be greater than 0.")
        z = (x[:, None] - self.position[None, :]) / s
        return np.exp(-0.5 * z * z) @ self.intensity / (s * math.sqrt(2 * math.pi))


def superpose(fixed, moving, masses) -> np.ndarray:
    """The rotation matrix R for which fixed - moving R^T is smallest in the mass-weighted sense (W. Kabsch,
    Acta Cryst. A 32, 922 (1976)); both geometries relative to their centres of mass."""
    u, _, vt = np.linalg.svd((fixed * np.asarray(masses)[:, None]).T @ moving)
    sign = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, sign]) @ vt


def from_results(lower, upper) -> tuple[FranckCondon, float]:
    """(FranckCondon, 0-0 position in cm-1) from two ab initio Results with frequencies, for the same
    atoms in the same order, for example a molecule and its cation."""
    from ..abinitio.constants import BOHR_ANGSTROM, HARTREE_CM
    a, b = lower.molecule, upper.molecule
    if lower.vibrations is None or upper.vibrations is None:
        raise ValueError("Both calculations need frequencies=True.")
    if list(a.numbers) != list(b.numbers):
        raise ValueError("Both states need the same atoms in the same order.")
    m = lower.vibrations.masses
    xa, xb = ((x.coords - m @ x.coords / m.sum()) * BOHR_ANGSTROM for x in (a, b))
    R = superpose(xa, xb, m)
    xb = xb @ R.T
    va, vb = lower.vibrations, upper.vibrations
    if len(va.frequencies) != len(vb.frequencies):
        raise ValueError("One state is linear and the other is not, so their modes do not match.")
    La = va.modes_mw.T
    Lb = (vb.modes_mw.reshape(len(vb.frequencies), -1, 3) @ R.T).reshape(len(vb.frequencies), -1).T
    K = Lb.T @ (np.sqrt(m)[:, None] * (xa - xb)).ravel()
    fc = FranckCondon(va.frequencies, vb.frequencies, Lb.T @ La, K)
    return fc, (upper.energy - lower.energy) * HARTREE_CM + vb.zpe() - va.zpe()


__all__ = ["FranckCondon", "Progression", "from_results", "superpose"]
