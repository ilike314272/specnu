"""Anharmonic vibrations and rotations of any semirigid molecule from a quartic force field.

Dimensionless normal coordinates y_r with momenta p_r = -i d/dy_r, energies in cm-1:

    V = 1/2 sum w_r y_r^2 + 1/6 sum phi_rst y_r y_s y_t + 1/24 sum phi_rstu y_r y_s y_t y_u

Watson's rotation-vibration Hamiltonian of a nonlinear molecule (J. K. G. Watson, Mol. Phys. 15, 479
(1968)), with the molecule-fixed components a, b, c along the principal axes at equilibrium:

    H  = 1/2 sum w_r p_r^2 + V + sum_ab (J_a - pi_a) M_ab (J_b - pi_b) - 1/4 sum_a M_aa
    pi_a = sum_(r < s) zeta^a_rs [ (w_s/w_r)^(1/2) y_r p_s - (w_r/w_s)^(1/2) y_s p_r ]
    M(y) = B^(1/2) (1 + X)^-2 B^(1/2) = B^(1/2) (1 - 2X + 3X^2 - ...) B^(1/2),   X = sum_r R_r y_r
    R_r  = 1/2 I^(-1/2) (dI/dy_r) I^(-1/2)

M is hbar^2/2 times the inverse inertia tensor and is exact as written, before the expansion. A linear
molecule has no rotation about its axis: only the two perpendicular components stay, and J_a = pi_a
(J. K. G. Watson, Mol. Phys. 19, 465 (1970)).

Two ways to the levels:

`ForceField.perturbation()`  second-order Van Vleck perturbation theory (VPT2). The second-order
    effective Hamiltonian is built as a matrix between harmonic-oscillator states, so degenerate modes
    (linear molecules, symmetric and spherical tops) need no formulas of their own. Terms of a Fermi
    resonance stay out of the perturbation sums and are diagonalised (GVPT2).
`ForceField.variational()`   configuration interaction (VCI) in a product basis of harmonic oscillators,
    and for J > 0 the lowest vibrational states times rotor functions. No perturbation theory; limited
    by the force field and the size of the basis.

Vibration-rotation constants, B_v = B_e - sum_r alpha_r (v_r + 1/2) (I. M. Mills, 1972):

    -alpha^b_r = 3 B_b sum_a (R^ba_r)^2 + B_b sum_s R^bb_s phi_rrs / w_s
                 + (2 B_b^2 / w_r) sum_s (zeta^b_rs)^2 (3 w_r^2 + w_s^2) / (w_r^2 - w_s^2)

The last factor is [(w_r + w_s)^2/(w_r - w_s) - (w_r - w_s)^2/(w_r + w_s)] / (2 w_s); its first part
is left out for a Coriolis resonance (w_r and w_s closer than `coriolis_gap`), and for degenerate pairs.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp

from . import rotor, units

MAX_BASIS = 60000           # harmonic-oscillator products of an operator matrix
MAX_DENSE = 6000            # dimension of a dense diagonalisation


class ForceFieldError(ValueError):
    """A force field or a request that cannot be calculated."""


def _states(n: int, top: int) -> np.ndarray:
    """All quantum numbers (v_1 ... v_n) with a sum up to `top`, ordered by the sum."""
    size = math.comb(n + top, n)
    if size > MAX_BASIS:
        raise ForceFieldError(f"{n} modes with up to {top} quanta give {size} basis functions; the limit "
                              f"is {MAX_BASIS}. Use fewer quanta.")
    out = np.zeros((size, n), np.int16)
    at = 0
    for total in range(top + 1):
        for combo in itertools.combinations_with_replacement(range(n), total):
            for i in combo:
                out[at, i] += 1
            at += 1
    return out


class _Operators:
    """Sparse matrices of y_r and i p_r (both real) between the products with up to `top` quanta."""

    def __init__(self, n: int, top: int):
        self.v = _states(n, top)
        size = len(self.v)
        radix = (top + 2) ** np.arange(n, dtype=object)
        if n * math.log2(top + 2) < 62:
            radix = radix.astype(np.int64)
        key = self.v.astype(radix.dtype) @ radix
        order = np.argsort(key)
        ranked = key[order]
        self.y, self.ip = [], []
        for r in range(n):
            col = np.flatnonzero(self.v.sum(1) < top)
            row = order[np.searchsorted(ranked, key[col] + radix[r])]
            amp = np.sqrt((self.v[col, r] + 1) / 2.0)
            up = sp.csr_matrix((amp, (row, col)), (size, size))         # a^+ / sqrt 2
            self.y.append((up + up.T).tocsr())
            self.ip.append((up.T - up).tocsr())                         # i p = d/dy

    def polynomial(self, terms: dict, keep: int):
        """sum c y_i y_j ... restricted to the first `keep` functions; `terms` maps sorted index
        tuples to coefficients. The products go through the whole basis, so an element between kept
        functions is exact if the basis has enough quanta beyond them."""
        size = len(self.v)
        total = sp.csr_matrix((keep, keep))
        by_prefix = defaultdict(list)
        for idx, c in terms.items():
            if c:
                half = (len(idx) + 1) // 2
                by_prefix[idx[:half]].append((idx[half:], c))
        left = sp.identity(size, format="csr")[:keep]
        for prefix, rest in by_prefix.items():
            a = left
            for i in prefix:
                a = a @ self.y[i]
            b = sp.csr_matrix((size, keep))
            for idx, c in rest:
                t = left.T.tocsr()
                for i in reversed(idx):
                    t = self.y[i] @ t
                b = b + c * t
            total = total + a @ b
        return total.tocsr()


def _multiplicity(idx) -> int:
    """Number of distinct orders of the indices."""
    out = math.factorial(len(idx))
    for i in set(idx):
        out //= math.factorial(idx.count(i))
    return out


@dataclass
class ForceField:
    """A quartic force field in dimensionless normal coordinates, with what the rotation needs."""
    omega: np.ndarray               # (n,) harmonic wavenumbers, cm-1
    phi3: np.ndarray                # (n, n, n), cm-1
    phi4: np.ndarray                # (n, n, n, n), cm-1
    B: np.ndarray                   # (3,) equilibrium constants about a, b, c, cm-1 (inf for a linear molecule)
    zeta: np.ndarray                # (3, n, n) Coriolis coupling constants
    R: np.ndarray                   # (n, 3, 3), see the module's formulas
    mu0: np.ndarray | None = None   # (3,) dipole components along a, b, c, debye
    mu1: np.ndarray | None = None   # (n, 3) first derivatives by y
    mu2: np.ndarray | None = None   # (n, n, 3) second derivatives by y
    linear: bool = False
    degenerate_gap: float = 1.0     # modes closer than this (cm-1) are taken as degenerate

    def __post_init__(self):
        self.omega = np.asarray(self.omega, float)
        n = len(self.omega)
        for name, shape in (("phi3", (n,) * 3), ("phi4", (n,) * 4), ("B", (3,)), ("zeta", (3, n, n)),
                            ("R", (n, 3, 3))):
            a = np.asarray(getattr(self, name), float)
            if a.shape != shape:
                raise ForceFieldError(f"{name} must have the shape {shape}, not {a.shape}.")
            setattr(self, name, a)
        if n and not (self.omega > 0).all():
            raise ForceFieldError("All harmonic wavenumbers must be greater than 0: the geometry is not a "
                                  "minimum.")

    @property
    def n(self) -> int:
        return len(self.omega)

    @cached_property
    def axes(self) -> tuple:
        """Axes with a rotational constant: all three, or b and c of a linear molecule."""
        return (1, 2) if self.linear else (0, 1, 2)

    @cached_property
    def groups(self) -> list[list[int]]:
        """Modes in sets of equal harmonic wavenumber."""
        order = np.argsort(self.omega)
        out = [[int(order[0])]] if self.n else []
        for a, b in zip(order, order[1:]):
            if self.omega[b] - self.omega[a] < self.degenerate_gap:
                out[-1].append(int(b))
            else:
                out.append([int(b)])
        return [sorted(g) for g in out]

    def _cubic(self) -> dict:
        return {i: self.phi3[i] * _multiplicity(i) / 6
                for i in itertools.combinations_with_replacement(range(self.n), 3)}

    def _quartic(self) -> dict:
        return {i: self.phi4[i] * _multiplicity(i) / 24
                for i in itertools.combinations_with_replacement(range(self.n), 4)}

    def _ipi(self, ops: _Operators, a: int):
        """i pi_a as a real matrix."""
        size = len(ops.v)
        out = sp.csr_matrix((size, size))
        for r in range(self.n):
            for s in range(r + 1, self.n):
                z = self.zeta[a, r, s]
                if abs(z) > 1e-10:
                    f = math.sqrt(self.omega[s] / self.omega[r])
                    out = out + z * (f * ops.y[r] @ ops.ip[s] - (1 / f) * ops.y[s] @ ops.ip[r])
        return out.tocsr()

    # ---- rotational constants ------------------------------------------------------------------

    def alpha(self, coriolis_gap: float = 50.0) -> np.ndarray:
        """alpha^b_r in cm-1, shape (n, 3) with the columns a, b, c, and zero for the axis of a linear
        molecule. Within a degenerate set, and between the two equal constants of a symmetric top or
        linear molecule, use the mean (see `mean_alpha`)."""
        w, out = self.omega, np.zeros((self.n, 3))
        for b in self.axes:
            Bb = self.B[b]
            for r in range(self.n):
                t = 3 * Bb * sum(self.R[r, b, a] ** 2 for a in self.axes)
                t += Bb * float(np.sum(self.R[:, b, b] * self.phi3[r, r, :] / w))
                for s in range(self.n):
                    if s == r or self.zeta[b, r, s] == 0:
                        continue
                    total = -(w[r] - w[s]) ** 2 / (w[r] + w[s])
                    if abs(w[r] - w[s]) >= max(coriolis_gap, self.degenerate_gap):
                        total += (w[r] + w[s]) ** 2 / (w[r] - w[s])
                    t += Bb ** 2 * self.zeta[b, r, s] ** 2 * total / (w[r] * w[s])
                out[r, b] = -t
        return out

    def mean_alpha(self, coriolis_gap: float = 50.0) -> np.ndarray:
        """`alpha` averaged over the modes of each degenerate set."""
        a = self.alpha(coriolis_gap)
        for g in self.groups:
            a[g] = a[g].mean(0)
        if self.linear:
            a[:, 1:] = a[:, 1:].mean(1, keepdims=True)
        return a

    def coriolis_resonances(self, gap: float = 50.0) -> list[tuple[int, int, int, float]]:
        """(axis, r, s, w_r - w_s) of mode pairs that `alpha` treats as resonant."""
        out = []
        for r in range(self.n):
            for s in range(r + 1, self.n):
                d = float(self.omega[r] - self.omega[s])
                if self.degenerate_gap <= abs(d) < gap:
                    out += [(b, r, s, d) for b in self.axes if abs(self.zeta[b, r, s]) > 0.05]
        return out

    def rotational_constants(self, v=None, coriolis_gap: float = 50.0) -> np.ndarray:
        """Effective A, B, C (cm-1) of the vibrational state v (default: the ground state)."""
        v = np.zeros(self.n) if v is None else np.asarray(v, float)
        return self.B - (v + 0.5) @ self.mean_alpha(coriolis_gap)

    # ---- perturbation theory -------------------------------------------------------------------

    def fermi_resonances(self, window: float = 200.0, threshold: float = 1.0) -> list:
        """Mode triples (r, s, t) with w_r + w_s close to w_t (r = s for 2 w_r), chosen by the test of
        Martin et al., J. Chem. Phys. 103, 2589 (1995): the fourth-order energy of the two-state
        problem that perturbation theory misses exceeds `threshold` cm-1. Degenerate modes enter as
        whole sets."""
        where = {m: k for k, g in enumerate(self.groups) for m in g}
        flagged = set()
        for r in range(self.n):
            for s in range(r, self.n):
                for t in range(self.n):
                    if t in (r, s):
                        continue
                    gap = abs(self.omega[r] + self.omega[s] - self.omega[t])
                    k = self.phi3[r, s, t] ** 4 / (256 if r == s else 64)
                    if gap < window and k >= threshold * gap ** 3 and abs(self.phi3[r, s, t]) > 1e-3:
                        flagged.add((*sorted((where[r], where[s])), where[t]))
        out = []
        for r in range(self.n):
            for s in range(r, self.n):
                for t in range(self.n):
                    if t not in (r, s) and (*sorted((where[r], where[s])), where[t]) in flagged:
                        out.append((r, s, t, float(self.omega[r] + self.omega[s] - self.omega[t])))
        return out

    def perturbation(self, quanta: int = 2, *, resonances=None, window: float = 300.0) -> Perturbation:
        """Levels with up to `quanta` quanta. `resonances` replaces `fermi_resonances()` ([] treats
        everything by perturbation theory)."""
        return Perturbation(self, quanta, self.fermi_resonances() if resonances is None else resonances,
                            window)

    # ---- variational ---------------------------------------------------------------------------

    def variational(self, quanta: int = 8, *, inertia_order: int = 2) -> Variational:
        """VCI with all products of up to `quanta` quanta; the inverse inertia tensor is expanded to
        the order `inertia_order` in the coordinates."""
        return Variational(self, quanta, inertia_order)


def rotation_from_modes(coords, masses, modes) -> dict:
    """What the rotation needs from a geometry: `coords` (atoms, 3) in angstrom at the equilibrium,
    `masses` in u, `modes` (n, 3 atoms) the orthonormal mass-weighted normal modes. Returns B (cm-1,
    inf for the axis of a linear molecule), zeta, `dI` (dI/dQ_k in u^(1/2) angstrom, (n, 3, 3)), axes
    (columns a, b, c, right-handed), `linear` and the moments. Everything is in the axes a, b, c."""
    m = np.asarray(masses, float)
    x = np.asarray(coords, float)
    x = x - m @ x / m.sum()
    inertia = (m[:, None] * x).T @ x
    moments, axes = np.linalg.eigh(np.trace(inertia) * np.eye(3) - inertia)
    for k in range(3):
        if axes[np.argmax(np.abs(axes[:, k])), k] < 0:
            axes[:, k] *= -1
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    linear = bool(moments[0] < 1e-6 * moments[2])
    x = x @ axes
    L = np.asarray(modes, float).reshape(len(modes), -1, 3) @ axes
    d = L * np.sqrt(m)[None, :, None]
    dI = np.array([2 * (x * k).sum() * np.eye(3) - x.T @ k - k.T @ x for k in d]).reshape(-1, 3, 3)
    zeta = np.cross(L[:, None], L[None, :]).sum(2).transpose(2, 0, 1) if len(L) else np.zeros((3, 0, 0))
    with np.errstate(divide="ignore"):
        B = units.F / np.where(moments > 1e-6 * moments[2], moments, 0.0)
    return {"B": B, "zeta": zeta, "dI": dI, "axes": axes, "linear": linear, "moments": moments}


def force_field(omega, phi3, phi4, coords, masses, modes, *, mu0=None, mu1=None, mu2=None) -> ForceField:
    """A `ForceField` from the force constants and the geometry (see `rotation_from_modes`). The dipole
    and its derivatives by y are in debye along the axes that `coords` uses."""
    omega = np.asarray(omega, float)
    g = rotation_from_modes(coords, masses, modes)
    I = np.where(g["moments"] > 1e-6 * g["moments"][2], g["moments"], np.inf)
    per_y = np.sqrt(2 * units.F / omega)
    R = 0.5 * g["dI"] * per_y[:, None, None] / np.sqrt(np.outer(I, I))[None]
    turn = lambda d: None if d is None else np.asarray(d, float) @ g["axes"]
    return ForceField(omega, phi3, phi4, g["B"], g["zeta"], R, turn(mu0), turn(mu1), turn(mu2), g["linear"])


def _label(v) -> str:
    parts = [(f"{q}" if q > 1 else "") + f"v{i + 1}" for i, q in enumerate(v) if q]
    return "+".join(parts) or "ground"


class Perturbation:
    """Second-order Van Vleck perturbation theory for a `ForceField`.

    With H1 the cubic terms and H2 the quartic and Coriolis terms, S_ij = H1_ij/(E_i - E_j) for the
    pairs that are not in resonance, and H1 = H1_res + H1_non,

        H_eff = H0 + H1_res + H2 + [S, H1_res] + 1/2 [S, H1_non].

    Attributes: `states` (quantum numbers) and `energy` of the levels (cm-1 above the potential
    minimum), `share` (weight of the named state in its level), `x` (anharmonicity constants, from the
    diagonal elements, so without the resonant terms), `zpe`.
    """

    def __init__(self, ff: ForceField, quanta: int, resonances, window: float):
        if quanta < 1:
            raise ForceFieldError("At least 1 quantum is needed.")
        self.ff, self.resonances = ff, list(resonances)
        inner = max(quanta, 2) + 2
        ops = _Operators(ff.n, inner + 3)
        size = len(ops.v)
        m = math.comb(ff.n + inner, ff.n)
        if m > MAX_DENSE:
            raise ForceFieldError(f"This needs a matrix of dimension {m}; the limit is {MAX_DENSE}.")
        E0 = ops.v @ ff.omega + 0.5 * ff.omega.sum()
        H1 = ops.polynomial(ff._cubic(), size).tocsr()[:m].tocoo()
        H1.sum_duplicates()
        row, col, h = H1.row, H1.col, H1.data
        change = ops.v[col].astype(int) - ops.v[row]
        resonant = np.zeros(len(h), bool)
        for r, s, t, *_ in self.resonances:
            d = np.zeros(ff.n, int)
            d[r] -= 1
            d[s] -= 1
            d[t] += 1
            resonant |= (change == d).all(1) | (change == -d).all(1)
        gap = E0[row] - E0[col]
        if (np.abs(gap[~resonant & (np.abs(h) > 1e-9)]) < 1e-6).any():
            raise ForceFieldError("Two coupled states coincide exactly; add their modes to the resonances.")
        S = sp.csr_matrix((np.where(resonant, 0, h / np.where(resonant, 1, gap)), (row, col)), (m, size))
        non = sp.csr_matrix((np.where(resonant, 0, h), (row, col)), (m, size))
        res = sp.csr_matrix((np.where(resonant, h, 0), (row, col)), (m, size))
        H = ops.polynomial(ff._quartic(), m)
        for a in ff.axes:
            p = ff._ipi(ops, a)
            H = H - ff.B[a] * (p[:m] @ p[:, :m])
        # [S, H]_ij = sum_k S_ik H_kj - H_ik S_kj, with S antisymmetric and H symmetric
        H = H + 0.5 * (S @ non.T + non @ S.T) + (S @ res.T + res @ S.T)
        H = H.toarray()
        H[np.diag_indices(m)] += E0[:m] - 0.25 * sum(ff.B[a] for a in ff.axes)
        diagonal = H.diagonal().copy()
        H[np.abs(E0[:m, None] - E0[None, :m]) > window] = 0
        H += res[:, :m].toarray()
        e, c = np.linalg.eigh((H + H.T) / 2)
        # name every level after the state it consists of most, each name once
        w = c ** 2
        names = np.full(m, -1)
        taken = np.zeros(m, bool)
        for flat in np.argsort(-w, axis=None, kind="stable"):
            i, k = divmod(int(flat), m)
            if names[i] < 0 and not taken[k]:
                names[i], taken[k] = k, True
                if taken.all():
                    break
        keep = np.flatnonzero(ops.v[:m].sum(1) <= quanta)
        self.states = ops.v[keep].astype(int)
        self.energy = e[names[keep]]
        self.share = w[keep, names[keep]]
        self._index = {tuple(v): i for i, v in enumerate(self.states.tolist())}
        d = {tuple(v): diagonal[i] for i, v in enumerate(ops.v[:m].tolist())}
        one = np.eye(ff.n, dtype=int)
        zero = d[(0,) * ff.n]
        self.deperturbed = np.array([d[tuple(one[r])] - zero for r in range(ff.n)])
        self.x = np.zeros((ff.n, ff.n))
        for r in range(ff.n):
            for s in range(r, ff.n):
                mixed = d[tuple(one[r] + one[s])] - d[tuple(one[r])] - d[tuple(one[s])] + zero
                self.x[r, s] = self.x[s, r] = mixed / (2 if r == s else 1)

    @property
    def zpe(self) -> float:
        """Zero-point energy in cm-1."""
        return float(self.energy[self._index[(0,) * self.ff.n]])

    def position(self, v) -> float:
        """Energy of the state v above the ground state, cm-1."""
        try:
            return float(self.energy[self._index[tuple(int(q) for q in v)]]) - self.zpe
        except KeyError:
            raise ForceFieldError(f"The state {tuple(v)} has more quanta than were calculated.") from None

    @property
    def fundamentals(self) -> np.ndarray:
        return np.array([self.position(v) for v in np.eye(self.ff.n, dtype=int)])

    def bands(self) -> list[dict]:
        """Every calculated state except the ground state: label, v, position, share."""
        out = [{"label": _label(v), "v": v.tolist(), "position": float(e - self.zpe), "share": float(s)}
               for v, e, s in zip(self.states, self.energy, self.share) if v.any()]
        return sorted(out, key=lambda b: b["position"])


@dataclass
class RovibLevels:
    """Levels of one J: energies above the potential minimum (cm-1), and eigenvectors in the basis
    vibrational state times |J k>, k = -J..J, with the k index running fastest."""
    J: int
    energy: np.ndarray
    vectors: np.ndarray = field(repr=False)
    vibration: np.ndarray           # vibrational state with the largest share
    share: np.ndarray


class Variational:
    """Variational levels of a `ForceField`: `energy` (cm-1 above the minimum), `labels` and `share`
    for J = 0, `levels(J)` for the rotation, `strengths(...)` for line strengths. For a linear molecule
    `energy` holds the vibrational term values G(v, l), to which B[J(J+1) - l^2] adds."""

    def __init__(self, ff: ForceField, quanta: int = 8, inertia_order: int = 2):
        if not 0 <= inertia_order <= 4:
            raise ForceFieldError("inertia_order must be from 0 to 4.")
        self.ff, self.order = ff, inertia_order
        size = math.comb(ff.n + quanta, ff.n)
        if size > MAX_DENSE:
            raise ForceFieldError(f"{quanta} quanta in {ff.n} modes give {size} functions; the limit is "
                                  f"{MAX_DENSE}. Use fewer quanta.")
        # pi M pi has up to 2 + order + 2 factors, half of which can lead out of the basis and back
        ops = _Operators(ff.n, quanta + max(2, 2 + (inertia_order + 1) // 2))
        self._ops, self._size = ops, size
        H = ops.polynomial({**ff._cubic(), **ff._quartic()}, size)
        H = H + sp.diags(ops.v[:size] @ ff.omega + 0.5 * ff.omega.sum())
        self._M = self._inverse_inertia()
        self._pi = {a: ff._ipi(ops, a) for a in ff.axes}
        for a in ff.axes:
            H = H - 0.25 * self._M[a, a][:size, :size]
            for b in ff.axes:
                if self._M[a, b].nnz:
                    H = H - self._pi[a][:size] @ self._M[a, b] @ self._pi[b][:, :size]
        H = H.toarray()
        self.energy, self._c = scipy.linalg.eigh((H + H.T) / 2, driver="evd", check_finite=False)
        w = self._c ** 2
        top = w.argmax(0)
        self.states = ops.v[top].astype(int)
        self.share = w[top, np.arange(size)]
        # A quartic polynomial can fall below the minimum far away from it; states in such a hole
        # are made of many quanta and lie among the lowest levels.
        low = self.energy < self.energy[0] + 1.5 * (ff.omega.min() if ff.n else 0)
        if ff.n and (self.states[0].any() or (self.states[low].sum(1) > 2).any()):
            raise ForceFieldError(
                f"With {quanta} quanta the basis reaches regions where the quartic force field lies below "
                "its minimum, so the levels are meaningless. Use fewer quanta, or perturbation().")

    def _inverse_inertia(self) -> dict:
        """M_ab(y) as matrices in the large basis, expanded to the chosen order."""
        ff, ops = self.ff, self._ops
        n = len(ops.v)
        axes = ff.axes
        power = {(a, b): sp.identity(n, format="csr") * float(a == b) for a in axes for b in axes}
        X = {(a, b): sum((ff.R[r, a, b] * ops.y[r] for r in range(ff.n) if abs(ff.R[r, a, b]) > 1e-12),
                         sp.csr_matrix((n, n))).tocsr() for a in axes for b in axes}
        total = dict(power)
        for k in range(1, self.order + 1):
            power = {(a, b): sum((power[a, c] @ X[c, b] for c in axes), sp.csr_matrix((n, n))).tocsr()
                     for a in axes for b in axes}
            total = {ab: total[ab] + (-1) ** k * (k + 1) * power[ab] for ab in total}
        out = {}
        for a, b in total:
            m = math.sqrt(ff.B[a] * ff.B[b]) * 0.5 * (total[a, b] + total[b, a].T)
            m.eliminate_zeros()
            out[a, b] = m.tocsr()
        return out

    @property
    def zpe(self) -> float:
        return float(self.energy[0])

    def label(self, i: int) -> str:
        return _label(self.states[i])

    def position(self, v) -> float:
        """Energy above the ground state of the lowest level that consists mostly of the state v."""
        v = np.asarray(v, int)
        hit = np.flatnonzero((self.states == v).all(1))
        if not len(hit):
            raise ForceFieldError(f"No level consists mostly of the state {_label(v)}; it is mixed.")
        return float(self.energy[hit[0]] - self.energy[0])

    def _vib(self, op, count: int) -> np.ndarray:
        """An operator between the lowest `count` vibrational states."""
        c = self._c[:, :count]
        return c.T @ (op @ c)

    def levels(self, J: int, count: int = 40) -> RovibLevels:
        """Rovibrational levels of J, from the lowest `count` vibrational states. They must reach well
        above the states of interest, because rotation mixes in higher ones: too few change B - B_e."""
        if J < 0 or J != int(J):
            raise ForceFieldError("J must be a whole number, 0 or more.")
        count = min(count, self._size)
        cache = self.__dict__.setdefault("_rotation", {})
        if count not in cache:
            s = self._size
            M = {ab: self._vib(m[:s, :s], count) for ab, m in self._M.items() if m.nnz}
            C = {}
            for a in self.ff.axes:
                t = sp.csr_matrix((s, s))
                for b in self.ff.axes:
                    t = t + self._M[a, b][:s] @ self._pi[b][:, :s]
                t = self._vib(t, count)
                C[a] = t - t.T          # i (M pi + pi M): M symmetric, i pi antisymmetric
            pz = self._vib(self.ff._ipi(self._ops, 0)[:s, :s], count) if self.ff.linear else None
            cache[count] = M, C, pz
        M, C, pz = cache[count]
        k = 2 * J + 1
        if count * k > MAX_DENSE:
            raise ForceFieldError(f"J = {J} with {count} vibrational states gives a matrix of dimension "
                                  f"{count * k}; the limit is {MAX_DENSE}.")
        jx, jy, jz = rotor.matrices(J)
        j = (jz, jx, jy)                            # a, b, c = z, x, y
        H = np.kron(np.diag(self.energy[:count]), np.eye(k)).astype(complex)
        for (a, b), m in M.items():
            H += np.kron(m, j[a] @ j[b])
        for a, m in C.items():                      # -(M pi + pi M) J, with pi = -i (i pi)
            H += 1j * np.kron(m, j[a])
        H = (H + H.conj().T) / 2
        if self.ff.linear:                          # only states with J_z = pi_z exist
            D = np.kron(np.eye(count), jz) + 1j * np.kron(pz, np.eye(k))
            e, u = np.linalg.eigh((D @ D.conj().T + (D @ D.conj().T).conj().T) / 2)
            u = u[:, e < 0.25]
            e, c = np.linalg.eigh(u.conj().T @ H @ u)
            c = u @ c
        else:
            e, c = scipy.linalg.eigh(H, driver="evd", check_finite=False)
        w = (np.abs(c) ** 2).reshape(count, k, -1).sum(1)
        top = w.argmax(0)
        return RovibLevels(J, e, c, top, w[top, np.arange(len(e))])

    def _moments(self, count: int) -> list[np.ndarray]:
        """Dipole components a, b, c (debye) between the lowest `count` vibrational states."""
        cache = self.__dict__.setdefault("_dipole", {})
        if count not in cache:
            ff, s = self.ff, self._size
            if ff.mu0 is None and ff.mu1 is None:
                raise ForceFieldError("The force field has no dipole moment.")
            n = ff.n
            out = []
            for a in range(3):
                terms = {(): 0.0 if ff.mu0 is None else float(ff.mu0[a])}
                if ff.mu1 is not None:
                    terms.update({(r,): float(ff.mu1[r, a]) for r in range(n)})
                if ff.mu2 is not None:
                    terms.update({(r, t): float(ff.mu2[r, t, a]) * (0.5 if r == t else 1.0)
                                  for r in range(n) for t in range(r, n)})
                out.append(self._vib(self._ops.polynomial(terms, s), count))
            cache[count] = out
        return cache[count]

    def transition_moments(self, count: int = 40) -> np.ndarray:
        """<0|mu|i> in debye for the lowest `count` vibrational states, shape (count, 3)."""
        return np.array([m[0] for m in self._moments(min(count, self._size))]).T

    def band_intensities(self, count: int = 40) -> np.ndarray:
        """Integrated absorption in km/mol from the ground state: (8 pi^3 N_A / 3 h c) nu |<0|mu|i>|^2,
        which is 2.506641 nu |mu|^2 (nu in cm-1, mu in debye)."""
        t = self.transition_moments(count)
        return 2.506641 * (self.energy[:len(t)] - self.energy[0]) * (t ** 2).sum(1)

    def strengths(self, lower: RovibLevels, upper: RovibLevels) -> np.ndarray:
        """Line strengths in D^2, summed over M, shape (number of lower, number of upper levels)."""
        kl, ku = 2 * lower.J + 1, 2 * upper.J + 1
        if abs(lower.J - upper.J) > 1 or lower.J + upper.J == 0:
            return np.zeros((len(lower.energy), len(upper.energy)))
        nl, nu = len(lower.vectors) // kl, len(upper.vectors) // ku
        count = max(nl, nu)
        ma, mb, mc = (m[:nl, :nu] for m in self._moments(count))
        spherical = ((mb - 1j * mc) / math.sqrt(2), ma, -(mb + 1j * mc) / math.sqrt(2))
        T = sum(np.kron(m, f) for m, f in zip(spherical, rotor.dipole_factors(lower.J, upper.J)))
        return kl * ku * np.abs(lower.vectors.T @ T @ upper.vectors.conj()) ** 2

    def line_list(self, jmax: int, temperature: float = 296.0, *, count: int = 40, numin: float = 0.0,
                  numax: float = np.inf, relative: float = 1e-6) -> dict:
        """Absorption lines up to jmax as arrays: nu (cm-1), strength (D^2), intensity (cm/molecule,
        no nuclear-spin weights), elower (cm-1 above the ground level), J and level numbers, and the
        vibrational labels. Lines weaker than `relative` times the strongest are left out."""
        kt = temperature / units.C2
        if not kt > 0:
            raise ForceFieldError("The temperature must be greater than 0 K.")
        levels = [self.levels(J, count) for J in range(jmax + 1)]
        e0 = min(lv.energy[0] for lv in levels if len(lv.energy))
        q = sum((2 * lv.J + 1) * np.exp(-(lv.energy - e0) / kt).sum() for lv in levels)
        cols = defaultdict(list)
        for lo in levels:
            for up in levels[max(0, lo.J - 1):lo.J + 2]:
                nu = up.energy[None, :] - lo.energy[:, None]
                S = self.strengths(lo, up)
                i, j = np.nonzero((nu > max(numin, 1e-9)) & (nu <= numax) & (S > 0))
                if not len(i):
                    continue
                nu, S, el = nu[i, j], S[i, j], lo.energy[i] - e0
                for key, value in (("nu", nu), ("strength", S), ("elower", el),
                                   ("intensity", units.LINE_STRENGTH * nu * S * np.exp(-el / kt)
                                    * -np.expm1(-nu / kt) / q),
                                   ("J_lower", np.full(len(i), lo.J)), ("J_upper", np.full(len(i), up.J)),
                                   ("n_lower", i), ("n_upper", j),
                                   ("vib_lower", lo.vibration[i]), ("vib_upper", up.vibration[j])):
                    cols[key].append(value)
        if not cols:
            return {"nu": np.zeros(0), "intensity": np.zeros(0)}
        out = {key: np.concatenate(v) for key, v in cols.items()}
        keep = np.flatnonzero(out["intensity"] >= relative * out["intensity"].max())
        keep = keep[np.argsort(out["nu"][keep], kind="stable")]
        return {key: v[keep] for key, v in out.items()}


def refine(ff: ForceField, observed: dict, *, quanta: int | None = None, prior: float = 0.03) -> tuple:
    """Adjust the harmonic wavenumbers to measured band origins.

    `observed` maps quantum numbers such as (1, 0, 0) to band origins in cm-1, or to (origin,
    uncertainty); without one, 1 cm-1. The cubic and quartic constants stay as calculated, which are
    usually the better known part. Every wavenumber is held to its starting value with the relative
    standard deviation `prior`, so modes without data stay put. Modes of a degenerate set move
    together. Returns (new field, {state: observed - calculated})."""
    if not observed:
        raise ForceFieldError("Give at least one observed band origin.")
    states = [tuple(int(q) for q in v) for v in observed]
    if any(len(v) != ff.n for v in states):
        raise ForceFieldError(f"Each state needs {ff.n} quantum numbers.")
    value = np.array([np.atleast_1d(o)[0] for o in observed.values()], float)
    error = np.array([np.atleast_1d(o)[1] if np.size(o) > 1 else 1.0 for o in observed.values()], float)
    if not (error > 0).all() or not prior > 0:
        raise ForceFieldError("Uncertainties must be greater than 0.")
    top = max(2, max(sum(v) for v in states)) if quanta is None else quanta
    resonances = ff.fermi_resonances()              # the same ones throughout, or the fit would jump

    def field_at(x):
        w = ff.omega.copy()
        for g, s in zip(ff.groups, x):
            w[g] *= 1 + s * prior
        return ForceField(w, ff.phi3, ff.phi4, ff.B, ff.zeta, ff.R, ff.mu0, ff.mu1, ff.mu2, ff.linear,
                          ff.degenerate_gap)

    def residuals(x):
        pt = field_at(x).perturbation(top, resonances=resonances)
        return np.concatenate([(np.array([pt.position(v) for v in states]) - value) / error, x])
    fit = scipy.optimize.least_squares(residuals, np.zeros(len(ff.groups)), x_scale=1.0, diff_step=1e-4)
    return field_at(fit.x), dict(zip(states, (-fit.fun[:len(states)] * error).tolist()))
