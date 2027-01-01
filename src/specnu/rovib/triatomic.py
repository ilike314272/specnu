"""Variational rovibrational levels of a triatomic molecule A-B-C (B central) from a potential-energy
surface, and dipole line strengths from a dipole surface.

Coordinates and grids
---------------------
The main route works in valence coordinates (r1, r2, alpha): r1 = |A-B|, r2 = |C-B|, alpha the angle
A-B-C, on a product of sinc DVRs. The kinetic operator is taken pointwise from the geometry, with
nothing derived by hand:

1. Body-fixed positions r_i(xi) relative to the centre of mass in a chosen embedding ("bisector":
   z along the bisector of the angle, the molecule in the xz plane; or "r1": bond A-B along z).
2. The covariant metric g (6 x 6: rotations x, y, z and the three vibrations)
       g_ab = sum m (r^2 delta_ab - r_a r_b),  g_an = sum m (r x d_n r)_a,  g_nn' = sum m d_n r . d_n' r
   with d_n r from fourth-order central differences, and G = g^-1 at every grid point.
3. With wavefunctions normalised in the plain measure dr1 dr2 dalpha, phi = (det g)^(1/4) Psi, the
   vibrational operator is  -F sum d_n G_nn' d_n' + U  with the pseudopotential
       U = F s^-1 sum d_n (G_nn' d_n' s),   s = (det g)^(1/4),
   evaluated by central differences; F = hbar^2/(2 u A^2) in cm-1.
4. Matrix elements by integration by parts and the DVR quadrature:
       <i| -d_n G d_n' |j> = sum_p D_n[p,i] G(p) D_n'[p,j]
   with the sinc first-derivative matrices D_n.

For J > 0, with molecule-fixed J_a (anomalous commutation, specnu.rovib.rotor):
       H = F sum J_a G_ab J_b + sum J_a C_a + H_vib,   C_a = -i F sum_n (G_an d_n + d_n G_an).
The J = 0 eigenfunctions |i> below a cutoff form the vibrational basis ("J = 0 contraction"): the
matrices <i|G_ab|i'> and <i|C_a|i'> are computed once and the block of each J is
       E_i delta + F <i|G_ab|i'> (J_a J_b)_kk' + <i|C_a|i'> (J_a)_kk'.
`direct_levels` builds the same operator in the full DVR x |J k> basis, for checks.

A second, independent J = 0 route uses Radau coordinates (R1, R2, theta), in which the kinetic
operator is orthogonal (Johnson and Reinhardt 1986; Tennyson et al., DVR3D 2004):
       T = -F/m_A d^2/dR1^2 - F/m_C d^2/dR2^2 + F (1/(m_A R1^2) + 1/(m_C R2^2)) L^2(theta)
with a Gauss-Legendre DVR in cos(theta) and, optionally, sequential diagonalisation: each theta
point is solved in (R1, R2), its low states kept, and the points coupled by L^2.

Symmetry (XY2, m_A = m_C)
-------------------------
Exchanging the two Y atoms swaps r1 and r2. In the bisector embedding it also turns the frame by pi
about z, so on rotor functions it is (-1)^k. Levels are classified A1/B2 (J = 0: symmetric or
antisymmetric in r1 <-> r2) and, for J > 0, by the exchange parity that decides the nuclear-spin
weight (for H2O: +1 para, -1 ortho).

Dipoles
-------
A dipole surface returns the projections (d1, d2) of the dipole on the two bond unit vectors from the
central atom, mu = d1 e1 + d2 e2, which makes it independent of the frame. Line strengths:
    S(f <- i) = (2Ji+1)(2Jf+1) |sum C_f^* C_i (-1)^kf (Ji 1 Jf; ki s -kf) <v_f|mu_s|v_i>|^2
with mu_0 = mu_z, mu_(+-1) = -+(mu_x +- i mu_y)/sqrt 2.
"""
from __future__ import annotations

import math
from dataclasses import astuple, dataclass, field
from functools import lru_cache

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from . import dvr, rotor, units

_FD = ((-2, 1 / 12), (-1, -8 / 12), (1, 8 / 12), (2, -1 / 12))     # 4th-order first derivative


class TriatomicError(ValueError):
    """The input cannot give levels. The message is for the user."""


# ---------------------------------------------------------------------------------------------
# molecules and surfaces
# ---------------------------------------------------------------------------------------------

@dataclass
class Molecule:
    """Masses in u of the end atom A, the central atom B and the end atom C."""
    mA: float
    mB: float
    mC: float

    @classmethod
    def of(cls, a, b, c) -> "Molecule":
        return cls(units.mass(a), units.mass(b), units.mass(c))

    @property
    def symmetric(self) -> bool:
        return abs(self.mA - self.mC) < 1e-12 * self.mA

    @property
    def masses(self) -> np.ndarray:
        return np.array([self.mA, self.mB, self.mC])


class MorseBendPES:
    """A test surface: Morse stretches, a harmonic bend and a stretch-stretch coupling,

        V = De [(1 - e^(-a dr1))^2 + (1 - e^(-a dr2))^2] + k/2 (alpha - alpha_e)^2 + f dr1 dr2,

    dr_i = r_i - re; cm-1, angstrom, radians. It is a model for tests and examples, not a published
    surface of any molecule."""

    def __init__(self, De=44000.0, a=2.2, re=0.9578, alpha_e=math.radians(104.48), k=35000.0, f=0.0):
        self.De, self.a, self.re, self.alpha_e, self.k, self.f = De, a, re, alpha_e, k, f

    def __call__(self, r1, r2, alpha):
        d1, d2 = r1 - self.re, r2 - self.re
        m1, m2 = 1 - np.exp(-self.a * d1), 1 - np.exp(-self.a * d2)
        return (self.De * (m1 * m1 + m2 * m2) + 0.5 * self.k * (alpha - self.alpha_e) ** 2
                + self.f * d1 * d2)

    @property
    def equilibrium(self):
        return self.re, self.re, self.alpha_e


class BondDipole:
    """d_i = d0 + d1 (r_i - re) along each bond (debye, D/A)."""

    def __init__(self, d0=-1.0, d1=0.5, re=0.9578):
        self.d0, self.d1, self.re = d0, d1, re

    def __call__(self, r1, r2, alpha):
        return self.d0 + self.d1 * (r1 - self.re), self.d0 + self.d1 * (r2 - self.re)


# ---------------------------------------------------------------------------------------------
# geometry and the metric
# ---------------------------------------------------------------------------------------------

def positions(mol: Molecule, r1, r2, alpha, embedding: str = "bisector") -> np.ndarray:
    """Body-fixed positions of A, B, C relative to the centre of mass: shape (..., 3 atoms, 3)."""
    r1, r2, alpha = np.broadcast_arrays(*(np.asarray(v, float) for v in (r1, r2, alpha)))
    z = np.zeros(r1.shape + (3, 3))
    if embedding == "bisector":
        s, c = np.sin(alpha / 2), np.cos(alpha / 2)
        z[..., 0, 0], z[..., 0, 2] = -r1 * s, r1 * c
        z[..., 2, 0], z[..., 2, 2] = r2 * s, r2 * c
    elif embedding == "r1":
        z[..., 0, 2] = r1
        z[..., 2, 0], z[..., 2, 2] = r2 * np.sin(alpha), r2 * np.cos(alpha)
    else:
        raise TriatomicError(f"Unknown embedding {embedding!r}: use 'bisector' or 'r1'.")
    m = mol.masses
    com = np.einsum("i,...ij->...j", m, z) / m.sum()
    return z - com[..., None, :]


def metric(mol: Molecule, r1, r2, alpha, embedding="bisector", h=2e-3) -> np.ndarray:
    """The covariant metric g (..., 6, 6), order (x, y, z, r1, r2, alpha)."""
    xi = [np.asarray(v, float) for v in np.broadcast_arrays(r1, r2, alpha)]
    pos = positions(mol, *xi, embedding)
    d = []
    for n in range(3):
        acc = 0.0
        for step, w in _FD:
            shifted = list(xi)
            shifted[n] = xi[n] + step * h
            acc = acc + w * positions(mol, *shifted, embedding)
        d.append(acc / h)
    m = mol.masses
    g = np.zeros(xi[0].shape + (6, 6))
    r2sum = np.einsum("i,...ij,...ij->...", m, pos, pos)
    inertia = -np.einsum("i,...ia,...ib->...ab", m, pos, pos)
    inertia = inertia + r2sum[..., None, None] * np.eye(3)
    g[..., :3, :3] = inertia
    for n in range(3):
        g[..., :3, 3 + n] = g[..., 3 + n, :3] = np.einsum("i,...ia->...a", m, np.cross(pos, d[n]))
        for n2 in range(n, 3):
            g[..., 3 + n, 3 + n2] = g[..., 3 + n2, 3 + n] = np.einsum("i,...ia,...ia->...", m, d[n], d[n2])
    return g


def wilson_g(mol: Molecule, r1, r2, alpha) -> np.ndarray:
    """The vibrational G matrix of Wilson, Decius and Cross in (r1, r2, alpha): (..., 3, 3) in u^-1 A^-2
    (u^-1 for the stretches). The reference formulas that `metric` must reproduce."""
    r1, r2, alpha = np.broadcast_arrays(*(np.asarray(v, float) for v in (r1, r2, alpha)))
    mu1 = mol.mA * mol.mB / (mol.mA + mol.mB)
    mu2 = mol.mC * mol.mB / (mol.mC + mol.mB)
    c, s = np.cos(alpha), np.sin(alpha)
    G = np.zeros(r1.shape + (3, 3))
    G[..., 0, 0], G[..., 1, 1] = 1 / mu1, 1 / mu2
    G[..., 0, 1] = G[..., 1, 0] = c / mol.mB
    G[..., 2, 2] = 1 / (mu1 * r1 ** 2) + 1 / (mu2 * r2 ** 2) - 2 * c / (mol.mB * r1 * r2)
    G[..., 0, 2] = G[..., 2, 0] = -s / (mol.mB * r2)
    G[..., 1, 2] = G[..., 2, 1] = -s / (mol.mB * r1)
    return G


def inverse_metric(mol, r1, r2, alpha, embedding="bisector"):
    """(G = g^-1, det g) on the points."""
    g = metric(mol, r1, r2, alpha, embedding)
    return np.linalg.inv(g), np.linalg.det(g)


def pseudopotential(mol: Molecule, r1, r2, alpha, h=1e-3) -> np.ndarray:
    """U = F s^-1 sum_nn' d_n (G_nn' d_n' s), s = (det g)^(1/4), in cm-1 (independent of the
    embedding), by nested fourth-order central differences."""
    xi = [np.asarray(v, float) for v in np.broadcast_arrays(r1, r2, alpha)]

    def s_of(p):
        return np.linalg.det(metric(mol, *p)) ** 0.25

    def gvib(p):
        return np.linalg.inv(metric(mol, *p))[..., 3:, 3:]

    def shift(p, n, step):
        q = list(p)
        q[n] = p[n] + step
        return q

    def grad_s(p):
        return [sum(w * s_of(shift(p, n, k * h)) for k, w in _FD) / h for n in range(3)]
    s0 = s_of(xi)
    total = 0.0
    for n in range(3):
        # d_n of the flux sum_n' G_nn' d_n' s
        acc = 0.0
        for k, w in _FD:
            p = shift(xi, n, k * h)
            G, ds = gvib(p), grad_s(p)
            acc = acc + w * sum(G[..., n, n2] * ds[n2] for n2 in range(3))
        total = total + acc / h
    return units.F * total / s0


# ---------------------------------------------------------------------------------------------
# the valence-coordinate DVR
# ---------------------------------------------------------------------------------------------

@dataclass
class ValenceGrid:
    r: np.ndarray           # grid of r1 and r2 (the same for a symmetric molecule)
    r2: np.ndarray
    alpha: np.ndarray

    @classmethod
    def uniform(cls, r_range, n_r, alpha_range, n_alpha, r2_range=None, n_r2=None):
        r, _ = dvr.sinc_grid(*r_range, n_r)
        r2, _ = dvr.sinc_grid(*(r2_range or r_range), n_r2 or n_r)
        a, _ = dvr.sinc_grid(*alpha_range, n_alpha)
        if a[0] <= 0 or a[-1] >= math.pi:
            raise TriatomicError("The angle grid must stay between 0 and 180 degrees.")
        if r[0] <= 0 or r2[0] <= 0:
            raise TriatomicError("The bond-length grids must stay above 0.")
        return cls(r, r2, a)

    @property
    def shape(self):
        return len(self.r), len(self.r2), len(self.alpha)

    @property
    def size(self):
        return int(np.prod(self.shape))

    def mesh(self):
        return np.meshgrid(self.r, self.r2, self.alpha, indexing="ij")

    def derivative_matrices(self):
        """Sparse d/dr1, d/dr2, d/dalpha on the product grid (N x N)."""
        n1, n2, n3 = self.shape
        out = []
        for k, (x, n) in enumerate(((self.r, n1), (self.r2, n2), (self.alpha, n3))):
            D = sp.csr_matrix(dvr.sinc_derivative(n, float(x[1] - x[0])))
            eye = [sp.identity(n1), sp.identity(n2), sp.identity(n3)]
            eye[k] = D
            out.append(sp.kron(sp.kron(eye[0], eye[1]), eye[2], format="csr"))
        return out


@dataclass
class Vibrations:
    """J = 0 states: energies (from the minimum of V on the grid... see `zero`), vectors on the full
    product grid (N x n), symmetry (+1 A1, -1 B2, 0 without symmetry), labels (v1, v2, v3)."""
    grid: ValenceGrid
    energy: np.ndarray
    vectors: np.ndarray
    symmetry: np.ndarray
    labels: np.ndarray = None
    operators: dict = field(default_factory=dict)


@lru_cache(8)
def _kinetic_parts(molecule, embedding, r, r2, alpha):
    """(inverse metric, pseudopotential) at the points of a grid. They do not depend on the potential, so a fit
    or a slider needs them once."""
    mol = Molecule(*molecule)
    p = [v.ravel() for v in np.meshgrid(r, r2, alpha, indexing="ij")]
    G, U = inverse_metric(mol, *p, embedding)[0], pseudopotential(mol, *p)
    G.flags.writeable = U.flags.writeable = False
    return G, U


class Triatomic:
    """A triatomic molecule with a potential surface (and optionally a dipole surface).

        pes(r1, r2, alpha) -> V in cm-1 (arrays of equal shape; angstrom and radians)
        dms(r1, r2, alpha) -> (d1, d2) in debye, the dipole projections on the two bonds
    """

    def __init__(self, mol: Molecule, pes, dms=None, *, embedding: str = "bisector",
                 equilibrium=None):
        self.mol, self.pes, self.dms, self.embedding = mol, pes, dms, embedding
        self.equilibrium = equilibrium or getattr(pes, "equilibrium", None)

    # ---- J = 0 -------------------------------------------------------------------------------
    def vibrational_operator(self, grid: ValenceGrid, with_rotation: bool = False):
        """(H_vib as a dense N x N matrix, pointwise G (N, 6, 6), derivative matrices)."""
        R1, R2, A = grid.mesh()
        p = (R1.ravel(), R2.ravel(), A.ravel())
        G, U = _kinetic_parts(astuple(self.mol), self.embedding, *(tuple(v.tolist()) for v in (grid.r, grid.r2, grid.alpha)))
        V = np.asarray(self.pes(*p), float)
        if not np.isfinite(V).all():
            raise TriatomicError("The potential surface returned values that are not numbers on the grid.")
        D = grid.derivative_matrices()
        T = sp.csr_matrix((grid.size, grid.size))
        for n in range(3):
            for m in range(3):
                T = T + D[n].T @ sp.diags(G[:, 3 + n, 3 + m]) @ D[m]
        H = units.F * T.toarray()
        H[np.diag_indices_from(H)] += U + V
        return H, G, D

    def _symmetry_bases(self, grid: ValenceGrid):
        """Orthonormal bases (N x n) of the symmetric and antisymmetric functions under r1 <-> r2."""
        n1, n2, n3 = grid.shape
        idx = np.arange(grid.size).reshape(grid.shape)
        swap = idx.transpose(1, 0, 2).ravel()
        cols = {1: [], -1: []}
        for a in range(n1):
            for b in range(a, n2):
                for c in range(n3):
                    i, j = idx[a, b, c], idx[b, a, c]
                    if i == j:
                        cols[1].append(((i,), (1.0,)))
                    else:
                        w = 1 / math.sqrt(2)
                        cols[1].append(((i, j), (w, w)))
                        cols[-1].append(((i, j), (w, -w)))
        out = {}
        for s, cs in cols.items():
            rows = np.concatenate([c[0] for c in cs])
            vals = np.concatenate([c[1] for c in cs])
            col = np.repeat(np.arange(len(cs)), [len(c[0]) for c in cs])
            out[s] = sp.csr_matrix((vals, (rows, col)), (grid.size, len(cs)))
        del swap
        return out

    def vibrations(self, grid: ValenceGrid, count: int = 20, *, symmetric: bool | None = None,
                   ecut: float | None = None) -> Vibrations:
        """The `count` lowest J = 0 states (or all below `ecut`, energies from the minimum of V on the
        grid... no: from the zero of the potential). With symmetry the count is split over A1 and B2
        by energy."""
        H, G, D = self.vibrational_operator(grid)
        sym = self.mol.symmetric and len(grid.r) == len(grid.r2) and np.allclose(grid.r, grid.r2) \
            if symmetric is None else symmetric
        parts = []
        if sym:
            for s, P in self._symmetry_bases(grid).items():
                if P.shape[1] == 0:
                    continue
                Hs = (P.T @ (P.T @ H.T).T)
                k = min(count, P.shape[1])
                e, c = scipy.linalg.eigh(Hs, subset_by_index=[0, k - 1], check_finite=False)
                parts.append((e, P @ c, np.full(len(e), s)))
        else:
            k = min(count, grid.size)
            e, c = scipy.linalg.eigh(H, subset_by_index=[0, k - 1], check_finite=False)
            parts.append((e, c, np.zeros(len(e), int)))
        e = np.concatenate([p[0] for p in parts])
        c = np.concatenate([p[1] for p in parts], axis=1)
        s = np.concatenate([p[2] for p in parts])
        order = np.argsort(e, kind="stable")[:count]
        if ecut is not None:
            order = order[e[order] <= ecut]
        vib = Vibrations(grid, e[order], c[:, order], s[order].astype(int))
        vib.operators = {"G": G, "D": D}
        vib.labels = self.labels(vib)
        return vib

    # ---- normal modes and labels --------------------------------------------------------------
    def equilibrium_geometry(self):
        """(r1, r2, alpha) of the minimum of the surface, from a local search near `equilibrium`."""
        from scipy.optimize import minimize
        start = np.array(self.equilibrium if self.equilibrium is not None else (1.0, 1.0, 1.8))
        res = minimize(lambda q: float(self.pes(*q)), start, method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
        return res.x

    def normal_modes(self):
        """(omega (3,), L (3, 3), equilibrium): harmonic wavenumbers in cm-1 and the map from
        dimensionless normal coordinates y to valence displacements, dxi = L y."""
        q0 = self.equilibrium_geometry()
        h = np.array([1e-3, 1e-3, 1e-3])
        Fm = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                def v(a, b):
                    q = q0.copy()
                    q[i] += a * h[i]
                    q[j] += b * h[j]
                    return float(self.pes(*q))
                Fm[i, j] = (v(1, 1) - v(1, -1) - v(-1, 1) + v(-1, -1)) / (4 * h[i] * h[j])
        Gm = np.asarray(inverse_metric(self.mol, *q0)[0])[3:, 3:]
        A = 2 * units.F * Gm
        w, Vec = np.linalg.eigh(A)
        sq = Vec @ np.diag(np.sqrt(w)) @ Vec.T
        lam, W = np.linalg.eigh(sq @ Fm @ sq)
        if not (lam > 0).all():
            raise TriatomicError("The surface has no minimum at the equilibrium geometry.")
        omega = np.sqrt(lam)
        L = sq @ W @ np.diag(omega ** -0.5)
        return omega, L, q0

    def labels(self, vib: Vibrations) -> np.ndarray:
        """(v1, v2, v3) by the largest overlap with products of harmonic-oscillator functions of the
        normal coordinates; each label is used once. v1 symmetric stretch, v2 bend, v3 antisymmetric
        stretch for XY2; for ABC the stretches in order of frequency."""
        try:
            omega, L, q0 = self.normal_modes()
        except (TriatomicError, np.linalg.LinAlgError):
            return np.full((len(vib.energy), 3), -1, int)
        # which mode is the bend: the largest alpha component
        bend = int(np.argmax(np.abs(L[2])))
        stretches = [k for k in range(3) if k != bend]
        if self.mol.symmetric:
            # symmetric stretch: r1 and r2 components of the same sign
            stretches.sort(key=lambda k: 0 if L[0, k] * L[1, k] > 0 else 1)
        else:
            stretches.sort(key=lambda k: omega[k])
        order = [stretches[0], bend, stretches[1]]
        R1, R2, A = vib.grid.mesh()
        y = np.linalg.solve(L, np.stack([R1.ravel() - q0[0], R2.ravel() - q0[1], A.ravel() - q0[2]]))
        w = math.sqrt((vib.grid.r[1] - vib.grid.r[0]) * (vib.grid.r2[1] - vib.grid.r2[0])
                      * (vib.grid.alpha[1] - vib.grid.alpha[0]))
        nmax = max(6, int(math.ceil(len(vib.energy) ** (1 / 2))) + 4)
        from numpy.polynomial import hermite
        herm = []
        for k in range(3):
            hk = []
            for v in range(nmax):
                c = np.zeros(v + 1)
                c[v] = 1
                norm = 1 / math.sqrt(2 ** v * math.factorial(v) * math.sqrt(math.pi))
                hk.append(norm * hermite.hermval(y[k], c) * np.exp(-y[k] ** 2 / 2))
            herm.append(hk)
        cands = [(a, b, c) for a in range(nmax) for b in range(nmax) for c in range(nmax)
                 if omega[order[0]] * a + omega[order[1]] * b + omega[order[2]] * c
                 <= vib.energy.max() - vib.energy.min() + 2 * omega.max()]
        M = np.empty((len(vib.energy), len(cands)))
        for j, (a, b, c) in enumerate(cands):
            f = herm[order[0]][a] * herm[order[1]][b] * herm[order[2]][c]
            M[:, j] = (vib.vectors.T @ f) * w
        M = M * M
        if self.mol.symmetric:      # v3 odd <-> B2
            par = np.array([1 if c % 2 == 0 else -1 for _, _, c in cands])
            M[vib.symmetry[:, None] != par[None, :]] = -1
        labels = -np.ones((len(vib.energy), 3), int)
        used = set()
        for flat in np.argsort(-M, axis=None):
            i, j = divmod(int(flat), M.shape[1])
            if labels[i, 0] >= 0 or j in used or M[i, j] < 0:
                continue
            labels[i] = cands[j]
            used.add(j)
            if (labels[:, 0] >= 0).all():
                break
        return labels

    # ---- J > 0 ---------------------------------------------------------------------------------
    def vibrational_matrices(self, vib: Vibrations) -> dict:
        """<i|G_ab|i'> (3, 3, n, n) and the Coriolis matrices A_a with C_a = -i F A_a (3, n, n),
        computed once per J = 0 basis."""
        if "rot" in vib.operators:
            return vib.operators["rot"]
        G, D = vib.operators["G"], vib.operators["D"]
        Phi = vib.vectors
        n = Phi.shape[1]
        Grot = np.empty((3, 3, n, n))
        for a in range(3):
            for b in range(a, 3):
                Grot[a, b] = Grot[b, a] = Phi.T @ (G[:, a, b][:, None] * Phi)
        dPhi = [Dn @ Phi for Dn in D]
        Acor = np.zeros((3, n, n))
        for a in range(3):
            for k in range(3):
                g = G[:, a, 3 + k][:, None]
                X = Phi.T @ (g * dPhi[k])
                Acor[a] += X - X.T
        out = {"G": Grot, "A": Acor}
        vib.operators["rot"] = out
        return out

    def rotational_levels(self, vib: Vibrations, J: int):
        """(energies, eigenvectors (n (2J+1) x m), basis (i, k) pairs) of J in the contracted basis."""
        M = self.vibrational_matrices(vib)
        n = len(vib.energy)
        jp = rotor.products(J)
        jm = rotor.matrices(J)
        H = np.kron(np.diag(vib.energy), np.eye(2 * J + 1)).astype(complex)
        if J:
            for a in range(3):
                for b in range(3):
                    H += units.F * np.kron(M["G"][a, b], jp[a, b])
                H += np.kron(-1j * units.F * M["A"][a], jm[a])
        H = 0.5 * (H + H.conj().T)
        e, c = scipy.linalg.eigh(H, check_finite=False)
        basis = [(i, k) for i in range(n) for k in range(-J, J + 1)]
        return e, c, basis

    def direct_levels(self, grid: ValenceGrid, J: int, count: int = 20) -> np.ndarray:
        """The lowest `count` levels of J in the full basis |DVR point> x |J k> (for checks)."""
        H0, G, D = self.vibrational_operator(grid)
        N = grid.size
        jp, jm = rotor.products(J), rotor.matrices(J)
        H = np.kron(H0, np.eye(2 * J + 1)).astype(complex)
        if J:
            for a in range(3):
                for b in range(3):
                    H += units.F * np.kron(np.diag(G[:, a, b]), jp[a, b])
                A = np.zeros((N, N))
                for k in range(3):
                    X = (sp.diags(G[:, a, 3 + k]) @ D[k]).toarray()
                    A += X - X.T
                H += np.kron(-1j * units.F * A, jm[a])
        H = 0.5 * (H + H.conj().T)
        return scipy.linalg.eigh(H, eigvals_only=True, subset_by_index=[0, count - 1], check_finite=False)

    # ---- dipoles and intensities ---------------------------------------------------------------
    def dipole_matrices(self, vib: Vibrations, other: Vibrations | None = None) -> np.ndarray:
        """<i|mu_s|j> for s = -1, 0, +1 (3, n_i, n_j), complex; `other` for a second state on the
        same grid."""
        if self.dms is None:
            raise TriatomicError("No dipole surface was given.")
        other = vib if other is None else other
        R1, R2, A = vib.grid.mesh()
        p = (R1.ravel(), R2.ravel(), A.ravel())
        d1, d2 = (np.broadcast_to(np.asarray(v, float), R1.ravel().shape) for v in self.dms(*p))
        pos = positions(self.mol, *p, self.embedding)
        e1 = pos[:, 0] - pos[:, 1]
        e2 = pos[:, 2] - pos[:, 1]
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 /= np.linalg.norm(e2, axis=1)[:, None]
        mu = d1[:, None] * e1 + d2[:, None] * e2            # (N, 3) body-fixed x, y, z
        sph = {0: mu[:, 2].astype(complex), 1: -(mu[:, 0] + 1j * mu[:, 1]) / math.sqrt(2),
               -1: (mu[:, 0] - 1j * mu[:, 1]) / math.sqrt(2)}
        return np.array([vib.vectors.T @ (sph[s][:, None] * other.vectors) for s in (-1, 0, 1)])

    @staticmethod
    def strengths(Ci: np.ndarray, Ji: int, Cf: np.ndarray, Jf: int, mus: np.ndarray) -> np.ndarray:
        """S (n_i, n_f) in D^2 summed over M between the eigenvectors Ci of Ji and Cf of Jf (columns,
        basis (vibration, k) with k fastest)."""
        if abs(Ji - Jf) > 1 or Ji + Jf == 0:
            return np.zeros((Ci.shape[1], Cf.shape[1]))
        R = rotor.dipole_factors(Ji, Jf)
        W = sum(np.kron(mus[s], R[s]) for s in range(3))
        amp = Ci.T @ W @ Cf.conj()
        return (2 * Ji + 1) * (2 * Jf + 1) * (amp.real ** 2 + amp.imag ** 2)

    # ---- the Radau route (J = 0) ----------------------------------------------------------------
    def radau_geometry(self, R1, R2, theta):
        """Bond lengths and angle (r1, r2, alpha) of Radau coordinates."""
        mA, mB, mC = self.mol.mA, self.mol.mB, self.mol.mC
        M, S = mA + mB + mC, mA + mC
        c = (math.sqrt(mB * M) - mB) / S
        Dd = mB + c * S
        R1v = np.stack([R1, np.zeros_like(R1)], -1)
        R2v = np.stack([R2 * np.cos(theta), R2 * np.sin(theta)], -1)
        xB = -(mA * R1v + mC * R2v) / Dd
        b1 = R1v + (c - 1) * xB
        b2 = R2v + (c - 1) * xB
        r1, r2 = np.linalg.norm(b1, axis=-1), np.linalg.norm(b2, axis=-1)
        cosa = (b1 * b2).sum(-1) / (r1 * r2)
        return r1, r2, np.arccos(np.clip(cosa, -1, 1))

    def radau_levels(self, R_range, n_R: int, n_theta: int, count: int = 20, *,
                     sequential: int | None = None, theta_min: float = 0.0) -> np.ndarray:
        """J = 0 levels in Radau coordinates with sinc DVRs in R1, R2 and a Legendre DVR in theta.
        With `sequential` = m, each theta point keeps its m lowest (R1, R2) states before the points are
        coupled (DVR3D's sequential diagonalisation); otherwise the full product basis is used.
        Points with theta < theta_min (near the linear geometry of no interest) are dropped."""
        mA, mC = self.mol.mA, self.mol.mC
        R, dR = dvr.sinc_grid(*R_range, n_R)
        T = dvr.sinc_kinetic(n_R, dR)
        theta, Theta = dvr.legendre_angular(n_theta)
        keep = np.flatnonzero(theta >= theta_min)
        theta, Theta = theta[keep], Theta[np.ix_(keep, keep)]
        nt = len(theta)
        R1g, R2g = np.meshgrid(R, R, indexing="ij")
        w = units.F * (1 / (mA * R1g ** 2) + 1 / (mC * R2g ** 2)).ravel()
        H2 = units.F * (np.kron(T, np.eye(n_R)) / mA + np.kron(np.eye(n_R), T) / mC)
        blocks, vecs = [], []
        for k in range(nt):
            r1, r2, a = self.radau_geometry(R1g, R2g, np.full_like(R1g, theta[k]))
            Vk = np.asarray(self.pes(r1, r2, a), float).ravel()
            if sequential:
                Hk = H2.copy()
                Hk[np.diag_indices_from(Hk)] += Vk + w * Theta[k, k]
                e, c = scipy.linalg.eigh(Hk, subset_by_index=[0, sequential - 1], check_finite=False)
                blocks.append(e)
                vecs.append(c)
            else:
                blocks.append(Vk)
        if sequential:
            sizes = [len(e) for e in blocks]
            start = np.concatenate([[0], np.cumsum(sizes)])
            H = np.zeros((start[-1], start[-1]))
            for k in range(nt):
                H[start[k]:start[k + 1], start[k]:start[k + 1]] = np.diag(blocks[k])
                for l in range(k + 1, nt):
                    X = Theta[k, l] * (vecs[k].T @ (w[:, None] * vecs[l]))
                    H[start[k]:start[k + 1], start[l]:start[l + 1]] = X
                    H[start[l]:start[l + 1], start[k]:start[k + 1]] = X.T
        else:
            n2 = n_R * n_R
            H = np.kron(np.eye(nt), H2) + np.kron(Theta, np.diag(w))
            H[np.diag_indices_from(H)] += np.concatenate(blocks)
            del n2
        count = min(count, len(H))
        return scipy.linalg.eigh(H, eigvals_only=True, subset_by_index=[0, count - 1], check_finite=False)


def product_apply(t1, t2, t3, diag, x):
    """(T1 x I x I + I x T2 x I + I x I x T3 + diag) x for vectors x (N, k) on an n1 x n2 x n3 grid:
    the matrix-free product of an orthogonal-coordinate DVR Hamiltonian (compiled twin in native)."""
    n1, n2, n3 = len(t1), len(t2), len(t3)
    X = np.asarray(x, float).reshape(n1, n2, n3, -1)
    y = np.einsum("ab,bjkv->ajkv", t1, X) + np.einsum("ij,ajkv->aikv", t2, X) \
        + np.einsum("kl,ajlv->ajkv", t3, X)
    return y.reshape(n1 * n2 * n3, -1) + np.asarray(diag, float)[:, None] * np.asarray(x, float).reshape(n1 * n2 * n3, -1)
