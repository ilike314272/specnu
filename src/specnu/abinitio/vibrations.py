"""Harmonic vibrational analysis.

The Cartesian Hessian $H_{ij} = \\partial^2 E/\\partial x_i\\partial x_j$ comes from central
differences of gradients, $H_{:,j} = [g(x + h e_j) - g(x - h e_j)]/2h$ with $h = 0.005$ bohr,
and is symmetrised. It does not depend on the masses, so isotopologues reuse it.

Mass weighting gives $\\tilde H = M^{-1/2} H M^{-1/2}$. Translations and rotations are removed
by projecting with $P = 1 - \\sum_k t_k t_k^T$, where the $t_k$ are the orthonormalised
mass-weighted translation and infinitesimal rotation vectors about the centre of mass (five for
a linear molecule). The eigenvalues $\\lambda$ of $P\\tilde H P$ give harmonic wavenumbers
$\\omega = \\sqrt{\\lambda}/(2\\pi c)$, printed as negative numbers for imaginary frequencies;
the eigenvectors $L$ are the normal coordinates $Q = L^T M^{1/2}\\Delta x$.

IR intensities (double-harmonic approximation) from the dipole derivatives
$\\partial\\mu/\\partial Q_k$, taken from the same displaced calculations:
$A_k = \\frac{N_A\\pi}{3 c^2 (4\\pi\\varepsilon_0)}\\left|\\frac{\\partial\\mu}{\\partial Q_k}\\right|^2$,
i.e. 974.88 km/mol per $(e^2/u)$.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.parallel import map_tasks
from .constants import FREQ_CM, IR_KMMOL


def rigid_motions(molecule, masses=None) -> np.ndarray:
    """Orthonormal mass-weighted translation and rotation vectors, shape (k, 3N), k = 5 or 6."""
    m = molecule.masses if masses is None else np.asarray(masses)
    r = molecule.coords - (m @ molecule.coords) / m.sum()
    sq = np.sqrt(m)
    vecs = []
    for k in range(3):
        t = np.zeros((molecule.natom, 3))
        t[:, k] = sq
        vecs.append(t.ravel())
    for k in range(3):
        axis = np.zeros(3)
        axis[k] = 1.0
        vecs.append((np.cross(axis, r) * sq[:, None]).ravel())
    v = np.array(vecs)
    u, s, _ = np.linalg.svd(v.T, full_matrices=False)
    keep = s > 1e-6 * s.max()
    return u[:, keep].T


@dataclass
class Vibrations:
    """Harmonic frequencies (cm-1, imaginary as negative), normal modes, IR intensities."""
    frequencies: np.ndarray
    modes_mw: np.ndarray           # (nmode, 3N) mass-weighted, orthonormal
    masses: np.ndarray
    intensities: np.ndarray | None = None
    hessian: np.ndarray | None = field(default=None, repr=False)
    eigenvalues: np.ndarray | None = field(default=None, repr=False)   # Eh/(bohr^2 u)
    linear: bool = False

    def displacements(self) -> np.ndarray:
        """Cartesian displacement vectors of each mode (not normalised), (nmode, N, 3)."""
        m = np.repeat(self.masses, 3)
        return (self.modes_mw / np.sqrt(m)).reshape(len(self.frequencies), -1, 3)

    def zpe(self) -> float:
        """Harmonic zero-point energy in cm-1 (real modes only)."""
        f = self.frequencies
        return float(0.5 * f[f > 0].sum())


def analyze(molecule, hessian: np.ndarray, dipole_derivs: np.ndarray | None = None,
            masses=None) -> Vibrations:
    """Vibrations from a Cartesian Hessian (Eh/bohr^2) and, optionally, dipole derivatives
    d mu_k / d x_i (atomic units), shape (3N, 3)."""
    m = molecule.masses if masses is None else np.asarray(masses, float)
    mol = molecule.copy(masses=m)
    inv = 1.0 / np.sqrt(np.repeat(m, 3))
    hm = hessian * inv[:, None] * inv[None, :]
    rig = rigid_motions(mol)
    proj = np.eye(len(hm)) - rig.T @ rig
    hp = proj @ hm @ proj
    lam, vec = np.linalg.eigh(hp)
    # drop the rigid motions: the eigenvectors with the largest overlap with them
    overlap = ((rig @ vec) ** 2).sum(0)
    nrig = rig.shape[0]
    order = np.argsort(-overlap, kind="stable")
    vib = np.sort(order[nrig:])
    lam, vec = lam[vib], vec[:, vib]
    freq = np.sign(lam) * np.sqrt(np.abs(lam)) * FREQ_CM
    inten = None
    if dipole_derivs is not None:
        dq = (vec * inv[:, None]).T @ dipole_derivs          # d mu / d Q  (nmode, 3)
        inten = (dq * dq).sum(1) * IR_KMMOL
    return Vibrations(freq, vec.T, m, inten, hessian, lam, nrig == 5)


def finite_difference_hessian(grad_fn, molecule, step: float = 0.005):
    """Hessian from central differences of gradients; grad_fn(mol) -> (gradient, dipole or
    None), called for several geometries at a time on different threads. Returns (hessian
    (3N,3N), dipole derivatives (3N,3) or None)."""
    n = 3 * molecule.natom
    h = np.zeros((n, n))
    dmu = np.zeros((n, 3))
    have_mu = True

    def displaced(task):
        i, s = task
        c = molecule.coords.copy().ravel()
        c[i] += s
        g, mu = grad_fn(molecule.copy(coords=c.reshape(-1, 3)))
        return np.asarray(g).ravel(), mu
    results = map_tasks(displaced, [(i, s) for i in range(n) for s in (step, -step)])
    for i in range(n):
        out = results[2 * i:2 * i + 2]
        h[:, i] = (out[0][0] - out[1][0]) / (2 * step)
        if out[0][1] is None:
            have_mu = False
        else:
            dmu[i] = (np.asarray(out[0][1]) - np.asarray(out[1][1])) / (2 * step)
    h = 0.5 * (h + h.T)
    return h, (dmu if have_mu else None)


def energy_hessian(energy_fn, molecule, step: float = 0.005):
    """Hessian from second differences of energies (for methods without gradients):
    diagonal $[E(+h) - 2E_0 + E(-h)]/h^2$, off-diagonal from the four points $(\\pm h, \\pm h)$.
    energy_fn(mol) -> (energy, dipole or None)."""
    n = 3 * molecule.natom
    x0 = molecule.coords.ravel()
    cache = {}

    def e(disp):
        key = tuple(sorted(disp.items()))
        if key not in cache:
            c = x0.copy()
            for i, s in disp.items():
                c[i] += s * step
            cache[key] = energy_fn(molecule.copy(coords=c.reshape(-1, 3)))
        return cache[key]
    e0, _ = e({})
    h = np.zeros((n, n))
    dmu = np.zeros((n, 3))
    have_mu = True
    for i in range(n):
        ep, mp = e({i: 1})
        em, mm = e({i: -1})
        h[i, i] = (ep - 2 * e0 + em) / step ** 2
        if mp is None:
            have_mu = False
        else:
            dmu[i] = (np.asarray(mp) - np.asarray(mm)) / (2 * step)
        for j in range(i):
            v = (e({i: 1, j: 1})[0] - e({i: 1, j: -1})[0] - e({i: -1, j: 1})[0] +
                 e({i: -1, j: -1})[0]) / (4 * step * step)
            h[i, j] = h[j, i] = v
    return h, (dmu if have_mu else None)
