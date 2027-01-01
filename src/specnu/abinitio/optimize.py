"""Geometry optimisation to a minimum.

Quasi-Newton in Cartesian coordinates with translations and rotations projected out:

* start Hessian: a simple valence model (stretches 0.45, bends 0.15 Eh/rad^2, a small
  diagonal), built from the bonds that the covalent radii suggest;
* step: rational-function optimisation (RFO; A. Banerjee, N. Adams, J. Simons, R. Shepard,
  J. Phys. Chem. 89 (1985) 52) inside a trust radius that grows or shrinks with the ratio of
  actual to predicted energy change;
* Hessian update: BFGS.

Convergence thresholds (Eh/bohr and bohr) follow the common defaults:

| criterion | ``normal`` | ``tight`` | ``verytight`` |
|---|---|---|---|
| max force | 4.5e-4 | 1.5e-5 | 2e-6 |
| rms force | 3.0e-4 | 1.0e-5 | 1e-6 |
| max step | 1.8e-3 | 6.0e-5 | 6e-6 |
| rms step | 1.2e-3 | 4.0e-5 | 4e-6 |

Harmonic frequencies and distortion constants need ``tight``: at a loosely converged geometry
the residual forces spoil the low frequencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import ANGSTROM
from .elements import COVALENT

THRESHOLDS = {"normal": (4.5e-4, 3.0e-4, 1.8e-3, 1.2e-3),
              "tight": (1.5e-5, 1.0e-5, 6.0e-5, 4.0e-5),
              "verytight": (2e-6, 1e-6, 6e-6, 4e-6)}


class OptimizationError(RuntimeError):
    pass


def _projector(coords) -> np.ndarray:
    """Projector removing rigid translations and rotations (unit masses)."""
    n = len(coords)
    r = coords - coords.mean(0)
    vecs = []
    for k in range(3):
        t = np.zeros((n, 3))
        t[:, k] = 1.0
        vecs.append(t.ravel())
        axis = np.zeros(3)
        axis[k] = 1.0
        vecs.append(np.cross(axis, r).ravel())
    u, s, _ = np.linalg.svd(np.array(vecs).T, full_matrices=False)
    u = u[:, s > 1e-6 * s.max()]
    return np.eye(3 * n) - u @ u.T


def bonds(molecule, scale: float = 1.3):
    r = molecule.coords
    out = []
    for i in range(molecule.natom):
        for j in range(i):
            lim = scale * (COVALENT[molecule.numbers[i]] + COVALENT[molecule.numbers[j]]) * ANGSTROM
            if np.linalg.norm(r[i] - r[j]) < lim:
                out.append((i, j))
    return out


def model_hessian(molecule) -> np.ndarray:
    n = molecule.natom
    r = molecule.coords
    h = np.eye(3 * n) * 0.02
    bl = bonds(molecule)
    if not bl and n > 1:
        bl = [(i, j) for i in range(n) for j in range(i)]
    for i, j in bl:
        d = r[i] - r[j]
        u = d / np.linalg.norm(d)
        b = np.zeros(3 * n)
        b[3 * i:3 * i + 3], b[3 * j:3 * j + 3] = u, -u
        h += 0.45 * np.outer(b, b)
    nb = {i: set() for i in range(n)}
    for i, j in bl:
        nb[i].add(j)
        nb[j].add(i)
    for c in range(n):
        for a in nb[c]:
            for b_ in nb[c]:
                if a >= b_:
                    continue
                u, v = r[a] - r[c], r[b_] - r[c]
                lu, lv = np.linalg.norm(u), np.linalg.norm(v)
                eu, ev = u / lu, v / lv
                cos = np.clip(eu @ ev, -1, 1)
                sin = np.sqrt(max(1 - cos * cos, 1e-8))
                if sin < 1e-3:
                    continue
                ga = (cos * eu - ev) / (lu * sin)
                gb = (cos * ev - eu) / (lv * sin)
                bvec = np.zeros(3 * n)
                bvec[3 * a:3 * a + 3] = ga
                bvec[3 * b_:3 * b_ + 3] = gb
                bvec[3 * c:3 * c + 3] = -ga - gb
                h += 0.15 * np.outer(bvec, bvec)
    return h


@dataclass
class OptResult:
    molecule: object
    energy: float
    gradient: np.ndarray
    converged: bool
    steps: int
    history: list = field(default_factory=list)
    last: object = None            # the calculation at the final geometry


def optimize(molecule, energy_and_gradient, *, convergence: str = "normal",
             max_steps: int = 100, trust: float = 0.3, verbose: bool = False) -> OptResult:
    """Minimise; energy_and_gradient(mol, previous) -> (energy, gradient (N,3), state), where
    `state` is passed back as `previous` to reuse orbitals."""
    fmax, frms, dmax, drms = THRESHOLDS[convergence]
    mol = molecule
    x = mol.coords.ravel().copy()
    e, g, state = energy_and_gradient(mol, None)
    g = g.ravel()
    H = model_hessian(mol)
    history = [(e, float(np.abs(g).max()))]
    converged = False
    for step in range(1, max_steps + 1):
        P = _projector(x.reshape(-1, 3))
        gp = P @ g
        Hp = P @ H @ P + 1000.0 * (np.eye(len(x)) - P)
        # RFO step
        aug = np.zeros((len(x) + 1, len(x) + 1))
        aug[:-1, :-1] = Hp
        aug[:-1, -1] = aug[-1, :-1] = gp
        w, v = np.linalg.eigh(aug)
        vec = v[:, 0]
        dx = vec[:-1] / vec[-1] if abs(vec[-1]) > 1e-8 else -gp / max(np.abs(np.diag(Hp)).max(), 1)
        dx = P @ dx
        norm = np.linalg.norm(dx)
        if norm > trust:
            dx *= trust / norm
        pred = gp @ dx + 0.5 * dx @ Hp @ dx
        xn = x + dx
        mn = mol.copy(coords=xn.reshape(-1, 3))
        en, gn, state_n = energy_and_gradient(mn, state)
        gn = gn.ravel()
        ratio = (en - e) / pred if abs(pred) > 1e-14 else 1.0
        if ratio < 0.25:
            trust = max(0.25 * np.linalg.norm(dx), 0.01)
        elif ratio > 0.75 and np.linalg.norm(dx) > 0.8 * trust:
            trust = min(2 * trust, 0.5)
        if en > e + 1e-6 and np.linalg.norm(dx) > 0.02:
            # reject: shrink and retry from the old point
            trust = 0.25 * np.linalg.norm(dx)
            history.append((en, float("nan")))
            if verbose:
                print(f"  step {step:3d}  rejected (E rose by {en - e:.2e})")
            continue
        s, y = dx, P @ gn - gp
        sy = s @ y
        if sy > 1e-10:
            Hs = H @ s
            H = H + np.outer(y, y) / sy - np.outer(Hs, Hs) / (s @ Hs)
        x, e, g, mol, state = xn, en, gn, mn, state_n
        gpn = _projector(x.reshape(-1, 3)) @ g
        fm, fr = float(np.abs(gpn).max()), float(np.sqrt((gpn ** 2).mean()))
        dm, dr = float(np.abs(dx).max()), float(np.sqrt((dx ** 2).mean()))
        history.append((e, fm))
        if verbose:
            print(f"  step {step:3d}  E = {e:20.12f}  max force {fm:9.2e}  max step {dm:9.2e}")
        if fm < fmax and fr < frms and (dm < dmax and dr < drms or fm < fmax / 100):
            converged = True
            break
    if not converged:
        raise OptimizationError(
            f"The geometry optimisation did not converge in {max_steps} steps (largest force "
            f"{history[-1][1]:.1e} Eh/bohr). Start from a better geometry or allow more steps "
            "(max_steps).")
    return OptResult(mol, e, g.reshape(-1, 3), converged, step, history, state)
