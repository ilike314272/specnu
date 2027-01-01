"""Anharmonic force field from ab initio gradients, and the constants that follow from it.

Cubic and quartic force constants in dimensionless normal coordinates y come from gradients
$g_k = \\partial V/\\partial y_k$ at displaced geometries, with the step $h$ (default 0.05):

* $\\phi_{iik} = [-g_k(2i) + 16 g_k(i) - 30 g_k(0) + 16 g_k(-i) - g_k(-2i)]/12h^2$
* $\\phi_{iiik} = [g_k(2i) - 2g_k(i) + 2g_k(-i) - g_k(-2i)]/2h^3$
* $\\phi_{ijk} = [g_k(i,j) - g_k(i,-j) - g_k(-i,j) + g_k(-i,-j)]/4h^2$
* $\\phi_{iijk} = \\{[g_k(i,j) + g_k(-i,j) - 2g_k(0,j)] - [g_k(i,-j) + g_k(-i,-j) - 2g_k(0,-j)]\\}/2h^3$

That is $2n(n+1) + 1$ gradients for $n$ modes: 25 for water, 85 for formaldehyde. All cubic constants
are found, and the quartic ones with at most three different indices, which is everything that
second-order perturbation theory needs. A constant found in several ways is averaged. The dipole
moments of the same calculations give the first and second dipole derivatives.

MP2 has no analytic gradient here, so its gradients come from energies on the same grid of steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from ..core.parallel import map_tasks
from .constants import AU_DEBYE, BOHR_ANGSTROM, HARTREE_CM, MHZ_PER_CM
from .elements import InputError

STEP = 0.05


def displacements(vib) -> np.ndarray:
    """Cartesian displacement in bohr per unit of each dimensionless normal coordinate, (n, N, 3):
    dx = L Q / sqrt(m) with Q = (2F/omega)^(1/2) y."""
    from ..rovib.units import F
    scale = np.sqrt(2 * F / vib.frequencies) / BOHR_ANGSTROM
    return vib.displacements() * scale[:, None, None]


def align_degenerate(vib, gap: float = 1.0) -> np.ndarray:
    """The normal modes with every degenerate set turned to a definite orientation: the
    eigenvectors of the projection of a fixed direction pattern within the set. The levels do not
    depend on it, but symmetric orientations make more force constants zero."""
    modes = vib.modes_mw.copy()
    w = vib.frequencies
    start = 0
    pattern = np.tile([0.0, 1.0, 2.0], modes.shape[1] // 3)
    for end in range(1, len(w) + 1):
        if end == len(w) or w[end] - w[end - 1] >= gap:
            if end - start > 1:
                block = modes[start:end]
                _, u = np.linalg.eigh((block * pattern) @ block.T)
                modes[start:end] = u.T @ block
            start = end
    return modes


def points(n: int) -> list[tuple]:
    """The displaced geometries as sorted ((mode, steps), ...)."""
    out = [()]
    for i in range(n):
        out += [((i, s),) for s in (1, -1, 2, -2)]
    for i in range(n):
        for j in range(i + 1, n):
            out += [((i, a), (j, b)) for a in (1, -1) for b in (1, -1)]
    return out


def _average(estimates: dict, n: int, rank: int) -> np.ndarray:
    out = np.zeros((n,) * rank)
    for key, values in estimates.items():
        v = sum(values) / len(values)
        for p in set(permutations(key)):
            out[p] = v
    return out


def force_constants(gradient: dict, n: int, h: float):
    """(phi3, phi4, spread) from gradients (n,) at `points(n)`; `spread` is the largest difference
    between two ways to the same constant, a measure of the numerical error."""
    g0 = gradient[()]
    one = lambda i, s: gradient[((i, s),)]
    cubic, quartic = {}, {}
    put = lambda d, key, v: d.setdefault(tuple(sorted(key)), []).append(float(v))
    for i in range(n):
        second = (-one(i, 2) + 16 * one(i, 1) - 30 * g0 + 16 * one(i, -1) - one(i, -2)) / (12 * h * h)
        third = (one(i, 2) - 2 * one(i, 1) + 2 * one(i, -1) - one(i, -2)) / (2 * h ** 3)
        for k in range(n):
            put(cubic, (i, i, k), second[k])
            put(quartic, (i, i, i, k), third[k])
        for j in range(i + 1, n):
            pp, pm, mp, mm = (gradient[((i, a), (j, b))] for a in (1, -1) for b in (1, -1))
            mixed = (pp - pm - mp + mm) / (4 * h * h)
            iij = ((pp + mp - 2 * one(j, 1)) - (pm + mm - 2 * one(j, -1))) / (2 * h ** 3)
            jji = ((pp + pm - 2 * one(i, 1)) - (mp + mm - 2 * one(i, -1))) / (2 * h ** 3)
            for k in range(n):
                put(cubic, (i, j, k), mixed[k])
                put(quartic, (i, i, j, k), iij[k])
                put(quartic, (j, j, i, k), jji[k])
    spread = max((max(v) - min(v) for d in (cubic, quartic) for v in d.values()), default=0.0)
    return _average(cubic, n, 3), _average(quartic, n, 4), float(spread)


def dipole_derivatives(dipole: dict, n: int, h: float):
    """First (n, 3) and second (n, n, 3) derivatives by y from the dipoles at `points(n)`."""
    one = lambda i, s: dipole[((i, s),)]
    d1, d2 = np.zeros((n, 3)), np.zeros((n, n, 3))
    for i in range(n):
        d1[i] = (-one(i, 2) + 8 * one(i, 1) - 8 * one(i, -1) + one(i, -2)) / (12 * h)
        d2[i, i] = (-one(i, 2) + 16 * one(i, 1) - 30 * dipole[()] + 16 * one(i, -1) - one(i, -2)) / (12 * h * h)
        for j in range(i + 1, n):
            pp, pm, mp, mm = (dipole[((i, a), (j, b))] for a in (1, -1) for b in (1, -1))
            d2[i, j] = d2[j, i] = (pp - pm - mp + mm) / (4 * h * h)
    return d1, d2


def gradients_from_energies(n: int, h: float):
    """(points whose energy is needed, function from {point: energy} to {point: gradient}): central
    differences on the grid of steps."""
    grid = points(n)

    def moved(p, k, s):
        d = dict(p)
        d[k] = d.get(k, 0) + s
        return tuple(sorted((i, v) for i, v in d.items() if v))
    needed = list(dict.fromkeys(moved(p, k, s) for p in grid for k in range(n) for s in (1, -1, 2, -2)))

    def convert(energy):
        out = {}
        for p in grid:
            e = lambda k, s: energy[moved(p, k, s)]
            out[p] = np.array([(8 * (e(k, 1) - e(k, -1)) - (e(k, 2) - e(k, -2))) / (12 * h)
                               for k in range(n)])
        return out
    return needed, convert


@dataclass
class Anharmonic:
    """The quartic force field of a molecule and the results of second-order perturbation theory.
    `field` is a specnu.rovib.polyatomic.ForceField: use ``field.variational()`` for levels without
    perturbation theory."""
    field: object
    step: float
    spread: float                   # cm-1, see force_constants
    modes: np.ndarray = field(repr=False)
    notes: list = field(default_factory=list)

    def __post_init__(self):
        self.perturbation = self.field.perturbation(2)

    @property
    def fundamentals(self) -> np.ndarray:
        return self.perturbation.fundamentals

    def distortion(self, reduction: str = "A") -> dict:
        """Quartic and sextic distortion constants in cm-1."""
        from ..rovib.distortion import constants
        return constants(self.field, reduction)

    def rotational(self, v=None) -> dict:
        """A, B, C in cm-1 of a vibrational state (default: the ground state)."""
        return {k: float(b) for k, b in zip("ABC", self.field.rotational_constants(v))}

    def band(self, mode: int) -> dict:
        """What specnu needs for the fundamental of `mode` (from 0): origin Te, constants of both
        states in cm-1, and the transition dipole mu_a, mu_b, mu_c in debye."""
        v = np.zeros(self.field.n, int)
        v[mode] = 1
        mu = self.field.mu1
        return {"Te": float(self.fundamentals[mode]), "ground": self.rotational(),
                "excited": self.rotational(v),
                "mu": None if mu is None else {f"mu_{k}": float(m) / np.sqrt(2) for k, m in zip("abc", mu[mode])}}

    def to_dict(self) -> dict:
        f, pt = self.field, self.perturbation
        a = f.mean_alpha()
        finite = lambda d: {k: float(x) if np.isfinite(x) else None for k, x in d.items()}
        names = lambda *m: " + ".join(f"v{i + 1}" for i in m)
        text = []
        for r, s, t, gap in pt.resonances:
            left = f"2v{r + 1}" if r == s else names(r, s)
            text.append(f"Fermi resonance {left} and v{t + 1}, {abs(gap):.1f} cm-1 apart (harmonic)")
        for b, r, s, gap in f.coriolis_resonances():
            text.append(f"Coriolis resonance of v{r + 1} and v{s + 1} about the {'abc'[b]} axis, "
                        f"{abs(gap):.1f} cm-1 apart; left out of alpha")
        return {"harmonic": f.omega.tolist(), "fundamentals": self.fundamentals.tolist(), "x": pt.x.tolist(),
                "zpe": pt.zpe, "alpha": {k: a[:, i].tolist() for i, k in enumerate("ABC")},
                "B0": finite(self.rotational()), "sextic": {k: v for k, v in self.distortion().items()
                                                             if k[0] in "Hh"},
                "sextic_S": {k: v for k, v in self.distortion("S").items() if k[0] in "Hh"},
                "resonances": text,
                "degenerate": [[i + 1 for i in g] for g in f.groups if len(g) > 1],
                "bands": [{"label": b["label"], "position": b["position"]} for b in pt.bands()],
                "phi3": f.phi3.tolist(), "phi4": f.phi4.tolist(), "step": self.step, "spread": self.spread,
                "notes": list(self.notes)}

    def summary(self) -> list[str]:
        f, d = self.field, self.to_dict()
        lines = ["Anharmonic wavenumbers from VPT2 (cm-1): harmonic, fundamental, alpha(A), alpha(B), alpha(C)"]
        a = f.mean_alpha()
        for i in range(f.n):
            lines.append(f"  v{i + 1:<3d}{f.omega[i]:10.2f} {d['fundamentals'][i]:10.2f} "
                         + " ".join(f"{x:11.6f}" for x in a[i]))
        lines.append(f"Anharmonic zero-point energy {d['zpe']:.2f} cm-1")
        lines.append("Ground-state rotational constants (MHz): " + "  ".join(
            f"{k} {v * MHZ_PER_CM:.3f}" for k, v in d["B0"].items() if v is not None))
        lines.append("Sextic distortion (Hz): " + "  ".join(
            f"{k} {v * MHZ_PER_CM * 1e6:.5g}" for k, v in d["sextic"].items()))
        return lines + d["resonances"]


def anharmonic(molecule, vib, calculate, *, energies=None, step: float = STEP, progress=None) -> Anharmonic:
    """The anharmonic force field about the minimum `molecule` with the harmonic `vib`.

    calculate(mol) -> (gradient in Eh/bohr, dipole in atomic units); with energies(mol) -> energy in Eh
    given, the gradients come from energies and `calculate` is asked only for the dipole.
    """
    if molecule.natom < 2:
        raise InputError("An atom has no vibrations.")
    if (vib.frequencies <= 0).any():
        raise InputError("The structure has imaginary frequencies; it is not a minimum, so there are no "
                         "anharmonic constants. Optimise the geometry first.")
    if not 0.005 <= step <= 0.5:
        raise InputError("The step for anharmonic constants must be from 0.005 to 0.5.")
    modes = align_degenerate(vib)
    from .vibrations import Vibrations
    vib = Vibrations(vib.frequencies, modes, vib.masses, linear=vib.linear)
    d = displacements(vib)
    n = len(d)

    def geometry(p):
        x = molecule.coords.copy()
        for i, s in p:
            x = x + s * step * d[i]
        return molecule.copy(coords=x)
    grid = points(n)
    results = map_tasks(lambda p: calculate(geometry(p)), grid)
    dipole = None if results[0][1] is None else {p: np.asarray(r[1]) for p, r in zip(grid, results)}
    if energies is None:
        cart = np.array([np.asarray(r[0]).ravel() for r in results])
        g = cart @ d.reshape(n, -1).T * HARTREE_CM
        gradient = dict(zip(grid, g))
    else:
        needed, convert = gradients_from_energies(n, step)
        e = np.array(map_tasks(lambda p: energies(geometry(p)), needed))
        gradient = convert(dict(zip(needed, (e - e.min()) * HARTREE_CM)))
    phi3, phi4, spread = force_constants(gradient, n, step)
    mu = (None,) * 3
    if dipole is not None:
        d1, d2 = dipole_derivatives(dipole, n, step)
        mu = (dipole[()] * AU_DEBYE, d1 * AU_DEBYE, d2 * AU_DEBYE)
    from ..rovib.polyatomic import force_field
    ff = force_field(vib.frequencies, phi3, phi4, molecule.coords * BOHR_ANGSTROM, vib.masses, modes,
                     mu0=mu[0], mu1=mu[1], mu2=mu[2])
    notes = []
    off = np.abs(gradient[()]).max()
    if off > 5:
        notes.append(f"The gradient is {off:.1f} cm-1 per dimensionless coordinate, not zero: optimise the "
                     "geometry with tight thresholds.")
    low = vib.frequencies.min()
    if low < 200:
        notes.append(f"The lowest wavenumber is {low:.0f} cm-1. Perturbation theory is unreliable for "
                     "soft, large-amplitude motions.")
    return Anharmonic(ff, step, spread, modes, notes)
