"""Kohn-Sham density functional theory: molecular integration grid and the exchange-correlation
energy, potential and gradient.

**Grid.** Each atom carries a radial grid times an angular grid.

* Radial: the M4 mapping of O. Treutler and R. Ahlrichs, J. Chem. Phys. 102 (1995) 346,
  $r = \\frac{\\xi}{\\ln 2}(1+x)^{0.6}\\ln\\frac{2}{1-x}$, on Gauss-Chebyshev (second kind) points
  $x_i = \\cos\\frac{i\\pi}{n+1}$ with weights $\\frac{\\pi}{n+1}\\sin^2\\frac{i\\pi}{n+1}$.
* Angular: Lebedev rules (V. I. Lebedev and D. N. Laikov, Dokl. Math. 59 (1999) 477), which
  integrate spherical harmonics up to a given degree exactly with octahedral symmetry. The
  rules used here were computed for this program by solving the moment equations for the
  published orbit structure (``data/make_lebedev.py``) and are checked in the tests to
  integrate every harmonic up to their degree to 1e-14.
* Partition: A. D. Becke, J. Chem. Phys. 88 (1988) 2547, with the cell function
  $s(\\mu) = \\frac12[1 - p(p(p(\\mu)))]$, $p(\\mu) = \\frac32\\mu - \\frac12\\mu^3$. Becke's
  atomic-size adjustment is not used: with it, functions on hydrogen atoms next to heavy atoms
  were integrated less accurately in our tests.

Grid levels (radial points for H-He / Li-Ne / Na-Ar / beyond, Lebedev points):

| level | radial | angular |
|---|---|---|
| 1 (coarse) | 30 / 40 / 50 / 60 | Lebedev 110 |
| 2 | 40 / 50 / 60 / 70 | Lebedev 194 |
| 3 (default) | 50 / 75 / 80 / 90 | Lebedev 302, or the largest available rule |
| 4 (fine) | 60 / 90 / 100 / 110 | Lebedev 434, or the largest available rule |
| 5 (very fine) | 80 / 120 / 130 / 140 | Gauss-Legendre product, 24 x 48 points (degree 47) |

A grid can also be given as (radial points, angular) with angular a number of Lebedev points
or "glN" for the Gauss-Legendre product rule with N polar points.

**Potential.** With $f(\\rho_\\alpha, \\rho_\\beta, \\sigma_{\\alpha\\alpha}, \\sigma_{\\alpha\\beta},
\\sigma_{\\beta\\beta})$ from ``functionals.py``:
$$ V^\\alpha_{\\mu\\nu} = \\sum_g w_g\\left[\\frac{\\partial f}{\\partial\\rho_\\alpha}\\chi_\\mu\\chi_\\nu
 + \\left(2\\frac{\\partial f}{\\partial\\sigma_{\\alpha\\alpha}}\\nabla\\rho_\\alpha
 + \\frac{\\partial f}{\\partial\\sigma_{\\alpha\\beta}}\\nabla\\rho_\\beta\\right)\\cdot
 \\nabla(\\chi_\\mu\\chi_\\nu)\\right]. $$
"""
from __future__ import annotations

import json
import math
import pathlib
from functools import lru_cache

import numpy as np

from ..core.parallel import map_tasks
from .basis import cart_components, cart_norms
from .elements import TA_XI, InputError
from .engine import compiled
from .functionals import evaluate, lookup

DATA = pathlib.Path(__file__).resolve().parent / "data"
LEVELS = {1: ((30, 40, 50, 60), 110), 2: ((40, 50, 60, 70), 194),
          3: ((50, 75, 80, 90), 302), 4: ((60, 90, 100, 110), 434),
          5: ((80, 120, 130, 140), "gl24")}
RHO_MIN = 1e-14


# ---------------------------------------------------------------------------- angular grids

@lru_cache(maxsize=None)
def _lebedev_table() -> dict:
    return json.loads((DATA / "lebedev.json").read_text(encoding="utf-8"))["rules"]


def lebedev_orders() -> list[int]:
    """Point counts of the available Lebedev rules."""
    return sorted(int(k) for k in _lebedev_table())


def _orbit(kind: str, par) -> np.ndarray:
    import itertools
    if kind == "a1":
        base = (1.0, 0.0, 0.0)
    elif kind == "a2":
        base = (0.0, math.sqrt(0.5), math.sqrt(0.5))
    elif kind == "a3":
        base = (1 / math.sqrt(3),) * 3
    elif kind == "b":
        base = (par[0], par[0], math.sqrt(1 - 2 * par[0] ** 2))
    elif kind == "c":
        base = (par[0], math.sqrt(1 - par[0] ** 2), 0.0)
    else:
        base = (par[0], par[1], math.sqrt(1 - par[0] ** 2 - par[1] ** 2))
    pts = set()
    for perm in itertools.permutations(base):
        for sg in itertools.product((1.0, -1.0), repeat=3):
            pts.add(tuple(round(s * v, 15) + 0.0 for s, v in zip(sg, perm)))
    return np.array(sorted(pts))


@lru_cache(maxsize=None)
def lebedev(npoints: int):
    """(points on the unit sphere, weights summing to 1) of the Lebedev rule with at least
    `npoints` points (the smallest available one that is large enough, or the largest)."""
    table = _lebedev_table()
    orders = lebedev_orders()
    n = next((o for o in orders if o >= npoints), orders[-1])
    rule = table[str(n)]
    pts, wts = [], []
    for kind, weight, par in rule["orbits"]:
        p = _orbit(kind, par)
        pts.append(p)
        wts.append(np.full(len(p), weight))
    pts = np.concatenate(pts)
    wts = np.concatenate(wts)
    if len(pts) != n:
        raise RuntimeError(f"Lebedev rule {n} is damaged ({len(pts)} points).")
    return pts, wts


def gauss_legendre_sphere(n: int):
    """Product rule: n Gauss-Legendre points in cos(theta) times 2n equally spaced phi.
    Exact for spherical harmonics up to degree 2n-1; weights sum to one."""
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * math.pi / n
    st = np.sqrt(1 - x * x)
    pts = np.stack([np.outer(st, np.cos(phi)).ravel(), np.outer(st, np.sin(phi)).ravel(),
                    np.repeat(x, 2 * n)], axis=1)
    return pts, np.repeat(w / (4 * n), 2 * n)


def angular_grid(spec):
    """Lebedev rule for an integer (number of points wanted), or 'glN' for the Gauss-Legendre
    product rule with N polar points."""
    if isinstance(spec, str) and spec.lower().startswith("gl"):
        return gauss_legendre_sphere(int(spec[2:]))
    return lebedev(int(spec))


# ---------------------------------------------------------------------------- radial grid

def treutler_radial(n: int, xi: float):
    """Radial points (bohr) and weights including r^2 for integrals over all space divided by
    4 pi (the angular weights sum to one)."""
    i = np.arange(1, n + 1)
    x = np.cos(i * math.pi / (n + 1))
    w = math.pi / (n + 1) * np.sin(i * math.pi / (n + 1)) ** 2
    w = w / np.sqrt(1 - x * x)                              # Chebyshev 2nd kind -> plain dx
    ln2 = math.log(2.0)
    r = xi / ln2 * (1 + x) ** 0.6 * np.log(2 / (1 - x))
    dr = xi / ln2 * (0.6 * (1 + x) ** -0.4 * np.log(2 / (1 - x)) + (1 + x) ** 0.6 / (1 - x))
    return r, w * dr * r * r * 4 * math.pi


def _radial_count(z: int, counts) -> int:
    return counts[0] if z <= 2 else counts[1] if z <= 10 else counts[2] if z <= 18 else counts[3]


def becke_weights(points: np.ndarray, atom: int, coords: np.ndarray, numbers) -> np.ndarray:
    """Becke partition weight of `atom` at the points."""
    nat = len(coords)
    if nat == 1:
        return np.ones(len(points))
    d = np.linalg.norm(points[:, None, :] - coords[None], axis=-1)          # (g, A)
    R = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    p = np.ones((len(points), nat))
    for i in range(nat):
        for j in range(nat):
            if i == j:
                continue
            nu = (d[:, i] - d[:, j]) / R[i, j]
            for _ in range(3):
                nu = 1.5 * nu - 0.5 * nu ** 3
            p[:, i] *= 0.5 * (1 - nu)
    return p[:, atom] / p.sum(axis=1)


def becke_weight_derivatives(points, owner, w0, coords, numbers):
    """Derivatives of the partition weights W_g = w0_g P_owner(r_g) / sum_C P_C(r_g) with
    respect to all nuclear positions, the points moving with their owner atom.
    Returns (W, dW) with dW of shape (g, natom, 3)."""
    g, nat = len(points), len(coords)
    if nat == 1:
        return w0.copy(), np.zeros((g, 1, 3))
    diff = points[:, None, :] - coords[None]                       # r - R_C      (g, N, 3)
    dist = np.linalg.norm(diff, axis=-1)                            # (g, N)
    unit = diff / np.maximum(dist, 1e-300)[..., None]
    Rv = coords[:, None] - coords[None]                              # R_C - R_D
    R = np.linalg.norm(Rv, axis=-1) + np.eye(nat)
    s = np.ones((g, nat, nat))
    # ds[g, C, D, X, k]: derivative of s_CD with respect to R_X (X over atoms) and r (X = nat)
    ds = np.zeros((g, nat, nat, nat + 1, 3))
    for C in range(nat):
        for D in range(nat):
            if C == D:
                continue
            mu = (dist[:, C] - dist[:, D]) / R[C, D]
            nu = mu
            p1 = 1.5 * nu - 0.5 * nu ** 3
            p2 = 1.5 * p1 - 0.5 * p1 ** 3
            p3 = 1.5 * p2 - 0.5 * p2 ** 3
            s[:, C, D] = 0.5 * (1 - p3)
            dsdmu = -0.5 * (1.5 - 1.5 * p2 ** 2) * (1.5 - 1.5 * p1 ** 2) * \
                (1.5 - 1.5 * nu ** 2)
            e = Rv[C, D] / R[C, D]                                   # unit R_C - R_D
            dmu_RC = -unit[:, C] / R[C, D] - (mu / R[C, D])[:, None] * e
            dmu_RD = unit[:, D] / R[C, D] + (mu / R[C, D])[:, None] * e
            dmu_r = (unit[:, C] - unit[:, D]) / R[C, D]
            ds[:, C, D, C] += dsdmu[:, None] * dmu_RC
            ds[:, C, D, D] += dsdmu[:, None] * dmu_RD
            ds[:, C, D, nat] += dsdmu[:, None] * dmu_r
    P = np.prod(s, axis=2)                                           # (g, N)
    dP = np.zeros((g, nat, nat + 1, 3))
    for C in range(nat):
        for D in range(nat):
            if C == D:
                continue
            others = np.prod(np.delete(s[:, C], [C, D], axis=1), axis=1) if nat > 2 else \
                np.ones(g)
            dP[:, C] += others[:, None, None] * ds[:, C, D]
    Z = P.sum(1)
    idx = np.arange(g)
    PA = P[idx, owner]
    dPA = dP[idx, owner]                                             # (g, N+1, 3)
    dZ = dP.sum(1)
    dW = (dPA / Z[:, None, None] - (PA / Z ** 2)[:, None, None] * dZ) * w0[:, None, None]
    out = dW[:, :nat].copy()
    out[idx, owner] += dW[:, nat]                                    # the point moves with its atom
    return w0 * PA / Z, out


class Grid:
    """Points (bohr) and weights of the molecular grid, and the atom each point belongs to."""

    def __init__(self, molecule, level=3, *, native: bool | None = None):
        if isinstance(level, tuple):
            counts, nang = (level[0],) * 4, level[1]
        else:
            if level not in LEVELS:
                raise InputError("The grid level must be 1 to 5, or (radial, angular) points.")
            counts, nang = LEVELS[level]
        ang, aw = angular_grid(nang)
        self.angular = len(ang)
        lib = compiled(native)

        def atom(a):
            z, c = molecule.numbers[a], molecule.coords[a]
            r, rw = treutler_radial(_radial_count(int(z), counts), TA_XI[int(z)])
            p = (r[:, None, None] * ang[None]).reshape(-1, 3) + c
            w0 = (rw[:, None] * aw[None]).ravel()
            if lib is not None:
                w, _ = lib.becke(p, a, w0, molecule.coords, False)
            else:
                w = w0 * becke_weights(p, a, molecule.coords, molecule.numbers)
            keep = w > 1e-15
            return p[keep], w[keep], w0[keep], np.full(keep.sum(), a)
        parts = map_tasks(atom, range(molecule.natom), 1 if lib is not None else None)
        self.points, self.weights, self.raw_weights, self.atom = map(np.concatenate, zip(*parts))
        self.coords = molecule.coords.copy()
        self.numbers = molecule.numbers.copy()

    def __len__(self):
        return len(self.weights)


# ---------------------------------------------------------------------------- basis on the grid

def ao_values(basis, points: np.ndarray, deriv: int = 1) -> np.ndarray:
    """Basis functions (final basis) at the points: [k, g, mu] with k = value, d/dx, d/dy,
    d/dz (deriv >= 1) and xx, xy, xz, yy, yz, zz (deriv 2)."""
    ncomp = (1, 4, 10)[deriv]
    out = np.zeros((ncomp, len(points), basis.ncart))
    for s, off in zip(basis.shells, basis.shell_offsets):
        d = points - s.center
        r2 = (d * d).sum(1)
        comps = cart_components(s.l)
        norm = cart_norms(s.l)
        lmax = s.l + 2
        pw = [np.ones((len(points), 3))]
        for _ in range(lmax):
            pw.append(pw[-1] * d)
        for alpha, c in zip(s.exps, s.coefs):
            e = c * np.exp(-alpha * r2)
            # 1-D factors f0 = x^a, f1 = d/dx, f2 = d2/dx2 of x^a exp(-alpha x^2) / exp(..)
            for i, (a, b, cc) in enumerate(comps):
                ex = (a, b, cc)
                f0 = [pw[ex[k]][:, k] for k in range(3)]
                v0 = e * f0[0] * f0[1] * f0[2] * norm[i]
                out[0, :, off + i] += v0
                if deriv == 0:
                    continue
                f1 = []
                for k in range(3):
                    n = ex[k]
                    t = -2 * alpha * pw[n + 1][:, k]
                    if n:
                        t = t + n * pw[n - 1][:, k]
                    f1.append(t)
                for k in range(3):
                    f = [f0[0], f0[1], f0[2]]
                    f[k] = f1[k]
                    out[1 + k, :, off + i] += e * f[0] * f[1] * f[2] * norm[i]
                if deriv < 2:
                    continue
                f2 = []
                for k in range(3):
                    n = ex[k]
                    t = -2 * alpha * (2 * n + 1) * pw[n][:, k] + 4 * alpha ** 2 * pw[n + 2][:, k]
                    if n > 1:
                        t = t + n * (n - 1) * pw[n - 2][:, k]
                    f2.append(t)
                for slot, (k1, k2) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
                    f = [f0[0], f0[1], f0[2]]
                    if k1 == k2:
                        f[k1] = f2[k1]
                    else:
                        f[k1], f[k2] = f1[k1], f1[k2]
                    out[4 + slot, :, off + i] += e * f[0] * f[1] * f[2] * norm[i]
    if basis.is_identity:
        return out
    return out @ basis.c2p


# ---------------------------------------------------------------------------- XC driver

class XC:
    """Exchange-correlation part of a Kohn-Sham calculation for one geometry. The grid is worked through in
    batches, several at a time; their contributions are added in order, so that the result does not depend on
    the number of threads."""

    def __init__(self, functional: str, molecule, basis, grid=None, batch: int = 2000, *,
                 native: bool | None = None):
        self.name, (self.terms, self.exact_exchange) = lookup(functional)
        self.gga = any(g for _, _, g in self.terms)
        self.molecule, self.basis = molecule, basis
        self._lib = compiled(native)
        self._weights = None if self._lib is None else self._lib.term_weights(self.terms)
        self.grid = grid if isinstance(grid, Grid) else Grid(molecule, 3 if grid is None else grid,
                                                             native=native)
        self.batch = batch
        self._cache = {}
        deriv = 1 if self.gga else 0
        n = len(self.grid) * basis.nbf * (4 if self.gga else 1) * 8
        self._keep = n < 1.5e9
        self._deriv = deriv

    def _ao(self, i, deriv=None):
        deriv = self._deriv if deriv is None else deriv
        key = (i, deriv)
        if key in self._cache:
            return self._cache[key]
        pts = self.grid.points[i:i + self.batch]
        ao = (ao_values if self._lib is None else self._lib.ao_values)(self.basis, pts, deriv)
        if self._keep and deriv == self._deriv:
            self._cache[key] = ao
        return ao

    def _batches(self, fn):
        """fn(first point) for all batches, in order, without the None of empty ones."""
        return [r for r in map_tasks(fn, range(0, len(self.grid), self.batch)) if r is not None]

    def _densities(self, ao, D):
        phi = ao[0]
        dphi = phi @ D
        rho = np.einsum("gm,gm->g", dphi, phi)
        grad = 2.0 * np.stack([np.einsum("gm,gm->g", a, dphi) for a in ao[1:4]], 1) if self.gga else None
        return rho, grad, dphi

    def _point_values(self, ra, rb, ga, gb, restricted):
        """f and derivatives at points; tiny densities are clamped."""
        if self.gga:
            saa = (ga * ga).sum(1)
            sbb = (gb * gb).sum(1)
            sab = (ga * gb).sum(1)
        else:
            saa = sab = sbb = np.zeros_like(ra)
        lowa, lowb = ra < RHO_MIN * 0.5, rb < RHO_MIN * 0.5
        ra = np.where(lowa, 1e-20, ra)
        rb = np.where(lowb, 1e-20, rb)
        saa = np.where(lowa, 0.0, saa)
        sbb = np.where(lowb, 0.0, sbb)
        sab = np.where(lowa | lowb, 0.0, sab)
        return evaluate(self.terms, ra, rb, saa, sab, sbb, restricted, True)

    def _selected(self, i, ao, Da, Db, restricted):
        """Densities of a batch at the points where there is any: (points, ao, weights, (rho, gradient,
        D phi) of each spin), or None."""
        a = self._densities(ao, Da)
        b = a if restricted else self._densities(ao, Db)
        keep = (a[0] + b[0]) > RHO_MIN
        if not keep.any():
            return None
        w = self.grid.weights[i:i + self.batch]
        if not keep.all():
            ao, w = ao[:, keep], w[keep]
            a = [None if x is None else x[keep] for x in a]
            b = a if restricted else [None if x is None else x[keep] for x in b]
        return keep, ao, w, a, b

    @staticmethod
    def _slopes(w, d, spin, ga, gb):
        """w df/d(grad rho) of one spin, shape (points, 3)."""
        own, other = (ga, gb) if spin == 0 else (gb, ga)
        vs = d[2] if spin == 0 else d[4]
        return w[:, None] * ((2.0 * vs)[:, None] * own + d[3][:, None] * other)

    def compute(self, Da, Db):
        """E_xc and the potential matrices V_alpha, V_beta."""
        restricted = Da is Db
        if self._weights is not None:
            return self._lib.xc(self.basis, self.grid, self._weights, Da, Db, restricted)

        def part(i):
            found = self._selected(i, self._ao(i), Da, Db, restricted)
            if found is None:
                return None
            _, ao, w, (ra, ga, _), (rb, gb, _) = found
            f, d = self._point_values(ra, rb, ga, gb, restricted)
            vs = []
            for spin in range(1 if restricted else 2):
                x = (0.5 * w * d[spin])[:, None] * ao[0]
                if self.gga:
                    vec = self._slopes(w, d, spin, ga, gb)
                    for k in range(3):
                        x += vec[:, k, None] * ao[1 + k]
                m = ao[0].T @ x
                vs.append(m + m.T)
            return float((w * f).sum()), vs
        n = self.basis.nbf
        va = np.zeros((n, n))
        vb = va if restricted else np.zeros((n, n))
        exc = 0.0
        for e, vs in self._batches(part):
            exc += e
            for v, x in zip((va, vb), vs):
                v += x
        return exc, va, vb

    def gradient(self, Da, Db) -> np.ndarray:
        """Derivative of E_xc with respect to the nuclei: the basis functions and the grid
        points move with their atoms, and the Becke partition weights change. This is the
        exact derivative of the grid energy, so it matches finite differences."""
        restricted = Da is Db or np.array_equal(Da, Db)
        if self._weights is not None:
            return self._lib.xc_gradient(self.basis, self.grid, self._weights, Da, Db, restricted)
        nat = self.molecule.natom
        ao_atom = self.basis.ao_atom
        slots = ((0, 1, 2), (1, 3, 4), (2, 4, 5))                # second derivative (k, j) -> place

        def part(i):
            found = self._selected(i, self._ao(i, 2 if self.gga else 1), Da, Db, restricted)
            if found is None:
                return None
            keep, ao, w, a, b = found
            (ra, ga, pa), (rb, gb, pb) = a, b
            f, d = self._point_values(ra, rb, ga, gb, restricted)
            own = self.grid.atom[i:i + self.batch][keep]
            g = np.zeros((nat, 3))
            for spin in range(1 if restricted else 2):
                D, dphi = (Da, pa) if spin == 0 else (Db, pb)
                # d(w f)/dR_k = sum_m T_k[point, m]: with v = w df/d(rho), u = w df/d(grad rho),
                # T_k = (d_k phi) (v D phi + sum_j u_j d_j phi D) + (sum_j u_j d_k d_j phi) (D phi)
                right = (w * d[spin])[:, None] * dphi
                if self.gga:
                    vec = self._slopes(w, d, spin, ga, gb)
                    right += sum(vec[:, j, None] * ao[1 + j] for j in range(3)) @ D
                scale = 4.0 if restricted else 2.0
                for k in range(3):
                    t = ao[1 + k] * right
                    if self.gga:
                        t += sum(vec[:, j, None] * ao[4 + slots[k][j]] for j in range(3)) * dphi
                    # the functions move with their atoms, and the points with theirs
                    g[:, k] -= scale * np.bincount(ao_atom, t.sum(0), nat)
                    g[:, k] += scale * np.bincount(own, t.sum(1), nat)
            # the partition weights change when the atoms move
            at = (self.grid.points[i:i + self.batch][keep], own, self.grid.raw_weights[i:i + self.batch][keep],
                  self.grid.coords)
            _, dw = becke_weight_derivatives(*at, self.grid.numbers) if self._lib is None else \
                self._lib.becke(*at, True)
            return g + np.einsum("gak,g->ak", dw, f)
        return sum(self._batches(part), np.zeros((nat, 3)))
