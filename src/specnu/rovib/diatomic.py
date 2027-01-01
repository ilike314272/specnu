"""Rovibrational levels, line lists and spectroscopic constants of a diatomic molecule in one
electronic state (or two, for a band system), from its potential-energy curve.

Python use, with the units of specnu.rovib.units (cm-1, angstrom, u, debye):

    from specnu.rovib import Diatomic, Morse
    co = Diatomic(Morse.from_constants(2169.81, 13.29, 1.1283, mu=6.8562), "12C", "16O",
                  dipole=[0.11, -3.6])              # mu(r) = 0.11 - 3.6 (r - re) D
    lv = co.levels(jmax=40, vmax=3)                  # E(v, J) from the minimum of the curve
    lines = co.lines(lv, temperature=296)            # fundamental, overtones, pure rotation
    fit = dunham_fit(lv, 3, 2)                       # Y_kl with covariance

The levels are found in a sinc DVR (specnu.rovib.radial); `method="numerov"` repeats each level with
the Numerov-Cooley integrator as an independent check. Line strengths are those of a 1Sigma-1Sigma
transition, S = |<v' J'|mu|v'' J''>|^2 times the Honl-London factor (J'' + 1 for R lines, J'' for
P lines), summed over M; Einstein A and intensities follow from them. The wavefunctions depend on J,
so Herman-Wallis effects are included.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import numerov, radial, units
from .potentials import Potential


def dipole_function(dipole, re: float):
    """A callable mu(r) in debye: a callable is used as it is, a sequence of numbers is a polynomial
    in (r - re), [mu0, mu1, mu2, ...] in D, D/A, D/A^2, ..., and None is a constant 1 D."""
    if dipole is None:
        return lambda r: np.ones_like(np.asarray(r, float))
    if callable(dipole):
        return dipole
    c = np.atleast_1d(np.asarray(dipole, float))
    return lambda r: np.polynomial.polynomial.polyval(np.asarray(r, float) - re, c)


@dataclass
class Lines:
    """A line list: columns of equal length. Energies and wavenumbers in cm-1, S in D^2 (summed over
    M, without nuclear spin), A in s-1, intensity in cm/molecule."""
    nu: np.ndarray
    S: np.ndarray
    A: np.ndarray
    intensity: np.ndarray
    v_upper: np.ndarray
    J_upper: np.ndarray
    v_lower: np.ndarray
    J_lower: np.ndarray
    E_lower: np.ndarray
    Q: float

    def __len__(self):
        return len(self.nu)

    def band(self, v_upper: int, v_lower: int) -> "Lines":
        keep = (self.v_upper == v_upper) & (self.v_lower == v_lower)
        return Lines(**{k: (getattr(self, k)[keep] if k != "Q" else self.Q) for k in self.__dataclass_fields__})


class Diatomic:
    """A diatomic molecule in one electronic state: a potential, two atoms and a dipole function."""

    def __init__(self, potential: Potential, atom1="H", atom2="H", *, mu: float | None = None,
                 dipole=None, window: tuple[float, float] | None = None):
        self.potential = potential
        self.mu = float(mu) if mu is not None else units.reduced_mass(atom1, atom2)
        if not self.mu > 0:
            raise ValueError("The reduced mass must be greater than 0 u.")
        self.K = units.F / self.mu
        self.dipole = dipole_function(dipole, potential.re)
        self.window = window or (0.05 * potential.re, 12.0 * potential.re)

    @property
    def Be(self) -> float:
        return units.rotational_constant(self.mu, self.potential.re)

    def levels(self, jmax: int, vmax: int | None = None, *, density: float = radial.DENSITY,
               grid: radial.Grid | None = None) -> radial.RadialLevels:
        """E(v, J) for J = 0..jmax and v = 0..vmax (all bound levels if vmax is None), counted from
        the minimum of the potential: subtract `potential.minimum` if it is not 0."""
        return radial.solve(self.potential, self.K, jmax, vmax, window=self.window, grid=grid,
                            density=density, hint=self.potential.re)

    def numerov(self, v: int, J: int, guess: float, *, step: float | None = None, tol: float = 1e-10):
        """(E, r, chi) of one level by Numerov-Cooley on a uniform grid with this step (A)."""
        g = radial.choose_grid(self.potential, self.K, guess + 5 * abs(guess - self.potential.minimum) + 1,
                               self.window, 0.25, self.potential.re)
        step = step or g.dx / 20
        r = np.arange(g.x0, g.x0 + g.dx * (g.n - 1) + step / 2, step)
        E, chi = numerov.level(r, self.potential, self.K, J, v, guess, tol=tol)
        return E, r, chi

    def moments(self, lower: radial.RadialLevels, J_lower: int, upper: radial.RadialLevels,
                J_upper: int) -> np.ndarray:
        """Transition dipoles <v'' J''|mu|v' J'> in D, shape (n_lower, n_upper)."""
        return radial.moments(lower, J_lower, upper, J_upper, self.dipole)

    def lines(self, lv: radial.RadialLevels, temperature: float = 296.0, *, upper=None,
              upper_levels: radial.RadialLevels | None = None, origin: float = 0.0,
              spin=(1.0, 1.0), cutoff: float = 0.0) -> Lines:
        """Absorption lines of a 1Sigma state (or from it to `upper`, another Diatomic with
        `upper_levels` and the electronic origin `origin`).

        The intensity in cm/molecule is 8 pi^3/(3 h c) nu S g exp(-E''/kT) (1 - exp(-nu/kT)) / Q,
        with Q = sum g (2J+1) exp(-E/kT) over the lower levels, energies from the lowest level, and
        g = spin[J % 2] the nuclear-spin weights of even and odd J. For a band to another state, the
        dipole function of this (lower) Diatomic is used as the electronic transition moment; `upper`
        only names the other state, whose levels come in `upper_levels`.
        """
        up_lv = lv if upper_levels is None else upper_levels
        same = upper_levels is None
        E0 = min(float(e.min()) for e in lv.energy if len(e))
        kt = temperature / units.C2      # cm-1
        g = np.array([spin[J % 2] for J in range(lv.jmax + 1)], float)
        Q = float(sum(g[J] * (2 * J + 1) * np.exp(-(e - E0) / kt).sum() for J, e in enumerate(lv.energy)))
        cols = {k: [] for k in ("nu", "S", "vu", "Ju", "vl", "Jl", "El")}
        for Jl in range(lv.jmax + 1):
            for Ju in (Jl - 1, Jl + 1):
                if Ju < 0 or Ju > up_lv.jmax:
                    continue
                el, eu = lv.energy[Jl], up_lv.energy[Ju]
                if not len(el) or not len(eu):
                    continue
                if same:
                    M = self.moments(lv, Jl, up_lv, Ju)
                else:
                    M = radial.moments(lv, Jl, up_lv, Ju, self.dipole)
                S = max(Jl, Ju) * M * M
                nu = origin + eu[None, :] - el[:, None]
                i, j = np.nonzero(nu > 0)
                for k, val in (("nu", nu[i, j]), ("S", S[i, j]), ("vu", j), ("Ju", np.full(len(i), Ju)),
                               ("vl", i), ("Jl", np.full(len(i), Jl)), ("El", el[i] - E0)):
                    cols[k].append(val)
        c = {k: np.concatenate(v) if v else np.empty(0) for k, v in cols.items()}
        nu, S, Jl = c["nu"], c["S"], c["Jl"].astype(int)
        A = units.einstein_a(nu, S, c["Ju"])
        w = g[Jl] if len(Jl) else np.empty(0)
        inten = units.LINE_STRENGTH * nu * S * w * np.exp(-c["El"] / kt) * -np.expm1(-nu / kt) / Q
        keep = inten > cutoff * inten.max(initial=0.0)
        order = np.argsort(nu[keep], kind="stable")
        pick = np.flatnonzero(keep)[order]
        return Lines(nu[pick], S[pick], A[pick], inten[pick], c["vu"][pick].astype(int),
                     c["Ju"][pick].astype(int), c["vl"][pick].astype(int), Jl[pick], c["El"][pick], Q)


def partition_function(lv: radial.RadialLevels, temperature: float, spin=(1.0, 1.0)) -> float:
    """Q(T) = sum g (2J+1) exp(-c2 E / T), E from the lowest level (the ExoMol convention with
    g = spin[J % 2])."""
    E0 = min(float(e.min()) for e in lv.energy if len(e))
    return float(sum(spin[J % 2] * (2 * J + 1) * np.exp(-units.C2 * (e - E0) / temperature).sum()
                     for J, e in enumerate(lv.energy)))


@dataclass
class DunhamFit:
    """Y_kl of E(v, J) = sum Y_kl (v + 1/2)^k [J(J+1)]^l."""
    Y: dict                 # (k, l) -> value
    sigma: dict             # (k, l) -> standard error from the covariance
    covariance: np.ndarray
    terms: list             # (k, l) in the order of `covariance`
    rms: float

    def __getitem__(self, kl):
        return self.Y[kl]


def dunham_fit(lv: radial.RadialLevels, kmax: int = 3, lmax: int = 2, *, vmax: int | None = None,
               jmax: int | None = None, offset: float = 0.0) -> DunhamFit:
    """Linear least squares of the levels (from the minimum, minus `offset`) to Dunham's expansion.

    Y_10 ~ we, Y_20 ~ -wexe, Y_01 ~ Be, Y_11 ~ -alpha_e, Y_02 ~ -D_e. The covariance is
    s^2 (X^T X)^-1 with s^2 the residual variance (the levels have no measurement errors: it
    measures how well the truncated expansion describes them).
    """
    rows = lv.table()
    if vmax is not None:
        rows = rows[rows[:, 0] <= vmax]
    if jmax is not None:
        rows = rows[rows[:, 1] <= jmax]
    terms = [(k, l) for k in range(kmax + 1) for l in range(lmax + 1)]
    x = rows[:, 0] + 0.5
    y = rows[:, 1] * (rows[:, 1] + 1.0)
    X = np.column_stack([x ** k * y ** l for k, l in terms])
    if len(rows) <= len(terms):
        raise ValueError(f"The Dunham fit needs more than {len(terms)} levels; it has {len(rows)}.")
    scale = np.abs(X).max(0)
    coef, *_ = np.linalg.lstsq(X / scale, rows[:, 2] - offset, rcond=None)
    coef = coef / scale
    resid = rows[:, 2] - offset - X @ coef
    dof = max(len(rows) - len(terms), 1)
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    Y = {t: float(c) for t, c in zip(terms, coef)}
    sig = {t: float(math.sqrt(max(cov[i, i], 0.0))) for i, t in enumerate(terms)}
    return DunhamFit(Y, sig, cov, terms, float(math.sqrt(s2)))


def band_constants(lv: radial.RadialLevels, v: int, order: int = 3, jmax: int | None = None) -> dict:
    """G_v (the J = 0 term from the fit), B_v, D_v, H_v ... of one vibrational level from a fit of
    E(v, J) to G + B x - D x^2 + H x^3 + L x^4, x = J(J+1)."""
    J = np.array([j for j in range(lv.jmax + 1) if len(lv.energy[j]) > v and (jmax is None or j <= jmax)])
    E = np.array([lv.energy[j][v] for j in J])
    x = J * (J + 1.0)
    if len(J) <= order + 1:
        raise ValueError(f"v = {v} has too few J levels for a fit of order {order}.")
    X = np.column_stack([x ** k for k in range(order + 1)])
    s = np.abs(X).max(0)
    c, *_ = np.linalg.lstsq(X / s, E, rcond=None)
    c = c / s
    names, signs = ["G", "B", "D", "H", "L", "M"], [1, 1, -1, 1, 1, 1]
    return {n: float(sign * c[k]) for k, (n, sign) in enumerate(zip(names[:order + 1], signs))}


def herman_wallis(lines: Lines, v_upper: int, v_lower: int, M0: float | None = None):
    """(C, D, M0^2) of |M(m)|^2 / M0^2 = (1 + C m + D m^2)^2 fitted to one band, m = -J'' (P) and
    J'' + 1 (R). M(m)^2 = S / HL with the Honl-London factor HL = |m|."""
    b = lines.band(v_upper, v_lower)
    m = np.where(b.J_upper > b.J_lower, b.J_lower + 1, -b.J_lower).astype(float)
    M2 = b.S / np.abs(m)
    f = np.sqrt(M2)
    X = np.column_stack([np.ones_like(m), m, m * m])
    c, *_ = np.linalg.lstsq(X, f, rcond=None)
    return c[1] / c[0], c[2] / c[0], c[0] ** 2
