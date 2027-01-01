"""specnu models built on the variational rovibrational solvers.

Diatomic models ("diatomic-morse", "diatomic-dunham", "diatomic-spf", "diatomic-emo",
"diatomic-lj", and grid models made by grid_model()) solve the radial equation of every J in the
reduced distance x = r/re,

    H = Be [-d^2/dx^2 + J(J+1)/x^2] + V(x),

so that every constant with the dimension of an energy is an energy (Be, we, De, ...). They follow the
units of the session, can be fitted, and the Hamiltonian is unit-free: changing cm-1 to MHz scales all
energies alike. Dimensionless shape parameters (the beta_i of the extended Morse form) have the kind
"parameter": they are not scaled when the units change, and the fit can vary them.

A Levels object holds one block per J with the levels v = 0..v max that are bound in the grid. The
labels are (v, J); v is the energy order within J, which is exact for one potential. The eigenvectors
stored in a block are the identity (the levels are their own basis) followed by rows that carry the
constants and J max, scaled by 2^-600 so that they add nothing to overlaps. strengths() and
derivatives() read them back and take the wavefunctions from a cache, recomputing them if needed,
so a Levels object is self-contained even after the disk cache.

Line strengths: S = max(J', J'') |<v' J'|mu(x)|v'' J''>|^2 for Delta J = +-1 (1Sigma-1Sigma, the
Honl-London factors J''+1 for R and J'' for P lines). mu(x) = mu_a + mu1 xi + mu2 xi^2 + mu3 xi^3 with
xi = x - 1 = (r - re)/re of the lower state; mu_a is the dipole of the session, mu1..mu3 are dipole
constants of the ground state. In the rotational mode one potential gives the pure rotation, the
fundamental, the overtone and the hot bands together; in the electronic mode the ground and the
excited state are two potentials and the transition dipole is mu(x) (Franck-Condon factors times the
Honl-London factors when only mu_a is set).

Derivatives for the fit are Hellmann-Feynman: dE/dc = <dV/dc> + [c is Be] (E - <V>)/Be, with dV/dc
taken on the grid by central differences. They are exact for the discretised problem.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict

import numpy as np

from ..core.simulate import SimulationError
from ..core.types import Levels
from ..models.base import Constant
from . import radial, units
from .potentials import Grid as GridPotential

_TINY = 2.0 ** -600     # exact scaling by a power of two
_WINDOW = (0.08, 10.0)


def pack(n: int, values) -> np.ndarray:
    """The identity of size n with the numbers `values` appended as extra rows (scaled)."""
    v = np.asarray(values, float)
    out = np.zeros((n + len(v), n))
    out[:n] = np.eye(n)
    out[n:] = (v * _TINY)[:, None]
    return out


def unpack(levels: Levels, count: int) -> np.ndarray:
    """The `count` numbers that pack() stored in the first non-empty block of `levels`."""
    for vec in levels.vectors:
        if vec.shape[1]:
            return vec[-count:, 0] / _TINY
    raise SimulationError("These levels are empty.")


class _Cache:
    """A small least-recently-used cache of solutions, shared by the threads of the app."""

    def __init__(self, size=24):
        self.size, self.data, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        value = make()
        with self.lock:
            self.data[key] = value
            while len(self.data) > self.size:
                self.data.popitem(last=False)
        return value


class _Solution:
    def __init__(self, levels: radial.RadialLevels, potential, Be: float):
        self.levels, self.V, self.Be = levels, potential, Be
        self._derivatives = None


class DiatomicModel:
    """Base of the diatomic models. A subclass sets `constants` (with "Be" first, the energy-valued
    potential constants, then "v max" and the dipole constants "mu1".."mu3") and `potential(c)`,
    which returns V(x) as a vectorised callable of the reduced distance."""

    name = "diatomic"
    title = "Diatomic"
    qn_names = ("v", "J")
    exact_labels = True
    spin_classes = ("even J", "odd J")
    constants: tuple = ()
    window = _WINDOW

    def __init__(self):
        names = [c.name for c in self.constants]
        self._be, self._vmax = names.index("Be"), names.index("v max")
        self._mu = [names.index(f"mu{k}") for k in (1, 2, 3)]
        self._cache = _Cache()

    # ---- the potential --------------------------------------------------------------------
    def potential(self, c: np.ndarray):
        raise NotImplementedError

    def check(self, c: np.ndarray) -> None:
        if not (np.isfinite(c).all()):
            raise SimulationError("Every constant must be a finite number.")
        if not c[self._be] > 0:
            raise SimulationError("Be must be greater than 0.")

    # ---- solving ---------------------------------------------------------------------------
    def _solution(self, c: np.ndarray, jmax: int) -> _Solution:
        c = np.asarray(c, float)
        key = (c.tobytes(), int(jmax))

        def make():
            self.check(c)
            V = self.potential(c)
            try:
                lv = radial.solve(V, float(c[self._be]), int(jmax), int(round(c[self._vmax])),
                                  window=self.window, hint=1.0)
            except radial.RadialError as e:
                raise SimulationError(str(e)) from None
            return _Solution(lv, V, float(c[self._be]))
        return self._cache.get(key, make)

    def _from_levels(self, levels: Levels) -> tuple[_Solution, np.ndarray]:
        n = len(self.constants)
        stored = unpack(levels, n + 1)
        c, jmax = stored[:n], int(round(stored[n]))
        return self._solution(c, jmax), c

    def levels(self, constants, jmax: int) -> Levels:
        c = np.asarray(constants, float)
        sol = self._solution(c, jmax)
        extra = np.concatenate([c, [int(jmax)]])
        J, qn, energy, vectors, offset = [], [], [], [], [0]
        for j, e in enumerate(sol.levels.energy):
            if not len(e):
                continue
            n = len(e)
            J.append(np.full(n, j))
            qn.append(np.column_stack([np.arange(n), np.full(n, j)]))
            energy.append(e)
            vectors.append(pack(n, extra))
            offset.append(offset[-1] + n)
        return Levels(np.concatenate(J).astype(np.int32), np.concatenate(qn).astype(np.int32),
                      np.concatenate(energy), np.array(offset, np.int64), tuple(vectors))

    # ---- transitions ---------------------------------------------------------------------------
    @staticmethod
    def _block_j(levels: Levels) -> np.ndarray:
        return levels.J[levels.offset[:-1]]

    def block_pairs(self, lower, upper):
        jl, ju = self._block_j(lower), self._block_j(upper)
        return [(a, b) for a in range(len(jl)) for b in np.flatnonzero(np.abs(ju - jl[a]) == 1).tolist()]

    def dipole(self, mu, ground, excited):
        """(mu_a, mu1, mu2, mu3): the session's dipole along the axis and the derivatives of the
        dipole function of the ground state."""
        g = np.asarray(ground, float)
        return (float(mu[0]), *(float(g[k]) for k in self._mu))

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        lo, c_lo = self._from_levels(lower)
        up, c_up = (lo, c_lo) if upper is lower else self._from_levels(upper)
        Jl, Ju = int(self._block_j(lower)[b_lo]), int(self._block_j(upper)[b_up])
        coef = np.asarray(dipole[:4], float) if len(dipole) >= 4 else np.array([dipole[0], 0, 0, 0.0])
        mu = lambda x: np.polynomial.polynomial.polyval(np.asarray(x) - 1.0, coef)
        scale = 1.0 if up is lo else math.sqrt(up.Be / lo.Be)
        M = radial.moments(lo.levels, Jl, up.levels, Ju, mu, scale)
        return max(Jl, Ju) * M * M

    # ---- fitting --------------------------------------------------------------------------------
    def derivatives(self, levels, index):
        sol, c = self._from_levels(levels)
        if sol._derivatives is None:
            sol._derivatives = self._hellmann_feynman(sol, c)
        table = sol._derivatives
        index = np.asarray(index)
        J, v = levels.J[index], levels.qn[index, 0]
        return np.array([table[j][k] for j, k in zip(J.tolist(), v.tolist())]).reshape(len(index), -1)

    def _hellmann_feynman(self, sol, c):
        """[J][v] -> dE/dc for every constant."""
        lv = sol.levels
        x = lv.grid.x
        vx = np.asarray(sol.V(x), float)
        dV = np.zeros((len(self.constants), len(x)))
        for k, q in enumerate(self.constants):
            if q.kind not in ("energy", "parameter"):
                continue
            h = 1e-6 * max(abs(c[k]), 1e-3)
            cp, cm = c.copy(), c.copy()
            cp[k] += h
            cm[k] -= h
            try:
                dV[k] = (np.asarray(self.potential(cp)(x), float) - np.asarray(self.potential(cm)(x), float)) / (2 * h)
            except (SimulationError, ValueError, ZeroDivisionError):
                dV[k] = np.nan
        out = []
        for J, u in enumerate(lv.vectors):
            w = u * u                                     # (points, levels)
            d = (dV @ w).T                                 # (levels, constants)
            ev = vx @ w
            d[:, self._be] += (lv.energy[J] - ev) / sol.Be
            out.append(d)
        return out

    def spin_class(self, levels):
        return (levels.J % 2).astype(int)

    def format_qn(self, qn):
        return f"v={int(qn[0])},J={int(qn[1])}"


def _dipole_constants():
    return (Constant("mu1", 3.5, "Dipole derivative d mu/d xi in D, xi = (r - re)/re. It drives the "
                                  "fundamental; mu_a of the session is the dipole at re.", kind="dipole"),
            Constant("mu2", 0.0, "Second-order dipole coefficient in D, times xi^2", kind="dipole"),
            Constant("mu3", 0.0, "Third-order dipole coefficient in D, times xi^3", kind="dipole"))


_VMAX = Constant("v max", 3, "Highest vibrational level calculated (levels above the dissociation "
                             "limit or the top of the potential are left out)", kind="count", lo=0, hi=80)


class DiatomicMorse(DiatomicModel):
    """V = De (1 - exp(-b (x - 1)))^2 with De = we^2/(4 wexe) and b = a re = sqrt(wexe/Be)."""
    name = "diatomic-morse"
    title = "Diatomic, Morse potential (variational)"
    constants = (
        Constant("Be", 1.9313, "Equilibrium rotational constant F/(mu re^2)"),
        Constant("we", 2169.81, "Harmonic wavenumber of the Morse potential"),
        Constant("wexe", 13.29, "Anharmonicity of the Morse potential; De = we^2/(4 wexe)"),
        _VMAX, *_dipole_constants())

    def check(self, c):
        super().check(c)
        if not (c[1] > 0 and c[2] > 0):
            raise SimulationError("we and wexe must be greater than 0.")

    def potential(self, c):
        Be, we, wexe = float(c[0]), float(c[1]), float(c[2])
        De, b = we * we / (4 * wexe), math.sqrt(wexe / Be)

        def V(x):
            e = 1.0 - np.exp(-b * (np.asarray(x, float) - 1.0))
            return De * e * e
        return V


class _Series(DiatomicModel):
    """V = sum_k c_k u^k, k = 2..6, with u = u(x) vanishing at x = 1."""
    variable = None

    def potential(self, c):
        coef = np.concatenate([[0.0, 0.0], np.asarray(c[1:6], float)])
        u = self.variable

        def V(x):
            return np.polynomial.polynomial.polyval(u(np.asarray(x, float)), coef)
        return V

    def check(self, c):
        super().check(c)
        if not c[1] > 0:
            raise SimulationError("c2 (a0) must be greater than 0.")


def _series_constants(variable):
    # a0 xi^2 (1 + a1 xi + ...) of the Morse curve of CO: c_k = a0 a_(k-2)
    Be, we, wexe = 1.9313, 2169.81, 13.29
    De, b = we * we / (4 * wexe), math.sqrt(wexe / Be)
    if variable == "xi":
        taylor = [b ** 2, -b ** 3, 7 / 12 * b ** 4, -1 / 4 * b ** 5, 31 / 360 * b ** 6]
    else:       # eta = 1 - 1/x, x = 1/(1 - eta): expand the Morse curve in eta numerically
        eta = np.linspace(-0.05, 0.05, 41)
        x = 1.0 / (1.0 - eta)
        v = (1.0 - np.exp(-b * (x - 1.0))) ** 2
        taylor = np.polynomial.polynomial.polyfit(eta, v, 6)[2:7]
    c = [De * t for t in taylor]
    sym = "xi" if variable == "xi" else "eta"
    return (Constant("Be", Be, "Equilibrium rotational constant F/(mu re^2)"),
            Constant("c2", round(c[0], 2), f"Coefficient of {sym}^2 (a0 = we^2/(4 Be) for Dunham)"),
            Constant("c3", round(c[1], 2), f"Coefficient of {sym}^3 (a0 a1)"),
            Constant("c4", round(c[2], 2), f"Coefficient of {sym}^4 (a0 a2)"),
            Constant("c5", round(c[3], 2), f"Coefficient of {sym}^5 (a0 a3)"),
            Constant("c6", round(c[4], 2), f"Coefficient of {sym}^6 (a0 a4)"),
            _VMAX, *_dipole_constants())


class DiatomicDunham(_Series):
    """V = c2 xi^2 + ... + c6 xi^6, xi = x - 1 = (r - re)/re."""
    name = "diatomic-dunham"
    title = "Diatomic, Dunham potential expansion (variational)"
    constants = _series_constants("xi")
    variable = staticmethod(lambda x: x - 1.0)


class DiatomicSPF(_Series):
    """V = c2 eta^2 + ... + c6 eta^6, eta = 1 - 1/x = (r - re)/r (Simons-Parr-Finlan)."""
    name = "diatomic-spf"
    title = "Diatomic, Simons-Parr-Finlan expansion (variational)"
    constants = _series_constants("eta")
    variable = staticmethod(lambda x: 1.0 - 1.0 / x)


class DiatomicEMO(DiatomicModel):
    """V = De (1 - exp(-beta(z) (x - 1)))^2, beta(z) = b0 + b1 z + b2 z^2, z = (x^q - 1)/(x^q + 1)."""
    name = "diatomic-emo"
    title = "Diatomic, extended Morse potential (variational)"
    constants = (
        Constant("Be", 1.9313, "Equilibrium rotational constant F/(mu re^2)"),
        Constant("De", 88566.0, "Depth of the potential (dissociation energy from the minimum)"),
        Constant("b0", 2.6233, "beta_0 re, dimensionless (Morse: a re)", kind="parameter", lo=1e-6, hi=100),
        Constant("b1", 0.0, "beta_1 re, dimensionless", kind="parameter", lo=-100, hi=100),
        Constant("b2", 0.0, "beta_2 re, dimensionless", kind="parameter", lo=-100, hi=100),
        Constant("q", 3, "Power q in z = (r^q - re^q)/(r^q + re^q)", kind="count", lo=1, hi=8),
        _VMAX, *_dipole_constants())

    def check(self, c):
        super().check(c)
        if not (c[1] > 0 and c[2] > 0):
            raise SimulationError("De and b0 must be greater than 0.")

    def potential(self, c):
        De, beta, q = float(c[1]), np.asarray(c[2:5], float), int(round(c[5]))

        def V(x):
            x = np.asarray(x, float)
            z = (x ** q - 1.0) / (x ** q + 1.0)
            e = 1.0 - np.exp(-np.polynomial.polynomial.polyval(z, beta) * (x - 1.0))
            return De * e * e
        return V


class DiatomicLJ(DiatomicModel):
    """V = eps [x^-12 - 2 x^-6] + eps (Lennard-Jones, counted from its minimum)."""
    name = "diatomic-lj"
    title = "Diatomic, Lennard-Jones potential (variational)"
    constants = (
        Constant("Be", 0.0597, "Equilibrium rotational constant F/(mu re^2)"),
        Constant("eps", 99.5, "Well depth epsilon"),
        Constant("v max", 2, "Highest vibrational level calculated", kind="count", lo=0, hi=80),
        *_dipole_constants())

    def check(self, c):
        super().check(c)
        if not c[1] > 0:
            raise SimulationError("eps must be greater than 0.")

    def potential(self, c):
        eps = float(c[1])

        def V(x):
            s6 = np.asarray(x, float) ** -6.0
            return eps * (s6 * s6 - 2.0 * s6 + 1.0)
        return V


class DiatomicGrid(DiatomicModel):
    """A potential given as points, in the reduced distance of its minimum. Made by grid_model()."""

    def __init__(self, name, title, curve: GridPotential, Be: float):
        self.name, self.title, self.curve = name, title, curve
        self.constants = (
            Constant("Be", Be, "Equilibrium rotational constant F/(mu re^2); changing it changes "
                               "the reduced mass"),
            Constant("cm-1", 1.0, "Value of 1 cm-1 in the units of the session. It follows the "
                                  "units by itself; do not fit it."),
            _VMAX, *_dipole_constants())
        super().__init__()

    def potential(self, c):
        unit, curve, re, vmin = float(c[1]), self.curve, self.curve.re, self.curve.minimum
        return lambda x: unit * (curve(np.asarray(x, float) * re) - vmin)


def grid_model(name: str, r, V, atom1="H", atom2="H", *, mu: float | None = None,
               asymptote: float | None = None, title: str | None = None) -> DiatomicGrid:
    """A model for a potential curve given as points: r in angstrom, V in cm-1. Register it with
    specnu.models.register_model to use it in the app. Energies count from the minimum."""
    curve = GridPotential(r, V, asymptote)
    m = float(mu) if mu is not None else units.reduced_mass(atom1, atom2)
    return DiatomicGrid(name, title or f"Diatomic, potential from points ({name})", curve,
                        units.rotational_constant(m, curve.re))


def morse_constants(De: float, a: float, re: float, atom1="H", atom2="H", *, mu=None) -> dict:
    """Constants of the model "diatomic-morse" (Be, we, wexe) for a Morse curve De (cm-1), a (1/A),
    re (A) and an isotopologue. Use it to go from one isotopologue to another."""
    m = float(mu) if mu is not None else units.reduced_mass(atom1, atom2)
    Be = units.rotational_constant(m, re)
    return {"Be": Be, "we": 2 * a * math.sqrt(units.F * De / m), "wexe": a * a * units.F / m}


# ---------------------------------------------------------------------------------------------
# triatomic
# ---------------------------------------------------------------------------------------------

class _TriSolution:
    def __init__(self, tri, vib, blocks, c):
        self.tri, self.vib, self.blocks, self.c = tri, vib, blocks, c
        self.dV = None


class TriatomicPES:
    """A triatomic molecule A-B-C from the test surface MorseBendPES (Morse bonds, harmonic bend,
    stretch-stretch coupling) and a bond-dipole surface, solved variationally: J = 0 in valence
    coordinates on a sinc-DVR grid, J > 0 in the J = 0-contracted basis. See specnu.rovib.triatomic.

    The grid depends only on re, a, alpha_e and the grid sizes: r from re - 0.6/a to re + 1.0/a and
    alpha within 55 degrees of alpha_e (the defaults converge the lowest six J = 0 levels of the
    default surface to about 0.005 cm-1). Each J has one block with the levels of the lowest `bands`
    vibrational states (bands x (2J+1) levels); its stored vectors are the identity followed by the
    constants (see pack), so level tracking follows the energy order within J. Labels are J, Ka, Kc (from the energy order within
    each vibrational state) and v1, v2, v3 (largest overlap with harmonic products).

    Energy constants (De, k_bend, f_rr) follow the units of the session through the constant "cm-1",
    which the session scales with the units; the kinetic factor is in cm-1. The derivatives for the fit
    are Hellmann-Feynman in the contracted basis: exact for J = 0, and for J > 0 up to the truncation
    of the contraction. Line strengths come from d0 and d1, the bond dipole at re and its slope; the
    dipole components of the session are not used. Nuclear-spin classes (symmetric molecules in the
    bisector frame): exchange of the two end atoms gives +1 or -1 (for H2O: para and ortho, weights 1
    and 3).
    """
    name = "triatomic-pes"
    title = "Triatomic, variational from a potential surface"
    qn_names = ("J", "Ka", "Kc", "v1", "v2", "v3")
    exact_labels = True
    spin_classes = ("exchange +1", "exchange -1")
    constants = (
        Constant("cm-1", 1.0, "Value of 1 cm-1 in the units of the session. It follows the units by "
                              "itself; do not fit it."),
        Constant("De", 44000.0, "Morse depth of each bond"),
        Constant("k_bend", 35000.0, "Bending force constant, per rad^2: V = k/2 (alpha - alpha_e)^2"),
        Constant("f_rr", 0.0, "Stretch-stretch coupling f (r1 - re)(r2 - re), per A^2"),
        Constant("a", 2.2, "Morse parameter of the bonds in 1/A", kind="parameter", lo=0.1, hi=20),
        Constant("re", 0.9578, "Equilibrium bond length in A", kind="parameter", lo=0.3, hi=5),
        Constant("alpha_e", 104.48, "Equilibrium angle in degrees", kind="parameter", lo=30, hi=175),
        Constant("m_A", 1.00782503223, "Mass of end atom A in u", kind="parameter", lo=0.5, hi=300),
        Constant("m_B", 15.99491461957, "Mass of the central atom B in u", kind="parameter", lo=0.5, hi=300),
        Constant("m_C", 1.00782503223, "Mass of end atom C in u", kind="parameter", lo=0.5, hi=300),
        Constant("n_r", 12, "Grid points in each bond length", kind="count", lo=5, hi=40),
        Constant("n_alpha", 16, "Grid points in the angle", kind="count", lo=5, hi=60),
        Constant("states", 20, "J = 0 states in the contracted basis for J > 0", kind="count", lo=1, hi=400),
        Constant("bands", 6, "Vibrational states whose rotational levels are kept", kind="count", lo=1, hi=100),
        Constant("d0", -1.0, "Bond dipole at re, in D, along each bond from the central atom", kind="dipole"),
        Constant("d1", 0.5, "Slope of the bond dipole in D/A", kind="dipole"),
    )
    _ENERGY = (1, 2, 3)

    def __init__(self):
        self._cache = _Cache(8)
        self._vib = _Cache(8)

    def _surface(self, c):
        from . import triatomic as T
        unit = float(c[0])
        if not unit > 0:
            raise SimulationError("The constant cm-1 must be greater than 0.")
        if not (c[1] > 0 and c[2] > 0):
            raise SimulationError("De and k_bend must be greater than 0.")
        pes = T.MorseBendPES(De=c[1] / unit, a=float(c[4]), re=float(c[5]), alpha_e=math.radians(c[6]),
                             k=c[2] / unit, f=c[3] / unit)
        mol = T.Molecule(float(c[7]), float(c[8]), float(c[9]))
        return T.Triatomic(mol, pes, T.BondDipole(1.0, 0.0, float(c[5]))), unit

    def _grid(self, c):
        from . import triatomic as T
        a, re, ae = float(c[4]), float(c[5]), float(c[6])
        lo, hi = max(re - 0.6 / a, 0.05 * re), re + 1.0 / a
        alo, ahi = math.radians(max(ae - 55.0, 5.0)), math.radians(min(ae + 55.0, 175.0))
        return T.ValenceGrid.uniform((lo, hi), int(c[10]), (alo, ahi), int(c[11]))

    def _solution(self, c, jmax):
        c = np.asarray(c, float)
        if not np.isfinite(c).all():
            raise SimulationError("Every constant must be a finite number.")
        key = (c.tobytes(), int(jmax))

        def make():
            from . import triatomic as T
            tri, unit = self._surface(c)
            grid = self._grid(c)
            vkey = c[np.r_[0:13]].tobytes()
            try:
                vib = self._vib.get(vkey, lambda: tri.vibrations(grid, int(c[12])))
            except T.TriatomicError as e:
                raise SimulationError(str(e)) from None
            bands = min(int(c[13]), len(vib.energy))
            blocks = []
            for J in range(int(jmax) + 1):
                e, v, _ = tri.rotational_levels(vib, J)
                keep = bands * (2 * J + 1)
                blocks.append((e[:keep] * unit, v[:, :keep]))
            return _TriSolution(tri, vib, blocks, c)
        return self._cache.get(key, make)

    def _from_levels(self, levels):
        n = len(self.constants)
        stored = unpack(levels, n + 1)
        return self._solution(stored[:n], int(round(stored[n])))

    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        sol = self._solution(c, jmax)
        extra = np.concatenate([c, [int(jmax)]])
        nvib = len(sol.vib.energy)
        J, qn, energy, vectors, offset = [], [], [], [], [0]
        for j, (e, v) in enumerate(sol.blocks):
            n = len(e)
            J.append(np.full(n, j))
            qn.append(self._labels(sol, j, v, nvib))
            energy.append(e)
            # the identity (levels as their own basis, in energy order within J) plus the stored
            # constants: level tracking then follows the energy order, which is the adiabatic order
            # of each J block. The contracted eigenvectors themselves live in a basis that moves
            # with the constants and would not be comparable.
            vectors.append(pack(n, extra))
            offset.append(offset[-1] + n)
        return Levels(np.concatenate(J).astype(np.int32), np.concatenate(qn).astype(np.int32),
                      np.concatenate(energy), np.array(offset, np.int64), tuple(vectors))

    @staticmethod
    def _labels(sol, J, v, nvib):
        from . import rotor
        weights = (np.abs(v.reshape(nvib, 2 * J + 1, -1)) ** 2).sum(1)      # (nvib, levels)
        dominant = np.argmax(weights, axis=0)
        tau = rotor.tau_labels(J)
        out = np.zeros((v.shape[1], 6), int)
        out[:, 0] = J
        for i in np.unique(dominant):
            members = np.flatnonzero(dominant == i)          # in energy order
            vl = sol.vib.labels[i] if sol.vib.labels is not None else (-1, -1, -1)
            for n, m in enumerate(members):
                ka, kc = tau[n] if n < len(tau) else (-1, -(n - len(tau) + 1))
                out[m, 1:] = (ka, kc, *vl)
        # labels must be unique: mark repeats (strongly mixed states) with negative Kc
        seen = set()
        for m in range(len(out)):
            t = tuple(out[m])
            while t in seen:
                out[m, 2] -= 100
                t = tuple(out[m])
            seen.add(t)
        return out

    def block_pairs(self, lower, upper):
        jl, ju = lower.J[lower.offset[:-1]], upper.J[upper.offset[:-1]]
        return [(a, b) for a in range(len(jl))
                for b in np.flatnonzero((np.abs(ju - jl[a]) <= 1) & (ju + jl[a] > 0)).tolist()]

    def dipole(self, mu, ground, excited):
        g = np.asarray(ground, float)
        return (float(g[14]), float(g[15]))

    def _dipoles(self, lo, up, dipole):
        key = ("mu", id(up), float(dipole[0]), float(dipole[1]))
        store = lo.__dict__.setdefault("mus", {})
        if key not in store:
            from . import triatomic as T
            if up is not lo:
                g1, g2 = lo.vib.grid, up.vib.grid
                if not (np.array_equal(g1.r, g2.r) and np.array_equal(g1.r2, g2.r2)
                        and np.array_equal(g1.alpha, g2.alpha)):
                    raise SimulationError("Both states of a triatomic band must have the same grid: "
                                          "give them the same re, a, alpha_e, n_r and n_alpha.")
            tri = T.Triatomic(lo.tri.mol, lo.tri.pes, T.BondDipole(dipole[0], dipole[1], lo.tri.pes.re),
                              embedding=lo.tri.embedding)
            store[key] = tri.dipole_matrices(lo.vib, up.vib)
        return store[key]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        from . import triatomic as T
        lo = self._from_levels(lower)
        up = lo if upper is lower else self._from_levels(upper)
        Jl, Ju = int(lower.J[lower.offset[b_lo]]), int(upper.J[upper.offset[b_up]])
        mus = self._dipoles(lo, up, dipole)
        return T.Triatomic.strengths(lo.blocks[Jl][1], Jl, up.blocks[Ju][1], Ju, mus)

    def derivatives(self, levels, index):
        sol = self._from_levels(levels)
        c = sol.c
        if sol.dV is None:
            R1, R2, A = sol.vib.grid.mesh()
            p = (R1.ravel(), R2.ravel(), A.ravel())
            Phi = sol.vib.vectors
            mats = []
            for k in range(len(self.constants)):
                q = self.constants[k]
                if q.kind not in ("energy", "parameter") or k == 0:
                    mats.append(None)
                    continue
                h = 1e-6 * max(abs(c[k]), 1e-3)
                vals = []
                for sgn in (1, -1):
                    cc = c.copy()
                    cc[k] += sgn * h
                    tri, unit = self._surface(cc)
                    vals.append(np.asarray(tri.pes(*p), float) * unit)
                dv = (vals[0] - vals[1]) / (2 * h)
                mats.append(Phi.T @ (dv[:, None] * Phi))
            sol.dV = mats
        index = np.asarray(index)
        out = np.zeros((len(index), len(self.constants)))
        nvib = len(sol.vib.energy)
        for row, i in enumerate(index.tolist()):
            J = int(levels.J[i])
            col = i - int(levels.offset[np.searchsorted(levels.offset, i, "right") - 1])
            v = sol.blocks[J][1][:, col].reshape(nvib, 2 * J + 1)
            for k, m in enumerate(sol.dV):
                if m is not None:
                    out[row, k] = float(np.real(np.vdot(v, m @ v)))
            energy = float(levels.energy[i])
            out[row, 0] = (energy - sum(c[k] * out[row, k] for k in self._ENERGY)) / c[0]
        return out

    def spin_class(self, levels):
        sol = self._from_levels(levels)
        out = np.zeros(len(levels), int)
        if not (sol.tri.mol.symmetric and sol.tri.embedding == "bisector"):
            return out
        nvib = len(sol.vib.energy)
        sym = sol.vib.symmetry.astype(float)
        for J, (e, v) in enumerate(sol.blocks):
            sign = np.where(np.arange(-J, J + 1) % 2, -1.0, 1.0)
            w = np.abs(v.reshape(nvib, 2 * J + 1, -1)) ** 2
            parity = np.einsum("i,k,ikn->n", sym, sign, w)
            start = int(levels.offset[np.searchsorted(levels.J[levels.offset[:-1]], J)])
            out[start:start + len(e)] = (parity < 0).astype(int)
        return out

    def format_qn(self, qn):
        J, ka, kc, v1, v2, v3 = (int(x) for x in qn[:6])
        vib = f" v={v1}{v2}{v3}" if v1 >= 0 else ""
        return f"{J}({ka},{kc}){vib}"


MODELS: list = [DiatomicMorse(), DiatomicDunham(), DiatomicSPF(), DiatomicEMO(), DiatomicLJ(),
                TriatomicPES()]
