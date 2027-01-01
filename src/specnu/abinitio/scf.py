"""Self-consistent field: Hartree-Fock and Kohn-Sham, restricted and unrestricted.

The orbitals are expanded in the basis, $\\phi_i = \\sum_\\mu C_{\\mu i}\\chi_\\mu$, and the
Roothaan-Hall (restricted) or Pople-Nesbet (unrestricted) equations $F C = S C \\varepsilon$ are
solved by iteration. With spin densities $D^\\alpha, D^\\beta$ and $D = D^\\alpha + D^\\beta$:

$$ F^\\sigma = h + J[D] - a_x K[D^\\sigma] + V_{xc}^\\sigma, \\qquad
   J_{\\mu\\nu} = \\sum_{\\lambda\\sigma} (\\mu\\nu|\\lambda\\sigma) D_{\\lambda\\sigma}, \\quad
   K_{\\mu\\nu} = \\sum_{\\lambda\\sigma} (\\mu\\lambda|\\nu\\sigma) D_{\\lambda\\sigma}. $$

Hartree-Fock has $a_x = 1$ and no $V_{xc}$; a pure functional has $a_x = 0$; B3LYP has
$a_x = 0.2$. The energy is
$E = \\sum D h + \\frac12 \\sum D J - \\frac{a_x}{2}\\sum_\\sigma \\sum D^\\sigma K[D^\\sigma]
+ E_{xc} + E_{nn}$.

Convergence is accelerated with Pulay's DIIS (P. Pulay, Chem. Phys. Lett. 73 (1980) 393;
J. Comput. Chem. 3 (1982) 556) on the commutator $FDS - SDF$. The start is a superposition of
atomic densities (SAD): spherically averaged, fractionally occupied atomic Hartree-Fock
densities in the same basis. ``guess="core"`` uses the eigenvectors of $h$ instead.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .basis import BasisSet, build
from .constants import AU_DEBYE
from .elements import InputError
from .engine import Integrals


class ConvergenceError(RuntimeError):
    """The SCF iterations did not converge."""


@dataclass
class SCFResult:
    method: str                    # rhf, uhf, rks, uks
    functional: str | None
    energy: float
    converged: bool
    iterations: int
    mo_energy: list                # [alpha, beta] arrays (restricted: the same array twice)
    mo_coeff: list
    mo_occ: list
    density: list                  # [D_alpha, D_beta] over the final basis
    components: dict
    molecule: object
    basis: BasisSet
    ints: Integrals = field(repr=False)
    xc: object = field(default=None, repr=False)
    timings: dict = field(default_factory=dict)

    @property
    def restricted(self) -> bool:
        return self.method in ("rhf", "rks")

    @property
    def total_density(self) -> np.ndarray:
        return self.density[0] + self.density[1]

    def homo_lumo(self):
        """(HOMO, LUMO) energies in Eh (alpha spin for open shells)."""
        e, occ = self.mo_energy[0], self.mo_occ[0]
        homo = e[occ > 0].max() if (occ > 0).any() else float("nan")
        lumo = e[occ == 0].min() if (occ == 0).any() else float("nan")
        return float(homo), float(lumo)

    def spin_contamination(self) -> float:
        """<S^2> of the unrestricted determinant (exact value S(S+1) for restricted)."""
        na, nb = self.molecule.nalpha, self.molecule.nbeta
        s = 0.5 * (na - nb)
        exact = s * (s + 1)
        if self.restricted:
            return exact
        ca = self.mo_coeff[0][:, self.mo_occ[0] > 0]
        cb = self.mo_coeff[1][:, self.mo_occ[1] > 0]
        ov = ca.T @ self.ints.S @ cb
        return float(exact + nb - (ov * ov).sum())

    def mulliken(self) -> np.ndarray:
        """Mulliken atomic charges."""
        pop = np.einsum("ij,ji->i", self.total_density, self.ints.S)
        q = self.molecule.numbers.astype(float).copy()
        np.subtract.at(q, self.basis.ao_atom, pop)
        return q

    def dipole(self, origin=None) -> np.ndarray:
        """Electric dipole moment in e*bohr (atomic units) about `origin` (default: the centre
        of mass). Multiply by AU_DEBYE (2.5417) for debye."""
        mol = self.molecule
        o = mol.center_of_mass() if origin is None else np.asarray(origin, float)
        mats = self.ints.dipole_matrices(o)
        el = -np.einsum("kij,ji->k", mats, self.total_density)
        nuc = (mol.numbers[:, None] * (mol.coords - o)).sum(0)
        return el + nuc

    def dipole_debye(self, origin=None) -> np.ndarray:
        return self.dipole(origin) * AU_DEBYE


# ---------------------------------------------------------------------------- helpers

def orthogonalizer(S: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Canonical orthogonalisation X = U s^-1/2 without near-linear dependencies."""
    s, u = np.linalg.eigh(S)
    keep = s > tol * s.max()
    return u[:, keep] / np.sqrt(s[keep])


class DIIS:
    """Pulay's direct inversion in the iterative subspace."""

    def __init__(self, size: int = 8):
        self.size = size
        self.focks: list = []
        self.errors: list = []

    def push(self, focks, errors):
        self.focks.append([f.copy() for f in focks])
        self.errors.append(np.concatenate([e.ravel() for e in errors]))
        if len(self.focks) > self.size:
            self.focks.pop(0)
            self.errors.pop(0)

    def extrapolate(self):
        n = len(self.focks)
        if n < 2:
            return self.focks[-1]
        b = -np.ones((n + 1, n + 1))
        b[n, n] = 0.0
        e = np.array(self.errors)
        b[:n, :n] = e @ e.T
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        try:
            c = np.linalg.solve(b, rhs)[:n]
        except np.linalg.LinAlgError:
            self.focks, self.errors = self.focks[-1:], self.errors[-1:]
            return self.focks[-1]
        return [sum(ci * f[k] for ci, f in zip(c, self.focks)) for k in range(len(self.focks[0]))]


def fractional(e: np.ndarray, nel: float, tol: float = 1e-3) -> np.ndarray:
    """Occupations for spherically averaged atoms: up to 2 per orbital, the electrons of a
    partly filled degenerate shell spread evenly over it."""
    order = np.argsort(e, kind="stable")
    occ = np.zeros(len(e))
    left = float(nel)
    i = 0
    while left > 1e-12 and i < len(e):
        j = i
        while j + 1 < len(e) and abs(e[order[j + 1]] - e[order[i]]) < tol:
            j += 1
        group = order[i:j + 1]
        put = min(left, 2.0 * len(group))
        occ[group] = put / len(group)
        left -= put
        i = j + 1
    return occ


_SAD_CACHE: dict = {}


def atomic_density(z: int, basis_name, shells_template) -> np.ndarray:
    """Spin-averaged density of a neutral atom in its own basis functions (final basis)."""
    from .molecule import Molecule
    key = (z, basis_name, tuple((s.l, tuple(s.exps), tuple(s.coefs), s.pure)
                                for s in shells_template))
    if key in _SAD_CACHE:
        return _SAD_CACHE[key]
    mol = Molecule([z], [[0.0, 0.0, 0.0]], units="bohr",
                   multiplicity=1 + z % 2)
    from .basis import Shell
    shells = [Shell(s.l, s.exps, s.coefs, np.zeros(3), 0, s.pure) for s in shells_template]
    basis = BasisSet(shells, str(basis_name), all(not s.pure for s in shells))
    ints = Integrals(mol, basis)
    X = orthogonalizer(ints.S)
    f = ints.H
    d = np.zeros_like(f)
    e_old = 0.0
    for it in range(60):
        e, c = np.linalg.eigh(X.T @ f @ X)
        c = X @ c
        occ = fractional(e, z)
        d_new = (c * occ) @ c.T
        d = d_new if it == 0 else 0.5 * d + 0.5 * d_new if it < 10 else d_new
        j, k = ints.jk([d])
        f = ints.H + j[0] - 0.5 * k[0]
        energy = float(((ints.H + 0.5 * (j[0] - 0.5 * k[0])) * d).sum())
        if abs(energy - e_old) < 1e-7 and it > 10:
            break
        e_old = energy
    _SAD_CACHE[key] = d
    return d


def sad_density(molecule, basis) -> np.ndarray:
    """Block-diagonal superposition of neutral-atom densities (total density)."""
    n = basis.nbf
    d = np.zeros((n, n))
    for a in range(molecule.natom):
        idx = [i for i, s in enumerate(basis.shells) if s.atom == a]
        lo, hi = basis.func_offsets[idx[0]], basis.func_offsets[idx[-1] + 1]
        d[lo:hi, lo:hi] = atomic_density(int(molecule.numbers[a]), basis.name,
                                         [basis.shells[i] for i in idx])
    return d


# ---------------------------------------------------------------------------- driver

def run_scf(molecule, basis="sto-3g", method: str = "rhf", *, functional=None, grid=None,
            guess="sad", conv_energy: float = 1e-10, conv_density: float = 1e-8,
            max_iter: int = 150, diis_size: int = 8, level_shift: float = 0.0,
            cartesian: bool | None = None, native: bool | None = None,
            verbose: bool = False, ints: Integrals | None = None) -> SCFResult:
    """Solve the SCF equations.

    method: 'rhf', 'uhf', 'rks' or 'uks' (Kohn-Sham needs `functional`, e.g. 'b3lyp').
    guess: 'sad', 'core', or an SCFResult of a nearby geometry (its orbitals are reused).
    conv_energy / conv_density: convergence on the energy change (Eh) and on the largest
    element of the orbital gradient FDS - SDF in the orthonormal basis.
    """
    t0 = time.perf_counter()
    method = method.lower()
    if method not in ("rhf", "uhf", "rks", "uks"):
        raise InputError(f"Unknown SCF method '{method}'. Use rhf, uhf, rks or uks.")
    restricted = method in ("rhf", "rks")
    if restricted and molecule.multiplicity != 1:
        raise InputError(f"A restricted calculation needs a closed shell, but the multiplicity "
                         f"is {molecule.multiplicity}. Use the unrestricted method "
                         f"({'uhf' if method == 'rhf' else 'uks'}).")
    if not isinstance(basis, BasisSet):
        basis = build(molecule, basis, cartesian)
    if ints is None:
        ints = Integrals(molecule, basis, native=native)
    t_int = time.perf_counter()

    xc = None
    a_x = 1.0
    if method in ("rks", "uks"):
        from .dft import XC
        if functional is None:
            raise InputError("Kohn-Sham needs a functional, for example 'b3lyp'.")
        xc = XC(functional, molecule, basis, grid, native=native)
        a_x = xc.exact_exchange
    S, H = ints.S, ints.H
    X = orthogonalizer(S)
    na, nb = molecule.nalpha, molecule.nbeta
    enuc = molecule.nuclear_repulsion()

    def diag(f):
        e, c = np.linalg.eigh(X.T @ f @ X)
        return e, X @ c

    # ---- start
    if isinstance(guess, SCFResult):
        cs = []
        for c, occ in zip(guess.mo_coeff, guess.mo_occ):
            c = c.copy()
            if c.shape[0] != basis.nbf:
                raise InputError("The previous result has another basis; use guess='sad'.")
            ov = c.T @ S @ c
            w, u = np.linalg.eigh(ov)
            keep = w > 1e-10
            c = c @ (u[:, keep] / np.sqrt(w[keep])) @ u[:, keep].T if keep.all() else c
            cs.append(c)
        da = (cs[0][:, :na]) @ cs[0][:, :na].T
        db = (cs[1][:, :nb]) @ cs[1][:, :nb].T
    elif guess == "core":
        e, c = diag(H)
        da = c[:, :na] @ c[:, :na].T
        db = c[:, :nb] @ c[:, :nb].T
    elif guess == "sad":
        d0 = sad_density(molecule, basis)
        # one Fock build from the atomic density, then occupy its orbitals
        j, k = ints.jk([0.5 * d0])
        f0 = H + j[0] * 2.0 - a_x * k[0]
        if xc is not None:
            exc, va, vb = xc.compute(0.5 * d0, 0.5 * d0)
            f0 = f0 + va
        e, c = diag(f0)
        da = c[:, :na] @ c[:, :na].T
        db = c[:, :nb] @ c[:, :nb].T
    else:
        raise InputError("guess must be 'sad', 'core' or an earlier result.")

    diis = DIIS(diis_size)
    e_old = 0.0
    converged = False
    energy = float("nan")
    history = []
    for it in range(1, max_iter + 1):
        if restricted:
            j, k = ints.jk([da], want_k=a_x != 0.0)
            jt = 2.0 * j[0]
            fa = H + jt - (a_x * k[0] if a_x else 0.0)
            exc = 0.0
            if xc is not None:
                exc, va, _ = xc.compute(da, da)
                fa = fa + va
            fock = [fa, fa]
            e1 = 2.0 * (da * H).sum()
            ej = 0.5 * (2 * da * jt).sum()
            ek = -a_x * (da * k[0]).sum() if a_x else 0.0
        else:
            j, k = ints.jk([da, db], want_k=a_x != 0.0)
            jt = j[0] + j[1]
            fa = H + jt - (a_x * k[0] if a_x else 0.0)
            fb = H + jt - (a_x * k[1] if a_x else 0.0)
            exc = 0.0
            if xc is not None:
                exc, va, vb = xc.compute(da, db)
                fa, fb = fa + va, fb + vb
            fock = [fa, fb]
            e1 = ((da + db) * H).sum()
            ej = 0.5 * ((da + db) * jt).sum()
            ek = -0.5 * a_x * ((da * k[0]).sum() + (db * k[1]).sum()) if a_x else 0.0
        energy = float(e1 + ej + ek + exc + enuc)
        errs = [X.T @ (f @ d @ S - S @ d @ f) @ X for f, d in zip(fock, (da, db))]
        if restricted:
            errs = errs[:1]
        err = max(float(np.abs(e).max()) for e in errs)
        history.append((energy, err))
        if verbose:
            print(f"  iter {it:3d}  E = {energy:20.12f}  dE = {energy - e_old:10.3e}  "
                  f"|FDS-SDF| = {err:9.2e}")
        if abs(energy - e_old) < conv_energy and err < conv_density:
            converged = True
            break
        e_old = energy
        diis.push(fock[:1] if restricted else fock, errs)
        use = diis.extrapolate() if it > 1 else (fock[:1] if restricted else fock)
        if restricted:
            use = [use[0], use[0]]
        new = []
        for f, d, n in zip(use, (da, db), (na, nb)):
            if level_shift:
                f = f + level_shift * (S - S @ d @ S)
            new.append(diag(f))
        (ea, ca), (eb, cb) = new
        da = ca[:, :na] @ ca[:, :na].T
        db = cb[:, :nb] @ cb[:, :nb].T
    t_end = time.perf_counter()
    if not converged:
        raise ConvergenceError(
            f"The SCF did not converge in {max_iter} iterations (last energy change "
            f"{history[-1][0] - history[-2][0] if len(history) > 1 else float('nan'):.1e} Eh, "
            f"orbital gradient {history[-1][1]:.1e}). Try max_iter=300, level_shift=0.3, or "
            "guess='core'; check the geometry, charge and multiplicity.")
    # final orbitals from the converged Fock matrices (without level shift)
    (ea, ca), (eb, cb) = diag(fock[0]), diag(fock[1])
    occa = np.zeros(len(ea))
    occa[:na] = 1.0
    occb = np.zeros(len(eb))
    occb[:nb] = 1.0
    if restricted:
        occa = occa + occb
        mo_e, mo_c, mo_o = [ea, ea], [ca, ca], [occa, occa]
    else:
        mo_e, mo_c, mo_o = [ea, eb], [ca, cb], [occa, occb]
    comps = {"nuclear_repulsion": enuc, "one_electron": float(e1), "coulomb": float(ej),
             "exchange": float(ek), "xc": float(exc)}
    name = functional.lower() if isinstance(functional, str) else (xc.name if xc else None)
    return SCFResult(method, name, energy, converged, it, mo_e, mo_c, mo_o, [da, db], comps,
                     molecule, basis, ints, xc,
                     {"integrals": t_int - t0, "scf": t_end - t_int})


def energy_weighted_density(res: SCFResult) -> np.ndarray:
    """W = sum_sigma sum_i occ eps_i C_i C_i^T."""
    w = 0.0
    for e, c, occ in zip(res.mo_energy, res.mo_coeff, res.mo_occ):
        o = occ / 2.0 if res.restricted else occ
        w = w + (c * (o * e)) @ c.T
    return w
