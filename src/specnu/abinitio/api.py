"""The front door: ``run`` a calculation, read its ``Result``, feed constants to specnu.

    from specnu.abinitio import Molecule, run
    mol = Molecule.from_xyz("water.xyz")
    res = run(mol, method="b3lyp", basis="6-31g*", optimize=True, frequencies=True)
    print(res.summary())
    res.constants()          # {"A": ..., "B": ..., "C": ..., "DJ": ..., ..., "mu_a": ...}
"""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .basis import build
from .constants import AU_DEBYE, BOHR_ANGSTROM, MHZ_PER_CM
from .elements import InputError
from .engine import Integrals
from .functionals import FUNCTIONALS, lookup
from .gradients import numeric_gradient, scf_gradient
from .mp2 import mp2_energy
from .optimize import optimize as _optimize
from .scf import run_scf
from .spectroscopy import spectroscopic_constants
from .symmetry import point_group
from .anharmonic import anharmonic as _anharmonic, gradients_from_energies, points
from .vibrations import analyze, energy_hessian, finite_difference_hessian

HF_NAMES = ("hf", "rhf", "uhf", "scf")


class Cancelled(RuntimeError):
    """The calculation was stopped through `cancel`."""


class _Progress:
    """Reports what :func:`run` is doing to `callback(info)` and stops it when `cancel` (an
    object with ``is_set()``, such as a threading.Event) is set. It is checked at every SCF
    iteration, so a cancel takes effect within one iteration (or while the two-electron
    integrals of a new geometry are being computed, right after them)."""

    def __init__(self, callback=None, cancel=None):
        self.callback, self.cancel = callback, cancel
        self.lock = threading.RLock()           # displaced geometries run on several threads
        self.info = {"stage": "start", "scf_iteration": 0, "scf_count": 0, "step": 0,
                     "done": 0, "total": None, "energy": None}

    def __call__(self, **changes):
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled("The calculation was cancelled.")
        self.info.update(changes)
        if self.callback is not None:
            self.callback(dict(self.info))
MP2_NAMES = ("mp2", "rmp2", "ump2")


def _parse_method(method: str, molecule, unrestricted):
    m = method.strip().lower()
    if m in HF_NAMES:
        kind, functional = "hf", None
        u = m == "uhf"
    elif m in MP2_NAMES:
        kind, functional = "mp2", None
        u = m == "ump2"
    else:
        u = False
        name = m
        if m.startswith("u") and m[1:] in FUNCTIONALS:
            u, name = True, m[1:]
        elif m.startswith("r") and m[1:] in FUNCTIONALS:
            name = m[1:]
        functional, _ = lookup(name)
        kind = "dft"
    if unrestricted is None:
        unrestricted = u or molecule.multiplicity != 1
    elif not unrestricted and molecule.multiplicity != 1:
        raise InputError("An open-shell molecule needs an unrestricted calculation.")
    scf_method = ("uhf" if unrestricted else "rhf") if kind in ("hf", "mp2") else \
        ("uks" if unrestricted else "rks")
    return kind, scf_method, functional


@dataclass
class Result:
    """Outcome of :func:`run`. Energies in Eh, lengths in bohr unless stated."""
    method: str
    basis: str
    molecule: object                    # final (optimised) geometry
    start: object                       # the geometry given
    energy: float
    scf: object
    mp2: dict | None = None
    gradient: np.ndarray | None = None
    dipole_au: np.ndarray | None = None
    point_group: str = ""
    optimization: object = None
    vibrations: object = None
    dipole_derivatives: np.ndarray | None = field(default=None, repr=False)
    anharmonic: object = None           # an anharmonic.Anharmonic
    notes: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    # ---- spectroscopy -------------------------------------------------------------------

    def spectroscopy(self, isotopes=None) -> dict:
        """Rotational constants, dipole components and (with frequencies) distortion constants
        for the parent or another isotopologue (see ``Molecule.isotopologue``)."""
        mol = self.molecule if isotopes is None else self.molecule.isotopologue(isotopes)
        return spectroscopic_constants(self.molecule, self.vibrations, self.dipole_au,
                                       None if isotopes is None else mol.masses)

    def constants(self, units: str = "cm-1", isotopes=None, reduction: str = "A",
                  distortion: bool = True, ground: bool = False) -> dict:
        """Ground-state constants for specnu's asymmetric-top model: A, B, C and (if
        frequencies were computed and `distortion`) DJ, DJK, DK, dJ, dK of Watson's A
        reduction (I^r), in `units` (cm-1, MHz or GHz); plus mu_a, mu_b, mu_c in debye, where a
        component below 1e-6 D (zero by symmetry, up to rounding) is exactly 0. Every value is
        a plain float, or None where it does not apply. These are equilibrium values from a
        harmonic force field: compare with experimental ground-state (v=0) constants with the
        accuracy of the method in mind. `ground` gives the constants of the vibrational ground
        state instead, and the sextic distortion constants too; it needs anharmonic=True."""
        scale = {"cm-1": 1.0, "MHz": MHZ_PER_CM, "GHz": MHZ_PER_CM / 1000}.get(units)
        if scale is None:
            raise InputError("Units must be cm-1, MHz or GHz.")
        s = self.spectroscopy(isotopes)
        rot = s["rotational_cm-1"]
        out = {}
        for k in "ABC":
            out[k] = float(rot[k] * scale) if np.isfinite(rot[k]) else None
        if s["type"] == "linear":
            out["A"] = None
        if distortion and "A_reduced_cm-1" in s:
            if reduction.upper() == "A":
                out.update({k: float(v * scale) for k, v in s["A_reduced_cm-1"].items()})
            else:
                out.update({k: float(v * scale) for k, v in s["S_reduced_cm-1"].items()})
        if ground:
            if self.anharmonic is None:
                raise InputError("Ground-state constants need a calculation with anharmonic=True.")
            if isotopes is not None:
                raise InputError("Ground-state constants of another isotopologue need their own "
                                 "anharmonic calculation: run it for Molecule.isotopologue(...).")
            out.update({k: float(v * scale) if np.isfinite(v) else None
                        for k, v in self.anharmonic.rotational().items()})
            if distortion:
                out.update({k: float(v * scale) for k, v in
                            self.anharmonic.distortion(reduction).items() if k[0] in "Hh"})
        if "dipole_D" in s:
            # components that vanish by symmetry come out as ~1e-14 D: write them as 0
            out.update({k: 0.0 if abs(s["dipole_D"][k]) < 1e-6 else float(s["dipole_D"][k])
                        for k in ("mu_a", "mu_b", "mu_c")})
        return out

    def apply_to_session(self, session, state: str = "ground", isotopes=None,
                         distortion: bool = True, switch_model: bool = True,
                         reduction: str = "auto", ground: bool = False) -> dict:
        """Put the constants into a ``specnu.Session`` as one undoable change: rotational and
        distortion constants into `state` (converted to the session's units), the dipole
        components into the parameters. If the session's model has no A, B, C, it is switched
        to the asymmetric top (unless switch_model=False). Linear molecules are refused: their
        B and D belong in a linear-molecule model. `reduction` "auto" uses Watson's S reduction
        for a model with d1, d2 (asymmetric-top-s) and the A reduction otherwise. `ground`
        takes the constants of the vibrational ground state (see `constants`). Returns the
        patch that was applied."""
        from ..core import units as U
        from ..models import get_model
        st = session.state
        units = st["units"]
        c = self.constants("cm-1", isotopes, "A", distortion, ground)
        if state not in ("ground", "excited"):
            raise InputError("The state must be 'ground' or 'excited'.")
        if c.get("A") is None:
            raise InputError("This is a linear molecule; the asymmetric-top constants do not "
                             f"apply. Use B = {c['B']:.8g} cm-1 and D = {c.get('DJ', 0):.6g} "
                             "cm-1 in a linear-molecule model.")
        f = U.PER_WAVENUMBER[units]
        patch = {}
        model = st["model"]
        names = {k.name for k in get_model(model).constants}
        if not {"A", "B", "C"} <= names:
            if not switch_model:
                raise InputError(f"The model '{model}' has no A, B, C constants.")
            patch["model"] = "asymmetric-top"
            names = {k.name for k in get_model("asymmetric-top").constants}
        if reduction == "auto":
            reduction = "S" if {"d1", "d2"} <= names else "A"
        if reduction.upper() != "A":
            c = self.constants("cm-1", isotopes, reduction, distortion, ground)
        consts = {k: float(v) * f for k, v in c.items()
                  if k in names and not k.startswith("mu_") and v is not None}
        patch["constants"] = {state: consts}
        mu = {k: c[k] for k in ("mu_a", "mu_b", "mu_c") if k in c}    # tiny ones are 0 already
        if mu:
            patch["params"] = mu
        session.update(patch)
        return patch

    def apply_band_to_session(self, session, mode: int, model: str | None = None) -> dict:
        """Set up the fundamental band of `mode` (1, 2, ... in the order of the harmonic wavenumbers)
        in a ``specnu.Session`` as one undoable change: electronic mode, Te at the VPT2 fundamental,
        the constants of both vibrational states, the same distortion constants in both, and the
        transition dipole. Needs anharmonic=True. `model` is 'asymmetric-top' (the default) or
        'asymmetric-top-s'. Returns the patch."""
        from ..core import units as U
        from ..models import get_model
        if self.anharmonic is None:
            raise InputError("A vibrational band needs a calculation with anharmonic=True.")
        field_ = self.anharmonic.field
        if not isinstance(mode, int) or not 1 <= mode <= field_.n:
            raise InputError(f"The mode must be from 1 to {field_.n}.")
        if field_.linear:
            raise InputError("This is a linear molecule; use its constants in a linear-molecule model.")
        group = next(g for g in field_.groups if mode - 1 in g)
        if len(group) > 1:
            raise InputError("This mode is degenerate. Its band needs a model with Coriolis coupling, such "
                             "as symmetric-top or spherical-top-f2.")
        model = model or "asymmetric-top"
        if model not in ("asymmetric-top", "asymmetric-top-s"):
            raise InputError("Choose the model asymmetric-top or asymmetric-top-s.")
        names = {k.name for k in get_model(model).constants}
        f = U.PER_WAVENUMBER[session.state["units"]]
        band = self.anharmonic.band(mode - 1)
        d = self.anharmonic.distortion("S" if "d1" in names else "A")
        constants = {state: {k: float(v) * f for k, v in {**band[state], **d}.items() if k in names}
                     for state in ("ground", "excited")}
        patch = {"model": model, "mode": "electronic", "te": band["Te"] * f, "constants": constants}
        if band["mu"]:
            mu = {k: 0.0 if abs(v) < 1e-6 else float(v) for k, v in band["mu"].items()}
            patch["params"] = mu
        session.update(patch)
        return patch

    # ---- reporting -----------------------------------------------------------------------

    def summary(self) -> str:
        mol = self.molecule
        lines = [f"{self.method.upper()}/{self.basis}  {mol!r}  point group {self.point_group}",
                 f"Energy {self.energy:.10f} Eh"]
        if self.mp2:
            lines.append(f"  SCF {self.scf.energy:.10f} Eh, MP2 correlation "
                         f"{self.mp2['correlation']:.10f} Eh")
        if not self.scf.restricted:
            lines.append(f"  <S^2> = {self.scf.spin_contamination():.4f}")
        homo, lumo = self.scf.homo_lumo()
        lines.append(f"  HOMO {homo:.6f} Eh, LUMO {lumo:.6f} Eh")
        if self.optimization is not None:
            lines.append(f"Optimised in {self.optimization.steps} steps")
        lines.append("Geometry (angstrom):")
        for s, (x, y, z) in zip(mol.symbols, mol.coords * BOHR_ANGSTROM):
            lines.append(f"  {s:<2s} {x:14.8f} {y:14.8f} {z:14.8f}")
        lines.append("Mulliken charges: " + "  ".join(
            f"{s}{i + 1} {q:+.4f}" for i, (s, q) in enumerate(zip(mol.symbols,
                                                                 self.scf.mulliken()))))
        if self.dipole_au is not None:
            d = self.dipole_au * AU_DEBYE
            lines.append(f"Dipole (D, about the centre of mass): {d[0]:.4f} {d[1]:.4f} "
                         f"{d[2]:.4f}  |mu| = {np.linalg.norm(d):.4f}")
        s = self.spectroscopy()
        lines.append(f"Rotor: {s['type']}, kappa = {s['kappa']:.5f}, inertial defect "
                     f"{s["inertial_defect_uA2"]:.5f} u angstrom^2")
        r = s["rotational_MHz"]
        lines.append("Equilibrium rotational constants (MHz): " +
                     "  ".join(f"{k} {v:.4f}" for k, v in r.items()))
        if "dipole_D" in s:
            d = s["dipole_D"]
            lines.append(f"Dipole components (D): mu_a {d['mu_a']:.4f}  mu_b {d['mu_b']:.4f}"
                         f"  mu_c {d['mu_c']:.4f}")
        if self.vibrations is not None:
            v = self.vibrations
            lines.append("Harmonic frequencies (cm-1) and IR intensities (km/mol):")
            for i, fr in enumerate(v.frequencies):
                inten = "" if v.intensities is None else f"  {v.intensities[i]:10.3f}"
                lines.append(f"  {i + 1:3d} {fr:12.2f}{'i' if fr < 0 else ' '}{inten}")
            lines.append(f"Zero-point energy {v.zpe():.2f} cm-1")
            if "A_reduced_MHz" in s:
                lines.append("Quartic distortion, Watson A (I^r), kHz: " + "  ".join(
                    f"{k} {v * 1e3:.5g}" for k, v in s["A_reduced_MHz"].items()))
                lines.append("Quartic distortion, Watson S (I^r), kHz: " + "  ".join(
                    f"{k} {v * 1e3:.5g}" for k, v in s["S_reduced_MHz"].items()))
        if self.anharmonic is not None:
            lines += self.anharmonic.summary()
        for n in self.notes:
            lines.append("Note: " + n)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Plain data (JSON-compatible)."""
        s = self.spectroscopy()
        s = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        out = {"method": self.method, "basis": self.basis, "energy": self.energy,
               "point_group": self.point_group,
               "symbols": self.molecule.symbols,
               "geometry_angstrom": (self.molecule.coords * BOHR_ANGSTROM).tolist(),
               "charge": self.molecule.charge, "multiplicity": self.molecule.multiplicity,
               "scf_energy": self.scf.energy, "mulliken": self.scf.mulliken().tolist(),
               "spectroscopy": s, "notes": self.notes}
        if self.mp2:
            out["mp2"] = self.mp2
        if self.dipole_au is not None:
            out["dipole_debye"] = (self.dipole_au * AU_DEBYE).tolist()
        if self.vibrations is not None:
            out["frequencies_cm-1"] = self.vibrations.frequencies.tolist()
            if self.vibrations.intensities is not None:
                out["ir_km_per_mol"] = self.vibrations.intensities.tolist()
        if self.anharmonic is not None:
            out["anharmonic"] = self.anharmonic.to_dict()
        return out


class _Calculator:
    """Energy, gradient and dipole of one method at any geometry, reusing orbitals."""

    def __init__(self, kind, scf_method, functional, basis, grid, cartesian, native,
                 conv, gradient, frozen_core, verbose, progress=None):
        self.kind, self.scf_method, self.functional = kind, scf_method, functional
        self.basis, self.grid, self.cartesian, self.native = basis, grid, cartesian, native
        self.conv, self.gradient_kind = conv, gradient
        self.frozen_core, self.verbose = frozen_core, verbose
        self.last = None
        self.count = 0
        self.progress = progress
        self.remember = True

    def fixed_guess(self):
        """A copy for tasks that run side by side: every calculation starts from the present
        orbitals, so that the results do not depend on the order of the tasks."""
        out = copy.copy(self)
        out.remember = False
        out.count = 0
        return out

    def scf(self, mol, field=None):
        self.count += 1
        b = build(mol, self.basis, self.cartesian)
        ints = Integrals(mol, b, native=self.native)
        eshift = 0.0
        if field is not None:
            o = mol.center_of_mass()
            dm = ints.dipole_matrices(o)
            ints.H = ints.H + np.einsum("k,kij->ij", field, dm)
            eshift = -float(field @ (mol.numbers[:, None] * (mol.coords - o)).sum(0))
        guess = self.last if self.last is not None and self.last.basis.nbf == b.nbf else "sad"
        p = self.progress
        if p is not None:
            with p.lock:
                p(scf_iteration=0, scf_count=p.info["scf_count"] + 1)
            jk = ints.jk

            def counted(dms, want_k=True):          # one call per SCF iteration (and the start)
                with p.lock:
                    p(scf_iteration=p.info["scf_iteration"] + 1)
                return jk(dms, want_k)
            ints.jk = counted
        res = run_scf(mol, b, self.scf_method, functional=self.functional, grid=self.grid,
                      guess=guess, conv_energy=self.conv[0], conv_density=self.conv[1],
                      ints=ints)
        if field is None and self.remember:
            self.last = res
        if p is not None:
            with p.lock:
                if p.info["stage"] in ("frequencies", "anharmonic"):
                    p(done=p.info["done"] + 1)
                p(energy=res.energy + eshift)
        return res, eshift

    def energy(self, mol, field=None) -> float:
        res, shift = self.scf(mol, field)
        e = res.energy + shift
        if self.kind == "mp2":
            e += mp2_energy(res, self.frozen_core)["correlation"]
        return e

    def energy_gradient(self, mol, previous=None):
        if self.progress is not None and self.progress.info["stage"] == "optimize":
            self.progress(step=self.progress.info["step"] + 1)
        if self.kind == "mp2" or self.gradient_kind == "numeric":
            e = self.energy(mol)
            res = self.last
            g = numeric_gradient(lambda m: self.energy(m), mol)
            if self.remember:
                self.last = res
            return e, g, res
        res, _ = self.scf(mol)
        return res.energy, scf_gradient(res), res

    def gradient_and_dipole(self, mol):
        _, g, res = self.energy_gradient(mol)
        return g, res.dipole()


def run(molecule, method: str = "hf", basis: str = "sto-3g", *, optimize: bool = False,
        frequencies: bool = False, anharmonic: bool = False, grid=3, unrestricted: bool | None = None,
        convergence: str | None = None, gradient: str = "analytic", frozen_core: bool = False,
        cartesian: bool | None = None, native: bool | None = None, max_steps: int = 100,
        verbose: bool = False, progress=None, cancel=None) -> Result:
    """Run an ab initio calculation.

    method: 'hf' (RHF or UHF by multiplicity), 'rhf', 'uhf', 'mp2', 'ump2', or a functional
        ('lda', 'svwn', 'blyp', 'b3lyp', 'b3lyp5'; prefix 'u' for unrestricted).
    basis: 'sto-3g', '3-21g', '6-31g', '6-31g*', '6-31g**', 'cc-pvdz', 'cc-pvtz',
        'aug-cc-pvdz', or a dict of shells per element.
    optimize: minimise the energy first. frequencies: harmonic frequencies, IR intensities
        and quartic distortion constants (needs a minimum: use optimize=True).
    anharmonic: cubic and quartic force field, anharmonic fundamentals, vibration-rotation
        constants, ground-state rotational constants and sextic distortion; implies
        frequencies. See specnu.abinitio.anharmonic.
    grid: DFT grid level 1-5 (default 3) or (radial, angular) points.
    convergence: optimisation thresholds 'normal', 'tight' (default when frequencies are
        requested) or 'verytight'.
    gradient: 'analytic' (HF and DFT) or 'numeric' (central differences; always for MP2).
    progress: called with a dict after every SCF iteration: stage ('scf', 'optimize',
        'properties', 'frequencies', 'anharmonic'), scf_iteration, scf_count (SCF calculations so far),
        step (optimisation step), done and total (calculations of the Hessian), energy (Eh,
        of the latest SCF).
    cancel: an object with is_set() (threading.Event); when set, run raises Cancelled at the
        next SCF iteration.
    """
    t0 = time.perf_counter()
    kind, scf_method, functional = _parse_method(method, molecule, unrestricted)
    if gradient not in ("analytic", "numeric"):
        raise InputError("gradient must be 'analytic' or 'numeric'.")
    frequencies = frequencies or anharmonic
    tight = frequencies or convergence in ("tight", "verytight")
    conv = (1e-11, 1e-9) if tight else (1e-9, 1e-7)
    track = _Progress(progress, cancel) if progress is not None or cancel is not None else None
    calc = _Calculator(kind, scf_method, functional, basis, grid, cartesian, native, conv,
                       gradient, frozen_core, verbose, track)
    notes = []
    opt = None
    mol = molecule
    if optimize:
        if track:
            track(stage="optimize")
        opt = _optimize(molecule, calc.energy_gradient,
                        convergence=convergence or ("tight" if frequencies else "normal"),
                        max_steps=max_steps, verbose=verbose)
        mol = opt.molecule
    t_opt = time.perf_counter()
    if track:
        track(stage="scf")
    res, _ = calc.scf(mol)
    energy = res.energy
    mp2 = None
    if kind == "mp2":
        mp2 = mp2_energy(res, frozen_core)
        energy = mp2["total"]
    # dipole: SCF density for HF and DFT; finite field (relaxed) for MP2
    if kind == "mp2":
        if track:
            track(stage="properties")
        f = 1e-4
        mu = np.zeros(3)
        for k in range(3):
            fv = np.zeros(3)
            fv[k] = f
            mu[k] = -(calc.energy(mol, fv) - calc.energy(mol, -fv)) / (2 * f)
        calc.last = res
        notes.append("MP2 dipole moment by finite field (relaxed); IR intensities use the "
                     "Hartree-Fock dipole derivatives.")
    else:
        mu = res.dipole()
    grad = None
    vib, dmu = None, None
    if frequencies:
        n3 = 3 * mol.natom
        if track:
            track(stage="frequencies", done=0,
                  total=1 + 2 * n3 * n3 + 2 * n3 if kind == "mp2" else 2 * n3)
        if not optimize:
            notes.append("Frequencies at the given geometry, which was not optimised; "
                         "low frequencies and distortion constants may be wrong.")
        if kind == "mp2":
            h, _ = energy_hessian(lambda m: (calc.energy(m), None), mol)
            hf = _Calculator("hf", scf_method, None, basis, grid, cartesian, native, conv,
                             "analytic", False, False, track)
            hf.last, hf.remember = res, False
            _, dmu = finite_difference_hessian(
                lambda m: (np.zeros((m.natom, 3)), hf.scf(m)[0].dipole()), mol)
        else:
            calc.last = res
            fixed = calc.fixed_guess()
            h, dmu = finite_difference_hessian(fixed.gradient_and_dipole, mol)
            calc.count += fixed.count
        vib = analyze(mol, h, dmu)
        if (vib.frequencies < 0).any():
            notes.append("There are imaginary frequencies: this is not a minimum.")
    anharm = None
    if anharmonic:
        calc.last = res
        fixed = calc.fixed_guess()
        energies, calculate = None, fixed.gradient_and_dipole
        nmode = len(vib.frequencies)
        total = len(points(nmode))
        if kind == "mp2":
            energies = fixed.energy
            calculate = lambda m: (np.zeros((m.natom, 3)), hf.scf(m)[0].dipole())
            total += len(gradients_from_energies(nmode, 1.0)[0])
        if track:
            track(stage="anharmonic", done=0, total=total)
        anharm = _anharmonic(mol, vib, calculate, energies=energies)
        calc.count += fixed.count
        notes += anharm.notes
    t_end = time.perf_counter()
    name = method.lower()
    return Result(name, res.basis.name, mol, molecule, energy, res, mp2, grad, mu,
                  point_group(mol), opt, vib, dmu, anharm, notes,
                  {"optimization": t_opt - t0, "total": t_end - t0,
                   "calculations": calc.count})
