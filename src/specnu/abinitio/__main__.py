"""Command line:  python -m specnu.abinitio molecule.xyz [options]

Examples:
    python -m specnu.abinitio water.xyz --method hf --basis sto-3g --opt --freq
    python -m specnu.abinitio water.xyz --method b3lyp --basis 6-31g* --opt --freq --json out.json
    python -m specnu.abinitio oh.xyz --method uhf --basis 6-31g* --mult 2
    python -m specnu.abinitio water.xyz --opt --freq --isotope 1=2 --isotope 2=2   # D2O too
"""
from __future__ import annotations

import argparse
import json
import sys

from .api import run
from .basis import available_basis_sets
from .elements import InputError
from .functionals import FUNCTIONALS
from .molecule import Molecule
from .optimize import OptimizationError
from .scf import ConvergenceError


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m specnu.abinitio",
        description="Ab initio structure, frequencies and rotational constants for specnu.")
    p.add_argument("xyz", help="xyz file (or '-' to read from standard input)")
    p.add_argument("--method", default="hf",
                   help="hf, rhf, uhf, mp2, ump2, or a functional: "
                        + ", ".join(k for k in FUNCTIONALS if k != "hf") + " (default hf)")
    p.add_argument("--basis", default="sto-3g",
                   help="basis set: " + ", ".join(available_basis_sets()) + " (default sto-3g)")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--mult", type=int, default=None, help="spin multiplicity 2S+1")
    p.add_argument("--bohr", action="store_true", help="coordinates are in bohr")
    p.add_argument("--opt", action="store_true", help="optimise the geometry")
    p.add_argument("--freq", action="store_true",
                   help="harmonic frequencies, IR intensities, distortion constants")
    p.add_argument("--anharmonic", action="store_true",
                   help="anharmonic wavenumbers, ground-state rotational constants, sextic "
                        "distortion (includes --freq)")
    p.add_argument("--grid", type=int, default=3, help="DFT grid level 1-5 (default 3)")
    p.add_argument("--convergence", choices=["normal", "tight", "verytight"], default=None)
    p.add_argument("--numeric-gradient", action="store_true",
                   help="central-difference gradients instead of analytic ones")
    p.add_argument("--frozen-core", action="store_true", help="MP2 without core electrons")
    p.add_argument("--cartesian", action="store_true", help="Cartesian d and f functions")
    p.add_argument("--isotope", action="append", default=[], metavar="ATOM=MASS",
                   help="also report an isotopologue: atom number (from 1) = mass number or "
                        "mass in u; repeat for several atoms")
    p.add_argument("--json", metavar="FILE", help="write all results as JSON")
    p.add_argument("--verbose", "-v", action="store_true")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):      # a redirected output may not know the letters
        sys.stdout.reconfigure(errors="replace")
    try:
        if a.xyz == "-":
            text = sys.stdin.read()
        else:
            with open(a.xyz, encoding="utf-8") as f:
                text = f.read()
        mol = Molecule.from_xyz(text, units="bohr" if a.bohr else "angstrom", charge=a.charge,
                                multiplicity=a.mult, name=a.xyz)
        iso = {}
        for item in a.isotope:
            k, _, v = item.partition("=")
            try:
                iso[int(k) - 1] = float(v)
            except ValueError:
                raise InputError(f"Cannot read --isotope {item}; write ATOM=MASS, e.g. 1=18.")
        res = run(mol, a.method, a.basis, optimize=a.opt, frequencies=a.freq,
                  anharmonic=a.anharmonic, grid=a.grid,
                  convergence=a.convergence,
                  gradient="numeric" if a.numeric_gradient else "analytic",
                  frozen_core=a.frozen_core, cartesian=True if a.cartesian else None,
                  verbose=a.verbose)
    except (InputError, ConvergenceError, OptimizationError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(res.summary())
    out = res.to_dict()
    if iso:
        s = res.spectroscopy(iso)
        print("\nIsotopologue", ", ".join(f"atom {k + 1}: {v:g}" for k, v in iso.items()))
        print("  rotational constants (MHz): " + "  ".join(
            f"{k} {v:.4f}" for k, v in s["rotational_MHz"].items()))
        if "A_reduced_MHz" in s:
            print("  Watson A (kHz): " + "  ".join(
                f"{k} {v * 1e3:.5g}" for k, v in s["A_reduced_MHz"].items()))
        out["isotopologue"] = {k: (v.tolist() if hasattr(v, "tolist") else v)
                               for k, v in s.items()}
    print(f"\n{res.timings['calculations']} SCF calculations, {res.timings['total']:.1f} s")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=float)
        print(f"Wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
