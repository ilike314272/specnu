"""Ab initio electronic structure for spectroscopy: Hartree-Fock, MP2 and density functional
theory with Gaussian basis sets, geometry optimisation, harmonic frequencies, and the
rotational constants, dipole components and quartic centrifugal distortion constants that
specnu's models use.

    from specnu.abinitio import Molecule, run
    mol = Molecule.from_xyz("O 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692")
    res = run(mol, method="b3lyp", basis="6-31g*", optimize=True, frequencies=True)
    print(res.summary())
    res.apply_to_session(session)       # a specnu.Session

Command line: ``python -m specnu.abinitio molecule.xyz --method hf --basis sto-3g --opt --freq``.
Only numpy and scipy are needed; ``python -m specnu.abinitio.native.build`` compiles an
optional faster kernel for the two-electron integrals (see ``native/__init__.py``).
"""
from .api import Result, run
from .basis import available_basis_sets
from .elements import InputError
from .molecule import Molecule
from .optimize import OptimizationError
from .scf import ConvergenceError, run_scf

__all__ = ["Molecule", "run", "Result", "run_scf", "available_basis_sets", "InputError",
           "ConvergenceError", "OptimizationError"]
