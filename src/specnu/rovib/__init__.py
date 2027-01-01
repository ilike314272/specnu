"""Variational rovibrational calculations: from a potential-energy (and dipole) surface to levels,
line strengths and spectra.

    diatomic     radial equation for each J (sinc DVR, Numerov-Cooley), line lists, Dunham fits
    triatomic    J = 0 vibrations of XY2 and ABC molecules (Radau / Jacobi with Legendre DVR, and
                 valence coordinates with the pointwise G matrix), J > 0 by the J = 0 contraction,
                 dipole intensities
    vpt2         second-order vibrational perturbation theory from a quartic force field
    models       adapters that make all of this a specnu model (see register())

Units everywhere: cm-1, angstrom, u, debye (see specnu.rovib.units). The documentation is the page
docs/rovibrational.md.
"""
from . import units
from .diatomic import Diatomic, DunhamFit, Lines, band_constants, dunham_fit, herman_wallis, partition_function
from .potentials import Dunham, ExtendedMorse, Grid, Harmonic, LennardJones, Morse, Potential, SimonsParrFinlan


def register() -> None:
    """Make the rovibrational models available to specnu by name (specnu.models.register_model)."""
    from ..models import register_model
    from .models import MODELS
    for m in MODELS:
        register_model(m)


__all__ = ["Diatomic", "Dunham", "DunhamFit", "ExtendedMorse", "Grid", "Harmonic", "LennardJones",
           "Lines", "Morse", "Potential", "SimonsParrFinlan", "band_constants", "dunham_fit",
           "herman_wallis", "partition_function", "register", "units"]
