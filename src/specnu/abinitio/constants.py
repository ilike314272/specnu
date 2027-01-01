"""Physical constants (CODATA 2018) and unit conversions used by the ab initio code.

Internally everything is in atomic units: lengths in bohr, energies in hartree (Eh), masses of
nuclei in unified atomic mass units (u) where stated.
"""
from __future__ import annotations

import math

BOHR_ANGSTROM = 0.529177210903          # 1 bohr in ångström
ANGSTROM = 1.0 / BOHR_ANGSTROM          # 1 ångström in bohr
HARTREE_J = 4.3597447222071e-18         # 1 Eh in joule
HARTREE_EV = 27.211386245988
HARTREE_KJMOL = 2625.4996394799
HARTREE_CM = 219474.6313632             # 1 Eh in cm-1
AMU_KG = 1.66053906660e-27
ELECTRON_MASS_U = 5.48579909065e-4      # electron mass in u
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
C_LIGHT = 299792458.0                   # m/s
C_CM = C_LIGHT * 100.0                  # cm/s
E_CHARGE = 1.602176634e-19
EPSILON0 = 8.8541878128e-12
N_AVOGADRO = 6.02214076e23
BOHR_M = BOHR_ANGSTROM * 1e-10
DEBYE = 1e-21 / C_LIGHT                 # 1 D in C m
AU_DEBYE = E_CHARGE * BOHR_M / DEBYE    # 1 e a0 in debye, 2.541746...
MHZ_PER_CM = C_CM * 1e-6                # 1 cm-1 in MHz, 29979.2458

#: Harmonic wavenumber in cm-1 from an eigenvalue of the mass-weighted Hessian in Eh/(bohr^2 u).
FREQ_CM = math.sqrt(HARTREE_J / (BOHR_M ** 2 * AMU_KG)) / (2.0 * math.pi * C_CM)

#: IR intensity in km/mol from |d mu / d Q|^2 in (e a0)^2 / (bohr^2 u) = e^2/u.
#: A = N_A pi / (3 (4 pi eps0) c^2) |d mu/dQ|^2  (SI, then m -> km).
IR_KMMOL = N_AVOGADRO / (12.0 * EPSILON0 * C_LIGHT ** 2) * E_CHARGE ** 2 / AMU_KG / 1000.0

#: Rotational constant in MHz from a moment of inertia in u * ångström^2: B = h / (8 pi^2 I).
ROT_MHZ = H_PLANCK / (8.0 * math.pi ** 2 * AMU_KG * 1e-20) * 1e-6
