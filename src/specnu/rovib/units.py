"""Units and constants of the rovibrational package.

Everything here works in these units unless a function says otherwise:

    energies and wavenumbers   cm-1
    lengths                    angstrom
    masses                     unified atomic mass units u (atomic, not nuclear, masses)
    dipoles                    debye
    angles                     radians (degrees only where a name says so)

The kinetic prefactor F = hbar^2 / (2 u angstrom^2), expressed in cm-1, turns a second derivative in
angstrom^-2 divided by a mass in u into cm-1:  hbar^2/(2 mu) = F / mu.
"""
from __future__ import annotations

import math

from ..core import units as _core

H = _core.H                     # J s (exact)
C_CM = _core.C_CM               # cm/s (exact)
KB = _core.KB                   # J/K (exact)
U_KG = 1.66053906660e-27        # kg, CODATA 2018
ANGSTROM = 1e-10                # m
BOHR = 0.529177210903           # angstrom, CODATA 2018
HARTREE = 219474.6313632        # cm-1, CODATA 2018
DEBYE_AU = 2.541746473          # debye per atomic unit of dipole

#: hbar^2 / (2 u A^2) in cm-1 = h / (8 pi^2 c u A^2), about 16.8576292.
F = H / (8 * math.pi ** 2 * C_CM * U_KG * ANGSTROM ** 2)
#: Second radiation constant c2 = h c / k in cm K.
C2 = H * C_CM / KB
#: A = A_PREFACTOR nu^3 S / (2 J' + 1) in s-1, nu in cm-1 and S in debye^2: 64 pi^4 / (3 h) with h in
#: erg s and 1 D = 1e-18 esu cm.
A_PREFACTOR = 64 * math.pi ** 4 / (3 * H * 1e7) * 1e-36
#: Integrated absorption in cm/molecule = LINE_STRENGTH nu S (boltzmann difference) / Q.
LINE_STRENGTH = _core.LINE_STRENGTH

#: Atomic masses in u (AME2020). Keys are "H", "D", "T" and "<mass number><symbol>" such as "13C".
#: A bare symbol means the most abundant isotope.
MASSES = {
    "1H": 1.00782503223, "2H": 2.01410177812, "3H": 3.0160492779,
    "3He": 3.0160293201, "4He": 4.00260325413,
    "6Li": 6.0151228874, "7Li": 7.0160034366,
    "9Be": 9.012183065, "10B": 10.01293695, "11B": 11.00930536,
    "12C": 12.0, "13C": 13.00335483507,
    "14N": 14.00307400443, "15N": 15.00010889888,
    "16O": 15.99491461957, "17O": 16.99913175650, "18O": 17.99915961286,
    "19F": 18.99840316273, "20Ne": 19.9924401762,
    "23Na": 22.9897692820, "24Mg": 23.985041697, "27Al": 26.98153853,
    "28Si": 27.97692653465, "31P": 30.97376199842,
    "32S": 31.9720711744, "33S": 32.9714589098, "34S": 33.967867004,
    "35Cl": 34.968852682, "37Cl": 36.965902602, "40Ar": 39.9623831237,
    "39K": 38.9637064864, "40Ca": 39.962590863,
    "79Br": 78.9183376, "81Br": 80.9162897, "127I": 126.9044719,
}
_ABUNDANT = {"H": "1H", "D": "2H", "T": "3H", "He": "4He", "Li": "7Li", "Be": "9Be", "B": "11B",
             "C": "12C", "N": "14N", "O": "16O", "F": "19F", "Ne": "20Ne", "Na": "23Na",
             "Mg": "24Mg", "Al": "27Al", "Si": "28Si", "P": "31P", "S": "32S", "Cl": "35Cl",
             "Ar": "40Ar", "K": "39K", "Ca": "40Ca", "Br": "79Br", "I": "127I"}


def mass(atom) -> float:
    """Atomic mass in u of an isotope such as "H", "D", "13C", "35Cl", or a number in u."""
    if isinstance(atom, (int, float)):
        if not atom > 0:
            raise ValueError(f"A mass must be greater than 0 u, not {atom}.")
        return float(atom)
    key = _ABUNDANT.get(atom, atom)
    try:
        return MASSES[key]
    except KeyError:
        raise ValueError(f"Unknown isotope {atom!r}. Give the mass in u, or one of: "
                         f"{', '.join(sorted(_ABUNDANT))} or {', '.join(MASSES)}.") from None


def reduced_mass(a, b) -> float:
    """m_a m_b / (m_a + m_b) in u of two atoms (names or masses)."""
    ma, mb = mass(a), mass(b)
    return ma * mb / (ma + mb)


def rotational_constant(mu: float, r: float) -> float:
    """B = F / (mu r^2) in cm-1 for a reduced mass in u and a distance in angstrom."""
    return F / (mu * r * r)


def einstein_a(nu, strength, j_upper):
    """Spontaneous emission rate in s-1 from a line strength in D^2 (summed over M, without nuclear
    spin) at the wavenumber nu in cm-1."""
    return A_PREFACTOR * nu ** 3 * strength / (2 * j_upper + 1.0)
