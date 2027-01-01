"""Element data: symbols, isotopic masses, radii.

Isotopic masses are atomic masses in unified atomic mass units (u) from the Atomic Mass
Evaluation as tabulated by NIST ("Atomic Weights and Isotopic Compositions for All Elements",
https://www.nist.gov/pml/atomic-weights-and-isotopic-compositions-relative-atomic-masses).
The first isotope listed for each element is the most abundant one, used by default.
"""
from __future__ import annotations

SYMBOLS = ("X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P",
           "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
           "Ga", "Ge", "As", "Se", "Br", "Kr")
Z_OF = {s.upper(): z for z, s in enumerate(SYMBOLS) if z}

#: {Z: [(mass number, mass in u), ...]}, most abundant first.
ISOTOPES = {
    1: [(1, 1.00782503223), (2, 2.01410177812), (3, 3.0160492779)],
    2: [(4, 4.00260325413), (3, 3.0160293201)],
    3: [(7, 7.0160034366), (6, 6.0151228874)],
    4: [(9, 9.012183065)],
    5: [(11, 11.00930536), (10, 10.01293695)],
    6: [(12, 12.0), (13, 13.00335483507)],
    7: [(14, 14.00307400443), (15, 15.00010889888)],
    8: [(16, 15.99491461957), (17, 16.99913175650), (18, 17.99915961286)],
    9: [(19, 18.99840316273)],
    10: [(20, 19.9924401762), (22, 21.991385114), (21, 20.993846685)],
    11: [(23, 22.9897692820)],
    12: [(24, 23.985041697), (25, 24.985836976), (26, 25.982592968)],
    13: [(27, 26.98153853)],
    14: [(28, 27.97692653465), (29, 28.97649466490), (30, 29.973770136)],
    15: [(31, 30.97376199842)],
    16: [(32, 31.9720711744), (34, 33.967867004), (33, 32.9714589098)],
    17: [(35, 34.968852682), (37, 36.965902602)],
    18: [(40, 39.9623831237), (36, 35.967545105), (38, 37.96273211)],
    19: [(39, 38.9637064864), (41, 40.9618252579)],
    20: [(40, 39.962590863), (44, 43.95548156)],
    21: [(45, 44.95590828)],
    22: [(48, 47.94794198), (46, 45.95262772)],
    23: [(51, 50.94395704)],
    24: [(52, 51.94050623), (53, 52.94064815)],
    25: [(55, 54.93804391)],
    26: [(56, 55.93493633), (54, 53.93960899)],
    27: [(59, 58.93319429)],
    28: [(58, 57.93534241), (60, 59.93078588)],
    29: [(63, 62.92959772), (65, 64.92778970)],
    30: [(64, 63.92914201), (66, 65.92603381)],
    31: [(69, 68.9255735), (71, 70.92470258)],
    32: [(74, 73.921177761), (72, 71.922075826)],
    33: [(75, 74.92159457)],
    34: [(80, 79.9165218), (78, 77.91730928)],
    35: [(79, 78.9183376), (81, 80.9162897)],
    36: [(84, 83.9114977282), (86, 85.9106106269)],
}

#: Covalent radii in ångström (Cordero et al., Dalton Trans. (2008) 2832), used to find bonds
#: for the model Hessian of the geometry optimiser.
COVALENT = (0.0, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21,
            1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26,
            1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16)

#: Radial-grid scale factors xi of the Treutler-Ahlrichs M4 mapping (dimensionless). They only
#: set where the radial points lie; any value near 1 converges to the same integral.
TA_XI = (1.0, 0.8, 0.9, 1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9, 1.4, 1.3, 1.3, 1.2, 1.1, 1.0,
         1.0, 1.0, 1.5, 1.4, 1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1, 1.1, 1.0, 0.9,
         0.9, 0.9, 0.9)


class InputError(ValueError):
    """A problem with what the user asked for; the message says what to change."""


def atomic_number(symbol) -> int:
    """Atomic number from a symbol ('O', 'o', 'O1', 'D' for deuterium) or a number."""
    if isinstance(symbol, int) or (isinstance(symbol, str) and symbol.isdigit()):
        z = int(symbol)
        if not 1 <= z < len(SYMBOLS):
            raise InputError(f"Atomic number {z} is not supported (1 to {len(SYMBOLS) - 1}).")
        return z
    s = str(symbol).strip()
    letters = "".join(ch for ch in s if ch.isalpha())
    if letters.upper() in ("D", "T"):
        return 1
    if letters.upper() not in Z_OF:
        raise InputError(f"Unknown element '{symbol}'. Use a symbol such as H, C or O, "
                         f"elements H to Kr.")
    return Z_OF[letters.upper()]


def isotope_mass(z: int, mass_number: int | None = None) -> float:
    """Mass in u of an isotope; the most abundant one if mass_number is None."""
    table = ISOTOPES[z]
    if mass_number is None:
        return table[0][1]
    for a, m in table:
        if a == mass_number:
            return m
    known = ", ".join(str(a) for a, _ in table)
    raise InputError(f"No mass for {SYMBOLS[z]}-{mass_number}. Known isotopes: {known}. "
                     f"Give the mass in u instead.")
