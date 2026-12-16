"""Physical constants (CODATA 2018, exact by definition of the SI) and unit factors."""
import math

H = 6.62607015e-34      # J s
KB = 1.380649e-23       # J/K
C_CM = 2.99792458e10    # cm/s

#: Value of 1 cm-1 in each supported unit.
PER_WAVENUMBER = {"cm-1": 1.0, "MHz": C_CM * 1e-6, "GHz": C_CM * 1e-9}

KB_WAVENUMBER = KB / (H * C_CM)     # cm-1 per K, 0.695034800...

#: 8 pi^3 / (3 h c) in cm^2 / D^2 (1 D = 1e-18 esu cm; h in erg s).
LINE_STRENGTH = 8 * math.pi ** 3 / (3 * H * 1e7 * C_CM) * 1e-36


def kt(temperature: float, units: str) -> float:
    """Thermal energy at `temperature` kelvin, in `units`."""
    return KB_WAVENUMBER * temperature * PER_WAVENUMBER[units]
