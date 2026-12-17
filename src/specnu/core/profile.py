"""Line profiles. Widths are half widths at half maximum (HWHM), as in SpecView."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import voigt_profile

from .. import native

_S = 1 / math.sqrt(2 * math.log(2))     # HWHM -> standard deviation


def hwhm(doppler: float, lorentz: float) -> float:
    """Voigt half width, Olivero-Longbothum approximation (0.02%). For step sizes only."""
    return 0.5346 * lorentz + math.sqrt(0.2166 * lorentz ** 2 + doppler ** 2)


def peak_height(doppler: float, lorentz):
    """Value of the unit-area profile at its centre; `lorentz` may be an array."""
    out = voigt_profile(0.0, doppler * _S, lorentz)
    return out if np.ndim(lorentz) else float(out)


def synthesize(x0: float, dx: float, n: int, freq, intensity, doppler: float, lorentz) -> np.ndarray:
    """Sum of unit-area Voigt profiles times `intensity` on the grid x0 + i*dx.

    Full Lorentzian wings are kept. `freq` must be sorted ascending. `lorentz` is one half width, or
    an array with one for every line.
    """
    least = np.min(lorentz, initial=1.0) if np.ndim(lorentz) else lorentz
    if not (doppler >= 0 and least >= 0 and doppler + least > 0):
        raise ValueError("At least one line width must be greater than 0, and none negative.")
    freq = np.ascontiguousarray(freq, float)
    intensity = np.ascontiguousarray(intensity, float)
    if native.available():
        return native.voigt_sum(x0, dx, n, freq, intensity, doppler, lorentz)
    out = np.zeros(n)
    x = x0 + dx * np.arange(n)
    for i in range(0, len(freq), max(1, 4_000_000 // max(n, 1))):
        s = slice(i, i + max(1, 4_000_000 // max(n, 1)))
        each = np.asarray(lorentz)[s, None] if np.ndim(lorentz) else lorentz
        out += intensity[s] @ voigt_profile(x - freq[s, None], doppler * _S, each)
    return out


def decimate(y: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Minimum and maximum in each of `bins` equal slices, so narrow peaks survive."""
    y = np.ascontiguousarray(y, float)
    if native.available():
        return native.minmax(y, bins)
    edges = np.arange(bins) * len(y) // bins
    return np.minimum.reduceat(y, edges), np.maximum.reduceat(y, edges)
