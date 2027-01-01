"""Constants to line list."""
from __future__ import annotations

import numpy as np

from .. import native
from . import units as U
from .blas import one_thread
from .types import Levels, LineList

#: Strengths below this fraction of the strongest in a block pair are rounding noise.
_NOISE = 1e-20
MAX_LINES = 5_000_000
_TOO_MANY = f"More than {MAX_LINES:,} lines. Raise the intensity cutoff or lower J max."


class SimulationError(ValueError):
    """The inputs cannot produce a spectrum. The message is meant for the user."""


@one_thread()
def line_list(model, lower: Levels, upper: Levels, *, origin: float, temperature: float,
              dipole, units: str, cutoff: float = 1e-4, spin=None) -> LineList:
    """Absorption lines from `lower` to `upper`, in cm/molecule.

    S = 8 pi^3/(3hc) * nu * strength * [exp(-E'/kT) - exp(-E''/kT)] / Q

    `origin` is added to upper-state energies. When both states are the same object and the
    origin is 0 this gives the pure rotational spectrum. Lines weaker than `cutoff` times
    the strongest are dropped. `spin` gives the nuclear-spin weight g of every lower level; the
    intensity is multiplied by it, and Q sums g (2J + 1) exp(-E/kT).
    """
    if not temperature > 0:
        raise SimulationError("Temperature must be greater than 0 K.")
    if not 0 <= cutoff < 1:
        raise SimulationError("The intensity cutoff must be between 0 and 1.")
    kt = U.kt(temperature, units)
    e0 = lower.energy.min()
    boltz = np.exp(-(lower.energy - e0) / kt)
    if spin is not None:
        boltz = boltz * spin
    Q = float(((2 * lower.J + 1) * boltz).sum())
    if not Q > 0:
        raise SimulationError("The nuclear-spin weights leave no populated level.")
    scale = U.LINE_STRENGTH / (U.PER_WAVENUMBER[units] * Q)

    if native.available() and hasattr(model, "operators"):
        f, s, lo, up, best = _native_lines(model, lower, upper, dipole, scale * boltz, origin,
                                           kt, cutoff)
    else:
        f, s, lo, up, best = _numpy_lines(model, lower, upper, dipole, scale * boltz, origin,
                                          kt, cutoff)
    keep = np.flatnonzero(s > cutoff * best)
    keep = keep[np.argsort(f[keep], kind="stable")]
    return LineList(f[keep], s[keep], lo[keep], up[keep])


def _native_lines(model, lower, upper, dipole, weight, origin, kt, cutoff):
    pairs, terms = [], []
    for bl, bu in model.block_pairs(lower, upper):
        new = model.operators(lower, bl, upper, bu, dipole)
        if new:
            pairs.append((bl, bu, len(terms), len(new)))
            terms += new
    try:
        f, s, pair, i, j, best = native.line_list(
            lower, upper, np.array(pairs, np.int64), terms, weight=weight, origin=origin, kt=kt,
            cutoff=cutoff, noise=_NOISE, max_lines=MAX_LINES)
    except native.TooManyLines:
        raise SimulationError(_TOO_MANY) from None
    if pairs:
        start = np.array(pairs)[pair]
        i, j = (lower.offset[start[:, 0]] + i, upper.offset[start[:, 1]] + j)
    return f, s, i.astype(np.int32), j.astype(np.int32), best


def _numpy_lines(model, lower, upper, dipole, weight, origin, kt, cutoff):
    parts, best, kept = [], 0.0, 0
    for bl, bu in model.block_pairs(lower, upper):
        l0, l1 = lower.offset[bl], lower.offset[bl + 1]
        u0, u1 = upper.offset[bu], upper.offset[bu + 1]
        S = model.strengths(lower, bl, upper, bu, dipole)
        top = S.max(initial=0.0)
        if top == 0:
            continue
        nu = origin + upper.energy[u0:u1][None, :] - lower.energy[l0:l1][:, None]
        # 1 - exp(-nu/kT) written with expm1 so microwave lines keep full precision
        inten = weight[l0:l1][:, None] * S * nu * -np.expm1(-np.maximum(nu, 0) / kt)
        inten[(nu <= 0) | (S <= _NOISE * top)] = 0.0
        best = max(best, inten.max())
        i, j = np.nonzero(inten > cutoff * best)
        if len(i):
            kept += len(i)
            if kept > MAX_LINES:
                raise SimulationError(_TOO_MANY)
            parts.append((nu[i, j], inten[i, j], (l0 + i).astype(np.int32),
                          (u0 + j).astype(np.int32)))
    if not parts:
        z = np.empty(0)
        return z, z, z.astype(np.int32), z.astype(np.int32), 0.0
    return *(np.concatenate(c) for c in zip(*parts)), best


def log_partition(lower: Levels, temperature: float, units: str, spin=None) -> float:
    """Logarithm of sum g (2J + 1) exp(-E/kT). E counts from the zero of the Hamiltonian."""
    kt, e0 = U.kt(temperature, units), lower.energy.min()
    w = (2 * lower.J + 1) * np.exp(-(lower.energy - e0) / kt)
    total = float((w if spin is None else w * spin).sum())
    return float(np.log(total) - e0 / kt) if total > 0 else -np.inf


def line_shapes(lines: LineList, lower: Levels, upper: Levels, *, temperature: float, units: str,
                lorentz: float, lorentz_j=0.0, lorentz_jj=0.0, saturation=0.0, spin=None):
    """(intensities, Lorentz half widths) of the lines. The width is one number if all are alike.

    The width before saturation is lorentz + lorentz_j J' + lorentz_jj J'(J' + 1) with the J' of the
    upper level, at least 0. `saturation` is the parameter G = I/I_sat of a line whose strength is
    1 D^2 per M component of the lower level, and G grows with the strength. In the steady state of a
    two-level system the peak drops by 1 + G and the width grows by sqrt(1 + G): the area, which is
    the intensity here, drops by sqrt(1 + G). Between Doppler-broadened lines only the area changes.
    """
    intensity = lines.intensity
    if not (lorentz_j or lorentz_jj or saturation):
        return intensity, lorentz
    J = upper.rotational_J[lines.upper]
    width = np.maximum(lorentz + lorentz_j * J + lorentz_jj * J * (J + 1.0), 0.0)
    if saturation and len(lines):
        kt, e0 = U.kt(temperature, units), lower.energy.min()
        g, E = 2 * lower.J[lines.lower] + 1.0, lower.energy[lines.lower]
        log_q = log_partition(lower, temperature, units, spin) + e0 / kt
        pumped = (U.LINE_STRENGTH / U.PER_WAVENUMBER[units] * np.exp(-(E - e0) / kt - log_q) * g * lines.freq
                  * -np.expm1(-lines.freq / kt))
        if spin is not None:
            pumped = pumped * spin[lines.lower]
        power = np.sqrt(1 + saturation * intensity / pumped)
        intensity, width = intensity / power, width * power
    # a width of exactly 0 would make a line without Doppler width infinitely high
    return intensity, np.maximum(width, 1e-3 * width.max(initial=0.0))


def truncation(lower: Levels, temperature: float, units: str, spin=1.0) -> float:
    """Fraction of the population in the highest J block: a check that J max is enough."""
    w = spin * (2 * lower.J + 1) * np.exp(-(lower.energy - lower.energy.min()) / U.kt(temperature, units))
    J = lower.rotational_J
    return float(w[J == J.max()].sum() / w.sum())
