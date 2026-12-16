"""Constants to line list."""
from __future__ import annotations

import numpy as np

from . import units as U
from .blas import one_thread
from .types import Levels, LineList

#: Strengths below this fraction of the strongest in a block pair are rounding noise.
_NOISE = 1e-20
MAX_LINES = 5_000_000


class SimulationError(ValueError):
    """The inputs cannot produce a spectrum. The message is meant for the user."""


@one_thread()
def line_list(model, lower: Levels, upper: Levels, *, origin: float, temperature: float,
              dipole, units: str, cutoff: float = 1e-4) -> LineList:
    """Absorption lines from `lower` to `upper`, in cm/molecule.

    S = 8 pi^3/(3hc) * nu * strength * [exp(-E'/kT) - exp(-E''/kT)] / Q

    `origin` is added to upper-state energies. When both states are the same object and the
    origin is 0 this gives the pure rotational spectrum. Lines weaker than `cutoff` times
    the strongest are dropped. No nuclear-spin weights are applied.
    """
    if not temperature > 0:
        raise SimulationError("Temperature must be greater than 0 K.")
    if not 0 <= cutoff < 1:
        raise SimulationError("The intensity cutoff must be between 0 and 1.")
    kt = U.kt(temperature, units)
    e0 = lower.energy.min()
    boltz = np.exp(-(lower.energy - e0) / kt)
    Q = float(((2 * lower.J + 1) * boltz).sum())
    scale = U.LINE_STRENGTH / (U.PER_WAVENUMBER[units] * Q)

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
        inten = scale * nu * S * boltz[l0:l1][:, None] * -np.expm1(-np.maximum(nu, 0) / kt)
        inten[(nu <= 0) | (S <= _NOISE * top)] = 0.0
        best = max(best, inten.max())
        i, j = np.nonzero(inten > cutoff * best)
        if len(i):
            kept += len(i)
            if kept > MAX_LINES:
                raise SimulationError(f"More than {MAX_LINES:,} lines. Raise the intensity "
                                      "cutoff or lower J max.")
            parts.append((nu[i, j], inten[i, j], (l0 + i).astype(np.int32),
                          (u0 + j).astype(np.int32)))
    if not parts:
        z = np.empty(0)
        return LineList(z, z, z.astype(np.int32), z.astype(np.int32))
    f, s, lo, up = (np.concatenate(c) for c in zip(*parts))
    keep = np.flatnonzero(s > cutoff * best)
    keep = keep[np.argsort(f[keep], kind="stable")]
    return LineList(f[keep], s[keep], lo[keep], up[keep])


def truncation(lower: Levels, temperature: float, units: str) -> float:
    """Fraction of the population in the highest J block: a check that J max is enough."""
    w = (2 * lower.J + 1) * np.exp(-(lower.energy - lower.energy.min()) / U.kt(temperature, units))
    return float(w[lower.J == lower.J.max()].sum() / w.sum())
