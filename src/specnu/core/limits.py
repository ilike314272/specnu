"""How high J may go: as far as the eigenvectors fit into free memory."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .simulate import SimulationError

#: No calculation goes beyond this J, whatever the memory.
MAX_JMAX = 2000
_PROBE = 24
#: Peak memory in units of the eigenvectors: solving and sorting hold them twice for a while.
_PEAK = 2.5


@lru_cache(64)
def _growth(model, fixed):
    """Coefficients of the memory of the eigenvectors as a polynomial in J max. Blocks grow like J,
    so it is a cubic for matrices and a straight line for the 2 x 2 blocks of linear molecules."""
    c = np.array([k.default for k in model.constants], float)
    for k, v in fixed:
        c[k] = v
    levels = model.levels(c, _PROBE)
    top = np.array([levels.rotational_J[min(a, len(levels) - 1)] for a in levels.offset[:-1]])
    size = np.array([v.nbytes for v in levels.vectors], float)
    J = np.arange(_PROBE // 2, _PROBE + 1)
    return np.polyfit(J, [size[top <= j + 0.5].sum() for j in J], 3)


def needed(model, constants, jmax) -> float:
    """Bytes that a calculation of these states, a list of arrays of constants, holds at its peak."""
    total = 0.0
    for c in constants:
        fixed = tuple((k, float(c[k])) for k, q in enumerate(model.constants) if q.kind == "count")
        total += max(float(np.polyval(_growth(model, fixed), jmax)), 0.0)
    return _PEAK * total


def check(jobs, jmax) -> None:
    """Raise SimulationError if the states in `jobs`, [(model, [constants, ...]), ...], do not fit."""
    if jmax <= 60:
        return
    from ..sparse.policy import usable_ram
    free = usable_ram()

    def total(j):
        return sum(needed(m, c, j) for m, c in jobs)
    if total(jmax) <= free:
        return
    low, high = 0, int(jmax)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if total(mid) <= free else (low, mid)
    raise SimulationError(f"J max {jmax} needs about {total(jmax) / 2 ** 30:.1f} GB of memory, and "
                          f"{free / 2 ** 30:.1f} GB can be used now. J max {low} would fit.")


__all__ = ["MAX_JMAX", "check", "needed"]
