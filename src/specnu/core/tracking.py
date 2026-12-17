"""Follow levels by the overlap of their eigenvectors while the constants change.

Quantum numbers that rest on the energy order, or on the largest share of a mixed state, change
hands where two levels of one symmetry avoid each other. An assigned line must stay with its state.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

#: Levels closer than this fraction of the block's energy range are one level: their vectors
#: may turn into each other without any meaning.
_SAME = 1e-11


def follow(old, new, index) -> tuple[np.ndarray, np.ndarray]:
    """(indices in `new` of the levels `index` of `old`, squared overlaps).

    Both must come from one model and one set of basis functions. Inside each block the
    correspondence is one to one and has the largest total overlap.
    """
    index = np.asarray(index, np.int64)
    out, overlap = index.copy(), np.ones(len(index))
    if old is new or not len(index):
        return out, overlap
    if not np.array_equal(old.offset, new.offset):
        raise ValueError("The two sets of levels have different blocks.")
    block = np.searchsorted(old.offset, index, "right") - 1
    for b in np.unique(block):
        at = np.flatnonzero(block == b)
        start, stop = old.offset[b], old.offset[b + 1]
        s = np.abs(old.vectors[b].conj().T @ new.vectors[b]) ** 2
        here = np.arange(stop - start)
        best = s.argmax(1)
        if not np.array_equal(best, here):
            best = linear_sum_assignment(-s)[1] if len(np.unique(best)) < len(best) else best
        wanted = index[at] - start
        out[at] = start + best[wanted]
        e, f = old.energy[start:stop], new.energy[start:stop]
        tol = _SAME * (1 + np.abs(e).max())
        for k, w in zip(at, wanted):
            rows, cols = np.abs(e - e[w]) <= tol, np.abs(f - f[best[w]]) <= tol
            overlap[k] = s[np.ix_(rows, cols)].sum() / rows.sum()
    return out, np.minimum(overlap, 1.0)
