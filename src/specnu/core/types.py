"""Array containers shared by models, simulation and fitting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Levels:
    """All energy levels of one electronic/vibrational state.

    Levels are stored block by block. Block ``b`` holds levels ``offset[b]:offset[b+1]``,
    and column ``i`` of ``vectors[b]`` is the eigenvector of level ``offset[b] + i``.
    """
    J: np.ndarray               # (n,) total angular momentum, may be half-integer
    qn: np.ndarray              # (n, n_qn) int32, e.g. J, Ka, Kc
    energy: np.ndarray          # (n,) float64
    offset: np.ndarray          # (n_blocks + 1,) int64
    vectors: tuple              # per block, (dim, dim) float64
    rotation: np.ndarray | None = None  # (n,) rotational J where J holds something else (M-resolved levels)

    def __len__(self):
        return len(self.energy)

    @property
    def rotational_J(self) -> np.ndarray:
        """The rotational quantum number, for line widths and the J max check."""
        return self.J if self.rotation is None else self.rotation


@dataclass(frozen=True)
class LineList:
    """Transitions as columns, sorted by frequency."""
    freq: np.ndarray            # float64, absolute (includes Te), session units
    intensity: np.ndarray       # float64, cm/molecule
    lower: np.ndarray           # int32, index into the lower Levels
    upper: np.ndarray           # int32, index into the upper Levels

    def __len__(self):
        return len(self.freq)
