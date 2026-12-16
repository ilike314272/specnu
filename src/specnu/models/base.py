"""The contract a molecular model must satisfy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from ..core.types import Levels


@dataclass(frozen=True)
class Constant:
    name: str
    default: float              # cm-1
    help: str = ""


class Model(Protocol):
    name: str                   # stable id used in files and the API
    title: str
    constants: Sequence[Constant]
    qn_names: Sequence[str]

    def levels(self, constants: np.ndarray, jmax: int) -> Levels:
        """Diagonalise every block up to `jmax`. `constants` follows `self.constants`."""

    def block_pairs(self, lower: Levels, upper: Levels) -> list[tuple[int, int]]:
        """Block pairs connected by the dipole operator."""

    def strengths(self, lower: Levels, b_lo: int, upper: Levels, b_up: int,
                  dipole: Sequence[float]) -> np.ndarray:
        """Line strengths in D^2 summed over M, shape (n_lower, n_upper)."""

    def derivatives(self, levels: Levels, index: np.ndarray) -> np.ndarray:
        """dE/dC for the given levels, shape (len(index), n_constants)."""

    # Optional: jmax_for(qn) -> int, the smallest jmax containing these levels. Needed only
    # if the model has no quantum number called "J" that jmax limits directly.

    def format_qn(self, qn: np.ndarray) -> str: ...
