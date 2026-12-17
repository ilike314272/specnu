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
    excited: float | None = None    # default for the excited state, if different
    kind: str = "energy"        # "energy" follows the units; "dipole", in debye, does not and can only
    lo: float = -1e30           # be fitted to a whole spectrum; "count", an integer from lo to hi, never
    hi: float = 1e30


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

    # Optional: operators(lower, b_lo, upper, b_up, dipole) -> [(weight, matrix, row, column,
    # group)], the dipole operator between the bases of two blocks as real CSR matrices
    # (core.blocks.real_csr) at a position. Groups add as intensities, terms in a group as
    # amplitudes: core.blocks.strengths(...) turns it into strengths(). The native line list
    # needs it and is much faster than strengths().
    # Optional: dipole(mu, ground, excited) -> tuple handed to strengths() instead of `mu`, for
    # models whose constants include further dipole components.
    # Optional: jmax_for(qn) -> int, the smallest jmax containing these levels. Needed only
    # if the model has no quantum number called "J" that jmax limits directly.

    # Optional: spin_classes, up to 4 names, and spin_class(levels) -> index into them per level:
    # the symmetry classes that may have different nuclear-spin weights.
    # Optional: exact_labels = True if the quantum numbers never change hands between levels that
    # avoid each other. Otherwise a fit follows the levels by their eigenvectors.

    def format_qn(self, qn: np.ndarray) -> str: ...
