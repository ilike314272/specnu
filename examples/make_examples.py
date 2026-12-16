"""Make the example spectra used in the guide: simulated lines plus noise, no real data."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from specnu import Session  # noqa: E402

EXAMPLES = {
    # name: (model, changes to the starting values, range)
    "asymmetric-top.dat": ("asymmetric-top", {
        "te": 22500.06, "constants": {"excited": {"A": 5.585, "B": 1.4425, "C": 1.1515}}},
        (22480, 22530)),
    "spin-rotation.dat": ("spin-rotation", {
        "te": 22500.0, "constants": {"ground": {"eaa": -0.03, "ebb": -0.12, "ecc": 0.01},
                                     "excited": {"A": 5.585, "B": 1.4425, "C": 1.1515}}},
        (22480, 22530)),
}


def make(name):
    model, changes, (lo, hi) = EXAMPLES[name]
    s = Session(model)
    s.update(changes)
    x, y = s.profile(lo, hi, round((hi - lo) / 0.004) + 1)
    rng = np.random.default_rng(1)
    y = y / y.max() + rng.normal(0, 0.008, len(y)) + 0.05
    np.savetxt(HERE / name, np.column_stack([x, y]), "%.3f %.4f",
               header=f"{model}: simulated with noise, 10 K\nwavenumber/cm-1 signal")


if __name__ == "__main__":
    for n in EXAMPLES:
        make(n)
