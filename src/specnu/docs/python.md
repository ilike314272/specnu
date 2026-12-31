# Using specnu from Python

Everything the app does is available in Python, with or without the web page. The model names are
listed on the [Models](models.md) page; `specnu.list_models()` gives them too.

## A first script

```python
import specnu

s = specnu.Session()                        # or specnu.Session("spin-rotation")
s.update({
    "te": 22500.06,
    "constants": {"excited": {"A": 5.585, "B": 1.4425, "C": 1.1515}},
    "params": {"temperature": 10, "jmax": 15},
})

lines = s.simulate().lines                  # arrays: lines.freq, lines.intensity
x, y = s.profile(22480, 22530, 20001)       # the spectrum with line shapes

s.load_data("examples/asymmetric-top.dat")  # a path, or a pair of arrays (x, y)
specnu.launch(s)                            # open this session in the browser
```

`launch` waits until you press Ctrl+C. In a notebook it returns at once:

```python
app = specnu.launch(s)
app.url                                     # open this address
app.close()                                 # when you are done
```

The page and your code share the session, so changes made in one are seen by the other. Reload the
page to show changes made from Python.

## Choose a model

```python
s = specnu.Session("symmetric-top")                    # a perpendicular band by default
s.update({"constants": {"ground": {"B": 0.8518, "A": 5.182},
                        "excited": {"B": 0.85, "A": 5.17, "Azeta": 1.2}},
          "params": {"temperature": 30, "jmax": 40, "mu_b": 1.0}})

m = specnu.Session("asymmetric-top-quadrupole")        # one nucleus, here 14N (2I = 2)
m.update({"units": "MHz", "mode": "rotational",
          "constants": {"ground": {"A": 9500.0, "B": 3700.0, "C": 2900.0,
                                   "chi_aa": -4.0, "chi_bb-cc": 1.5, "2I": 2}}})
```

Switching models keeps the constants with the same name.

## Assign and fit

```python
line = s.near(22509.12, tol=0.05)[0]        # the strongest simulated line there
s.assign(line["lower"], line["upper"], 22509.09, snap=0.02)
# ... more lines ...

s.update({"vary": {"excited": ["A", "B", "C"], "te": True}})
result = s.fit()
print(result.summary())
s.accept()                                  # or leave the session as it is

s.save("project.json")
s = specnu.Session.load("project.json")
```

Useful methods: `undo()`, `redo()`, `assignments()`, `update_assignment()`,
`remove_assignments()`, `remove_data()`. `s.state` is a copy of all settings. A value that is not
allowed raises an error that names the field, and changes nothing.

## Fit the whole spectrum

```python
bounds = {("excited", "A"): (5.3, 5.9), ("excited", "B"): (1.40, 1.48),
          ("excited", "C"): (1.11, 1.19), ("te", "te"): (22498, 22502)}

r = s.fit_profile(bounds, seed=0)           # about ten seconds
print(r.summary())
r.params                                    # value, error and bounds of each parameter
r.samples                                   # draws from the posterior, one column per parameter
r.solutions                                 # all solutions found, with their probabilities
s.accept()
```

The states are `ground`, `excited`, `te` (name `te`), `params` (every parameter except `jmax` and `cutoff`)
and, with several bands, `band` (`weight`, `energy`). A third item names another band than the selected one:
`("te", "te", "b2")`. Without bounds, those of `s.profile_bounds()` are used. Other arguments:
`loss="wasserstein"`, `lo=` and `hi=` for a part of the spectrum, `trials=` for a longer search, `live=`
for a finer error estimate, and `progress=` and `cancel=` for long runs. The same seed gives the same
result on the same computer.

The two losses are also available alone. Rows of `a` are compared with the spectrum `b`:

```python
from specnu.core.transport import sinkhorn, wasserstein
sinkhorn(a, b, dx, blur=0.5)                # blur and dx in the same units
```

## Several bands

```python
s = specnu.Session("linear-singlet")        # the first band has the id "b1"
hot = s.add_band("hot band")                # a copy, which is now selected; returns "b2"
s.update({"te": 22498.2, "band": {"energy": 63.4, "share": {"excited": "b1"}}})

s.select_band("b1")                         # update, assign, ... work on the selected band
s.switch_band(hot, False)                   # leave it out
s.remove_band(hot)

s.band_list()                               # id, title, model and more of every band
lines = s.spectrum()                        # all bands: freq, intensity, band, index
s.simulate()                                # only the selected band: levels and lines
```

`band` takes `name`, `on`, `weight`, `energy`, `species` and `share`. Fits use all bands that are on, and
`s.varied()` lists what they vary.

## Assign automatically

```python
r = s.auto_assign()                         # or tolerance=0.2, in the session's units
r.found, r.expected, r.chance               # 29 of 29 lines have a peak, 0 would by chance
r.params                                    # the fitted constants
r.fit                                       # the fit to the lines, or None if too few stand alone
s.accept()                                  # adds the lines and takes over the fitted constants
```

## Levels, lines and spin weights

```python
from specnu import tables
t = tables.levels(s, "ground", filter="J<=5 Ka=1", sort="E")
t["rows"][0]["label"], t["rows"][0]["E"]
open("lines.tsv", "w").write(tables.to_tsv(tables.lines(s, filter="int>0.01", limit=None)))

s.model.spin_classes                        # which levels spin_1, spin_2, ... belong to
s.update({"params": {"spin_1": 1, "spin_2": 3, "spin_3": 3, "spin_4": 1}})
```

## Old SpecView files

```python
s = specnu.Session.load("old.svw")          # or an .asn file
print(*s.notes, sep="\n")                   # what was changed, and what differs

from specnu import legacy
doc = legacy.read("old.svw")                # the numbers in the file, not converted
doc.model, doc.ground, doc.lines
```

## Saved calculations

Slow simulations are stored in a small database and reused. A change to a model's code makes its
old results unused. Set the environment variable `SPECNU_CACHE=0` to turn this off, or
`SPECNU_CACHE_DIR` to choose another folder.

You can cache your own calculations too. Put the function in a `.py` file, so that specnu can tell
when its code changes; functions typed into a notebook are always run again.

```python
# in myscan.py
import numpy as np
from specnu import cache

def scan(a, b):
    def compute():
        x = np.linspace(a, b, 1000) ** 2    # your slow calculation
        return {"x": x}, {"note": "done"}   # named arrays, and a small dictionary
    return cache.default().call("my-scan", [a, b], compute)

arrays, info = scan(0.0, 1.0)
```

The list must contain every input that `compute` uses.

## Very large matrices

`specnu.sparse` finds a few eigenvalues of large symmetric or Hermitian sparse matrices. The
models do not need it.

```python
from specnu.sparse import solve

r = solve(H, 10)                            # the 10 lowest
r.values, r.vectors, r.converged
```

A matrix in memory is solved there with the fastest suitable method. One too large for memory is
written to disk in pieces with `CSRBuilder`. `solve` then loads it if it fits into free memory,
keeps it compressed in memory if only that fits, and otherwise works from disk with a
Jacobi-Davidson solver. `r.storage` and `r.reason` say what it chose.

Ask for eigenvalues nearest a value with `which=value`. Without a factorisation this is slow deep
inside the spectrum: with thousands of levels below the target it can take many minutes. Always
check `r.converged`.

## Add a model

The [Developer guide](developer.md#add-a-model) explains the contract and the tests a model needs,
with a complete small example. In short: write a class with the members listed in
[`models/base.py`](../models/base.py), and register it:

```python
specnu.register_model(MyModel())
```

It then appears in the **Model** menu. Two things make a model fast:

- **`operators(...)`** gives the dipole operator between two blocks as sparse matrices. With it the
  line list is calculated by the compiled code. `core.blocks.strengths` turns the same matrices into
  `strengths(...)`.
- **`core.blocks.solve_blocks`** diagonalises many small matrices at once on the P-cores.

Both fall back to numpy if the compiled part is missing. A model whose energy matrix is linear in its
constants, and that has `operators(...)`, also works with the fast whole-spectrum fit.

The simplest built-in model,
[`asymmetric_top.py`](../models/asymmetric_top.py), is a good pattern. Its tests in
[`tests/test_core.py`](../../../tests/test_core.py) show what to check: symmetry, known formulas, and
derivatives against small steps.

## Speed

```
python -m specnu.native.build               build the compiled part (Windows, Visual Studio C++ tools)
python -m specnu.bench                      measure this computer, about 5 minutes
python -m specnu.bench --only "line list"   only some cases
python -m specnu.bench --json result.json   keep all numbers
```

`specnu.native.info()` tells whether the compiled part is in use and, if not, why. Set
`SPECNU_NATIVE=0` to do without it. Results: [Benchmarks](benchmarks.md).
