# Python interface

Everything the app does is available from Python, with or without the web page. The central object
is `specnu.Session`: one project with its model, constants, bands, measured data, assignments and
undo history. The app itself is a `Session` with a web page in front of it.

The examples on this page continue from each other. Run them in order from the specnu folder, so
that the path `examples/asymmetric-top.dat` is found. Model names are listed on the
[Models overview](models.md); `specnu.list_models()` returns them too.

## A first script

```python
import specnu

s = specnu.Session()                        # the asymmetric top; or specnu.Session("spin-rotation")
s.update({
    "te": 22500.06,
    "constants": {"excited": {"A": 5.585, "B": 1.4425, "C": 1.1515}},
    "params": {"temperature": 10, "jmax": 15},
})

result = s.simulate()                       # levels and lines of the selected band
lines = result.lines                        # arrays: lines.freq, lines.intensity, ...
x, y = s.profile(22480, 22530, 20001)       # the spectrum with line shapes, on 20001 points
s.load_data("examples/asymmetric-top.dat")  # a file name, or a pair of arrays (x, y)
print(len(lines), "lines; data sets:", [d["name"] for d in s.data_list()])
```

`update` takes a partial state, as in the project file (see
[Developer guide: state](developer.md#the-state-and-the-project-file)). A value that is not allowed
raises `specnu.session.InputError`, which names the field, and nothing is changed. `s.state` returns
a copy of the whole state.

## Open the session in the browser

```python
# not run in tests: launch waits for Ctrl+C in a script
specnu.launch(s)
```

In a script, `launch` waits until you press Ctrl+C. In Jupyter, IPython or an interactive
interpreter it returns at once:

```python
# not run in tests: opens a browser window
app = specnu.launch(s)
app.url                                     # the address of the page
app.close()                                 # stop the server when you are done
```

The page and your code share the session, so a change made in one is seen by the other. The page
looks for changes when its window comes back to the front; reload it to be sure.

## Choose a model

```python
sym = specnu.Session("symmetric-top")       # a perpendicular band by default
sym.update({"constants": {"ground": {"B": 0.8518, "A": 5.182},
                          "excited": {"B": 0.85, "A": 5.17, "Azeta": 1.2}},
            "params": {"temperature": 30, "jmax": 40, "mu_b": 1.0}})

hfs = specnu.Session("asymmetric-top-quadrupole")   # one nucleus, here 14N (2I = 2)
hfs.update({"units": "MHz", "mode": "rotational",
            "constants": {"ground": {"A": 9500.0, "B": 3700.0, "C": 2900.0,
                                     "chi_aa": -4.0, "chi_bb-cc": 1.5, "2I": 2}}})
print(len(sym.simulate().lines), len(hfs.simulate().lines))
```

Changing the model of a session with `s.update({"model": "spin-rotation"})` keeps the constants that
have the same name in both models.

## Assign and fit

`near` lists the simulated lines close to a position, strongest first. `assign` pairs a line with a
measured position; with `snap` it moves to the top of the nearest measured peak within that
distance.

```python
for target in (22504.9, 22509.1, 22513.0, 22516.8, 22520.6, 22495.5, 22491.6):
    line = s.near(target, tol=0.3)[0]                   # the strongest line there
    s.assign(line["lower"], line["upper"], line["freq"], snap=0.05)

s.update({"vary": {"excited": ["A", "B", "C"], "te": True}})
fit = s.fit()
print(fit.message)
s.accept()                                  # take the new constants; s.undo() brings the old ones back

s.save("project.json")
s = specnu.Session.load("project.json")
```

Other methods: `undo()`, `redo()`, `assignments()`, `update_assignment()`,
`remove_assignments()`, `remove_data()`, `reject_outliers()`, `round_constants()`,
`parameter_tests()` and `check_derivatives()`. The result of `fit()` carries all statistics
described in [Fitting and statistics](fitting.md).

## Assign automatically

```python
r = s.auto_assign()                         # or tolerance=0.2, in the units of the session
print(r.found, "of", r.expected, "lines have a peak;", round(r.chance), "would by chance")
s.accept()                                  # adds the lines and takes over the fitted constants
```

`r.params` holds the fitted constants and `r.fit` the fit to the lines (None if too few lines stand
alone).

## Fit the whole spectrum

```python
# not run in tests: about ten seconds with the compiled code, much longer without it
bounds = {("excited", "A"): (5.3, 5.9), ("excited", "B"): (1.40, 1.48),
          ("excited", "C"): (1.11, 1.19), ("te", "te"): (22498, 22502)}
r = s.fit_profile(bounds, seed=0)
print(r.summary())
r.params                                    # value, error and bounds of each parameter
r.samples                                   # draws from the posterior, one column per parameter
r.solutions                                 # all solutions found, with their probabilities
s.accept()
```

A bound is keyed by `(state, name)`. The states are `ground`, `excited`, `te` (name `te`),
`params` (every parameter except `jmax` and `cutoff`) and, with several bands, `band` (names
`weight` and `energy`). A third item names a band other than the selected one:
`("te", "te", "b2")`. Without bounds, those of `s.profile_bounds()` are used.

Other arguments: `loss="wasserstein"`; `lo=` and `hi=` to use part of the spectrum; `trials=` for a
longer search; `live=` for a finer error estimate; `progress=` and `cancel=` for long runs. The same
seed gives the same result on the same computer.

The two distances used to compare spectra are available on their own. Each row of `a` is compared
with the spectrum `b`:

```python
import numpy as np
from specnu.core.transport import sinkhorn, wasserstein

grid = np.linspace(0, 10, 512)
b = np.exp(-(grid - 5.0) ** 2)
a = np.array([np.exp(-(grid - c) ** 2) for c in (5.0, 5.5, 7.0)])
d = sinkhorn(a, b, grid[1] - grid[0], blur=0.5)
print(np.round(d, 2) + 0.0)                 # about 0, 0.11, 1.11: it grows with the shift
```

## Several bands

```python
lin = specnu.Session("linear-singlet")      # the first band has the id "b1"
hot = lin.add_band("hot band")              # a copy, now selected; returns its id, "b2"
lin.update({"te": 22498.2, "band": {"energy": 63.4, "share": {"excited": "b1"}}})

lin.select_band("b1")                       # update, assign, ... act on the selected band
lin.switch_band(hot, False)                 # leave it out of the spectrum and the fits
print([b["title"] for b in lin.band_list()])
spectrum = lin.spectrum()                   # all bands: freq, intensity, band, index
lin.remove_band(hot)
```

`band` takes `name`, `on`, `weight`, `energy`, `species` and `share`. Fits use all bands that are
switched on, and `varied()` lists what they vary.

## Tables of levels and lines

```python
from specnu import tables

t = tables.levels(s, "ground", filter="J<=5 Ka=1", sort="E")
print(t["total"], "levels; first:", t["rows"][0]["label"])
text = tables.to_tsv(tables.lines(s, filter="int>0.01", limit=None))   # tab-separated text

print(s.model.spin_classes)                 # which levels spin_1, spin_2, ... belong to
s.update({"params": {"spin_1": 1, "spin_2": 3, "spin_3": 3, "spin_4": 1}})
```

The filter syntax is described in the [User guide](guide.md#the-levels-tab).

## Old SpecView files

```python
# not run in tests: needs an old SpecView file
s = specnu.Session.load("old.svw")          # or an .asn file
print(*s.notes, sep="\n")                   # what was converted, and what differs

from specnu import legacy
doc = legacy.read("old.svw")                # the numbers in the file, not converted
doc.model, doc.ground, doc.lines
```

## Saved calculations

Slow simulations are stored in a small database and reused (see
[How specnu works](how-it-works.md#saved-calculations)). A change to a model's code makes its old
results unused. Set the environment variable `SPECNU_CACHE=0` to turn this off, or
`SPECNU_CACHE_DIR` to choose another folder.

You can cache your own calculations too. Put the function in a `.py` file, so that specnu can tell
when its code changes; functions typed into a notebook are always run again.

```python
import numpy as np
from specnu import cache

def scan(a, b):
    def compute():
        x = np.linspace(a, b, 1000) ** 2    # your slow calculation
        return {"x": x}, {"note": "done"}   # named arrays, and a small dictionary
    return cache.default().call("my-scan", [a, b], compute)

arrays, info = scan(0.0, 1.0)
```

The list `[a, b]` must contain every input that `compute` uses.

## Very large matrices

`specnu.sparse` finds a few eigenvalues of a large symmetric or Hermitian sparse matrix. The models
do not need it; it is there for your own Hamiltonians.

```python
import scipy.sparse as sp
from specnu.sparse import solve

n = 20000
H = sp.diags([np.full(n - 1, -1.0), np.arange(n) * 1e-3 + 2.0, np.full(n - 1, -1.0)],
             [-1, 0, 1], format="csr")
r = solve(H, 5)                             # the 5 lowest eigenvalues
print(r.converged, r.storage)
```

A matrix in memory is solved there with the fastest suitable method. A matrix too large for memory
is written to disk in pieces with `CSRBuilder`. `solve` then loads it if it fits into free memory,
keeps it compressed in memory if only that fits, and otherwise works from disk with a
Jacobi–Davidson solver. `r.storage` and `r.reason` say what it chose.

Ask for the eigenvalues nearest a value with `which=value`. Deep inside the spectrum this is slow:
with thousands of levels below the target it can take many minutes. Always check `r.converged`.

## Add a model

A model is a Python object that turns constants into energy levels and line strengths. Register it
with `specnu.register_model(model)` and it appears in the **Model** menu of the app. The
[Developer guide](developer.md#add-a-model) explains the contract and the tests a model needs, with
a complete small example.

## Speed

```
python -m specnu.native.build               build the compiled code (Windows, Visual Studio C++ tools)
python -m specnu.bench                      measure this computer, about 5 minutes
python -m specnu.bench --only "line list"   only some cases
python -m specnu.bench --json result.json   keep all numbers
```

`specnu.native.info()` says whether the compiled code is in use and, if not, why. Set
`SPECNU_NATIVE=0` to run without it. Results: [Benchmarks](benchmarks.md).
