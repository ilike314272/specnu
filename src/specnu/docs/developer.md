# Developer guide

How the code is laid out, how to test and build it, and how to add a model, a kernel or a page.
The design notes, the review of the old SpecView and the reference models are in
[`docs/agents`](../../../docs/agents/README.md) in the repository.

## Rules of the code base

- **Plain, systems-level Python.** numpy, scipy and the standard library only; no web framework, no
  plotting library, no build tool beyond setuptools. The web page is hand-written HTML, CSS and
  JavaScript without libraries.
- **Correct before fast.** Every model is checked against an independent calculation: a closed
  formula, a different basis, a brute-force matrix, or a sum rule. A speed-up must give the same
  numbers as the code it replaces.
- **Hot loops in C++ and MASM**, built with MSVC for Windows x64 and tuned for Alder Lake. Every
  compiled kernel has a numpy twin that gives the same result, and the tests compare them.
- **Messages for people.** Errors that reach the user are `InputError` or `SimulationError` with a
  sentence that says what to do, and the name of the field that caused it.
- **Nothing leaves the computer.** The server listens on 127.0.0.1, checks the host name and a
  per-launch token, and serves files only from fixed lists.

## Layout

```
src/specnu/
  __main__.py        command line: the app, the docs, the cache
  session.py         the project: constants, bands, data, assignments, undo history
  server.py          local HTTP server and its JSON API
  web/               the page: index.html, app.js (state, forms, tables), plot.js (canvas plot)
  models/            one file per family of models, registered in models/__init__.py
  core/              simulation: blocks, line list, profile, batch, transport, limits, units
  fit.py             least squares on assigned lines, level tracking
  profilefit.py      whole-spectrum fit: search, polish, nested sampling
  autoassign.py      automatic assignment
  tables.py          level and line tables with filters
  legacy.py          old SpecView .svw and .asn files
  data.py            reading measured spectra
  cache.py           saved calculations in SQLite
  sparse/            very large matrices: in memory, compressed, or on disk
  native/            C++ and MASM kernels, the build script, the ctypes binding
  bench.py           benchmarks
  docs/              this documentation and its web server
tests/               unittest suites, one per area
docs/agents/         design notes and reviews for developers
docs/make_pictures.py  retakes the screenshots
examples/            simulated example spectra
```

## Set up, test, build

```
pip install -e .
python -m specnu.native.build        # Windows, Visual Studio C++ tools (cl, ml64, link)
python -m unittest                   # all tests, about 6 minutes
python -m unittest tests.test_new_models
```

Run the tests both with and without the compiled code. Without it, set `SPECNU_NATIVE=0`; a few
whole-spectrum fits are skipped then, because they take very long in numpy:

```
$env:SPECNU_NATIVE = "0"; python -m unittest
```

`specnu.native.info()` says whether the compiled part is in use and, if not, why.

## The flow of one request

1. `web/app.js` sends a change, for example `POST /api/update` with `{"constants": {...}}`, with the
   launch token in a header.
2. `server.py` checks host, origin and token, finds the handler in `ROUTES`, and calls `Session.update`.
3. `Session` validates the change, records it for undo, and works out what has to be recalculated.
4. `Session.simulate` asks each band's model for levels (through the cache), builds the line list in
   `core.simulate`, and `core.profile` draws the spectrum.
5. The server answers with the new state; the page asks `GET /api/view` for the visible range.

Long work (fits) runs in a job thread: `POST /api/fit/profile` returns a job id, the page polls
`GET /api/fit/job` for progress and can `POST /api/fit/cancel`.

| Route | Method | Purpose |
|---|---|---|
| `state` | GET | The whole state of the project |
| `update`, `undo`, `redo` | POST | Change constants and settings; history |
| `bands`, `band/<id>` | POST, DELETE | Add, change, select, switch on or off, remove bands |
| `view` | GET | Simulated and measured spectrum of a range, reduced for the plot |
| `data`, `data/<id>` | POST, DELETE | Add or remove a measured spectrum |
| `near`, `assign`, `assignment/<id>`, `assignments/remove` | GET, POST | Assignments |
| `fit`, `fit/accept`, `fit/bounds`, `fit/profile`, `fit/assign` | POST | Fits |
| `fit/job`, `fit/cancel` | GET, POST | Progress of a long fit |
| `table/<name>` | GET | Level and line tables |
| `open`, `export/<kind>` | POST, GET | Project files and exports |
| `cache`, `cache/clear` | GET, POST | Saved calculations |

The documentation is served without a token under `/docs/`.

## The model contract

A model is any object with the members of the `Model` protocol in
[`models/base.py`](../models/base.py). Energies are in the units of the constants; nothing in a model
knows about units.

| Member | Required | What it is |
|---|---|---|
| `name`, `title` | yes | Id in files and the API; name in the menu |
| `constants` | yes | Sequence of `Constant(name, default, help, excited, kind, lo, hi)` |
| `qn_names` | yes | Names of the quantum numbers; `"J"` (or `jmax_for`) tells the fit the largest J |
| `levels(constants, jmax)` | yes | A `Levels`: J, labels, energies, block offsets, eigenvectors per block |
| `block_pairs(lower, upper)` | yes | Pairs of blocks the dipole connects |
| `strengths(lower, b_lo, upper, b_up, dipole)` | yes | Line strengths in D², summed over M |
| `derivatives(levels, index)` | yes | $\partial E/\partial c_k$ for the fit |
| `format_qn(qn)` | yes | A label such as `2(1,2)` |
| `operators(...)` | for speed | The dipole as sparse matrices between block bases; enables the compiled line list and the fast batch |
| `dipole(mu, ground, excited)` | optional | Extra numbers handed to `operators`, for example Λ of each state |
| `jmax_for(qn)` | optional | Largest J needed for these labels, if there is no `"J"` |
| `spin_classes`, `spin_class(levels)` | optional | Up to four nuclear-spin classes |
| `exact_labels` | optional | True if labels never swap; the fit then skips tracking |

`kind` of a constant: `"energy"` (fitted, follows the units), `"count"` (a whole number such as a
spin, never fitted, may change the basis), or `"dipole"` (in debye, fitted only to a whole spectrum).

**Conventions that keep things fast and right:**

- Put degenerate levels in different blocks. The batch path of the whole-spectrum fit rebuilds and
  re-solves each block, and members of a degenerate pair that share a block would mix.
- Make $H$ linear in the energy constants. The fit's derivatives and the batch path rely on it.
- `Levels.J` is the degeneracy: the partition function counts every level $2J+1$ times. A model with
  hyperfine structure stores $F$ there.

## Add a model

1. Write `src/specnu/models/my_model.py` with a class that has the members above. The
   [symmetric top](../models/symmetric_top.py) is a short, complete example with a diagonal
   Hamiltonian; the [asymmetric top](../models/asymmetric_top.py) shows tridiagonal blocks and
   `solve_blocks`.
2. Register it in `models/__init__.py`: `register_model(MyModel())`. It now appears in the app.
3. Add an entry to `MOLECULES` in `bench.py`; a test checks that every model has one.
4. Write tests in `tests/`. Check at least:
   - energies against a closed formula or a brute-force matrix (`numpy.linalg.eigvalsh`);
   - a special case against an existing model;
   - `derivatives` against central differences, or $\sum_k c_k\,\partial E/\partial c_k = E$ when $H$ is
     linear;
   - a sum rule of the strengths, for example $\sum_f |\mu_{if}|^2$ from one level;
   - that it runs in a `Session`.
5. The loops in `test_bands`, `test_native_physics` and `test_tracking` run every registered model
   through the batch path, the compiled code and level tracking.
6. Document it on the [Models](models.md) page, with its formula.

A minimal sketch:

```python
import numpy as np
from specnu.core.blocks import real_csr, strengths
from specnu.core.types import Levels
from specnu.models import Constant, register_model


class LinearRotor:
    name, title = "my-linear-rotor", "Linear rotor (example)"
    qn_names = ("J",)
    exact_labels = True
    constants = (Constant("B", 1.9, "Rotational constant"), Constant("D", 0.0, "Distortion"))

    def levels(self, c, jmax):
        J = np.arange(jmax + 1)
        x = J * (J + 1.0)
        return Levels(J.astype(np.int32), J[:, None].astype(np.int32), c[0] * x - c[1] * x * x,
                      np.arange(jmax + 2, dtype=np.int64), tuple(np.ones((1, 1)) for _ in J))

    def block_pairs(self, lower, upper):
        return [(j, j + d) for j in range(len(lower)) for d in (-1, 1) if 0 <= j + d < len(upper)]

    def operators(self, lower, j, upper, k, dipole):
        hl = (j + 1.0) if k == j + 1 else float(j)          # Hönl-London factor of a Σ-Σ line
        return [(dipole[0], real_csr(np.array([[np.sqrt(hl)]])), 0, 0, 0)] if dipole[0] else []

    def strengths(self, lower, j, upper, k, dipole):
        return strengths(self.operators(lower, j, upper, k, dipole),
                         lower.vectors[j], upper.vectors[k])

    def derivatives(self, levels, index):
        x = levels.J[index] * (levels.J[index] + 1.0)
        return np.column_stack([x, -x * x])

    def format_qn(self, qn):
        return f"J={qn[0]}"


register_model(LinearRotor())
```

## Compiled code

`native/` holds `kernels.h`, the C++ files and `kernels.asm`. `python -m specnu.native.build` finds
the MSVC tools, compiles with AVX2 and FMA, assembles the MASM file and links
`specnu_native.dll` next to the sources. `native/__init__.py` loads it with `ctypes`, checks the ABI
number and the CPU, and exposes Python functions. Each of them has a numpy fallback elsewhere in the
code.

To add a kernel: declare it in `kernels.h`, implement it, raise `SPECNU_ABI` in `kernels.h` and
`_ABI` in `native/__init__.py`, bind it in `native/__init__.py`, and add a test in `tests/test_native.py` that
compares it with the numpy version. Parallel loops use `parallel_for`, which runs on the P-cores.

## Saved calculations

`cache.py` hashes the inputs and the source of all code involved, so most changes need nothing. If a
model reads data files or module-level settings, put them into the inputs. A change to the format of
stored results needs a new `FORMAT` number in `cache.py`.

## Documentation

The pages are Markdown files in `src/specnu/docs/`. They read the same on GitHub and in
`python -m specnu docs`, which renders them on request: save a page and reload the browser.

- **Menu.** A new page needs an entry in `PAGES` in `docs/__init__.py`.
- **Math.** `$...$` inline and `$$ ... $$` on their own lines for display formulas, in LaTeX. They
  become MathML, which browsers draw without any script. Supported: `\frac`, `\sqrt`, sub- and
  superscripts, Greek letters, `\left( \right)`, `\langle \rangle`, `\text`, `\mathbf`, accents,
  `pmatrix`, `Bmatrix`, `cases`, `aligned`. Anything else shows as a red error, and
  `tests/test_docs.py` fails.
- **Links** to other pages are `guide.md#anchor`, as on GitHub. Links to files outside the docs
  folder work on GitHub and show as plain text on the site.
- **Pictures** go into `docs/pictures/`. `python docs/make_pictures.py` (from the repository root)
  retakes the screenshots of the app with a headless Edge or Chrome.

## Benchmarks

`python -m specnu.bench` measures every kernel with and without the compiled code. Close other
programs first: other work on the computer changes the numbers. `--json FILE` keeps all numbers,
`--markdown` prints the table for [Benchmarks](benchmarks.md), and `--only TEXT` runs some cases.
