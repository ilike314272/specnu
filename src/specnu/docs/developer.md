# Developer guide

This page is for people who change specnu: how the code is organised, how a request travels through
it, the contract a model must satisfy, the compiled code, the project file, the tests and the
documentation. Design notes, the review of the old SpecView program and the reference models are in
[`docs/agents`](../../../docs/agents/README.md) in the repository.

## Principles

- **Plain Python.** numpy, scipy and the standard library only; no web framework, no plotting
  library, no build tool beyond setuptools. The web page is hand-written HTML, CSS and JavaScript
  without libraries.
- **Correct before fast.** Every model is checked against an independent calculation: a closed
  formula, a different basis, a brute-force matrix or a sum rule. A faster version must give the
  same numbers as the code it replaces.
- **Optional compiled code.** The slowest loops also exist in C++ and assembly, built with MSVC for
  Windows x64 and tuned for Intel Alder Lake. Every compiled kernel has a numpy twin that gives the
  same result, and the tests compare the two.
- **Messages for people.** Errors that reach the user are `InputError` or `SimulationError`, with a
  sentence that says what to do and the name of the field that caused it.
- **Nothing leaves the computer.** The server listens on 127.0.0.1, checks the host name, the
  origin and a per-launch token, and serves files only from fixed lists.

## Code map

```
src/specnu/
  __main__.py          command line: the app, the docs, the cache
  session.py           the project: state, bands, data, assignments, undo history, fits
  server.py            local HTTP server, its JSON API and the exports
  web/                 the page: index.html, app.js (state, forms, tables, dialogs), plot.js (canvas)
  models/              the effective-Hamiltonian models, registered in models/__init__.py
    base.py            the model contract: Constant and the Model protocol
    angular.py         3j, 6j and 9j symbols and reduced matrix elements (hyperfine, fields, Raman)
    families.py        headings of the model menu and of the constants
    operator_blocks.py base class for models built from operator matrices
    tensorial.py       group theory of the cube for spherical tops: irreps, rotations, tensor operators
  rovib/               from a potential or force field: diatomics, triatomics, polyatomics, VPT2,
                       distortion, large-amplitude motion, Franck–Condon factors; own DLL
  abinitio/            Hartree–Fock, MP2 and DFT: geometries, frequencies, constants; own DLL
  core/                simulation: blocks, line list, profile, batch, transport, tracking, limits, units
  fit.py               least squares on assigned lines, level tracking, the fit tools
  intensityfit.py      least squares on line intensities
  termvalues.py        fit of level energies without a model
  spfit.py             SPFIT/SPCAT .par, .var and .int files
  diagrams.py          data of the energy-level, Fortrat and Loomis–Wood views
  stats.py             statistics of weighted least squares, independent of molecules
  profilefit.py        whole-spectrum fit: search, refinement, nested sampling
  autoassign.py        automatic assignment
  linelists.py         SPFIT .lin, SPCAT .cat, HITRAN, ExoMol and CSV line lists
  tables.py            level and line tables with filters
  legacy.py            old SpecView .svw and .asn files
  data.py              reading measured spectra
  cache.py             saved calculations in SQLite
  sparse/              very large matrices: in memory, compressed, or on disk
  native/              C++ and MASM kernels of the simulation, build script, ctypes binding
  bench.py             benchmarks
  docs/                this documentation, its Markdown renderer and its web server
tests/                 unittest suites, one or more per area
docs/agents/           design notes and reviews
docs/cleanroom/        clean-room functional specifications (see below)
tests/parallel.py      runs the test modules side by side, each in its own process
docs/make_pictures.py  retakes the screenshots of the documentation
examples/              simulated example spectra and the script that made them
```

## Set up, test, build

```
pip install -e .
python -m specnu.native.build              # optional; Windows, Visual Studio C++ tools
python -m unittest                         # all tests
python -m unittest tests.test_docs         # one suite
```

## How a request flows

1. `web/app.js` sends a change, for example `POST /api/update` with `{"constants": {...}}`, with
   the launch token in a header.
2. `server.py` checks the host, the origin and the token, finds the handler in `ROUTES`, and calls
   `Session.update`.
3. `Session` validates the change, records it for undo, and works out what must be recalculated.
4. `Session.simulate` asks each band's model for its levels (through the cache), builds the line
   list in `core.simulate`, and `core.profile` draws the spectrum.
5. The server answers with the new state; the page then asks `GET /api/view` for the visible range.

Long work runs in a job thread: `POST /api/fit/profile` returns at once, the page polls
`GET /api/fit/job` for progress and can `POST /api/fit/cancel`. Ab initio calculations work the
same way with `abinitio/run`, `abinitio/job` and `abinitio/cancel`.

### API routes

All routes are under `/api/`. A trailing `/` in the table means the route takes one more path
segment, such as a band or data-set id.

| Route | Method | Purpose |
|---|---|---|
| `state` | GET | The whole state of the project |
| `update`, `undo`, `redo` | POST | Change constants and settings; history |
| `bands`, `band/` | POST, DELETE | Add a band; change, select, switch on or off, or remove one |
| `view` | GET | Simulated and measured spectrum of a range, reduced for the plot |
| `data` | POST | Add a measured spectrum (after a preview) |
| `data/preview` | POST | Read a file and guess its units, without adding it |
| `data/` | POST, DELETE | Rename, select or change the settings of a data set; remove it |
| `near` | GET | Simulated lines near a position |
| `assign`, `assignment/`, `assignments/remove` | POST | Add, change and remove assignments |
| `import/lin`, `import/par` | POST | Read assignments from an SPFIT `.lin` file, constants from a `.par` file |
| `fit`, `fit/accept` | POST | Fit the assigned lines; accept the proposed result |
| `fit/outliers`, `fit/round`, `fit/values`, `fit/tests`, `fit/derivatives` | POST | The fit tools: reject outliers, round, apply rounded values, parameter tests, derivative check |
| `fit/levels`, `fit/starts` | POST | Term values; fits from other starting points |
| `fit/bounds`, `fit/profile`, `fit/assign` | POST | Suggested bounds; whole-spectrum fit; automatic assignment |
| `fit/job`, `fit/cancel` | GET, POST | Progress of a long fit; cancel it |
| `table/` | GET | Level and line tables |
| `open` | POST | Open a project or an old SpecView file |
| `export/` | GET | Project file, spectra, line lists, assignments, catalogue formats, predicted uncertainties |
| `cache`, `cache/clear` | GET, POST | Saved calculations |
| `abinitio/options`, `abinitio/check`, `abinitio/run`, `abinitio/job`, `abinitio/cancel`, `abinitio/isotopes`, `abinitio/apply`, `abinitio/band` | GET, POST | The **Ab initio…** dialog: choices, input check, run, progress, cancel, isotopologues, apply to the project, set up a vibrational band |

The documentation is served without a token under `/docs/`.

## The state and the project file

`Session.state` is a JSON-compatible dictionary. `update` takes any part of it, validates it and
makes one undo step. The selected band's settings live at the top level; the other bands are full
records in `bands`.

| Key | Content |
|---|---|
| `model`, `title`, `units`, `mode`, `te` | Model id of the selected band, project title, `cm-1`/`MHz`/`GHz`, `electronic`/`rotational`, band origin |
| `constants` | `{"ground": {name: value}, "excited": {...}}` |
| `vary` | `{"ground": [names], "excited": [names], "te": bool}`: the ticked constants |
| `params` | Temperature, J max, widths, cutoff, saturation, dipoles `mu_a`…`mu_c`, spin weights `spin_1`…`spin_4` |
| `band` | The selected band: `id`, `name`, `on`, `share` (`{"ground": id, "excited": id}`), `weight`, `energy`, `species` |
| `bands` | All bands in order; the selected one is only `{"id": ...}`, the others carry `model`, `te`, `constants`, `vary`, `assignments`, `params` and the `band` fields |
| `assignments` | Of the selected band. Each has `id`, `lower`, `upper` (quantum numbers), `observed`, `weight`, `active`, `uncertainty` (null: the default), `blend` (bool), `data` (id of the data set it was measured in) |
| `data` | One entry per measured spectrum: `id`, `name`, `file`, `read_as`, `shift`, `scale`, `offset`, `x_scale`, `fit` (use in fits), `bands` (ids compared with it; empty: all) |
| `current_data` | Id of the selected data set (the plot tab) |
| `fit_options` | `default_uncertainty`, `scale_errors`, `robust`, `robust_tuning`, `outlier_threshold`, `method`, `max_iterations`, `merge_blends`, `calibrate` (`{data id: "none"/"offset"/"scale"/"both"}`), `constraints` (`param`, `source`, `factor`, `offset`), `priors` (`param`, `value`, `uncertainty`) |

A measured spectrum is shown at x_scale × (x + shift), with intensity y × scale + offset.

A **project file** is `Session.to_dict()` as JSON: `{"format": "specnu-project", "version": 1}`,
the state above, and `datasets`, the measured spectra. Each data set stores its points exactly:
little-endian float64, bytes grouped by significance, zlib-compressed and base64-encoded (encoding
`f8le-shuffle-zlib-base64`). `Session.restore` checks everything, because a project file is
untrusted input. The keys `data`, `current_data` and `fit_options` were added after specnu 0.1.0
without a new version number; older versions ignore them and newer versions fill in defaults.

## The model contract

A model is any object with the members of the `Model` protocol in
[`models/base.py`](../models/base.py). Energies are in the units of the constants; a model knows
nothing about units.

| Member | Required | What it is |
|---|---|---|
| `name`, `title` | yes | Id in files and the API; name in the menu |
| `constants` | yes | Sequence of `Constant(name, default, help, excited, kind, lo, hi)` |
| `qn_names` | yes | Names of the quantum numbers. `"J"` (or `jmax_for`) tells the fit the largest J |
| `levels(constants, jmax)` | yes | A `Levels`: J, labels, energies, block offsets and the eigenvectors of each block |
| `block_pairs(lower, upper)` | yes | Pairs of blocks that the dipole connects |
| `strengths(lower, b_lo, upper, b_up, dipole)` | yes | Line strengths in D², summed over M |
| `derivatives(levels, index)` | yes | $\partial E/\partial c_k$ for the fit |
| `format_qn(qn)` | yes | A label such as `2(1,2)` |
| `operators(...)` | for speed | The dipole as sparse matrices between block bases; enables the compiled line list and the fast batch of the whole-spectrum fit |
| `dipole(mu, ground, excited)` | optional | Extra numbers handed to `operators` and `strengths` instead of `mu`, for example Λ of each state |
| `jmax_for(qn)` | optional | Largest J needed for these labels, if there is no `"J"` |
| `spin_classes`, `spin_class(levels)` | optional | Up to four nuclear-spin classes, and the class of each level |
| `default_spin_weights` | optional | Weights set when the model is chosen, for example `(5, 2, 3)` for the spherical tops |
| `exact_labels` | optional | True if labels never change hands between levels; the fit then skips level tracking |
| `m_resolved` | optional | True if every level is one $M$ state (the field models). `Levels.J` is then 0 and `Levels.rotation` holds the rotational J; the compiled batch is not used |

`kind` of a constant:

| Kind | Meaning |
|---|---|
| `"energy"` | Fitted; converted when the units change |
| `"parameter"` | Fitted, but dimensionless or geometric (the shape of a potential), so never converted |
| `"count"` | A whole number from `lo` to `hi`, such as a spin; never fitted; may change the basis |
| `"dipole"` | In debye; fitted only to a whole spectrum |

**Conventions that keep things fast and right:**

- Put degenerate levels in different blocks. The batch of the whole-spectrum fit rebuilds and
  re-solves each block, and members of a degenerate pair that share a block would mix.
- Make $H$ linear in the energy constants. The fit's derivatives and the batch rely on it.
- `Levels.J` is the degeneracy: the partition function counts every level $2J+1$ times. A model with
  hyperfine structure stores $F$ there. Where `J` holds something else, `Levels.rotation` gives the
  rotational J for the line widths that depend on J′ and for the check that J max is high enough.

## Add a model

1. Write `src/specnu/models/my_model.py` with a class that has the members above. The
   [symmetric top](../models/symmetric_top.py) is a short, complete example with a diagonal
   Hamiltonian; the [asymmetric top](../models/asymmetric_top.py) shows tridiagonal blocks and
   `solve_blocks`.
2. Register it in `models/__init__.py` with `register_model(MyModel())`. It then appears in the app.
   The model menu sorts it by its title and quantum numbers; to choose the heading, set the attribute
   `family`, and `groups` (constant name → heading) for the constants.
3. Add an entry to `MOLECULES` in `bench.py`; a test checks that every model has one.
4. Write tests in `tests/`. Check at least:
   - energies against a closed formula or a brute-force matrix (`numpy.linalg.eigvalsh`);
   - a special case against an existing model;
   - `derivatives` against central differences, or $\sum_k c_k\,\partial E/\partial c_k = E$ when
     $H$ is linear;
   - a sum rule of the strengths, for example $\sum_f |\mu_{if}|^2$ from one level;
   - that it runs in a `Session`.
5. The loops in `test_bands`, `test_native_physics` and `test_tracking` run every registered model
   through the batch, the compiled code and level tracking.
6. Add it to the [Models overview](models.md), with its formula or a link to its own page. A test
   checks that every model id appears there.

A minimal, complete model, a rigid linear rotor:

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

Each $J$ is one block of size 1, so its eigenvector is the number 1. `operators` returns the dipole
between two blocks as a list of `(weight, matrix, row, column, group)`; `core.blocks.strengths`
turns that into line strengths. `tests/test_docs.py` runs this example.

## Compiled code

There are three DLLs, all optional. Each works without the others, but they share some source files:

| Folder | Build | DLL | Switch off |
|---|---|---|---|
| `specnu/native` | `python -m specnu.native.build` | `specnu_native.dll` | `SPECNU_NATIVE=0` |
| `specnu/abinitio/native` | `python -m specnu.abinitio.native.build` | `specnu_abinitio.dll` | `SPECNU_ABINITIO_NATIVE=0` (or `SPECNU_NATIVE=0`) |
| `specnu/rovib/native` | `python -m specnu.rovib.native.build` | `specnu_rovib.dll` | `SPECNU_NATIVE=0` |

Each build script finds the MSVC tools (`cl`, `ml64`, `link`) of an installed Visual Studio,
compiles with AVX2 and FMA, and writes the DLL next to the sources. Each `__init__.py` loads its DLL
with `ctypes`, checks its ABI number and the CPU, and reports through `info()` whether it is in use
and, if not, why. If anything is wrong, the numpy code is used.

| Environment variable | Effect |
|---|---|
| `SPECNU_NATIVE=0` | Use no compiled code at all |
| `SPECNU_ABINITIO_NATIVE=0` | Do not use the ab initio kernels |
| `SPECNU_ABINITIO_THREADS` | Threads of the ab initio kernels (default: all logical processors) |
| `SPECNU_THREADS` | Upper limit for the threads of all compiled code |
| `SPECNU_ABINITIO_MEMORY_GB` | Largest size of the two-electron integrals in memory (default 4) |
| `SPECNU_CACHE=0`, `SPECNU_CACHE_DIR` | Turn off saved calculations, or move their folder |

`native/` holds `kernels.h`, the C++ files and `kernels.asm`. To add a kernel there: declare it in
`kernels.h`, implement it, raise `SPECNU_ABI` in `kernels.h` and `_ABI` in `native/__init__.py`,
bind it in `native/__init__.py`, and add a test in `tests/test_native.py` that compares it with the
numpy version.

| Shared file in `native/` | Content | Used by |
|---|---|---|
| `pool.h`, `pool.cpp` | Thread pool, `parallel_for`, CPU check; P-cores first, then E-cores | all three DLLs |
| `leaf.h`, `leaf.cpp` | Inner loops: sums of scaled vectors, three dot products | ab initio, `rovib` |

The ab initio kernels are in `eri.cpp` (two-electron integrals and their gradient), `one.cpp` (one-electron
integrals), `matrix.cpp` (Coulomb and exchange matrices), `grid.cpp` (functions and functionals on the DFT grid) and
`abinitio.cpp` (tables and the exported functions).

Rules for a parallel kernel:

- The result must not depend on the number of threads. Either each element is calculated by one thread, or the work is
  divided into parts that do not depend on the number of threads, each with its own sum, and the sums are added in order.
- Files compiled with `/arch:AVX2` must not run any code when the DLL is loaded, because the CPU is checked after that.
- Test it with `tests/guarded.py`, whose arrays end at a page without access.

### Independent calculations side by side

`core.parallel.map_tasks` runs a function for several items on threads and returns the results in order. It divides
the processors among the tasks, so compiled code called inside does not start more threads than the computer has:

```python
from specnu.core.parallel import budget, limit, map_tasks

print(map_tasks(lambda x: x * x, [1, 2, 3]))      # [1, 4, 9]
with limit(2):                                    # compiled code in this block uses at most two threads
    print(budget())                               # 2
```

The first failed item raises its exception, and `cancel=` takes a `threading.Event` or a function that returns
true to stop. Threads help only where the time is spent in numpy or compiled code.

## Saved calculations

`cache.py` hashes the inputs and the source of all code involved, so most changes need nothing. If
a model reads data files or module-level settings, add them to the inputs. A change to the format of
stored results needs a new `FORMAT` number in `cache.py`.

## Tests

```
python tests/parallel.py                             # everything, several modules at once
python -m unittest                                   # everything, one after another
python -m unittest tests.test_fit tests.test_docs    # some suites
$env:SPECNU_NATIVE = "0"; python -m unittest         # without compiled code (PowerShell)
$env:SPECNU_SLOW = "1"; python -m unittest           # with the slow checks
```

- Run the tests both with and without the compiled code. Without it, a few whole-spectrum fits are
  skipped because they take very long in numpy.
- `SPECNU_SLOW=1` adds slow checks of the ab initio module (basis-set limits, MP2 frequencies, a
  B3LYP optimisation) and larger triatomic grids.
- `SPECNU_LEGACY_DIR` points the SpecView tests at a folder of old SpecView files (default:
  `Specview/` in the repository, which git ignores). Tests that need these files are skipped
  without them.
- The tests set `SPECNU_CACHE=0`, so they never read or write saved calculations.
- `tests/test_docs.py` renders every documentation page, checks links, pictures and formulas, and
  runs every Python example (see [Documentation](#documentation)).

## Clean-room development

Several features were written from *clean-room specifications*: functional descriptions of what
another program does, written in plain language and standard physics notation, without any of its
source code, identifiers, user-interface text, file layouts or data. The people who implemented
these features in specnu worked only from the specification and the published literature; they did
not read the original program's source code. This keeps specnu's code independent of programs under
other licences.

| Specification | Describes | Used for |
|---|---|---|
| [pgopher-spec.md](https://github.com/ilike314272/specnu/blob/main/docs/cleanroom/pgopher-spec.md) | Fitting, molecule models and analysis tools of a general rotational-spectroscopy program | `fit.py`, `stats.py`, `linelists.py`, the hyperfine, field, Raman and polyad models |
| [trove-spec.md](https://github.com/ilike314272/specnu/blob/main/docs/cleanroom/trove-spec.md) | A variational rovibrational engine | `rovib/` |
| [xtds-spec.md](https://github.com/ilike314272/specnu/blob/main/docs/cleanroom/xtds-spec.md) | A tensorial-formalism package for spherical tops | `models/tensorial.py`, `models/spherical_top.py` |

The specifications are in `docs/cleanroom/` in the repository. They are design material, not user
documentation. When you extend one of these features, work from the specification and the
literature cited there, not from the other program.

## Documentation

The pages are Markdown files in `src/specnu/docs/`. They read the same on GitHub and in
`python -m specnu docs`, which renders them on request: save a page and reload the browser.

- **Menu.** `SECTIONS` in `docs/__init__.py` lists the pages under their headings, in reading order.
  A new page needs an entry there. The file name is the URL, so do not rename pages.
- **Footer.** `FOOTER` in the same file is shown on every page.
- **Math.** `$...$` inline and `$$ ... $$` on their own lines for display formulas, in LaTeX. They
  become MathML, which browsers draw without any script. Supported: `\frac`, `\sqrt`, sub- and
  superscripts, Greek letters, `\left( \right)`, `\langle \rangle`, `\text`, `\mathbf`, accents,
  `pmatrix`, `Bmatrix`, `cases`, `aligned`. Anything else shows as a red error, and
  `tests/test_docs.py` fails.
- **Links** to other pages are written `guide.md#anchor`, as on GitHub. Links to files outside the
  docs folder work on GitHub and show as plain text on the site.
- **Python examples** in `python` code blocks are run by `tests/test_docs.py`, page by page and in
  order, in a temporary folder that contains a copy of `examples/`. A block whose first line is
  `# not run in tests` is skipped: use it for code that needs a missing file, opens a browser, or
  takes more than a few seconds, and say why after the marker.
- **Pictures** go into `src/specnu/docs/pictures/`. `python docs/make_pictures.py` (from the
  repository root) retakes the screenshots of the app with a headless Edge or Chrome.

## Benchmarks

`python -m specnu.bench` measures every kernel with and without the compiled code. Close other
programs first: other work on the computer changes the numbers. `--json FILE` keeps all numbers,
`--markdown` prints the table for [Benchmarks](benchmarks.md), and `--only TEXT` runs some cases.
