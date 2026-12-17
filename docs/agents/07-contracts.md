# Interface contracts

Fixed interfaces between modules, so they can be built in parallel. Change the contract here
first, then the code. Runtime dependencies are numpy and scipy only.

## Files and owners

| Area | Files |
|---|---|
| Core, model, session | `core/`, `models/`, `session.py` |
| Native kernels | `native/` |
| Data and fit | `data.py`, `fit.py` |
| Old files | `legacy.py` |
| Benchmarks | `bench.py`, results in `docs/benchmarks/` |
| Server | `server.py`, `__main__.py` |
| Web page | `web/` |
| Sparse eigensolver | `sparse/` |

Tests use the standard library `unittest`; run `python -m unittest` from the repo root.

## `specnu.native`

```python
def available() -> bool          # False if the DLL is missing, broken or the CPU lacks AVX2+FMA
def info() -> dict               # compiler, threads, cpu features, large_pages: bool, reason
def voigt_sum(x0, dx, n, freq, intensity, doppler, lorentz) -> ndarray   # lorentz: number, or one per line
def minmax(y, bins) -> (min, max)            # slice b starts at int(len(y)*b/bins)
def line_list(lower, upper, pairs, terms, *, weight, origin, kt, cutoff, noise, max_lines)
    -> (freq, intensity, pair, lower column, upper column, strongest)
def eigh_blocks(jobs) -> [(energies, vectors, expectation values)]
```

- Widths are HWHM. `freq` is sorted. Either width may be 0, not both. Profiles have unit area.
  Full Lorentzian wings: the result must match the numpy fallback to 1e-6 of the peak.
- `line_list` may return lines at or below the cutoff; `core.simulate` filters and sorts them.
  Raises `TooManyLines`. `eigh_blocks` is used through `core.blocks.solve_blocks`.
- `kernels.h` declares the structs and `SPECNU_ABI`. Change it together with `_ABI` in `__init__.py`.
- A plain C ABI DLL called through `ctypes`, so it does not depend on the Python version and
  releases the GIL. Missing DLL means the numpy path, never an error.
- Build: `python -m specnu.native.build`.

## Models

`models/base.py` describes the class. Beyond the first version:

- `Constant.kind` is `energy` (converted with the units, can be fitted), `count` (integer with limits, never
  fitted) or `dipole` (in debye, fitted only by `profilefit`). `Constant.excited` is a default for the excited state.
- Optional `operators(lower, b_lo, upper, b_up, dipole)` gives `[(weight, csr, row, column, group)]`.
  The native line list needs it.
- Optional `dipole(mu, lower, upper)` turns the three components and the constants of both states
  into what `operators` and `strengths` receive.

## `specnu.legacy`

```python
def read(source) -> Document                 # as stored; path or bytes
def open_legacy(source) -> (Session, notes)  # converted and compared with the stored energies
def is_legacy(data, name="") -> bool
```

`Session.load(path)` and `Session.open_bytes(data, name)` use it; the notes are in `session.notes`.

## `specnu.data`

```python
@dataclass
class Dataset:
    id: str; name: str; x: ndarray; y: ndarray; skipped: int; x_unit: str
    def to_dict(self) -> dict
    @classmethod
    def from_dict(cls, d) -> "Dataset"       # validates; raises ValueError
def load(source, *, name=None, x_unit="native", units="cm-1") -> Dataset
def snap_to_peak(datasets, freq, window) -> float   # unchanged if there is no data in range
```

`source` is a path (`str`/`Path`), `bytes` of file content, or an `(x, y)` pair. `x_unit` is
`native` or `nm` (vacuum). x ends up in session units, finite and strictly sorted ascending.
User errors raise `specnu.session.InputError`.

## `specnu.fit`

```python
def fit_lines(model, *, mode, te, constants, vary, assignments, bands=(), progress=None, cancel=None) -> FitResult
```

- `constants` = `{"ground": ndarray, "excited": ndarray}`; `vary` = `[(state, name)]` with
  `("te", "te")` for the origin; `assignments` = dicts with `id, lower, upper, observed, weight`.
- `bands` = `Session.bands()`, the first being the one given by the other arguments. Keys of the others have a
  third item, the band id, and their entries in `params` have `band` and `band_name`. A state that bands
  share belongs to the first of them (`session.owner`). `profilefit` and `autoassign` work alike.
- `FitResult` has `params` (list of `{state, name, start, value, error}`), `covariance`,
  `correlation`, `residuals` (`{id: observed - calculated}`), `chisq`, `rms`, `sigma`, `n_lines`,
  `n_params`, `converged`, `message`, `warnings`, `to_dict()` (JSON-safe) and `summary()`.

## HTTP API (`specnu.server`)

JSON in and out unless stated. Every state-changing call is POST or DELETE and returns the
**state document**. Errors: HTTP 4xx with `{"error": {"message": str, "field": str|null}}`.

The launch URL is `http://127.0.0.1:<port>/#token=<token>`. The page reads the token, removes
it from the address bar, keeps it in `sessionStorage`, and sends it as `X-Specnu-Token` on every
`/api` request.

| Call | Body or query | Returns |
|---|---|---|
| GET `/api/state` | | state document |
| POST `/api/update` | a patch for `Session.update` | state document |
| POST `/api/undo`, `/api/redo` | | state document |
| POST `/api/bands` | `{name?}` | state document; adds a copy of the selected band |
| POST `/api/band/<id>` | `{select?: true, on?: bool}` | state document |
| DELETE `/api/band/<id>` | | state document |
| GET `/api/view` | `lo, hi, bins` | view document |
| POST `/api/data` | query `name, x_unit`; body = raw file bytes | state document |
| DELETE `/api/data/<id>` | | state document |
| GET `/api/near` | `freq, tol` | `{"lines": [...]}` from `Session.near` |
| POST `/api/assign` | `{lower, upper, observed, snap, band?}` | state document |
| POST `/api/assignment/<id>` | `{active?, weight?, observed?}` | state document |
| POST `/api/assignments/remove` | `{ids: [...]}` | state document |
| POST `/api/fit` | `{}` | `{"fit": FitResult.to_dict(), "summary": str}` |
| POST `/api/fit/accept` | | state document |
| POST `/api/fit/bounds` | `{keys?: [[state, name, band?], ...]}` | `{"bounds": [{state, name, band?, lo, hi}]}` |
| POST `/api/fit/profile` | `{bounds: [{state, name, band?, lo, hi}], seed?, loss?, lo?, hi?, data?}` | job document |
| POST `/api/fit/assign` | `{tolerance?, lo?, hi?, data?}` | job document |
| GET `/api/fit/job` | | job document of the newest job |
| POST `/api/fit/cancel` | `{}` | job document |
| GET `/api/table/<kind>` | `ground`, `excited` or `lines`; `filter, sort, descending=1, offset, limit, format=tsv` | `{total, columns, rows, offset, revision}`, or a file |
| POST `/api/open` | query `name`; body = project, `.svw` or `.asn` file bytes | state document with `notes`, a list of texts |
| GET `/api/export/<kind>` | `spectrum` (`lo, hi, points`), `lines`, `assignments`, `project` | file download |

Job document: `{kind, running, stage, fraction, loss, seconds, cancelled, error}`, and `result` and
`summary` when it succeeded. `kind` is `profile`, `assign` or null. One fit of any kind runs at a time,
others get 409. `fit/accept` takes the newest result of any kind.

State document:

```json
{"revision": 3, "can_undo": true, "can_redo": false,
 "state": {"model": "asymmetric-top", "title": "", "units": "cm-1", "mode": "electronic",
   "te": 22500.0, "constants": {"ground": {"A": 5.6}, "excited": {"A": 5.6}},
   "vary": {"ground": [], "excited": [], "te": true},
   "params": {"temperature": 10.0, "jmax": 15, "doppler": 0.01, "lorentz": 0.005,
              "cutoff": 0.0001, "mu_a": 0.0, "mu_b": 1.0, "mu_c": 0.0,
              "lorentz_j": 0.0, "lorentz_jj": 0.0, "saturation": 0.0,
              "spin_1": 1.0, "spin_2": 1.0, "spin_3": 1.0, "spin_4": 1.0},
   "band": {"id": "b1", "name": "", "on": true, "share": {"ground": "", "excited": ""},
            "weight": 1.0, "energy": 0.0, "species": 1}},
 "bands": [{"id": "b1", "title": "Band 1", "name": "", "on": true, "model": "asymmetric-top", "te": 22500.0,
            "assigned": 0, "share": {"ground": [], "excited": []}}],
 "model": {"name": "", "title": "", "qn_names": ["J","Ka","Kc"], "spin_classes": [],
           "constants": [{"name": "A", "help": "", "kind": "energy"}]},
 "models": [{"name": "", "title": ""}],
 "param_limits": {"temperature": [0.001, 100000.0]},
 "datasets": [{"id": "", "name": "", "n": 0, "x_min": 0, "x_max": 0, "skipped": 0}],
 "assignments": [{"id": "", "lower": [0,0,0], "upper": [1,1,1], "label": "1(1,1) <- 0(0,0)",
    "observed": 0.0, "calc": 0.0, "residual": 0.0, "weight": 1.0, "active": true}],
 "stats": {"n_lines": 0, "freq_min": null, "freq_max": null, "max_intensity": null,
           "full_lo": 0.0, "full_hi": 1.0, "width": 0.0125, "rms": null, "warnings": []},
 "fit": {"n_active": 0, "n_vary": 1, "ready": false, "reason": "...", "varied": [["te", "te", "b1"]],
         "inputs": {"lines": "hash", "spectrum": "hash"}}}
```

`state`, `model` and `assignments` describe the selected band; `bands` lists all, and `stats` counts the lines of
those that are on. `fit.inputs` change when a fit made before can no longer be accepted.

`full_lo`/`full_hi` cover all lines and data with a margin, and are valid even with no lines.
`calc` and `residual` are null if the level is above J max. `rms` is over active assignments.

View document:

```json
{"revision": 3, "lo": 0.0, "hi": 1.0, "bins": 1500, "min": [], "max": [],
 "lines": {"freq": [], "intensity": [], "label": [], "total": 0},
 "data": [{"id": "", "x": [], "min": [], "max": []}]}
```

`min`/`max` are the simulated trace per pixel column. `lines` holds the 400 strongest in range.
`data` is per column; `x` is the column centre, and empty columns are omitted.

## Settled while building

**Session**
- Changing `units` also converts measured data, always from the values first loaded, so repeated changes and undo add no rounding.
- Numbers must be finite and within +/-1e30. The two line widths must not both be zero.
- `trace()` shows every line's full peak height even when the grid is too coarse to sample it.

**Fit**
- An undetermined constant has `error: null`; its covariance and correlation entries are NaN (`null` in JSON). Its value stays at the start value, and a warning names it.
- Cancelling raises `FitCancelled`, a subclass of `InputError`. There is no partial result.

**HTTP**
- An accepted edit that cannot be simulated still returns 200, with the reason in `stats.warnings` and no lines, so the user can correct it. View, near and the exports return 400.
- Other codes: 403 bad token, Host or Origin; 404; 405; 409 a fit is already running; 411 chunked body; 413 body too large.
- View `lines` are strongest first. `bins` is 2 to 20,000.
- Only the bound address is accepted as Host, so `localhost:<port>` is refused.
- `frame-ancestors 'none'` means the page cannot be embedded in a notebook cell yet.
- `/api/update` accepts an extra `merge` text. Consecutive updates with the same text are one undo step.
- View `data` includes the nearest sample outside the range on each side.
- GET `/api/cache` gives `enabled, path, entries, file_bytes, limit, problem`; POST `/api/cache/clear`
  with `{}` deletes all saved calculations and returns the same.
- `Levels.J` may be half-integer. A model whose `jmax` does not limit a quantum number called "J"
  provides `jmax_for(qn)`.
- Changing `model` keeps shared constants, parameters, Te, mode and units, and removes assignments.
- `sparse.solve(A, k, which=, memory=)` uses `eigh_auto` if the matrix fits in free RAM, Jacobi-Davidson
  on the packed matrix if only that fits, and Jacobi-Davidson from the file otherwise. The result's
  `storage` is `ram`, `compressed`, `disk` or `caller`.
