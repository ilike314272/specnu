# Python API, HTTP API and UI parity

The API as built is in [07-contracts.md](07-contracts.md) and `src/specnu/session.py`. Sections 1
and 2 here are the original proposal; sections 3 and 4 were the guide for the page.

## 1. Python API

```python
def list_models() -> list[ModelInfo]: ...
def register_model(model: Model) -> None: ...

class Session:
    def __init__(self, model="asymmetric-top", *, excited=0, ground=0, te=22500.0,
                 units: Literal["cm-1", "MHz", "GHz"] = "cm-1", microwave=False): ...
    @classmethod
    def load(cls, path) -> "Session": ...            # .specnu.json or .svw
    def save(self, path) -> None: ...                # .specnu.json

    # inputs
    def set_constants(self, state: Literal["ground", "excited"],
                      values: Mapping[str, float] | None = None, /, **kw: float) -> None: ...
    def set_parameters(self, values: Mapping[str, float] | None = None, /, **kw) -> None: ...
    def vary(self, *, ground=(), excited=(), te=True) -> None: ...
    def undo(self) -> None: ...
    def redo(self) -> None: ...

    # results
    def simulate(self) -> Spectrum: ...
    def transitions(self, where: Filter | None = None) -> Table: ...
    def levels(self, state, where: Filter | None = None) -> Table: ...

    # data and assignments
    def load_data(self, path_or_arrays, *, x_unit="native", columns=(0, 1)) -> Dataset: ...
    def align_te_to_data(self) -> float: ...
    def assign(self, transition, freq: float, *, snap: float | None = None,
               weight=1.0) -> Assignment: ...
    def unassign(self, assignment_id: str) -> None: ...
    def set_active(self, assignment_id: str, active: bool) -> None: ...

    # fitting: returns a proposal, never changes the session
    def fit(self, *, derivatives="analytic", max_iter=50,
            tracking: Literal["overlap", "energy"] = "overlap",
            progress=None, cancel=None) -> FitResult: ...
    def fit_profile(self, bounds, *, method="evolution", seed=None,
                    progress=None, cancel=None) -> FitResult: ...
    def accept(self, result: FitResult) -> None: ...

    # output
    def export_spectrum(self, path, *, step=None) -> None: ...
    def export_sticks(self, path, *, legacy=False) -> None: ...
    def export_assignments(self, path) -> None: ...  # .asn
    def plot(self, ax=None): ...

class Spectrum:
    lines: LineList
    def profile(self, grid=None, *, profile="voigt") -> tuple[NDArray, NDArray]: ...

class FitResult:
    constants; errors; covariance; correlation; residuals
    chisq; rms; n_lines; n_params; converged; message
    def summary(self, *, legacy=False) -> str: ...

def launch(session=None, *, host="127.0.0.1", port=0, open_browser=True,
           inline=None, block=None) -> App: ...      # App.url, App.close()
```

- Constant names such as `A-(B+C)/2` are not Python identifiers, so every setter takes a
  mapping as well as keywords.
- Frequencies are absolute. Errors are exceptions, never message boxes.
- `Table` converts to pandas if it is installed; pandas is not required.
- `launch()` blocks in scripts and does not block in notebooks, unless `block` is given.

## 2. HTTP API

All under `/api`. Every edit returns the new `revision`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/models`, `/session` | Model metadata; full state |
| PATCH | `/session` | Constants, parameters, vary flags, Te, units, title, mode |
| POST | `/session/undo`, `/redo` | History |
| POST | `/session/open` | Upload `.specnu.json`, `.svw` or `.asn` |
| GET | `/session/file` | Download the project |
| GET | `/profile?lo&hi&points` | Simulated trace for the visible range |
| GET | `/lines?lo&hi&limit` | Strongest sticks in range, with ids |
| GET | `/transitions`, `/levels` | Filtered, paged tables |
| POST, DELETE | `/data`, `/data/{id}` | Upload and remove data |
| GET | `/data/{id}?lo&hi&points` | Trace reduced by min/max per pixel, so peaks survive |
| POST, PATCH, DELETE | `/assignments`, `/assignments/{id}` | Edit by id |
| POST | `/fits` | Start a job |
| GET, DELETE | `/fits/{id}` | Status; cancel |
| POST | `/fits/{id}/accept` | Apply the proposal |
| GET | `/export/{kind}` | spectrum, sticks, assignments, transitions, levels |
| WS | `/ws` | Server sends `spectrum_ready`, `fit_progress`, `fit_done`, `error` |

Errors return `{"code", "message", "field"}`, and the UI shows the message beside the field.

## 3. Web UI layout

| Area | Contents |
|---|---|
| Centre | Plot: data above, simulation below, sticks, assignment marks |
| Left panel | Model, constants (ground and excited side by side, each with a "fit" tick), Te, parameters |
| Right panel | Tabs: Assignments, Fit, Transitions, Levels |
| Header | Open, Save, Undo, Redo, Export |
| Footer | Cursor frequency, line count, RMS residual, calculation status |

### Plot gestures

| Old | New |
|---|---|
| Wheel steps a constant | Wheel zooms. Arrow keys or wheel **in a focused constant field** step it |
| Left-drag pans, shown only on release | Drag pans live |
| Shift/Ctrl+click zoom | Box zoom; double-click empty space resets |
| Double-click a line, OK a dialog, click the data | Click a line, then click the peak. A banner says what to click; Esc cancels |
| Uses the raw cursor position | Snaps to the nearest peak, with a toggle; shows both values |
| Every line within 2 px is assigned | A list of nearby lines, none preselected beyond the one clicked |
| Shift+right-drag moves Te | Drag handle on the Te field, or Alt+drag |

Stepping: percentage steps multiply up and divide down, so up then down returns to the
start. A constant equal to zero steps by an absolute amount. The old app did neither.

## 4. Parity checklist

Tick an item only when it has a test. P = phase.

### Keep

- [ ] New, open, save (P2; `.svw` import P3)
- [ ] Import data; nm conversion per file (P4)
- [ ] Export spectrum, sticks, assignments (P4; tables P6)
- [ ] Model and state-type selection, with a warning before assignments are discarded (P2)
- [ ] Constants, Te, parameters, units, microwave mode (P2; microwave P4)
- [ ] Step a constant by 0.1, 0.5, 1 or 5%, or by 0.01 or 0.1 absolute (P2)
- [ ] Simulated profile and sticks; show or hide sticks (P2)
- [ ] Vertical offset and scale for data and simulation; auto Y (P2)
- [ ] Zoom, pan, full range, set exact range, view back and forward (P2)
- [ ] Overlap: move Te to the middle of the data (P4)
- [ ] Show lines near the cursor, with coefficients (P4)
- [ ] Assign, edit, deactivate, reactivate, clear; drop zero-intensity lines (P4)
- [ ] Least-squares fit; analytic and numeric derivatives; tracking mode (P4)
- [ ] Fit report: constants with errors, covariance, correlation (P4)
- [ ] Assigned count and RMS residual always visible (P4)
- [ ] Level and transition tables with energy and quantum-number filters (P6)
- [ ] Highlight filtered lines on the plot (P6)
- [ ] Profile fit (P6)
- [ ] Title on the plot (P2)

### Change

| Old | New |
|---|---|
| One-level undo, broken by a reversed copy | Full undo/redo for every edit |
| Fit button greyed out with no reason | Says "needs at least N more assignments" |
| Cancel in the constants dialog still applies some changes | Inline edits with undo; no dialog |
| Filter rule: all AND ranges hold, *or* any OR range holds | Two labelled groups, "match all" and "match any"; confirm the combined rule with the user |
| Grid and genetic profile fits | One "Profile fit" with a method option |

### Drop

| Old | Reason |
|---|---|
| Cut/Copy/Paste, F6 pane keys | No handler in the old app |
| Memory size | Arrays grow as needed |
| Space to skip | The manual says it is unused |
| Custom dialog colours, acute cursor | Theme follows the system; crosshair always on |
| Fast mode, PageUp/PageDown | Full recalculation replaces them |
| Print preview, MDI window commands | The browser does this |
| Profile-fit log file prompt | Results are kept in the fit job |
