# Desktop dependencies, file formats and server security

## 1. Windows dependencies and replacements

| Old dependency | Where | Replacement |
|---|---|---|
| MFC document/view, MDI, toolbars | whole app | `Session` object + web page |
| Model DLLs: `LoadLibrary`, `GetProcAddress` | Doc:4248-4304 | Python classes; `register_model()` and an entry-point group `specnu.models` |
| `C:\Windows\specview.ini` model list | Doc:278, 4255, 4263 | Model registry |
| Registry: UI colours, recent files | Doc:97-100; SpecView.cpp:67, 95 | CSS theme; optional JSON in `platformdirs.user_config_dir("specnu")` |
| `CFileDialog` | View, InfoDlg, DataFileDlg, Doc | Browser upload/download; plain paths in Python |
| GDI drawing | Doc:3727-4235 | Canvas plot in the browser; matplotlib optional in Python |
| Printing | View:114-208 | PNG/SVG export and browser print |
| Progress bar drawn inside the fit loop | Doc:5458, 6329 | WebSocket progress events |
| Absolute data paths in documents | `.svw` | Data embedded in the project file |
| `.svw` shell association | SpecView.reg | `specnu open file.svw` |

The app has no threads or timers: **everything runs on the UI thread**, including a full
recalculation from `OnDraw` and on each mouse-wheel step. No calculation can be cancelled.

### Job model

- One worker thread per session. A job gets an immutable snapshot of the inputs.
- Slider changes are newest-wins: each request carries a revision number, and stale
  results are dropped on both sides.
- Fits report progress and check a cancel flag every evaluation.
- A finished fit is stored as a proposal. Only `accept` changes the session.
- A process backend can be added later for models that hold the GIL.

### Cross-platform rules

- `pathlib` everywhere; text files read and written with an explicit encoding.
- No writes outside the user's chosen path or `platformdirs` folders.
- Pure-Python wheel; numpy and scipy supply the compiled parts.
- CI on Windows, macOS and Linux from phase 0.

## 2. File formats

### `.svw` document: import only

Little-endian, packed, no magic number, no version. Writer at Doc:216-262.

| # | Field | Type |
|---|---|---|
| 1 | model name | CString |
| 2 | excited type, ground type | int32 x2 (**excited first**) |
| 3 | ground constants, excited constants | float64 (**ground first**) |
| 4 | fit flags: ground, excited, Te | int32 x (nG+nX+1) |
| 5 | parameters | float64 x nP |
| 6 | selected constant, selected state, colour, increment | int32 x4 |
| 7 | Te | float64 |
| 8 | number of ground, excited states | int32 x2 |
| 9 | transition buffer size | **int32 in old files; int64 in the Win10 source** |
| 10 | microwave flag, file count | int32 x2 |
| 11 | data file paths | CString each |
| 12 | active count, inactive count | int32 x2 |
| 13 | assignment records | see below |
| 14 | title; title position | CString; float64 |

Assignment record:

| Field | Type |
|---|---|
| assigned flag | int32 |
| assigned frequency (**includes Te**), simulated frequency (**excludes Te**), intensity | float64 x3 |
| qG, qX, hG, hX (array lengths) | int32 x4 |
| ground vector, excited vector | float64 x hG, x hX |
| ground QNs, excited QNs | int32 x qG, x qX |
| ground energy; order, number | float64; int32 x2 |
| excited energy; order, number | float64; int32 x2 |

CString: 1 length byte, then text. Length `0xFF` means a longer form follows (uint16, then
uint32 if that is `0xFFFF`). Decode as cp1252.

Reader rules:

- nG, nX and nP are **not in the file**. Take them from the model, matched by
  `legacy_names`.
- Try int32 for field 9, then int64. Accept only a parse that ends exactly at end of file.
- Bound every count by the bytes remaining.
- Never open the stored paths. Return them so the user can supply the files.
- Unknown model: report the name and stop. Do not guess.

| Model | nG | nX | nP | Evidence |
|---|---|---|---|---|
| `Asym.Rotor(&spin-rot.) case B Watson` | 15 | 15 | 16 | Tested: 70 of 70 files parse exactly |
| `Methoxy_Liu` (excited type 1, ground type 0) | 24 | 28 | 51 | Tested on one file |

As built: `legacy.py`. Its `LAYOUTS` has the counts of all models that open, and
[08-reference-models.md](08-reference-models.md) lists the files that do not.

### Experimental data

Old rules (Doc:2269-2397): two numeric columns, any separator, no header, lines under 80
characters. Signs are lost, and an nm conversion of `1e7/x` applies to every loaded file.

New rules: detect the delimiter, skip and report non-numeric header lines, keep signs,
accept any line length, store units per dataset, sort ascending, and report the number of
rows skipped. Reject files with no usable rows.

### `.asn` assignment export: import and export

The old app only writes this format. Importing it recovers published work and supplies test
cases. As built, `legacy.py` reads it; nothing writes it.

```
Model: <name>
Tag: <title>
Electronic transitions | Microwave transitions
Constants:
Origin Te = <f>
Excited State:<type>\t\t\tGround State:<type>
<name> = <e>\t\t\t<name> = <e>
...
Parameters:
Units = cm-1 | MHz | GHz
...
Assignment
<column header>
Active:
<n>. [%][@]|<excited QNs>,> -> |<ground QNs>,>   <sim>   <assigned>   <residual>
Inactive:
...
Results of the last fit:
```

- `%` and `@` mark a mixed excited or ground state: its two largest coefficients are within
  10% of each other.
- `sim` and `assigned` include Te.
- Constant names contain spaces, `/` and parentheses. Split each `name = value` cell on its
  last ` = `.
- When nG and nX differ, unpaired constants appear alone. Match them by model, not column.
- Exponents may have 2 or 3 digits. The fit section may contain `CR CR LF`.
- Values are rounded, so this is not a save format.

### Other exports to keep

| Export | Format |
|---|---|
| Spectrum | `freq<TAB>intensity`, step = plot resolution |
| Sticks | One row per line by default; the old three-row form (f,0), (f,I), (f,0) as an option |
| Levels and transitions | CSV, replacing `.sti` |

### Native project: `.specnu.json`

```json
{"format": "specnu-project", "version": 1, "model": "...", "state_types": {},
 "constants": {}, "vary": {}, "te": 0.0, "parameters": {}, "units": "cm-1",
 "microwave": false, "datasets": [], "assignments": [], "view": {}}
```

Constants are keyed by name, not position. Unknown versions are rejected with a clear
message.

### Debug dumps: not a format

`APP/Release/Assigndata.dat` is 2.3 GB. The app does not contain that file name; it probably
came from a 2019 debug model DLL that is not in the tree (inferred). Ignore it. The user
decides whether to delete it.

## 3. Server security

A local server that reads files is reachable by any web page the user visits unless it
checks who is asking.

1. Bind to `127.0.0.1` on a free port. Another host needs an explicit argument and prints a
   warning.
2. Create a random token per launch. The launch URL carries it once, in the fragment; the
   page exchanges it for an `HttpOnly`, `SameSite=Strict` cookie.
3. Reject any request whose `Host` is not the bound address (stops DNS rebinding), and any
   state change or WebSocket whose `Origin` does not match.
4. No CORS headers. No state change by GET.
5. The browser uploads file *content*. The server never accepts a path from the browser.
6. No `pickle`, no `eval`, and no model loading from uploads. Models come from installed
   packages or the user's own Python session.
7. Limit upload size, number of lines, matrix size and job time.
8. Escape titles, file names and model names in the page; set a Content-Security-Policy that
   allows only the app's own files.

Embedding in a Jupyter cell puts the page in an iframe on another origin, where a strict
cookie may not be sent. Phase 2 must test this and, if needed, send the token in a header
instead of weakening the rules above.
