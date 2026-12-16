# Migration blueprint

## 1. Why the current app does not work

There is no single fault. Which one you meet depends on what you do.

| What you do | What happens | Cause | Evidence |
|---|---|---|---|
| Open a saved `.svw` whose model is not in `C:\Windows\specview.ini` | Freezes permanently | The model lookup compares a pointer with text, so it never ends (Doc:275) | Read. 111 of the 219 `.svw` files here name a model missing from the installed INI |
| Open an older `.svw` in the Win10 version | Fields load shifted, then errors | One field grew from 4 to 8 bytes with no file version | Tested on files: all 70 files of the most-used model, plus one Methoxy_Liu file, fit only the 4-byte layout |
| Start it where the INI or first model DLL is missing | Crash | A failed model load is ignored, then its functions are called (Doc:112-118) | Read |
| Import data with a line of 80+ characters | Freezes | The reader never reaches end of file (Doc:2304) | Read |
| Use settings that give no visible lines | Crash | The code says "Sorry, I am going to crash now..." and continues (View:812) | Read |
| Fit a line profile | Wrong result or crash | Wrong array offsets, reused and uninitialised variables | Read; one is also a compiler warning |
| Build it | Fails with MSB8041 | Needs MFC libraries, which were not found on this PC | Read (Feb 2025 log) |
| Build it as 64-bit | Cannot load any model | All 269 model DLLs in the tree are 32-bit | Tested |

Two installed-INI entries (`linear.dll`, `asyrot_par.dll`) also point to files that are
not installed.

**Conclusion: reimplement, do not repair.** Fixing the C++ would still leave a
Windows-only, 32-bit app. The numerical core is small and maps well to numpy/scipy.

### Results that may need a second look

These defects give wrong numbers without any error message:

1. **Linewidths.** The mixed Doppler/Lorentz profile uses `log 2` where it needs
   `sqrt(log 2)`. Area is 20% too large. At equal widths the half-width is 11% too
   large. Tested. Affects widths judged or fitted against the simulated profile.
2. **Assignments.** Moving several lines at once in the assignment dialog pairs the
   displayed rows with the wrong transitions. Read.
3. **Wigner 3j / Clebsch-Gordan routine.** Wrong whenever a projection is non-zero
   (0.00003 instead of 0.548 in one case). Tested. Affects models that call `TJS` or
   `cg_`, such as `RigidODCP_hfs`; most use separate, unaffected routines.
4. **Fit errors.** Uncertainties divide by the number of lines, not the degrees of
   freedom, so they are too small. For the 70-line, 10-parameter reference fit, the
   correct errors are 8% larger.
5. **Negative data.** Minus signs are dropped on import. Read.

## 2. Target design

```
 browser (static HTML + JS, no build step)
      |  HTTP + JSON, 127.0.0.1 only, per-launch token
 specnu.server     routes, jobs, security
 specnu.session    editable state, undo, assignments
 specnu.core       simulate, profile, fit      (pure functions, numpy/scipy)
 specnu.models     one Python class per molecular model
 specnu.data       measured spectra
 specnu.native     optional AVX2 / MASM kernels (numpy fallback)
 specnu.sparse     eigensolver and disk-backed matrices for future large models
 specnu.io         .svw/.asn import (not written yet)
```

Dependencies point downwards only. `core`, `models` and `io` never import the server, so
the library works in scripts and notebooks with no UI.

```
src/specnu/
  __init__.py            # Session, launch, register_model, list_models
  __main__.py            # python -m specnu
  core/{units,types,simulate,profile}.py
  models/{base,asymmetric_top}.py
  session.py  data.py  fit.py  server.py
  native/{kernels.cpp,kernels.asm,runtime.cpp,build.py}
  sparse/{solver,storage}.py
  web/{index.html,app.js,plot.js,style.css}
tests/
```

### Design decisions

| # | Decision | Reason |
|---|---|---|
| D1 | Models become Python classes; no DLL loading | DLLs are 32-bit Windows only |
| D2 | Standard-library HTTP server, JSON, no framework (replaces FastAPI + uvicorn) | The user asked for few dependencies; numpy and scipy are the only ones |
| D3 | Plain JS modules with our own canvas plot | Users need no Node; works offline |
| D4 | Public frequencies are **absolute** (include Te) | The old mix of absolute and Te-relative values caused several bugs |
| D5 | Correct physics only; no legacy mode | User decision |
| D6 | Native file is versioned JSON, data embedded | `.svw` has no version and stores absolute paths |
| D7 | Recalculation and fits run on a worker thread with a cancel flag | Models defined in a notebook cannot always be sent to another process; LAPACK releases the GIL |
| D8 | The server runs in a background thread | `launch()` must work inside Jupyter's own event loop |
| D9 | A fit returns a result; the user accepts it separately | Fits never change the session silently |
| D10 | Use scipy/numpy routines; do not translate the old numerical code | The old routines have bugs, and several resemble *Numerical Recipes* code, which has restrictive licence terms |
| D11 | Native kernels are a plain C DLL loaded with ctypes, and optional | No Python ABI dependency; other systems use numpy |
| D12 | BLAS runs on one thread; specnu threads over blocks | Threaded BLAS was 2.0-2.7x slower at n = 50-200 |

### What is dropped

Toolbars, MDI windows, registry colours, the transition-buffer setting, "space to skip"
(the manual says it is unused), and the dead Cut/Copy/Paste commands. Details in
[04-ui-api.md](04-ui-api.md).

### Feasibility check (Tested)

A prototype Hamiltonian of the simplest model, `AsyRotSkip`:

- matches the closed-form J=1 energies (A+B, A+C, B+C)
- has analytic derivatives that agree with finite differences to 6e-6
- solved all 2,601 levels up to J=50 in 0.04 s

Intensities and the larger coupled models have not been prototyped.

## 3. Phases

Each phase leaves something usable. Work items are in [06-tasks.md](06-tasks.md).

| Phase | You get | Done when |
|---|---|---|
| 0 Scaffold | Installable empty package with CI | Tests pass on Windows, macOS and Linux |
| 1 Core + pilot model | Stick spectra and profiles from Python | Closed-form energies and profile tests pass |
| 2 First web UI | `launch()` opens a live plot with editable constants | Works from script and Jupyter; security tests pass |
| 3 Priority model + old files | The most-used model; opens its 70 saved documents | Reproduces the reference line positions |
| 4 Data, assign, fit | The full daily workflow | Reproduces the reference fit |
| 5 More models | Models in the order you choose | Each passes the model test suite |
| 6 Contour fits, release | Profile fitting, exports, docs, packaging | Parity checklist closed |

### Reference case

`Specview/specview_BAK/WORK/t-Buthoxy/bandA7-9-03ccccassignment.asn` is a full export from
the priority model: constants, parameters, assigned lines, and a fit with covariance.
Use it as the end-to-end test for phases 3 and 4. Constants are printed to 7 digits, so
expect agreement to about 1e-3 GHz, not exactly.

## 4. Risks

| Risk | Response |
|---|---|
| The old models contain physics errors (see the author's notes, summarised in 02) | Do not treat old output as truth. Check against closed forms and PGOPHER |
| Several versions of a model's source exist (Methoxy_Liu has about 19) | Confirm the version with the user before porting |
| SOCJT is out of scope (user decision) | Its 36 saved files can only be partly imported |
| The old `.svw` reader needs each model's array sizes | Store them in model metadata; require an exact end of file |
| Tracking states between fit steps can swap levels | One-to-one overlap matching, with a warning on low overlap |
| Third-party code in the old source | Confirm the right to publish ports under this repo's Apache 2.0 licence |

## 5. Decisions needed from you

Work can start on phases 0 to 2 with the defaults below.

| # | Question | Default if you don't say |
|---|---|---|
| Q1 | Which models do you need first? | By saved-file count: spin-rotation case B Watson (70), then Methoxy_Liu (19), C1 Watson (18) |
| Q2 | Should results be correct, or match the old app? | **Answered:** correct |
| Q3 | Are the a/b/c weights intensities or dipole components? May they be negative? | **Resolved:** dipole components in debye, signed. The old formula is right: with real I^r eigenvectors a and b add coherently and c separately |
| Q4 | May real spectra and assignments be committed as test data? | No: keep them in the ignored folder and skip those tests elsewhere |
| Q5 | (SOCJT is dropped.) Do you have permission to publish ports of the group's models? | Port nothing to the public repo that you have not cleared |
| Q6 | Are wavelengths in nm measured in air or vacuum? | Vacuum, as the old app assumes |
