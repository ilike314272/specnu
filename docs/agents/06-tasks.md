# Implementation tasks

## Rules for agents

1. Read [01-blueprint.md](01-blueprint.md) and the doc named in the task first.
2. Treat `Specview/` as read-only. Never commit it, and never copy research data from it into
   the repo without the user's approval (Q4).
3. Reimplement from the formulas and tests. Do not translate the old numerical routines
   (D10).
4. Before relying on an **Audit** claim, reread the cited lines. If it is wrong, correct the
   doc in the same change.
5. A task is done when its acceptance tests pass on all three systems, not when the code
   exists.
6. If old output and correct physics disagree, stop and record it. Do not tune the code to
   match.

Tests that need the old files read `SPECNU_LEGACY_DIR` and skip when it is unset.

Status (2026-12-16): `[x]` done and tested on Windows only. `[~]` partly done, see the note.

## Phase 0: scaffold

- [~] **T0.1** `pyproject.toml` (src layout, Python >= 3.11; numpy, scipy), package skeleton,
  stdlib `unittest`.
  *Accept:* `pip install -e .` then `import specnu` works.
  *Note:* `pip install` not tried yet.
- [ ] **T0.2** CI on Windows, macOS and Linux.
  *Accept:* green on all three. *Needs the user's OK before pushing.*

## Phase 1: core and pilot model (doc 02)

- [x] **T1.1** `core/types.py`, `models/base.py`, `models/registry.py`.
  *Accept:* a 2x2 toy model registers and runs.
- [~] **T1.2** Angular momentum: exact Clebsch-Gordan, 3j, 6j, cached.
  *Accept:* orthogonality sums to 1e-12; <5 3;1 0|5 3> = 0.54772; <3 1;2 0|3 1> = -0.38730.
  *Note:* the pilot uses closed forms, tested for orthogonality. Exact 3j and 6j are not needed until T3.3.
- [x] **T1.3** `models/asymmetric_top.py` from `AsyRotSkip`.
  *Accept:* J=1 energies are A+B, A+C, B+C to 1e-12 relative; with A=5.65586966,
  B=1.45190753, C=1.15664490 they are 7.10777719, 6.81251456, 2.60855243. Model suite passes.
- [x] **T1.4** `core/simulate.py`: blocks, line list, Boltzmann factors, cut-off.
  *Accept:* a pure a-type run has only a-type lines; an impossible cut-off returns an empty
  spectrum; the total strength from one level obeys the sum rule.
- [~] **T1.5** `core/profile.py`: Voigt on a grid, with a window cut-off.
  *Accept:* unit area for any width ratio; Gaussian and Lorentzian limits; both widths zero
  gives a clear error; legacy option gives area 1.201 at equal widths.
  *Note:* full wings instead of a window; no legacy option (D5).

## Phase 2: first web UI (docs 03 section 3, 04)

- [x] **T2.1** `session.py`: edits, undo/redo, revision counter, JSON save and load.
  *Accept:* random edits followed by undo-all restore the exact start; save/load round-trips.
- [x] **T2.2** `server/security.py`.
  *Accept:* requests with a wrong Host, wrong Origin or no token are refused, including
  WebSocket.
- [~] **T2.3** `server/jobs.py`: worker, newest-wins, cancel.
  *Accept:* 50 rapid edits end on the last revision; cancel returns within one evaluation.
  *Note:* the page keeps one request in flight and the newest wins; fits can be cancelled. No separate jobs module.
- [~] **T2.4** `launch()`.
  *Accept:* works from a script and from a Jupyter cell; `close()` frees the port.
  *Note:* works from scripts; not tried in real Jupyter. Embedding in a cell is blocked by `frame-ancestors`.
- [~] **T2.5** Web page: plot, constants panel, parameters, stepping, zoom and pan.
  *Accept:* usable by keyboard; light and dark; changing a constant updates the plot; works
  with no internet connection.
  *Note:* used in the built-in Chromium browser only; no Firefox, Safari or screen-reader check.

## Phase 3: priority model and old files (docs 02 section 6, 03 section 2)

- [x] **T3.1** `legacy.py`, documents.
  *Accept:* all 70 priority-model files end exactly at end of file; a synthetic int64 file
  loads; truncated and random input raise a clean error and never hang.
  *Note:* 80 distinct files open. Methoxy, SOCJT, multistate, singlet and triplet files are refused (08).
- [x] **T3.2** `legacy.py`, assignment lists.
  *Accept:* parses the reference case: 15 + 15 constants, units GHz, Te 802790.415272.
- [x] **T3.3** Port `Asym.Rotor(&spin-rot.) case B Watson`. First compare its two source
  versions and record the differences.
  *Accept:* model suite passes; with all spin-rotation constants zero it reduces to the pilot
  model; simulated positions of the reference case match to 1e-3 GHz.
  *Note:* positions match to 0.011 GHz, not 1e-3, because the old model lacks one element (05, N16).
  Dz, Dx and D3 are in `spin-rotation-c1`.

## Phase 4: data, assignment, fit (docs 02 section 3, 04)

- [x] **T4.1** `io/data.py`.
  *Accept:* headers, tabs, commas, negative values, 500-character lines, empty files.
- [ ] **T4.2** `core/tracking.py`.
  *Accept:* one-to-one through an avoided crossing; low overlap gives a warning.
- [x] **T4.3** `core/fit.py`.
  *Accept:* recovers known constants from synthetic noisy lines within 3 sigma; a
  deliberately correlated pair is reported by name; the reference case (70 lines, 10
  varied) gives chisq 0.942 within 1% and the constants within their errors. The 70 listed
  residuals alone sum to 0.942377, the value in the file.
  *Note:* `fit.py`; synthetic recovery and error statistics pass. The reference case passes (`tests/test_reference_case.py`): chisq 0.945 against 0.942.
- [~] **T4.4** Assignment and fit UI.
  *Accept:* every phase 4 item in the parity checklist has a test.
  *Note:* no automated page tests; assign, fit, accept and undo were checked by hand.
- [~] **T4.5** Microwave mode.
  *Accept:* Te is never used or changed; ground constants fit on synthetic lines.
  *Note:* called rotational mode; tested in Python.

## Phase 5: more models

One task per model, in the order of 02 section 6 or as the user decides (Q1).

- [x] **T5.1** `spin-rotation-c1`, `coupled-states`, `linear-doublet`. See 08 for their tests.
- [x] **T5.2** `asymmetric-multiplet`, `linear-multiplet`, `symmetric-top-e`, and opening old Methoxy and
  triplet files. Tests: `tests/test_multiplets.py`.
- [x] **T5.3** Nuclear-spin weights and level tracking. Tests: `tests/test_tracking.py`.
- [x] **T5.4** `linear-singlet`, sextic constants, the Jahn-Teller terms of All Methoxy and Asym.Rotor&JT, and
  opening all old files except SOCJT. Tests: `tests/test_legacy.py`.
- [x] **T5.5** Several bands, line widths that depend on J, saturation, J max limited by memory
  (`core/limits.py`). Tests: `tests/test_bands.py`.

## Phase 6: contour fits and release

- [x] **T6.1** `profilefit.py`: global search, then local refinement, then nested sampling. Also
  `autoassign.py`. Tests: `tests/test_spectrum_fits.py`.
  *Accept:* recovers constants from a synthetic blended band; repeatable with a seed;
  cancellable.
- [x] **T6.2** `tables.py`: level and transition tables with filters.
- [ ] **T6.3** User guide, a "write your own model" guide, example notebook.
- [ ] **T6.4** Wheel including web files.
  *Accept:* installs into a clean environment on each system and `launch()` works.
  *Publishing needs the user's OK, and an answer to Q5.*

## Performance notes

- Build the kernels with `python -m specnu.native.build` (needs MSVC; `src` on `PYTHONPATH` or
  the package installed). `SPECNU_NATIVE=0` turns them off.
- Measure with `python -m specnu.bench`. Results are in [benchmarks.md](../../src/specnu/docs/benchmarks.md); run it
  again after changing a kernel. The accuracy of the Voigt kernel is 8e-9 of the peak.
- Line list: `native/lines.cpp`. Levels: `native/blocks.cpp`, which calls scipy's own LAPACK through
  function pointers. Both give the same bits for any number of threads.
- What is left of a step: mostly LAPACK in the levels, then Python around it.
- The build renames a DLL that is in use to `*.old` and deletes it at a later build.
- MASM and C++ intrinsics came out equal within a few percent. P-cores only is the default;
  adding E-cores was slower for most jobs.
- Batches of spectra (`native/batch.cpp`, `core/batch.py`): the energy matrix is H = sum c_k O_k, and the
  O_k are taken from `model.levels` with unit constants. One trial runs on one thread, trials in parallel.
- Sinkhorn (`native/transport.cpp`): with the cost |x - y| the kernel is a recursive filter, so an
  iteration is O(n). Four spectra per vector. Denormal numbers made it several times slower, so they are
  flushed to zero during the call.
- Large pages need the "Lock pages in memory" right, which is off by default on Windows. That
  path is written but has never run. Without the right, normal pages are used.
- MKL is not used: its `dsyevd` was about 10 % faster than scipy's OpenBLAS for n = 300 to 480, and
  equal below 30.
- The archived Jacobi-Davidson solver (`archive-main/`) solves a correction equation whose
  solution is the current vector, so it stops at iteration 0 with a wrong answer.
- `specnu.sparse` is for future large models; the pilot does not use it. Call `eigh_auto`, which
  prefers shift-invert (scipy) when the matrix factorises cheaply: 0.8 s against 3.3 s for our
  Jacobi-Davidson on a 98k rotor matrix. Jacobi-Davidson is for matrices on disk and for
  diagonally dominant ones that cannot be factorised.
- Plain `eigsh(A, which="SA")` can miss a level at exactly E = 0, such as J = 0. Use `eigh_auto`.
- Interior levels of a matrix that cannot be factorised are slow and may not converge. A matrix
  larger than RAM has not been tried.
- OpenBLAS with its own threads, called from several threads, crashed the process on Windows. Wrap
  code that calls BLAS or LAPACK from worker threads in `specnu.core.blas.one_thread`.
- `docs/make_pictures.py` retakes the guide's screenshots (headless Edge or Chrome). Run it after
  changing the page.
