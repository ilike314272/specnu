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

## Phase 0: scaffold

- [ ] **T0.1** `pyproject.toml` (src layout, Python >= 3.11; numpy, scipy, fastapi,
  uvicorn, platformdirs), package skeleton, ruff, pytest.
  *Accept:* `pip install -e .` then `import specnu` works.
- [ ] **T0.2** CI on Windows, macOS and Linux.
  *Accept:* green on all three. *Needs the user's OK before pushing.*

## Phase 1: core and pilot model (doc 02)

- [ ] **T1.1** `core/types.py`, `models/base.py`, `models/registry.py`.
  *Accept:* a 2x2 toy model registers and runs.
- [ ] **T1.2** Angular momentum: exact Clebsch-Gordan, 3j, 6j, cached.
  *Accept:* orthogonality sums to 1e-12; <5 3;1 0|5 3> = 0.54772; <3 1;2 0|3 1> = -0.38730.
- [ ] **T1.3** `models/asymmetric_top.py` from `AsyRotSkip`.
  *Accept:* J=1 energies are A+B, A+C, B+C to 1e-12 relative; with A=5.65586966,
  B=1.45190753, C=1.15664490 they are 7.10777719, 6.81251456, 2.60855243. Model suite passes.
- [ ] **T1.4** `core/simulate.py`: blocks, line list, Boltzmann factors, cut-off.
  *Accept:* a pure a-type run has only a-type lines; an impossible cut-off returns an empty
  spectrum; the total strength from one level obeys the sum rule.
- [ ] **T1.5** `core/profile.py`: Voigt on a grid, with a window cut-off.
  *Accept:* unit area for any width ratio; Gaussian and Lorentzian limits; both widths zero
  gives a clear error; legacy option gives area 1.201 at equal widths.

## Phase 2: first web UI (docs 03 section 3, 04)

- [ ] **T2.1** `session.py`: edits, undo/redo, revision counter, JSON save and load.
  *Accept:* random edits followed by undo-all restore the exact start; save/load round-trips.
- [ ] **T2.2** `server/security.py`.
  *Accept:* requests with a wrong Host, wrong Origin or no token are refused, including
  WebSocket.
- [ ] **T2.3** `server/jobs.py`: worker, newest-wins, cancel.
  *Accept:* 50 rapid edits end on the last revision; cancel returns within one evaluation.
- [ ] **T2.4** `launch()`.
  *Accept:* works from a script and from a Jupyter cell; `close()` frees the port.
- [ ] **T2.5** Web page: plot, constants panel, parameters, stepping, zoom and pan.
  *Accept:* usable by keyboard; light and dark; changing a constant updates the plot; works
  with no internet connection.

## Phase 3: priority model and old files (docs 02 section 6, 03 section 2)

- [ ] **T3.1** `io/svw.py`.
  *Accept:* all 70 priority-model files end exactly at end of file; a synthetic int64 file
  loads; truncated and random input raise a clean error and never hang.
- [ ] **T3.2** `io/asn.py` reader.
  *Accept:* parses the reference case: 15 + 15 constants, units GHz, Te 802790.415272.
- [ ] **T3.3** Port `Asym.Rotor(&spin-rot.) case B Watson`. First compare its two source
  versions and record the differences.
  *Accept:* model suite passes; with all spin-rotation constants zero it reduces to the pilot
  model; simulated positions of the reference case match to 1e-3 GHz.

## Phase 4: data, assignment, fit (docs 02 section 3, 04)

- [ ] **T4.1** `io/data.py`.
  *Accept:* headers, tabs, commas, negative values, 500-character lines, empty files.
- [ ] **T4.2** `core/tracking.py`.
  *Accept:* one-to-one through an avoided crossing; low overlap gives a warning.
- [ ] **T4.3** `core/fit.py`.
  *Accept:* recovers known constants from synthetic noisy lines within 3 sigma; a
  deliberately correlated pair is reported by name; the reference case (70 lines, 10
  varied) gives chisq 0.942 within 1% and the constants within their errors. The 70 listed
  residuals alone sum to 0.942377, the value in the file.
- [ ] **T4.4** Assignment and fit UI.
  *Accept:* every phase 4 item in the parity checklist has a test.
- [ ] **T4.5** Microwave mode.
  *Accept:* Te is never used or changed; ground constants fit on synthetic lines.

## Phase 5: more models

One task per model, in the order of 02 section 6 or as the user decides (Q1).

- [ ] **T5.x** Port `<model>`.
  *Accept:* source version confirmed with the user; model suite passes; known physics doubts
  recorded in the docstring; `.svw` sizes added to its metadata.

## Phase 6: contour fits and release

- [ ] **T6.1** `core/contour.py`: global search, then local refinement.
  *Accept:* recovers constants from a synthetic blended band; repeatable with a seed;
  cancellable.
- [ ] **T6.2** Level and transition tables with filters.
- [ ] **T6.3** User guide, a "write your own model" guide, example notebook.
- [ ] **T6.4** Wheel including web files.
  *Accept:* installs into a clean environment on each system and `launch()` works.
  *Publishing needs the user's OK, and an answer to Q5.*
