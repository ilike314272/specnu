# Defects in the old code

Use this to decide what **not** to reproduce. Each row says what the port must do. Evidence
tags are defined in the [README](README.md). Severity reflects the effect on the user:
**critical** = hang, crash or silently wrong results in normal use.

## Numerical: wrong results without an error

| ID | Where | Defect | Evidence | Port must |
|---|---|---|---|---|
| N1 critical | Doc:6088, 6090 | Voigt profile uses `log(2)` instead of `sqrt(log(2))`. Area 1.201x; at equal widths, peak 1.106x and HWHM 1.113x | Tested: the one-symbol fix matches `scipy.special.voigt_profile` to 4 digits | Use scipy; offer legacy for comparison |
| N2 critical | MATHUTIL.CPP:129-155 | Clebsch-Gordan helper loops to `a-d` instead of `a+d`; the bound is uninitialised when `d == a` | Tested: <5 3;1 0\|5 3> gives 0.00003, exact 0.54772 | Exact Racah sum |
| N3 critical | AsDlg.cpp:391-455 | Moving several rows appends text ascending but data descending, so rows show the wrong transition | Read | Address rows by id |
| N4 critical | Doc:5606, 6492 | Contour fits test `m_ind[k+cnumX]`; the offset should be `cnumG`. Varies the wrong constants when the counts differ | Read | Named flags |
| N5 major | Doc:2928-2961 | Analytic derivatives receive uninitialised constants. Harmless for linear models; wrong otherwise | Read | Pass current constants |
| N6 major | Several models | `DHamilt` is empty (for example CsPJT, Methoxy_Geo) or treats a nonlinear constant as linear | Read (both examples); Audit (other models) | Finite-difference default and a test |
| N7 major | Doc:2586 and fit text | Standard error uses `chisq/n` | Read | `chisq/(n-p)` |
| N8 major | Doc:2665-2674 | A microwave fit adds the last ground constant to Te and reads past the array | Read | Separate parameter vectors |
| N9 major | Doc:742-767 | State tracking uses absolute differences and is not one-to-one; the "linear" and "quadratic" modes use the same distance | Read | Overlap matching |
| N10 major | Doc:2334, 2340 | Minus signs are skipped in data files | Read | Parse signed numbers |
| N11 major | Doc:1292, 1426, 1609, 1743 | Microwave re-tracking passes the excited state type | Read | Single state type in microwave mode |
| N12 major | Doc:3548-3609 | A singular fit shows a message and continues with garbage | Read | Report rank deficiency and the constants involved |
| N13 major | Doc:2512-2560 | Always 10 + 10 iterations, no convergence check | Read | Report `converged` |
| N14 major | Doc:4861 | Microwave `.asn` prints excited constants under ground names | Read | Write by name |
| N16 major | AsyRotB_Vadim.cpp, `Hamilt` (in `if (fabs(K)<N)`) | The element <N-1, K=-N+2\| H \|N, K=-N> is never set although its mirror at K = +N is. Positions are wrong by up to 0.01 GHz when Ebb - Ecc = -1.57 GHz. The matching Eab element is skipped too | Tested: the old formulas reproduce all 93 lines of the t-butoxy file to 5e-6 GHz, and adding the element gives the exact case (a) energies | Done in `models/spin_rotation.py` |
| N17 critical | AsySRcomplex2stsMulti | Off-diagonal spin-rotation constants (ab, bc, ac) act wrongly: energies change when the axes are renamed, by up to 5e-2 for eps = 0.1 | Tested: compiled and compared | Done in `models/doublet.py` |
| N18 major | C1 symmetry (2001) | Has the missing element of N16 as well. Levels move by up to 0.15 GHz without eab and 1.9 GHz with it | Tested on the saved files | Done in `models/doublet.py` |
| N19 critical | AsymsrABC.cpp | Adds the imaginary ebc and eac couplings as if they were real | Tested | Done in `models/doublet.py` |
| N20 critical | diat2.cpp, Linear Doublet | gamma has the wrong sign at J = Lambda - 1/2; Lambda doubling tests `jj+p>0?1:0`, where `jj+(p>0?1:0)` must be meant, and has a wrong sign off the diagonal | Tested: compiled and compared | Done in `models/linear.py` |
| N21 major | Linear `model.c` (Vadim) | Wrong sign of gamma | Tested | Done in `models/linear.py` |
| N22 minor | Sandhya Watson | The source defines constant 12 as a0 + a/2, the saved files use a0 + a | Tested: stored energies | `legacy.py` tries both |
| N15 minor | LinHF.cpp, Linear.cpp:305 | Stray `;` after an `if`; division by zero at low J | Audit | Fix if these models are ported |

## Hangs and crashes

| ID | Where | Defect | Evidence | Port must |
|---|---|---|---|---|
| H1 critical | Doc:275 | `buffer != ""` compares pointers, so an unknown model loops forever; the error branch at Doc:280 can never run | Read | Registry lookup with a clear error |
| H2 critical | SpecViewDoc.h `m_memory`; Doc:238, 315 | Field widened to 64 bits without a file version | Tested on files | Try both layouts; version the new format |
| H3 critical | Doc:112-118 | Failed model load ignored, then model functions called | Read | Start with no external files |
| H4 critical | Doc:293 | Failed `ResetModel()` ignored while opening; the file is read with another model's sizes | Read | Stop with an error |
| H5 critical | Doc:2304-2326 | `getline(buf, 80)` with `while(!eof())` never ends on a long line or unopened file | Read | Real parser |
| H6 critical | View:812-823 | Zero lines: warns, then indexes an empty array | Read | An empty spectrum is valid |
| H7 critical | Doc:593, 626, 649 | Transition buffer never checked against its size | Read | Growable arrays, with a limit and a clear message |
| H8 critical | Doc:5527-5577, 6398-6448 | Inner loops reuse `i`, which holds the number of fitted constants | Read | Rewrite |
| H9 critical | Doc:6306-6309 | The loop declares its own `k`, so the code after it uses the uninitialised outer `k` | Read, and compiler warning C4700 | `numpy.interp` |
| H10 critical | Doc:5852, 5872, 6729, 6790, 6813 | Cancelling the log-file dialog leaves a null file that is then written to; logging is on by default | Read | No log prompt |
| H11 critical | ConstDlg.cpp:778-790 | Arrays are sized for the old state types, then the types are reset to 0 | Read | Immutable state per model |
| H12 major | Doc:6171-6186; GenAlg.cpp:22-38 | Cancelling the genetic dialog destroys an object whose pointers were never set | Read | Not applicable |
| H13 major | Doc:4775-4787 | Clearing assignments in one document frees those of all open documents | Read | Per-session data |
| H14 major | Doc:2354-2358 | An empty data file reads unallocated memory | Read | Reject with a message |
| H15 major | InfoDlg.cpp:535-590 | Switching list type keeps the old indices and reads the wrong array | Read | Typed results |
| H16 major | Doc:86-149, 166-179 | State counts uninitialised; closing before the first calculation can crash | Read | Not applicable |
| H17 major | ConstDlg.cpp:206, 338 | Editing with nothing selected uses index -1 | Read | Inline fields |
| H18 major | GenAlg.cpp:84-100 | Crossover can loop forever if one candidate dominates | Read | Use scipy |

## Lost work and confusing behaviour

| ID | Where | Defect | Evidence | Port must |
|---|---|---|---|---|
| W1 major | Doc:4727 | Undo copies the buffer over the constants instead of saving them, so undo restores older values | Read | Real undo stack |
| W2 major | ConstDlg.cpp:560-592 | Opening and closing the state-type list resets constants even when nothing changed; assignments are then deleted, even on Cancel | Read | Act only on a real change |
| W3 major | ConstDlg.cpp:147, 159 | Ticking "microwave" asks first, but then deletes assignments even if the dialog is cancelled | Read | Keep the warning; make it undoable |
| W4 major | Doc:2460-2470 | Marking an already assigned line as "Removed" does nothing | Read | Direct state change |
| W5 major | View:1582, 1619 | The plot is not refreshed after a profile fit | Read | Results are events |
| W6 major | Doc:334 | nm conversion is not saved, so data reloads in the wrong units | Read | Units stored per dataset |
| W7 minor | Doc:4263 | Model paths are cut at 79 characters | Read | Not applicable |
| W8 minor | Doc:5548-5551 | Array allocated twice; various `delete`/`delete[]` mismatches and GDI leaks | Read (first); Audit (rest) | Not applicable |

## Build and installation

| ID | Defect | Evidence |
|---|---|---|
| B1 | Build fails with MSB8041; no `afxwin.h` or `mfc140*.lib` was found under either Visual Studio folder | Read |
| B2 | All 269 DLLs in the tree are 32-bit, so no 64-bit build can load them | Tested |
| B3 | Debug x64 uses Unicode while the code uses narrow strings, so it should not compile | Inferred |
| B4 | x64 builds write to the same folders as 32-bit builds | Audit |
| B5 | Installed INI lists 8 models; two point to missing DLLs | Read |
| B6 | `Specview/specview.ini` starts with stray text, `ee[Settings]` | Read |
| B7 | INI model names must match the DLL's own name exactly for saved files to reopen; two entries in `Specview/specview.ini` do not (lib16, lib19) | Audit |

## Where the audits disagreed

| Topic | Resolution |
|---|---|
| Is MFC installed? One audit said yes, for a newer toolset | A search for its header and libraries found neither, so treat it as missing |
| Number of DLLs: 60 or 269 | 269, counted from file headers |
| Does the app crash at startup on this PC? | Not expected: the INI and first DLL exist. H3 applies to other PCs |
