# Reference models and old files

What was found in `archive-main/spectrasimulation/src/Reference/` and in the `.svw` and `.asn` files
under `Specview/`, and what specnu does about it. Both folders are read-only and ignored by git.
All results here are **Tested** unless marked otherwise: the old C++ was compiled on its own, or its
formulas were rewritten, and the energies were compared.

## Result per reference model

| Source | In specnu | Verdict on the source |
|---|---|---|
| `AsyRotB_Vadim.cpp`, case B Watson | `spin-rotation` | One element missing (05, N16) |
| `C1 (2001)` versions | `spin-rotation-c1` | The same element is missing |
| `AsymsrABC.cpp` | `spin-rotation-c1` | Adds the imaginary ebc and eac couplings as real numbers |
| Sandhya Watson, "C1 … sym" | `spin-rotation-c1` | Correct, but with its own constants. See below |
| `AsySRcomplex2stsMulti` | `coupled-states` | Rotation, distortion, Coriolis, spin-orbit and diagonal eps agree to 1e-13. Off-diagonal eps (ab, bc, ac) are wrong: the energies change when the axes are renamed, by up to 5e-2 for eps = 0.1 |
| `diat2.cpp`, Linear Doublet | `linear-doublet` | Rotation and spin-orbit agree to 1e-14 for J > Λ − ½. gamma has the wrong sign at J = Λ − ½. Λ doubling has an operator-precedence bug (`jj+p>0?1:0`) and a wrong sign off the diagonal |
| Vadim's linear `model.c` | `linear-doublet` | Λ doubling off the diagonal is right, the sign of gamma is wrong |
| `ABCModel.cpp` | | Incomplete, does not compile |
| `HundsCaseB` | | Only reads a configuration file |
| SOCJT and other Jahn-Teller programs | | Left out on the user's request |

## How the new models were checked

Not one of them was translated from the old code. They are built from operator matrices.

| Check | Result |
|---|---|
| `spin-rotation-c1` and `coupled-states` with one state, against `spin-rotation` | 1e-11 relative |
| Energies after each of the 6 permutations of the axes | Same to 1e-13 |
| Hellmann-Feynman derivatives against finite differences | Pass |
| Sum of strengths from one level | Pass |
| OH Λ doubling from literature constants | 1665.2 MHz, measured 1665 and 1667 |
| NO, size and order of the p + 2q splitting | Right |

Tests: `tests/test_doublet_models.py`.

**Labels.** `spin-rotation` takes Ka and Kc from symmetry, the operator models from the energy order.
In the test case two levels with J = 15/2 get Kc exchanged. Their energies are the same.

## Conversion of constants

`legacy.py` implements this. p, q, r are the first three old constants.

| Old model | Conversion |
|---|---|
| Asym.Rotor(&spin-rot.) family | A = p + q, B = p + r, C = p − r; off-diagonal eps = 2 × old value |
| …C1 … ABC, AsySRcomplex | A, B, C directly; off-diagonal eps unchanged |
| Sandhya Watson, C1 … sym | eaa = −a0 − 2a, ebb = −a0 + a − b, ecc = −a0 + a + b, eab = −d. Constants 11 and 12 are a0 − a and a0 + a |
| AsySRcomplex2stsMulti | Polar angles of the coupling vectors to components; dE = −(splitting), Te shifted by half of it |
| Linear Doublet | The old program uses R² = N² − Λ²: B, D and Te change. p and q are redefined |

The Sandhya source says constant 12 is a0 + a/2. The saved files were written by a version that used
a0 + a, which their stored energies prove. The importer tries both and keeps the one that fits.

Old weights w become dipole components √|w|. The old widths are HWHM already.

| Methoxy_Liu, All Methoxy | `symmetric-top-e`, or `coupled-states` with asymmetry constants. B = c1 + c22, e2a = 2·c13, e2b = 2·c14, dE = −c23. Two versions with different tilts exist; the stored energies choose |
| Diatomic Triplet Sigma (heteronuclear) | `linear-multiplet`; lambdaD has the opposite sign. Agrees to 1e-14 |

Methoxy levels without Jahn-Teller terms agree to 5e-10. With them the largest difference is 2.7e-5, and one
file has a single level that is off by 4e-4.

## How old levels are found

The old labels are not reliable, so a level is identified by 2J and its stored energy. `.asn` files
hold no energies; there 2J, N and the simulated frequency decide. If two levels fit, the line is kept
only when they coincide, and the pair with the stronger line is taken. Otherwise it is dropped and
named in the notes.

## Outcome for the files here

107 different files open. Files of the correct old programs give the old residuals exactly. For case
B Watson and C1, levels move by up to 0.15 GHz without eab and 1.9 GHz with it, because of N16.

These are refused with a message that names the model:

| Model | Files |
|---|--:|
| SOCJT | 17 |

Linear singlets: each vibrational level of the file becomes a band. The old intensities have a factor 2J' + 1 too
much (the line strength already contains it), which specnu does not copy. `AsyMulti` states and the singlet
`case B` become bands of `asymmetric-top`. Methoxy `.asn` lists name the state types in their header; the version
of the tilt formula is chosen by the line positions, because such lists hold no energies.

The old Methoxy program uses a wrong index for eps_ab; differences up to 4.5e-3 in files with that constant are
its fault.

`LAYOUTS` in `legacy.py` gives the numbers of constants and parameters per model. To add a model, add
its layout there and a converter. Tests that use real files need `SPECNU_LEGACY_DIR`, or the folder
`Specview`, and are skipped without them. The other tests write their own files.
