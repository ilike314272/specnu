# Benchmarks

specnu's compiled code is optimized for Intel Alder Lake CPUs (12th-generation Core). This page
compares it with the plain numpy version of the same calculations. The numbers were measured on
2027-01-01 with `python -m specnu.bench` on this computer:

| | |
|---|---|
| CPU | Intel Core i7-12700F: 8 P-cores and 4 E-cores, 20 threads |
| Memory | 16 GB DDR4-3200, two modules |
| Graphics card | NVIDIA GeForce RTX 3060. **Not used by specnu** |
| System | Windows 11 Home, power plan Balanced |
| Software | Python 3.14.5, numpy 2.4.6, MSVC 19.52 |

## Compiled code against numpy

Each time is the fastest of many runs. All numbers are in
[docs/benchmarks/i7-12700F.json](../../../docs/benchmarks/i7-12700F.json).

| Case | Size | numpy | compiled, 1 thread | compiled, P-cores | Gain |
|---|---|--:|--:|--:|--:|
| Voigt profile | 200,000 points, 2,000 lines | 5.36 s | 1.63 ms | 0.417 ms | 12,856x |
| Minimum and maximum for the plot | 20,000,000 points to 1,500 | 11.1 ms | 5.49 ms | 2.97 ms | 3.8x |
| Levels: Asymmetric top, J max 100 | 10,201 levels | 50.3 ms | 27.4 ms | 12.1 ms | 4.1x |
| Levels: Doublet with spin-rotation, J max 75 | 11,704 levels | 91.2 ms | 78.3 ms | 31.2 ms | 2.9x |
| Levels: Doublet, no symmetry, J max 75 | 11,704 levels | 57.7 ms | 134 ms | 33.2 ms | 1.7x |
| Levels: Two coupled doublet states, J max 60 | 15,128 levels | 107 ms | 74.5 ms | 34 ms | 3.2x |
| Line list: Asymmetric top, J max 100 | 46,347 lines at 300 K | 120 ms | 28.3 ms | 8.68 ms | 14x |
| Line list: Doublet with spin-rotation, J max 75 | 33,563 lines at 100 K | 145 ms | 19.8 ms | 8.03 ms | 18x |
| Line list: Doublet, no symmetry, J max 75 | 34,169 lines at 100 K | 168 ms | 28.1 ms | 7.9 ms | 21x |
| Line list: Two coupled doublet states, J max 60 | 113,586 lines at 60 K | 630 ms | 72.4 ms | 20 ms | 32x |
| Line list: Doublet with spin-rotation, J max 150 | 101,304 lines at 300 K | 1.22 s | 133 ms | 32.2 ms | 38x |
| Whole step: Asymmetric top, J max 30 | change A, simulate, plot | 1.38 s | 4.58 ms | 3.62 ms | 382x |
| Whole step: Doublet with spin-rotation, J max 30 | change A, simulate, plot | 4.44 s | 16.3 ms | 11.7 ms | 380x |
| Whole step: Doublet, no symmetry, J max 30 | change A, simulate, plot | 4.55 s | 11.8 ms | 6.63 ms | 686x |
| Whole step: Two coupled doublet states, J max 30 | change A, simulate, plot | 16.7 s | 50.2 ms | 22.2 ms | 750x |
| Batch of spectra: Asymmetric top, J max 12 | 64 spectra of 2,048 points | 6.11 s | 34.3 ms | 5.66 ms | 1,080x |
| Batch of spectra: Doublet with spin-rotation, J max 12 | 64 spectra of 2,048 points | 18 s | 101 ms | 18.4 ms | 979x |
| Batch of spectra: Two coupled doublet states, J max 12 | 32 spectra of 2,048 points | 41.6 s | 287 ms | 54.6 ms | 762x |
| Batch of spectra: Linear molecule, any spin, J max 25 | 64 spectra of 2,048 points | 1.6 s | 9.17 ms | 1.62 ms | 987x |
| Batch of spectra: Symmetric top, doublet E state, J max 12 | 32 spectra of 2,048 points | 4.65 s | 32.4 ms | 5.51 ms | 844x |
| Sinkhorn divergence | 256 spectra of 2,048 points | 2.01 s | 212 ms | 30.5 ms | 66x |

How to read this:

- **P-cores** are the fast performance cores of the processor; the slower efficiency cores (E-cores)
  are left to the rest of the system.
- **Gain** compares numpy with the compiled code on the P-cores.
- **Whole step** is what happens when you change a constant on the page. With J max 30
  it takes 4 to 22 ms, so the plot follows without delay. Without the compiled part, nearly all of that
  time goes into the line profile.
- **Batch of spectra** is the work of a whole-spectrum fit: many sets of constants, each with its own levels,
  lines and spectrum. On the P-cores one spectrum takes 0.03 to 1.7 ms. Again most of the numpy time is the
  line profile.
- **Sinkhorn divergence** is the comparison of calculated spectra with the measured one, 0.12 ms each.
- The **Voigt profile** gains so much because the two versions work differently. numpy evaluates every
  line at every point. The compiled code uses short series far from each line, with an error below
  10⁻⁸ of the peak.
- The numpy version of **Levels** already uses several threads. That is why one compiled thread can
  be slower than numpy.

## Ab initio calculations and potential surfaces

The same comparison for the [ab initio part](abinitio.md) and for the matrix-vector product of the
[variational models](rovibrational.md). In this table "P-cores" means eight threads. By default the ab initio
kernels use all logical processors.

| Case | Size | numpy | compiled, 1 thread | compiled, P-cores | Gain |
|---|---|--:|--:|--:|--:|
| Two-electron integrals: ethanol | 72 functions, cc-pVDZ | 11.4 s | 252 ms | 55.8 ms | 205x |
| Energy: water | 24 functions, HF/cc-pVDZ | 244 ms | 8.54 ms | 5.42 ms | 45x |
| Gradient: water | 24 functions, HF/cc-pVDZ | 2.38 s | 15.9 ms | 4.74 ms | 502x |
| Energy: water | 24 functions, B3LYP/cc-pVDZ | 1.06 s | 202 ms | 36.4 ms | 29x |
| Gradient: water | 24 functions, B3LYP/cc-pVDZ | 2.71 s | 45.1 ms | 8.96 ms | 303x |
| Energy: ethanol | 57 functions, HF/6-31G* | 2.1 s | 125 ms | 53.7 ms | 39x |
| Gradient: ethanol | 57 functions, HF/6-31G* | 20.6 s | 151 ms | 25 ms | 826x |
| Energy: ethanol | 57 functions, B3LYP/6-31G* | 5.63 s | 1.55 s | 283 ms | 20x |
| Gradient: ethanol | 57 functions, B3LYP/6-31G* | 27 s | 361 ms | 55.4 ms | 487x |
| Product with a grid Hamiltonian | 40 x 40 x 40 points, 10 vectors | 27.3 ms | 9.82 ms | 1.63 ms | 17x |

- **Energy** is a whole self-consistent calculation at one geometry, **Gradient** the forces on the nuclei
  after it. Frequencies and anharmonic constants consist mostly of such gradients.
- The matrix algebra between the kernels belongs to numpy, which uses its own threads in all three columns.
- The results do not depend on the number of threads, not even in the last bit: the work is divided into the same
  parts for any number of threads, and the parts are added in the same order.

## Whole fits

With the compiled code on the P-cores, for a simulated asymmetric-top spectrum with noise: 645 lines,
12,001 points, A, B, C and Te fitted.

| Fit | Start | Time |
|---|---|--:|
| Automatic assignment | Constants 0.03 % off | 0.24 s |
| Whole spectrum: search, refinement and nested sampling | Bounds ±5 % | 8.7 s |

Models with larger matrices and more constants take longer: 20 to 45 s for seven constants of a symmetric
top in a degenerate state.

## Against the version before the compiled line list

The same calculation with an earlier version of specnu (commit `9f71965`). That version already had
the compiled line profile, so only these stages changed.

| Case | Levels of the lower state | Line list |
|---|--:|--:|
| Asymmetric top, J max 100, 300 K | 57 → 11 ms | 151 → 8.9 ms (17x) |
| Spin-rotation, J max 30, 100 K | 25 → 6.3 ms | 104 → 3.7 ms (28x) |
| Spin-rotation, J max 75, 100 K | 90 → 31 ms | 497 → 8.3 ms (60x) |
| Spin-rotation, J max 150, 300 K | 343 → 158 ms | 3497 → 33 ms (105x) |

Both versions find the same number of lines. Individual lines can differ where two levels coincide
to within rounding, about 10⁻¹¹ cm⁻¹. How the intensity is shared between such lines is arbitrary;
their sum is the same.

## Large sparse matrices

The lowest 10 eigenvalues of a random sparse matrix with the Jacobi-Davidson solver. This is numpy
and scipy code. The matrix on disk had a quarter of its size as memory.

| Matrix kept in | Size | Time |
|---|---|--:|
| memory | 300,000 rows, 3,299,962 elements | 9.8 s |
| compressed memory | 300,000 rows, 3,299,962 elements | 14.2 s |
| disk | 300,000 rows, 3,299,962 elements | 15.4 s |

## What makes it fast on Alder Lake

| Technique | Where | Why |
|---|---|---|
| AVX2 and FMA with 12 accumulators | Matrix product, 6 × 8 doubles, in assembly | Fills both FMA units of a P-core |
| Blocks that fit the caches | 256 rows at a time | Half of the 48 KB L1 cache; the rest stays in the 1.25 MB L2 cache |
| P-cores only | Windows thread pool tied to them | E-cores finish later, and the others would wait |
| Skipping what cannot matter | Line list | An exact upper limit (Bessel's inequality) shows which levels have no line above the cutoff |
| Four spectra per vector | Sinkhorn divergence | Each step needs the one before it, so the spectra run side by side instead |
| The same integrals of four pairs of functions per vector | Ab initio integrals | The steps are the same for each, so no lane waits |
| One spectrum per thread | Batches | No waiting inside a spectrum, and all its data stay in the L2 cache |
| Large work first | Line list and levels | All threads end at about the same time |
| LAPACK called without Python in between | Levels | Python runs one thread at a time, LAPACK does not have to |

Alder Lake desktop CPUs have no usable AVX-512, so specnu has no AVX-512 code. Large pages are used
for very long spectra if your Windows account has the right "Lock pages in memory".

**Tried and left out:**

- **Intel MKL** solved the matrices of these models only about 10 % faster than the OpenBLAS that
  comes with scipy. That is not worth another dependency.
- **Assembly for the ab initio kernels.** Their inner loops were also written in assembly. For short
  sums they took up to 20 % less or 16 % more time than the C++ versions, for long ones they were within about
  10 %, and whole calculations did not get faster. The C++ versions stayed.
- **The graphics card** was not tried. The matrices are small, and a step already takes a few
  milliseconds.

## Measure your own computer

```
python -m specnu.native.build
python -m specnu.abinitio.native.build
python -m specnu.rovib.native.build
python -m specnu.bench
```

The build needs Windows and the Visual Studio C++ tools. The benchmark takes about 8 minutes. Close
other programs first. Add `--quick` for a short check that everything
works, `--markdown` for a table like the one above, or `--json FILE` for all numbers.
