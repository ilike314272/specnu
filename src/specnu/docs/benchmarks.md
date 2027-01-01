# Benchmarks

specnu's compiled code is optimized for Intel Alder Lake CPUs (12th-generation Core). This page
compares it with the plain numpy version of the same calculations. The numbers were measured on
2026-12-16 with `python -m specnu.bench` on this computer:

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
| Voigt profile | 200,000 points, 2,000 lines | 5.67 s | 1.66 ms | 0.415 ms | 13,661x |
| Minimum and maximum for the plot | 20,000,000 points to 1,500 | 12 ms | 5.75 ms | 3.06 ms | 3.9x |
| Levels: Asymmetric top, J max 100 | 10,201 levels | 54.7 ms | 27.1 ms | 12.5 ms | 4.4x |
| Levels: Doublet with spin-rotation, J max 75 | 11,704 levels | 95.8 ms | 82.2 ms | 31.6 ms | 3.0x |
| Levels: Doublet, no symmetry, J max 75 | 11,704 levels | 61.9 ms | 141 ms | 34.3 ms | 1.8x |
| Levels: Two coupled doublet states, J max 60 | 15,128 levels | 108 ms | 75.8 ms | 33.6 ms | 3.2x |
| Line list: Asymmetric top, J max 100 | 46,347 lines at 300 K | 139 ms | 31 ms | 9.39 ms | 15x |
| Line list: Doublet with spin-rotation, J max 75 | 33,563 lines at 100 K | 165 ms | 21.6 ms | 8.34 ms | 20x |
| Line list: Doublet, no symmetry, J max 75 | 34,169 lines at 100 K | 187 ms | 30.4 ms | 8.01 ms | 23x |
| Line list: Two coupled doublet states, J max 60 | 113,586 lines at 60 K | 671 ms | 77.4 ms | 20.8 ms | 32x |
| Line list: Doublet with spin-rotation, J max 150 | 101,304 lines at 300 K | 1.37 s | 142 ms | 33.7 ms | 41x |
| Whole step: Asymmetric top, J max 30 | change A, simulate, plot | 1.49 s | 4.66 ms | 3.62 ms | 412x |
| Whole step: Doublet with spin-rotation, J max 30 | change A, simulate, plot | 4.64 s | 17.7 ms | 11.8 ms | 392x |
| Whole step: Doublet, no symmetry, J max 30 | change A, simulate, plot | 5.01 s | 13.1 ms | 6.75 ms | 742x |
| Whole step: Two coupled doublet states, J max 30 | change A, simulate, plot | 18.1 s | 49.6 ms | 22.3 ms | 810x |
| Batch of spectra: Asymmetric top, J max 12 | 64 spectra of 2,048 points | 6.55 s | 37 ms | 5.73 ms | 1,143x |
| Batch of spectra: Doublet with spin-rotation, J max 12 | 64 spectra of 2,048 points | 19.8 s | 111 ms | 18.3 ms | 1,083x |
| Batch of spectra: Two coupled doublet states, J max 12 | 32 spectra of 2,048 points | 44.2 s | 224 ms | 35.3 ms | 1,252x |
| Batch of spectra: Linear molecule, any spin, J max 25 | 64 spectra of 2,048 points | 1.68 s | 9.47 ms | 1.61 ms | 1,048x |
| Batch of spectra: Symmetric top, doublet E state, J max 12 | 32 spectra of 2,048 points | 5.24 s | 33.8 ms | 5.51 ms | 950x |
| Sinkhorn divergence | 256 spectra of 2,048 points | 2.3 s | 309 ms | 36.6 ms | 63x |

How to read this:

- **P-cores** are the fast performance cores of the processor; the slower efficiency cores (E-cores)
  are left to the rest of the system.
- **Gain** compares numpy with the compiled code on the P-cores.
- **Whole step** is what happens when you change a constant on the page. With J max 30
  it takes 4 to 22 ms, so the plot follows without delay. Without the compiled part, nearly all of that
  time goes into the line profile.
- **Batch of spectra** is the work of a whole-spectrum fit: many sets of constants, each with its own levels,
  lines and spectrum. On the P-cores one spectrum takes 0.03 to 1.1 ms. Again most of the numpy time is the
  line profile.
- **Sinkhorn divergence** is the comparison of calculated spectra with the measured one, 0.14 ms each.
- The **Voigt profile** gains so much because the two versions work differently. numpy evaluates every
  line at every point. The compiled code uses short series far from each line, with an error below
  10⁻⁸ of the peak.
- The numpy version of **Levels** already uses several threads. That is why one compiled thread can
  be slower than numpy.

## Whole fits

With the compiled code on the P-cores, for a simulated asymmetric-top spectrum with noise: 645 lines,
12,001 points, A, B, C and Te fitted.

| Fit | Start | Time |
|---|---|--:|
| Automatic assignment | Constants 0.03 % off | 67 ms |
| Whole spectrum: search, refinement and nested sampling | Bounds ±5 % | 9.4 s |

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
| memory | 300,000 rows, 3,299,962 elements | 16.4 s |
| compressed memory | 300,000 rows, 3,299,962 elements | 23.1 s |
| disk | 300,000 rows, 3,299,962 elements | 23.6 s |

## What makes it fast on Alder Lake

| Technique | Where | Why |
|---|---|---|
| AVX2 and FMA with 12 accumulators | Matrix product, 6 × 8 doubles, in assembly | Fills both FMA units of a P-core |
| Blocks that fit the caches | 256 rows at a time | Half of the 48 KB L1 cache; the rest stays in the 1.25 MB L2 cache |
| P-cores only | Windows thread pool tied to them | E-cores finish later, and the others would wait |
| Skipping what cannot matter | Line list | An exact upper limit (Bessel's inequality) shows which levels have no line above the cutoff |
| Four spectra per vector | Sinkhorn divergence | Each step needs the one before it, so the spectra run side by side instead |
| One spectrum per thread | Batches | No waiting inside a spectrum, and all its data stay in the L2 cache |
| Large work first | Line list and levels | All threads end at about the same time |
| LAPACK called without Python in between | Levels | Python runs one thread at a time, LAPACK does not have to |

Alder Lake desktop CPUs have no usable AVX-512, so specnu has no AVX-512 code. Large pages are used
for very long spectra if your Windows account has the right "Lock pages in memory".

**Tried and left out:**

- **Intel MKL** solved the matrices of these models only about 10 % faster than the OpenBLAS that
  comes with scipy. That is not worth another dependency.
- **The graphics card** was not tried. The matrices are small, and a step already takes a few
  milliseconds.

## Measure your own computer

```
python -m specnu.native.build
python -m specnu.bench
```

The build needs Windows and the Visual Studio C++ tools. The benchmark takes about 5 minutes. Close
other programs first. Add `--quick` for a short check that everything
works, `--markdown` for a table like the one above, or `--json FILE` for all numbers.
