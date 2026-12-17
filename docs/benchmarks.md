# Benchmarks

specnu is optimized for Intel Alder Lake CPUs. These numbers were measured on 2026-12-16 with
`python -m specnu.bench` on this computer:

| | |
|---|---|
| CPU | Intel Core i7-12700F: 8 P-cores and 4 E-cores, 20 threads |
| Memory | 16 GB DDR4-3200, two modules |
| Graphics card | NVIDIA GeForce RTX 3060. **Not used by specnu** |
| System | Windows 11 Home, power plan Balanced |
| Software | Python 3.14.5, numpy 2.4.6, MSVC 19.52 |

## Compiled code against numpy

Each time is the fastest of many runs. All numbers are in
[benchmarks/i7-12700F.json](benchmarks/i7-12700F.json).

| Case | Size | numpy | native, 1 thread | native, P-cores | Gain |
|---|---|--:|--:|--:|--:|
| Voigt profile | 200,000 points, 2,000 lines | 5.65 s | 1.67 ms | 0.43 ms | 13,147x |
| Minimum and maximum for the plot | 20,000,000 points to 1,500 | 11.9 ms | 5.67 ms | 3.04 ms | 3.9x |
| Levels: Asymmetric top, J max 100 | 10,201 levels | 51.5 ms | 26.5 ms | 13.7 ms | 3.8x |
| Levels: Doublet with spin-rotation, J max 75 | 11,704 levels | 94 ms | 83.4 ms | 31.5 ms | 3.0x |
| Levels: Doublet, no symmetry, J max 75 | 11,704 levels | 62.5 ms | 138 ms | 33.8 ms | 1.9x |
| Levels: Two coupled doublet states, J max 60 | 15,128 levels | 111 ms | 76.6 ms | 33.2 ms | 3.3x |
| Line list: Asymmetric top, J max 100 | 46,347 lines at 300 K | 138 ms | 31 ms | 9.34 ms | 15x |
| Line list: Doublet with spin-rotation, J max 75 | 33,563 lines at 100 K | 157 ms | 20.9 ms | 8.31 ms | 19x |
| Line list: Doublet, no symmetry, J max 75 | 34,169 lines at 100 K | 193 ms | 30.1 ms | 8.09 ms | 24x |
| Line list: Two coupled doublet states, J max 60 | 113,586 lines at 60 K | 669 ms | 77.3 ms | 20.6 ms | 32x |
| Line list: Doublet with spin-rotation, J max 150 | 101,304 lines at 300 K | 1.35 s | 140 ms | 32.5 ms | 41x |
| Whole step: Asymmetric top, J max 30 | change A, simulate, plot | 1.45 s | 4.58 ms | 3.44 ms | 423x |
| Whole step: Doublet with spin-rotation, J max 30 | change A, simulate, plot | 4.6 s | 17.4 ms | 11.8 ms | 389x |
| Whole step: Doublet, no symmetry, J max 30 | change A, simulate, plot | 4.75 s | 12.6 ms | 6.64 ms | 716x |
| Whole step: Two coupled doublet states, J max 30 | change A, simulate, plot | 17.4 s | 47.8 ms | 21.5 ms | 809x |

How to read this:

- **Gain** compares numpy with the compiled code on the P-cores.
- **Whole step** is what happens when you change a constant on the page. With J max 30
  it takes 3 to 22 ms, so the plot follows without delay. Without the compiled part, nearly all of that time goes into the line
  profile.
- The **Voigt profile** gains so much because the two versions work differently. numpy evaluates every
  line at every point. The compiled code uses short series far from each line, with an error below
  10⁻⁸ of the peak.
- The numpy version of **Levels** already uses several threads. That is why one native thread can be
  slower than numpy.

## Against the previous version

The same calculation with the version before this work (commit `9f71965`). That version already had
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
| memory | 300,000 rows, 3,299,962 elements | 15.7 s |
| compressed memory | 300,000 rows, 3,299,962 elements | 22.5 s |
| disk | 300,000 rows, 3,299,962 elements | 24.2 s |

## What makes it fast on Alder Lake

| Technique | Where | Why |
|---|---|---|
| AVX2 and FMA with 12 accumulators | Matrix product, 6 × 8 doubles, in assembly | Fills both FMA units of a P-core |
| Blocks that fit the caches | 256 rows at a time | Half of the 48 KB L1 cache; the rest stays in the 1.25 MB L2 cache |
| P-cores only | Windows thread pool tied to them | E-cores finish later, and the others would wait |
| Skipping what cannot matter | Line list | An exact upper limit (Bessel's inequality) shows which levels have no line above the cutoff |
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

It takes about four minutes. Close other programs first. Add `--quick` for a short check that everything
works, `--markdown` for a table like the one above, or `--json FILE` for all numbers.
