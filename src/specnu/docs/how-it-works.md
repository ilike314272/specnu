# How specnu works

This page follows a spectrum from the constants you type to the plot you see, and then explains how
the fits work. You do not need it to use specnu, but it helps you judge a result. The statistics of
the line fit are described in more depth in [Fitting and statistics](fitting.md).

![From constants to spectrum: the steps of a simulation and of the fits](pictures/pipeline.svg)

## The app

`python -m specnu` starts a small web server on your own computer, at an address such as
`http://127.0.0.1:52417/`, and opens it in your browser. The page draws the plot and the tables;
everything else happens in Python on your computer.

- Only this computer can connect, unless you start specnu with `--host`. Each start creates a new
  random key (the part of the address after `#token=`) that the page must send with every request,
  so other web sites cannot talk to the server.
- Every change you make is one step in a history, so **Undo** and **Redo** work for everything,
  including fits.
- A project file (`.json`) holds the constants, assignments, bands and settings, and the measured
  data.

## From constants to energy levels

A model writes the Hamiltonian $H$ as a matrix in a basis of rotational functions, for example
$|J\,K\rangle$ for a closed-shell molecule or $|N\,K\,S\,J\rangle$ for a radical. The energies are the
eigenvalues and the wave functions the eigenvectors:

$$
H\,\mathbf{v}_i = E_i\,\mathbf{v}_i .
$$

**Blocks.** $H$ never couples different total angular momentum $J$, and symmetry splits each $J$
further. An asymmetric top's matrix for one $J$ splits into four Wang blocks, each tridiagonal. The
blocks are solved with LAPACK, many at a time and in parallel when the compiled code is available.
A model with $J_\text{max} = 100$ has 404 blocks and 10,201 levels, which take about 12 ms on an
Intel Core i7-12700F.

**Labels.** A level keeps the quantum numbers of its block. Inside a block the order of the energies
gives the rest, for example $K_a$ and $K_c$. Where symmetry fixes them the labels are exact.

**Very large matrices.** When one block is too large for an ordinary solver, specnu chooses where the
matrix lives:

1. In memory, solved with the fastest method that fits.
2. Compressed in memory, if only the compressed form fits, solved with Jacobi-Davidson.
3. On disk, read in pieces, solved with Jacobi-Davidson.

How much memory a calculation needs is estimated before it starts. A $J_\text{max}$ that would not fit
into free memory is refused with the largest value that would; the upper limit is 2000.

## From levels to lines

A line joins a lower level $i$ and an upper level $f$. Its **strength** in D² is summed over the
$M$ components of both levels:

$$
|\mu_{if}|^2 = (2J_i + 1)\left|\sum_{g = a,b,c} \mu_g\,\langle i|\Phi_{Zg}|f\rangle\right|^2 ,
$$

where $\Phi_{Zg}$ are the direction cosines between the laboratory axis $Z$ and the molecular axis
$g$, whose matrix elements follow from Clebsch-Gordan coefficients. a- and b-type amplitudes add
before they are squared, so their relative sign can matter. Only pairs of blocks that the dipole
connects are looked at, for example $\Delta J = 0, \pm 1$.

The **intensity** in cm/molecule follows from the strength, the population of the lower level and
stimulated emission:

$$
S_{if} = \frac{8\pi^3}{3hc}\,\nu_{if}\,|\mu_{if}|^2\,\frac{g_i\left(e^{-E_i/kT} - e^{-E_f/kT}\right)}{Q},
\qquad Q = \sum_i g_i\,(2J_i+1)\,e^{-E_i/kT} .
$$

$g_i$ is the nuclear-spin weight. Lines weaker than the cutoff (1e-4 of the strongest at the
start) are dropped. The frequency is $\nu_{if} = T_e + E_f - E_i$.

## From lines to a spectrum

Each line becomes a Voigt profile, the convolution of a Gaussian (Doppler) and a Lorentzian
(lifetime, pressure, saturation), with unit area times its intensity:

$$
I(\nu) = \sum_{\text{lines}} S_{if}\; V(\nu - \nu_{if};\, \sigma_D, \gamma_L) .
$$

The Lorentzian wings are kept in full, which matters in crowded spectra. The compiled code
evaluates the Voigt function with short series far from each line, accurate to 10⁻⁸ of the peak;
for 2,000 lines on 200,000 points it is about 10,000 times faster than the plain numpy version
(see [Benchmarks](benchmarks.md)).

**The plot** shows a measured spectrum of millions of points without slowing down: for every
column of pixels the server sends only the lowest and highest point, so no peak is lost.

## Fitting assigned lines

You assign measured positions $\nu_i^\text{obs}$ to calculated lines. The fit then minimises

$$
\chi^2 = \sum_i w_i\left(\nu_i^\text{obs} - \nu_i^\text{calc}(\mathbf{c})\right)^2
$$

over the constants $\mathbf{c}$ you mark as varied.

- **Derivatives** $\partial\nu/\partial c_k$ come from the Hellmann-Feynman theorem,
  $\partial E/\partial c_k = \langle \mathbf{v}|\,\partial H/\partial c_k\,|\mathbf{v}\rangle$. They are exact,
  because $H$ is linear in its constants.
- **Steps** are Levenberg-Marquardt steps on the singular value decomposition of the Jacobian, with
  each column scaled to unit length, so constants of 1 and of 1e-9 are judged alike. Combinations
  that the lines do not determine stay at their starting values, and the result says which.
- **Errors** are one standard deviation from the covariance matrix, scaled by
  $\sqrt{\chi^2/(n-p)}$ for $n$ lines and $p$ constants.
- **Level tracking.** When constants change, two levels can come close and swap names. Between steps
  specnu finds every level again by the overlap of its new wave function with the old one, so an
  assignment stays with its level.

## Fitting the whole spectrum

Without assignments specnu compares whole spectra. Point by point, a line that misses its peak by
two widths is as wrong as one that misses it by a hundred, so least squares alone would not know
which way to go. specnu therefore uses a **transport distance**: how far intensity has to move to
turn one spectrum into the other.

1. **Search.** Differential evolution (a genetic search) on four independent populations tries up
   to 30,000 sets of constants inside your bounds. **Te** is placed first by cross-correlation of the
   two spectra. Each trial is scored by the debiased, unbalanced Sinkhorn divergence

   $$
   S_\varepsilon(a, b) = \mathrm{OT}_\varepsilon(a, b) - \tfrac{1}{2}\mathrm{OT}_\varepsilon(a, a) - \tfrac{1}{2}\mathrm{OT}_\varepsilon(b, b),
   $$

   an optimal-transport cost with entropy $\varepsilon$ and the distance $|\nu - \nu'|$ as cost. Moving
   intensity much further than $\varepsilon$ costs more than creating or removing it, so lines of
   another molecule and wrong intensities have a limited price. $\varepsilon$, the blur, shrinks from
   broad to about one line width. The alternative score is the Wasserstein-1 distance.
2. **Polish.** Least squares on the spectra themselves, first smoothed, then as measured. Height and a
   straight baseline are calculated for every trial instead of searched.
3. **Errors.** Nested sampling (one ellipsoid, 300 live points) around each good solution gives
   mean values, standard deviations,
   correlations, and the evidence $Z = \int L(\mathbf{c})\,\pi(\mathbf{c})\,d\mathbf{c}$ that tells
   competing solutions apart. The noise level is unknown and integrated out; neighbouring points that
   are not independent count less.

Thousands of spectra that differ only in their constants are calculated together: the matrix of
every constant is prepared once, and each trial only adds them with new coefficients, solves the
blocks and draws its spectrum. With the compiled code each trial runs on its own thread.

**Limits.** The errors describe the noise. They do not cover a wrong model or lines of another
molecule. The search can miss the best solution when many constants have wide bounds; fitting again
with another seed is a cheap test.

## Assigning automatically

Starting from constants that are nearly right, specnu

1. refines them on the spectrum itself,
2. finds peaks in the measured spectrum, and calculated peaks of which one line makes up at least
   60 %; the shift caused by neighbouring lines is calculated and corrected,
3. pairs them by position and intensity, and gives each pair a probability to be real, from a mixture
   of true pairs (close) and chance pairs (spread evenly),
4. keeps pairs above 0.9, fits, throws out lines that do not follow, and repeats with a tighter
   window.

If the constants fitted to the lines describe the whole spectrum clearly worse than the spectrum fit
does, specnu keeps the latter and tells you.

## Several bands

Every band has its own model and constants. Their lines are added before the profile is drawn.
Bands that share a lower state share its partition function, so a hot band takes population from the
cold one, while two bands from one ground state do not halve each other. The factor is given on the
[Models](models.md#several-bands) page.

## Saved calculations

Energies, eigenvectors and line lists are saved in one SQLite file in your cache folder
(`%LOCALAPPDATA%\specnu` on Windows). The key is a SHA-256 hash of the exact inputs **and of the
code**: the source of the model, the solvers, the compiled library and the versions of numpy and
scipy. A changed model therefore never finds old results. Trouble with the file is never an error,
only a miss. `python -m specnu --cache` shows the size and `--clear-cache` empties it.

## The compiled code

The most time-consuming loops are written in C++ and assembly, compiled into DLLs and called from
Python through `ctypes`. There are three libraries, each optional:

| Library | Build command | Used for |
|---|---|---|
| `specnu/native` | `python -m specnu.native.build` | Levels, line lists, line profiles, plot data, transport distances and batches of trial spectra |
| `specnu/abinitio/native` | `python -m specnu.abinitio.native.build` | Two-electron integrals of the [ab initio](abinitio.md) module |
| `specnu/rovib/native` | `python -m specnu.rovib.native.build` | Numerov integration and DVR matrix products of the [rovibrational](rovibrational.md) models |

specnu checks each library's version and the processor at start, and uses numpy if anything is
missing or wrong. Every compiled kernel has a numpy twin that gives the same numbers, and the tests
compare them.

| Kernel of `specnu/native` | What it does |
|---|---|
| Blocks | Builds and solves many small matrices in parallel |
| Line list | Dipole matrices times eigenvectors, intensities and the cutoff, with sparse operators |
| Voigt sum | The spectrum on a grid: the Faddeeva function by the trapezoidal rule with a pole correction |
| Min/max | The points sent to the plot |
| Sinkhorn | Transport distances for the search, one spectrum per thread |
| Batch | Thousands of trial spectra, each on its own thread |

The code is optimized for Intel Alder Lake CPUs (12th-generation Core). These processors have fast
performance cores (P-cores) and slower efficiency cores (E-cores). A parallel loop is as slow as its
slowest thread, so specnu runs one thread per P-core by default and leaves the E-cores to the rest
of the system. Large outputs use large memory pages when Windows allows it. [Benchmarks](benchmarks.md)
lists the techniques and their effect.
