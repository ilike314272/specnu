# specnu

specnu simulates, assigns and fits rotationally resolved molecular spectra: microwave, infrared and
electronic spectra of gas-phase molecules. It is a Python library with a local web app that opens
in your browser. It runs on your own computer, and your data stays there.

![A fitted spectrum: measured data above, simulation below, fit results on the right](src/specnu/docs/pictures/5-accepted.png)

## Install

You need [Python](https://www.python.org/downloads/) 3.11 or newer. In this folder, run:

```
pip install -e .
```

This also installs numpy and scipy if they are missing. Nothing else is required.

## Run

```
python -m specnu                                  # the app, with a simulated spectrum
python -m specnu examples/asymmetric-top.dat      # the app, with example data
python -m specnu docs                             # the documentation in your browser
```

Press Ctrl+C in the terminal to stop. Then follow
[Getting started](src/specnu/docs/getting-started.md), a ten-minute tutorial.

## Features

- **Simulate** spectra of asymmetric, symmetric and spherical tops and linear molecules, radicals and
  higher spin multiplicities, coupled electronic states, hyperfine structure of up to three nuclei,
  molecules in electric and magnetic fields, Raman spectra and interacting vibrational states:
  30 models in all. The plot follows as you change a constant.
- **Calculate from a potential:** diatomic and triatomic molecules solved variationally from a
  potential-energy curve or surface.
- **Predict constants ab initio** with Hartree–Fock, MP2 or DFT: rotational constants, dipole
  components, distortion constants and harmonic frequencies, also for isotopologues.
- **Compare** with measured spectra in cm⁻¹, MHz, GHz or nm, with one plot tab per data set and
  calibration of each.
- **Assign** lines with two clicks, automatically, or from an SPFIT `.lin` file.
- **Fit** constants to assigned lines with full statistics: uncertainties and blends, correlation
  matrix, leverage and Studentised residuals, robust weights, constraints, priors, calibration,
  parameter tests and rounding.
- **Fit the whole spectrum** without assigning lines, with errors from nested sampling.
- **Combine several bands:** hot bands, isotopologues, and bands that share a state.
- **Export** line lists as SPCAT catalogues, HITRAN records, ExoMol files or CSV.
- **Open old SpecView files** (`.svw`, `.asn`), with a check of every assigned level.
- **Save** everything in one project file, undo any step, and script it all from Python.

## Documentation

Run `python -m specnu docs`, or click **Help** in the app. The pages can also be read on GitHub in
[src/specnu/docs](src/specnu/docs/index.md):

| Page | Read it to |
|---|---|
| [Home](src/specnu/docs/index.md) | Find your way |
| [Getting started](src/specnu/docs/getting-started.md) | Go from a measured spectrum to fitted constants |
| [User guide](src/specnu/docs/guide.md) | Learn every part of the app |
| [Fitting and statistics](src/specnu/docs/fitting.md) | Understand the fit and its numbers |
| [Models overview](src/specnu/docs/models.md) | Choose a model and see its Hamiltonian |
| [Ab initio calculations](src/specnu/docs/abinitio.md) | Predict starting constants |
| [Python interface](src/specnu/docs/python.md) | Use specnu in scripts and notebooks |
| [Developer guide](src/specnu/docs/developer.md) | Change the code or add a model |

## Good to know

- Tested on Windows 11 with Python 3.14. It should also run on macOS and Linux.
- To run the tests: `python -m unittest`. To measure the speed: `python -m specnu.bench`.
- **Performance.** specnu has optional compiled code, optimized for Intel Alder Lake CPUs
  (12th-generation Core). On Windows with the Visual Studio C++ tools, build it once with
  `python -m specnu.native.build`. Without it specnu uses numpy, with the same results. See
  [Benchmarks](src/specnu/docs/benchmarks.md).
