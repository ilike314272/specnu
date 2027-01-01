# specnu

An HTTP server that simulates, assigns, and fits resolved molecular spectra. Open locally on any device, or host it online. Optimized for Intel Alder Lake CPUs. 

![A fitted spectrum: measured data above, simulation below, fit results on the right](src/specnu/docs/pictures/5-accepted.png)

## Install

You need [Python](https://www.python.org/downloads/) 3.11 or newer. In the repository folder, run:

```
pip install -e .
```

## Run

```
python -m specnu                                  # app
python -m specnu examples/asymmetric-top.dat      # asymmetric top example
python -m specnu docs                             # docs
```

Press Ctrl+C in the terminal to stop. Then follow
[Getting started](src/specnu/docs/getting-started.md), a ten-minute tutorial.

## Features

- **Simulate** spectra of asymmetric, symmetric and spherical tops and linear molecules, radicals and
  higher spin multiplicities, coupled electronic states, hyperfine structure of up to three nuclei,
  molecules in electric and magnetic fields, Raman spectra and interacting vibrational states:
  atoms, inversion and internal rotation: 43 models in all. The plot follows as you change a constant.
- **Calculate from a potential:** diatomic and triatomic molecules solved variationally from a
  potential-energy curve or surface.
- **Predict constants ab initio** with Hartree–Fock, MP2 or DFT: rotational constants, dipole
  components, distortion constants and harmonic frequencies, also for isotopologues.
- **Anharmonic constants** from the same calculation: fundamentals and overtones, vibration–rotation and
  sextic distortion constants, variational levels of polyatomic molecules, Franck–Condon factors.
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
