# specnu

specnu simulates, assigns and fits rotationally resolved molecular spectra. You give it the
constants of a molecule, and it calculates the energy levels, the transitions and the spectrum.
You load a measured spectrum, match calculated lines to measured peaks, and specnu fits the
constants to your measurements, with their uncertainties.

specnu is a Python library and a small web app. The app runs on your own computer and opens in
your web browser; your data never leaves the computer.

![A fitted spectrum: measured data above, the simulation below, the fit results on the right](pictures/5-accepted.png)

## Who it is for

specnu is for spectroscopists who analyse high-resolution spectra of gas-phase molecules:
microwave and millimetre-wave rotational spectra, infrared rovibrational bands, and rotationally
resolved electronic bands. It covers, among others:

- closed-shell asymmetric, symmetric and spherical tops, and linear molecules;
- radicals and molecules with electron spin (doublets, triplets and higher multiplicities);
- hyperfine structure, Stark and Zeeman effects, Raman spectra and interacting vibrational states;
- diatomic and triatomic molecules calculated directly from a potential-energy curve or surface.

If you have used SPFIT/SPCAT, PGOPHER or SpecView, you will find the same ideas here. specnu can
read SPFIT `.lin` files and old SpecView projects, and write SPCAT, HITRAN and ExoMol line lists.

## Install

You need [Python](https://www.python.org/downloads/) 3.11 or newer. Open a terminal in the specnu
folder and run:

```
pip install -e .
```

This also installs numpy and scipy if they are missing. Nothing else is required.

## First run

```
python -m specnu
```

Your browser opens with a simulated spectrum. Change a constant on the left and the plot follows.
Press Ctrl+C in the terminal to stop specnu.

To start with the example data instead:

```
python -m specnu examples/asymmetric-top.dat
```

Then follow [Getting started](getting-started.md): a ten-minute tutorial from a measured spectrum
to fitted constants.

## Read this documentation

This documentation is a website. Open it with

```
python -m specnu docs
```

or with the **Help** button in the app. The search box at the top finds any word on any page
(press `/` to jump to it), and formulas are drawn by the browser. The same pages can be read on
GitHub in the folder `src/specnu/docs`.

![This documentation in the browser, with rendered formulas](pictures/14-docs.png)

## Where to go next

| I want to | Read |
|---|---|
| Try the app step by step | [Getting started](getting-started.md) |
| Look up a part of the app: data, plot, assignments, fits, tables, files | [User guide](guide.md) |
| Understand the fit, its statistics and its options | [Fitting and statistics](fitting.md) |
| Choose a model for my molecule | [Models overview](models.md) |
| Fit a whole spectrum without assigning lines | [User guide: fit the whole spectrum](guide.md#fit-the-whole-spectrum) |
| Predict constants with a quantum-chemistry calculation | [Ab initio calculations](abinitio.md) |
| Use specnu in scripts and notebooks | [Python interface](python.md) |
| Understand the calculation behind the plot | [How specnu works](how-it-works.md) |
| Change the code or add a model | [Developer guide](developer.md) |

![A whole-spectrum fit: search bounds and the constants found](pictures/8-profile-fit.png)

## Good to know

- specnu is tested on Windows 11 with Python 3.14. It should also run on macOS and Linux.
- Slow calculations are saved on disk and reused when the same inputs come again. See
  [Saved calculations](guide.md#saved-calculations).
- Old SpecView files (`.svw`, `.asn`) open for every model except SOCJT. See
  [Old SpecView models](models.md#old-specview-models).

## Performance

specnu contains compiled code (C++ and assembly) for its most time-consuming steps. It is
optimized for Intel Alder Lake CPUs (12th-generation Core) and needs a processor with AVX2 and FMA
instructions. On Windows with the Visual Studio C++ build tools, build it once with

```
python -m specnu.native.build
```

Without the compiled code, specnu uses numpy and gives the same results, only more slowly. The
difference matters mostly for whole-spectrum fits. [Benchmarks](benchmarks.md) gives the numbers
and explains how to measure your own computer.
