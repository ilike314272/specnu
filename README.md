# specnu

Simulate, assign and fit rotationally resolved molecular spectra in your web browser.
specnu runs on your own computer, and your data stays there.

**Optimized for Intel Alder Lake CPUs** (12th-generation Core), with hand-written AVX2/FMA and
assembly code that runs on the P-cores. It also works on other computers, only slower.

![A fitted spectrum: measured data above, simulation below, fit results underneath](docs/pictures/5-accepted.png)

## Install

You need [Python](https://www.python.org/downloads/) 3.11 or newer. Open a terminal in this
folder and run:

```
pip install -e .
```

This also installs numpy and scipy, if you do not have them. Nothing else is needed.

## Start

```
python -m specnu
```

Your browser opens with a simulated spectrum. Press Ctrl+C in the terminal to stop.

To try it with the example data:

```
python -m specnu examples/asymmetric-top.dat
```

![A whole-spectrum fit: search bounds and the constants found](docs/pictures/8-profile-fit.png)

Then follow the [five-minute tutorial](docs/guide.md).

## What you can do

- **Simulate** asymmetric tops, radicals, triplets and higher spins, two coupled electronic states,
  degenerate states of symmetric tops such as methoxy, and linear molecules. The plot follows as you
  change a constant.
- **Combine several bands** in one spectrum: hot bands, isotopologues, or bands that share a state. One
  fit uses the lines of all of them.
- **Fit the whole spectrum** without assigning a line. You give search bounds; specnu compares
  thousands of spectra, then tells you the constants with their errors.
- **Assign automatically.** specnu matches lines to peaks and says how convincing the result is.
- **Open old SpecView files** (`.svw` and `.asn`). specnu checks them against its own calculation and
  tells you what differs.
- **Compare** with measured spectra from two-column text files, in cm⁻¹, MHz, GHz or nm.
- **Assign** lines with two clicks. The second click snaps to the nearest peak.
- **Fit** constants, with their errors and a warning when the lines cannot determine one.
- **Look up levels and lines** in tables with filters such as `J<=5 Ka=1`.
- **Set nuclear-spin weights** for molecules with equivalent nuclei.
- **Save** everything in one project file, and undo any step.
- **Use it from Python**, with or without the web page.

## Documentation

| Page | Read it to |
|---|---|
| [Guide](docs/guide.md) | Learn the app step by step, look up mouse and keys, solve problems |
| [Models](docs/models.md) | See the constants, quantum numbers and formulas |
| [Benchmarks](docs/benchmarks.md) | See how fast it is, and measure your own computer |
| [Python](docs/python.md) | Use specnu in scripts and notebooks, or add your own model |
| [For developers](docs/agents/README.md) | Read the design, the old SpecView's errors and the open tasks |

## Good to know

- Tested on Windows 11 with Python 3.14. It should run on macOS and Linux, but nobody has tried.
- **Build the compiled part for full speed.** On Windows with the Visual Studio C++ tools installed,
  run `python -m specnu.native.build` once. It needs a CPU with AVX2 and FMA. Without it specnu
  uses numpy, with the same results.
- specnu does not use the graphics card.
- Old SpecView files open for every model except SOCJT. See
  [Models](docs/models.md#old-specview-models).
- To run the tests: `python -m unittest`. To measure the speed: `python -m specnu.bench`
