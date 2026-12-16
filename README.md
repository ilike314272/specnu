# specnu

Simulate, assign and fit rotationally resolved molecular spectra in your web browser.
specnu runs on your own computer, and your data stays there.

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

Then follow the [five-minute tutorial](docs/guide.md).

## What you can do

- **Simulate** asymmetric tops, with or without spin-rotation coupling. The plot follows as you
  change a constant.
- **Compare** with measured spectra from two-column text files, in cm⁻¹, MHz, GHz or nm.
- **Assign** lines with two clicks. The second click snaps to the nearest peak.
- **Fit** constants, with their errors and a warning when the lines cannot determine one.
- **Save** everything in one project file, and undo any step.
- **Use it from Python**, with or without the web page.

## Documentation

| Page | Read it to |
|---|---|
| [Guide](docs/guide.md) | Learn the app step by step, look up mouse and keys, solve problems |
| [Models](docs/models.md) | See the constants, quantum numbers and formulas |
| [Python](docs/python.md) | Use specnu in scripts and notebooks, or add your own model |
| [For developers](docs/agents/README.md) | Read the design, the old SpecView's errors and the open tasks |

## Good to know

- Tested on Windows 11 with Python 3.14. It should run on macOS and Linux, but nobody has tried.
- Old SpecView files (`.svw`, `.asn`) cannot be opened yet.
- Crowded spectra draw much faster with the optional compiled part. On Windows with the Visual
  Studio C++ tools installed, run `python -m specnu.native.build` once.
- To run the tests: `python -m unittest`
