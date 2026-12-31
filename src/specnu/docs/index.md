# specnu

specnu simulates, assigns and fits rotationally resolved molecular spectra. It runs as a small web
app on your own computer: your data stays there, and the page works in any modern browser.

**Optimized for Intel Alder Lake CPUs** (12th-generation Core). Hand-written AVX2/FMA and assembly
kernels run on the P-cores. specnu also runs on other computers, only slower, and it does not use
the graphics card.

![A fitted spectrum: measured data above, the simulation below, the fit results underneath](pictures/5-accepted.png)

## Start in three steps

1. **Install.** You need [Python](https://www.python.org/downloads/) 3.11 or newer. In a terminal,
   in the specnu folder:

   ```
   pip install -e .
   ```

   This also installs numpy and scipy if you do not have them. Nothing else is needed.

2. **Start the app.**

   ```
   python -m specnu
   ```

   Your browser opens with a simulated spectrum. Press Ctrl+C in the terminal to stop. To start with
   the example data instead: `python -m specnu examples/asymmetric-top.dat`.

3. **Follow the five-minute [tutorial](guide.md#tutorial-from-data-to-constants).**

To read this documentation without the app, run `python -m specnu docs`. In the app, the **Help**
button opens it in a new tab. Formulas are drawn by the browser, and the search box at the top finds
any word on any page (press `/` to jump to it).

![This documentation in the browser, with rendered formulas](pictures/14-docs.png)

**For full speed**, build the compiled part once. On Windows with the Visual Studio C++ tools:

```
python -m specnu.native.build
```

It needs a CPU with AVX2 and FMA. Without it specnu uses numpy and gives the same results.

## What you can do

| Task | Where to read |
|---|---|
| Simulate a spectrum and watch it change with a constant | [Guide](guide.md#change-a-constant-and-watch-the-effect) |
| Assign lines with two clicks and fit constants with errors | [Tutorial](guide.md#tutorial-from-data-to-constants) |
| Fit a whole spectrum without assigning a line | [Guide](guide.md#fit-the-whole-spectrum) |
| Assign lines automatically | [Guide](guide.md#assign-lines-automatically) |
| Combine hot bands, isotopologues or bands that share a state | [Guide](guide.md#put-several-bands-into-one-spectrum) |
| Choose a model: asymmetric and symmetric tops, hyperfine structure, radicals, triplets, linear molecules | [Models](models.md) |
| Open old SpecView files (`.svw`, `.asn`) | [Guide](guide.md#open-an-old-specview-file) |
| Script it from Python or a notebook | [Python](python.md) |
| Understand what happens inside | [How specnu works](how-it-works.md) |
| Change the code or add a model | [Developer guide](developer.md) |
| See how fast it is | [Benchmarks](benchmarks.md) |

![A whole-spectrum fit: search bounds and the constants found](pictures/8-profile-fit.png)

## The models at a glance

| Molecule | Model |
|---|---|
| Closed-shell asymmetric top | Asymmetric top (A or S reduction) |
| … with one quadrupolar nucleus (¹⁴N, ³⁵Cl) | Asymmetric top, quadrupole hyperfine |
| Closed-shell symmetric top, parallel and perpendicular bands | Symmetric top, A or E state |
| Radical, $S = \tfrac{1}{2}$ | Doublet with spin-rotation, or Doublet, no symmetry |
| Two close electronic states | Two coupled doublet states |
| Triplets and higher spins | Asymmetric top, any spin; Linear molecule, any spin |
| Linear molecules | Linear molecule, singlet or doublet states |
| Methoxy and other ²E symmetric tops | Symmetric top, doublet E state |

Every model is built from operator matrices and checked against independent calculations. The
formulas are on the [Models](models.md) page.

## Good to know

- Tested on Windows 11 with Python 3.14. It should run on macOS and Linux, where the compiled part
  is not available.
- specnu needs no quantum-chemistry program. Calculated constants make good starting values.
- Calculations are saved on disk and reused when the same inputs come again. See
  [Manage saved calculations](guide.md#manage-saved-calculations).
- To run the tests: `python -m unittest`. To measure the speed: `python -m specnu.bench`.
