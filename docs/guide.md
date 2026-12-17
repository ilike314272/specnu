# Guide

- [Tutorial: from data to constants](#tutorial-from-data-to-constants)
- [The page at a glance](#the-page-at-a-glance)
- [How to…](#how-to)
- [Mouse and keyboard](#mouse-and-keyboard)
- [If something goes wrong](#if-something-goes-wrong)

## Tutorial: from data to constants

This takes about five minutes. The example is a simulated spectrum with noise. Its excited-state
constants differ a little from the starting values, and you will find them.

### 1. Open the spectrum

```
python -m specnu examples/asymmetric-top.dat
```

![The page after opening the example](pictures/1-open.png)

The measured spectrum is on top in orange and the simulation below it in blue. The short lines
under the simulation mark each transition. The two spectra look alike, but the peaks do not line
up everywhere.

### 2. Assign a line

1. Put the pointer on a strong line and turn the mouse wheel to zoom in.
2. Click the **simulated** peak. If several lines are close together, choose one from the list.
3. Click the **measured** peak it belongs to.

![Assigning the line 2(1,2) <- 1(0,1)](pictures/2-assign.png)

The blue bar names the line you are assigning. With **Snap to peak** on you need not click
exactly: the top of the peak is used. Press Esc to cancel.

### 3. Assign more lines

Assign at least five lines, and better ten or more, with different quantum numbers. Each is listed
under **Assignments** and joined to its measured peak in the plot.

![Twenty assigned lines](pictures/3-assignments.png)

**Obs − calc** is the distance between measured and simulated position. One value much larger than
the rest often means a wrong assignment. Click its row to see it in the plot, untick **Use** to
leave it out, or click × to remove it.

### 4. Fit

1. In the **Excited** column, tick the boxes next to **A**, **B** and **C**. Leave **Te** ticked.
2. Open the **Fit** tab and click **Fit**.

![The proposed constants](pictures/4-fit.png)

Nothing has changed yet: this is a proposal. Check the errors and any warning, then click
**Accept** or **Discard**.

### 5. Check the result

![After accepting the fit](pictures/5-accepted.png)

The peaks now line up. The example was made with these values:

| Constant | True value | Fit in the picture |
|---|---|---|
| A, excited | 5.585 | 5.58491 ± 0.00018 |
| B, excited | 1.4425 | 1.44268 ± 0.00014 |
| C, excited | 1.1515 | 1.15153 ± 0.00013 |
| Te | 22500.06 | 22500.0593 ± 0.0005 |

Yours will differ a little, because you chose other lines. Click **Save** to keep your work.

## The page at a glance

| Where | What |
|---|---|
| Left | Units, mode, model, constants, temperature, line widths, loaded data |
| Middle | The plot. Use **Overlay** to draw data and simulation on top of each other |
| Right, or below on a narrow window | Assignments and fit |
| Bottom | Cursor position, number of lines, rms of the active assignments, saved calculations |

**Parameters**

| Name | Meaning |
|---|---|
| Temperature | Sets which levels are populated |
| J max | Highest J calculated. A warning appears if it is too low for the temperature |
| Doppler, Lorentz HWHM | Half widths at half maximum of the two parts of the line shape |
| Cutoff | Lines weaker than this fraction of the strongest are left out |
| Dipole µa, µb, µc | Strength of a-, b- and c-type lines, in debye |

## How to…

### Load my own data

Click **Import data…** or drop the file on the page. It needs two columns, position and signal,
separated by spaces, tabs, commas or semicolons. Header lines are skipped. Choose whether the
first column is in the units shown on the page or in nm (vacuum).

### Change a constant and watch the effect

Click in its field and press the up or down arrow, or hold it. **Arrow keys step by** sets how
much. All steps made in one go are undone together.

### Find a good starting point

Hold Alt and drag the simulation sideways to move Te until the pattern matches. Then adjust the
constants, strong lines first.

### Work with a radical

![The spin-rotation example](pictures/6-spin-rotation.png)

Choose **Doublet with spin-rotation** under **Model**. Most lines split in two, by an amount set by
`eaa`, `ebb` and `ecc`. Try it with `python -m specnu examples/spin-rotation.dat`. Constants the
two models share are kept when you switch. Assignments are removed, because the levels have
different names; Undo brings them back.

For a radical without a plane of symmetry choose **Doublet, no symmetry**, for two electronic states
close together **Two coupled doublet states**, and for a linear one **Linear molecule, doublet
states**. [Models](models.md) explains their constants. Constants without a tick box, such as
`Lambda` or the number of states, choose what is calculated and cannot be fitted.

![A 2-Pi to 2-Sigma band of a linear radical](pictures/7-linear.png)

### Open an old SpecView file

Click **Open…** and choose a `.svw` or `.asn` file, drop it on the page, or run
`python -m specnu old.svw`. specnu converts the constants, widths, settings and assignments. It then
calculates every assigned level again and compares it with the energy in the file.

A message tells you what to look at: lines that were not found, values that were changed, and
differences between the two programs. Some old SpecView models contain mistakes, so a difference does
not mean that specnu is wrong. The measured spectrum is not inside these files. Load it again with
**Import data…**.

Saving makes a new `.json` project. Your old file is never changed.

### Simulate a microwave spectrum

Set **Mode** to **Rotational**. Lines then run between levels of the ground state, and Te and the
excited state are not used.

### Save and share

- **Save** downloads a project file with constants, settings, data and assignments. Open it with
  **Open…**, or with `python -m specnu project.json`.
- **Export** gives the simulated spectrum, the line list or the assignments as text files for a
  spreadsheet or plotting program.

### Manage saved calculations

Slow calculations are kept on your computer, so the same spectrum appears at once next time.
specnu uses at most about 1 GB and removes the least used results first. Click **Saved
calculations** at the bottom of the page to see the size or delete them, or use the terminal:

```
python -m specnu --cache          show the folder and size
python -m specnu --clear-cache    delete all saved calculations
python -m specnu --no-cache       start without reading or saving any
```

Deleting them is always safe. Your projects and data are not stored there.

## Mouse and keyboard

| Action | Effect |
|---|---|
| Wheel | Zoom at the pointer. Over the left axis: change the vertical scale |
| Drag | Move along the spectrum |
| Shift + drag | Zoom to a box |
| Alt + drag | Move Te |
| Double-click, or Home | Show everything |
| `[` and `]` | Previous and next view |
| Ctrl+Z, Ctrl+Y | Undo, redo |
| Ctrl+S | Save the project |

The **?** button on the page shows the full list.

## If something goes wrong

**The browser does not open.** Copy the address from the terminal, including the part after `#`.

**"specnu did not accept this page."** specnu was restarted, and every start has a new address. Use
the one in the terminal now.

**"specnu is not responding."** The terminal window was probably closed. Start specnu again and open
your saved project. Work that was not saved is lost.

**The plot is empty.** Click **Full range**. If there are no lines at all, check that at least one
dipole component is not 0.

**"J max is too low".** Raise it until the warning goes away, or lower the temperature.

**The Fit button is grey.** The text next to it says what is missing. You need more active lines
than ticked constants.

**"Not determined" or "strongly correlated".** Your lines cannot tell these constants apart. Untick
one, or assign lines with other quantum numbers. DK, for example, needs lines with several values
of Ka.

**The fit makes it worse.** Look for one wrong assignment: the row with the largest Obs − calc.
Undo, untick it, and fit again.

**My old SpecView file is refused.** specnu does not have every old model. See the
[list](models.md#old-specview-models).

**My data file is refused.** The message says why. Commas are refused when they could be either decimal
signs or separators; export the file with decimal points instead.

**It is slow.** Build the compiled part once with `python -m specnu.native.build`, and do not set J max
higher than the warning asks for. `python -m specnu.bench` shows what your computer can do.

**"No module named specnu".** Run `pip install -e .` in the specnu folder first.
