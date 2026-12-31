# User guide

The documentation is also a website: run `python -m specnu docs`, or click **Help** in the app.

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
| Left | Units, mode, bands, model, constants, temperature, line widths, loaded data |
| Middle | The plot. Use **Overlay** to draw data and simulation on top of each other |
| Right, or below on a narrow window | Assignments and fit |
| Bottom | Cursor position, number of lines, rms of the active assignments, saved calculations |

**Parameters**

| Name | Meaning |
|---|---|
| Temperature | Sets which levels are populated |
| J max | Highest J calculated, up to 2000 if your memory allows it. A warning appears if it is too low for the temperature |
| Doppler, Lorentz HWHM | Half widths at half maximum of the two parts of the line shape |
| Cutoff | Lines weaker than this fraction of the strongest are left out |
| Dipole µa, µb, µc | Strength of a-, b- and c-type lines, in debye |
| Saturation, Lorentz × J′ | For lines of unequal width. Click **Saturation and widths that depend on J** to see them, and read [the formulas](models.md#intensity-and-line-shape) |

The **Method** list on the **Fit** tab offers three ways to fit:

| Method | Use it when |
|---|---|
| Fit the assigned lines | You have assigned lines yourself |
| Assign lines automatically, then fit | The simulation is already within a few line widths |
| Fit the whole spectrum | The constants are only roughly known, or lines overlap |

## How to…

### Put several bands into one spectrum

![A cold band and a hot band that share their upper state](pictures/11-bands.png)

1. Click **Add band**. It makes a copy of the band you were working on and selects it.
2. Give it a name and change what is different: its model, constants, Te or dipole.
3. Choose **same as …** under **Lower state** or **Upper state** if both bands have that state in common. Its
   constants then stay equal, and a fit treats them as one.

Click a band in the list to edit it. The constants, the assignments and the tables always belong to the
selected band; the plot shows all of them. Untick a band to leave it out of the spectrum and the fits.

| To add | Set |
|---|---|
| Another band from the same lower state | **Lower state**: same as the first band |
| A hot band | **Energy of lower state**: how far it lies above the lower state of the first band. Keep the species number |
| Another isotopologue | **Weight**: its abundance, such as 0.011 for one ¹³C. Give it its own **Species** number |

Temperature, J max, cutoff, Doppler width and saturation are the same for all bands. Every fit uses the lines
of all bands that are ticked, so assign lines in each of them.

### Fit the whole spectrum

This needs no assignments.

![Search bounds on the right, with the result below them](pictures/8-profile-fit.png)

1. Tick the constants to fit, as for any fit.
2. On the **Fit** tab, set **Method** to **Fit the whole spectrum**.
3. Check the **search bounds**. specnu suggests 5 % around each constant and 2 cm⁻¹ around Te, or more for
   broad lines. The true value must lie between them. Narrower bounds are faster and safer.
4. Use **Also fit** to add the temperature, a line width, a dipole component, a spin weight, or the weight
   of a band. Up to 20 parameters can be fitted at once. Keep at least one dipole component fixed, and one
   spin weight: a spectrum only tells their ratios.
5. Click **Fit**. It takes about 10 seconds for four constants, and two to four minutes for 15 parameters.
   You can keep working, or click **Cancel**.

What happens meanwhile:

1. **Search.** Thousands of spectra between the bounds are compared with the measured one. The comparison
   measures how far signal would have to be moved to turn one spectrum into the other (the Sinkhorn or
   Wasserstein distance). So it notices that a line is *near* its peak, where a normal fit sees nothing
   until they overlap.
2. **Refine.** The best candidates are fitted to the measured points.
3. **Measure the errors.** Nested sampling maps all values that fit the data, and gives the mean, the
   error, and the probability of each solution if there are several.

Check the answer as you would any fit:

- **Look at the plot** after Accept. Undo brings the old values back.
- **Change the seed** and fit again. The seed sets the random numbers: the same seed repeats the same
  search, another one is an independent check. Both should agree within the errors.
- **"Ends at one of its bounds"** means the true value may lie outside. Widen them.
- **"Misses the measured one by more than the noise"** means something is missing from the model, such as
  foreign lines, another line width or temperature. Fit those too, or use **Visible range only**.

**How good is it on real spectra?** It was tried on three jet-cooled spectra of 2-butoxy and 2-pentoxy
radicals, which are full of overlapping lines, with 15 parameters each. The agreement (the correlation of
calculated and measured spectrum) rose from 0.59–0.73 with the constants of the old fits to 0.87–0.91.
But several constants ran to their bounds, and specnu said so. Treat such a result as a better starting
point for assigning lines, not as final constants.

### Assign lines automatically

![Lines assigned automatically, with how many were expected](pictures/9-automatic.png)

Bring the simulation close first, by hand or with a whole-spectrum fit. Then click **Assign
automatically…** under the assignments, and **Assign**. specnu first improves the ticked constants on the
spectrum itself. Then it matches peaks that are mostly due to one line, fits the constants, and repeats this
with more lines and a smaller tolerance. A match that does not fit in with the others is left out. Lines you
assigned yourself stay as they are.

Read the sentence above the table. Of the lines that should be visible alone, nearly all must have a peak,
and many more than would by chance. If the first round finds too few lines, enter a larger **Tolerance**.

**Crowded spectra.** In simulated tests with up to 400 foreign lines among 650, no line was assigned
wrongly, but fewer lines were assigned. In real spectra where nearly every peak is a blend, too few lines stand
alone. specnu then says so, improves the constants on the spectrum as a whole, and assigns only the few
lines that are clear, or none.

### Find a level or a line

![The level table with a filter](pictures/10-levels.png)

Open the **Levels** tab and choose lower levels, upper levels or lines. Click a column to sort, a level to
list its lines, or a line to see it in the plot. **Download** saves all rows that pass the filter.

| Filter | Shows |
|---|---|
| `J<=5 Ka=1` | Both conditions hold |
| `Ka=0..2` | A range |
| `J=3/2` | Half-integer values, also where the column is 2J |
| `E<100` | Levels below 100, in the units of the page |
| `J''=2 dJ=1` | Lines from J = 2 up to J = 3. `'` is the upper level, `''` the lower one, `d` the change |
| `int>0.1` | Lines with more than a tenth of the strongest one's intensity |

### Set nuclear-spin weights

If a molecule has equivalent nuclei, some levels count more than others. Enter the **spin weights**
at the end of the parameters. Only their ratios matter. Examples:

- Two equivalent hydrogen atoms: 1 and 3. Which levels get which depends on the symmetry axis of the
  molecule and of the state. For H₂O in its ground state, levels with Ka + Kc even have 1, the others 3.
- A methoxy-like symmetric top with three equivalent H atoms: A1 and A2 levels 2, E levels 1 each, because the
  E levels come in pairs that are listed separately.
- A linear molecule with two equivalent nuclei without spin, such as ¹⁶O₂: 0 for one of the parities.

The weights apply to the lower level of each line. Models without symmetry have none.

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
states**. Linear molecules without electron spin have **Linear molecule, singlet states**. Triplets and higher spins have the models **… any spin**, and methoxy-like radicals have
**Symmetric top, doublet E state**. [Models](models.md) explains their constants. Constants without a tick box, such as
`Lambda` or the number of states, choose what is calculated and cannot be fitted.

![A 2-Pi to 2-Sigma band of a linear radical](pictures/7-linear.png)

### Simulate a symmetric top

![A perpendicular band of a symmetric top: one sub-band for each K](pictures/12-symmetric-top.png)

Choose **Symmetric top, A or E state**. The default is a perpendicular band from an A ground state to
an E excited state, with its typical sub-bands, one for each $K$. Set **E state** of the excited
state to 0 and use the dipole $\mu_a$ instead of $\mu_b$ for a parallel band. In an E state,
**Azeta** sets how far the sub-bands move with $K$, $-2A\zeta k l$. For an oblate top type the
rotational constant $C$ into the field **A**.

To weight the levels of a molecule with three equivalent protons, such as CH₃F, set the nuclear-spin
weights of A1 and A2 to 4 and of E to 2 (see [Set nuclear-spin weights](#set-nuclear-spin-weights)).

### See hyperfine structure

![One rotational line split by a 14N nucleus into its F components](pictures/13-hyperfine.png)

For a molecule with one nucleus of spin 1 or more, such as ¹⁴N or ³⁵Cl, choose **Asymmetric top,
quadrupole hyperfine**. Set **Units** to MHz first: the coupling constants **chi_aa** and
**chi_bb-cc** are usually a few MHz. **2I** is twice the nuclear spin: 2 for ¹⁴N, 3 for ³⁵Cl and
³⁷Cl. Every rotational line splits into components labelled with $F$; the strongest follow
$\Delta F = \Delta J$. Use **Rotational** mode for a microwave spectrum and a Doppler width small
enough to resolve them.

### Use the S reduction

For a molecule close to the symmetric limit ($A \approx B$ or $B \approx C$) choose **Asymmetric top,
S reduction**. It has $d_1$, $d_2$ and $h_1$ to $h_3$ instead of $\delta_J$, $\delta_K$ and $\phi_J$ to
$\phi_K$. Constants with the same name are kept when you switch.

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

**A fit says that levels crossed.** Two levels with the same symmetry passed each other while the
constants changed. specnu follows each level by its wave function, so your assignment stays with the right
level, and the new name is entered when you accept.

**The whole-spectrum fit finds something wrong.** Check temperature and line widths first: they must be
roughly right, or be fitted too. Then narrow the bounds, or fit fewer constants at first.

**The fit makes it worse.** Look for one wrong assignment: the row with the largest Obs − calc.
Undo, untick it, and fit again.

**My old SpecView file is refused.** specnu opens files of every model except SOCJT. See the
[list](models.md#old-specview-models).

**"J max … needs about … GB of memory".** The message says which J max would fit. Close other programs, or
lower it.

**A dipole such as m2a has no tick box.** Dipoles change intensities, not positions, so assigned lines cannot
determine them. Choose them under **Also fit** for a whole-spectrum fit.

**My data file is refused.** The message says why. Commas are refused when they could be either decimal
signs or separators; export the file with decimal points instead.

**It is slow.** Build the compiled part once with `python -m specnu.native.build`, and do not set J max
higher than the warning asks for. A whole-spectrum fit needs the compiled part: without it, it can take an
hour instead of seconds. `python -m specnu.bench` shows what your computer can do.

**"No module named specnu".** Run `pip install -e .` in the specnu folder first.
