# User guide

This guide describes the app part by part. If you have not used specnu before, start with
[Getting started](getting-started.md), which walks through one complete analysis. Names in **bold**
are the labels you see on the screen.

## The window

![The app with a measured spectrum, the simulation and the assignments](pictures/5-accepted.png)

| Area | Contents |
|---|---|
| Top bar | Project title, **Open…**, **Save**, **Import data…**, **Ab initio…**, **Export**, **Undo**, **Redo**, **Help** |
| Left sidebar | **Data**, then **Units** and **Mode**, **Bands**, **Model**, **Constants** and **Parameters** |
| Centre | One tab per measured spectrum, the **View** switch, the plot toolbar, and the plot |
| Right sidebar | The tabs **Assignments**, **Fit** and **Levels**. On a narrow window they move below the plot. Drag the border between them and the plot to resize; double-click it for the usual size |
| Bottom bar | Cursor position, number of calculated lines, rms of the active assignments, **Saved calculations** |

**Undo** and **Redo** (Ctrl+Z and Ctrl+Y) work for every change: constants, settings, assignments,
fits, data sets and bands. **Unsaved** appears next to the title when the project has changes that
are not in a saved file.

**Units and mode.** **Units** sets the unit of all positions and energy constants: cm⁻¹, MHz or
GHz. Changing it converts every value. **Mode** is **Electronic** for a band between two states
(lower and upper state, with the band origin **Te**) or **Rotational** for transitions within the
lower state only, as in a microwave spectrum.

## Measured data

### Import a spectrum

![The import dialog, with the guessed unit and the option to set up the simulation](pictures/16-import-dialog.png)

Click **Import data…** in the top bar, **Import…** in the **Data** section, or **+ Import…** next
to the plot tabs. You can also drop files on the page. A data file has two columns, position and
intensity, separated by spaces, tabs, commas or semicolons. Header lines are skipped.

A dialog shows what specnu read from the file: the number of points, the range, and
**Positions in**, the unit the positions are read in. specnu guesses the unit from the values (cm⁻¹,
MHz, GHz, or nm as vacuum wavelength) and says so; correct it if the guess is wrong. Then choose:

- **Import** adds the spectrum as it is.
- **Import and set up simulation** also switches the page to the unit of the data, moves the plot
  to the range of the data and, in electronic mode, offers to move **Te** to the centre of the data
  so that the simulation appears next to the measurement.

If a file is refused, the message says why. A file with commas is refused when the commas could be
either decimal separators or column separators; export it with decimal points instead.

### Plot tabs

Each measured spectrum gets a tab above the plot. The plot compares the simulation with the
spectrum of the selected tab. Without data there is one tab, **Simulation**.

- Click a tab to select it. The arrow keys move between tabs.
- **Double-click** a tab, or press **F2**, to rename it. Enter saves the name, Esc cancels.
- Click **×** on a tab, or press **Delete**, to remove the spectrum. **Undo** brings it back.
- Right-click a tab for **Rename…** and **Remove**.

### The Data section

The **Data** section at the top of the left sidebar always shows the spectrum of the selected tab.

| Field | Meaning |
|---|---|
| **Name** | The name on the tab |
| **File**, **Points**, **Range**, **Read as** | Where the data came from, how many points were read, their range, and the unit the positions were read in |
| **Shift** | Added to every position, in the units of the page: a calibration offset |
| **Position scale** | Every position, after the shift, is multiplied by this number: a calibration factor |
| **Intensity scale** | Every intensity is multiplied by this number |
| **Baseline offset** | Added to every intensity, after the scale |
| **Use in fits** | Whether whole-spectrum fits and automatic assignment may use this spectrum |
| **Compare with** | Shown when the project has several bands: the bands that the plot and the fits compare with this spectrum |

The position shown in the plot is therefore (position scale) × (position in the file + shift).

## The plot

### Moving around

| Action | Effect |
|---|---|
| Mouse wheel | Zoom at the pointer. Over the left axis: change the vertical scale |
| Drag | Move along the spectrum |
| Shift + drag | Zoom to a box |
| Alt + drag | Move **Te**, so that the simulation slides along the spectrum |
| Double-click, or Home | Show the full range |
| `[` and `]` | Previous and next view |

The toolbar above the plot has the same commands as buttons (**←**, **→**, **+**, **−**, **Full
range**), two boxes for the range shown, and these options:

- **Lines** shows the sticks, one per calculated transition.
- **Overlay** draws the measured and the simulated spectrum on top of each other instead of one
  above the other.
- **Difference** adds the measured minus the simulated spectrum below the plot. The simulation is
  first scaled to the whole data set by least squares, with a constant baseline. The legend shows the
  rms of the difference.

  ![The difference below the plot after a fit](pictures/23-difference.png)

- **Lock Y** keeps the vertical scale fixed while you move around.
- **?** lists all mouse and keyboard commands.

### The context menu

![The menu that opens with a right-click on the plot](pictures/15-plot-menu.png)

Right-click the plot, or press Shift+F10 when it has the keyboard focus, to open a menu for the
position under the pointer. The menu shows only the items that apply there:

| Item | Effect |
|---|---|
| **Remove assignment …** | On the marker of an assignment: removes it |
| **Assign line here: …** | Starts assigning the nearest simulated line |
| **Lines near here** | Lists the simulated lines at this position |
| **Zoom in here**, **Zoom out**, **Full range** | Change the view |
| **Set Te so … lands here** | Electronic mode: moves the band origin so that the nearest line falls on this position |
| **Copy frequency …** | Copies the position to the clipboard |
| **Rename this plot…** | Renames the selected data set |
| **Export visible range…** | Saves the measured or the simulated spectrum of the visible range as a text file |
| **Hide simulation** / **Show simulation** | Hides or shows the simulated spectrum |
| **Hide lines (sticks)** / **Show lines (sticks)** | Hides or shows the sticks |

### Other views of the spectrum

**View**, above the plot, replaces the spectrum by a diagram. All views show the selected plot tab
and follow every change of the constants.

**Energy levels** draws the levels of the upper and the lower state against J.

![Energy levels of an asymmetric top against J, coloured by Ka](pictures/20-energy-levels.png)

- **Subtract B·J(J+1)** draws the reduced energy $E - B\,J(J+1)$, so that small shifts are visible.
  Leave **B** empty to use the slope of the lowest levels of each state, or type a value.
- **Colour by** chooses the quantum number that sets the colour, and **Against** the horizontal axis.
- Click a level to join it to the levels it has transitions with. The **Levels** tab then lists these
  lines.

**Fortrat** plots J″ of every line against its position, coloured by branch, with the measured
spectrum below. A branch that turns back forms a band head. Click a point to open the branch as a
Loomis–Wood plot, or to show or assign the line in the spectrum.

![Fortrat diagram above the measured spectrum](pictures/21-fortrat.png)

**Loomis–Wood** cuts the spectrum into one strip for each line of a series and stacks the strips by
J″, each centred on the calculated position. Peaks that belong to the series lie on a smooth curve,
even where the constants are still wrong. This makes it a good view to assign a crowded spectrum.

![Loomis–Wood plot of an R branch; dots mark the assigned lines](pictures/22-loomis-wood.png)

1. Choose a branch under **Series**. The strongest is first; **‹** and **›** step through the list.
2. Set the half width of the strips with **±**, or with **+** and **−**.
3. Click the peak in a row to assign it to the line of that row. Dots mark assigned lines, and grey
   ticks show other calculated lines. Right-click a row to remove its assignment.
4. Fit after a few rows. The peaks move to the dashed centre line, and you can follow the series to
   higher J.

Without measured data the rows show the simulation.

## Bands, models and constants

### Constants

The **Constants** table has a **Ground** and an **Excited** column (only **Ground** in rotational
mode). The tick box next to a value means "fit this constant". Constants without a tick box, such
as a spin or the number of states, choose what is calculated and cannot be fitted.

To change a value, type it, or click in the field and press the up or down arrow key (hold it for
repeated steps). **Arrow keys step by** sets the step: a percentage of the value or a fixed amount.
**from 0 by** sets the first step of a constant that is 0. All steps made in one go are undone
together.

Models with many constants show them in groups, such as **Rotation** and **Quartic distortion**. Click a
heading to open or close it; it says how many constants are set and fitted. Groups in which every
constant is 0 start closed. For the longest lists, a box above the table filters by name or meaning.

### Parameters

| Name | Meaning |
|---|---|
| **Temperature** | Rotational temperature in K. It sets which levels are populated |
| **J max** | Highest J calculated, up to 2000 if memory allows. A warning appears if it is too low for the temperature |
| **Doppler HWHM**, **Lorentz HWHM** | Half widths at half maximum of the Gaussian and Lorentzian parts of the line shape |
| **Cutoff** | Lines weaker than this fraction of the strongest line are left out |
| **Dipole µa, µb, µc** | Components of the transition dipole, in debye. They set the strengths of a-, b- and c-type lines |
| **Spin weight …** | Nuclear-spin weights of the symmetry classes of the model. See [nuclear-spin weights](#set-nuclear-spin-weights) |
| **Saturation**, **Lorentz × J′**, **Lorentz × J′(J′+1)** | For lines of unequal width. Open **Saturation and widths that depend on J** to see them; the formulas are in [Models](models.md#intensity-and-line-shape) |

With several bands, the parameters that belong to each band (dipoles, Lorentz widths and spin
weights) are listed under **Parameters of this band**.

### Choose a model

The **Model** menu lists every registered model by family, such as linear molecules or
asymmetric tops. The [Models overview](models.md) says which model suits which molecule. When you
switch models, constants with the same name are kept. If the new model has no lines with them, specnu
uses a dipole component that has lines or the default constants of the model, and says so at the
bottom of the window. Assignments are removed when the level labels differ; **Undo** brings them back.

### Several bands in one spectrum

![A cold band and a hot band that share their upper state](pictures/11-bands.png)

1. Click **Add band**. It adds a copy of the selected band and selects it.
2. Give it a **Name** and change what is different: its model, constants, **Te** or dipole.
3. If both bands have a state in common, choose **same as …** under **Lower state** or
   **Upper state**. The constants of that state then stay equal, and a fit treats them as one.

Click a band in the list to edit it. The constants, the assignments and the tables always belong to
the selected band; the plot shows the sum of all bands. Clear the tick box of a band to leave it out
of the spectrum and the fits, or click **×** to remove it.

| To add | Set |
|---|---|
| Another band from the same lower state | **Lower state**: **same as** the first band |
| A hot band | **Energy of lower state**: how far its lower state lies above that of the first band. Keep the same **Species** |
| Another isotopologue | **Weight**: its abundance, such as 0.011 for one ¹³C. Give it its own **Species** number |

Temperature, J max, cutoff, Doppler width and saturation are shared by all bands. Every fit uses the
lines of all bands that are switched on, so assign lines in each of them. The intensity formula is
in [Models](models.md#several-bands).

## Assignments

### Assign lines by hand

1. Click a simulated line. If several lines are close, choose one from the list.
2. Click the measured peak it belongs to.

With **Snap to peak** ticked, specnu uses the top of the nearest measured peak. Press Esc to cancel.
The right-click item **Assign line here** does the same as the first click.

### The Assignments tab

![Twenty assigned lines](pictures/3-assignments.png)

| Column | Meaning |
|---|---|
| **Use** | Whether the line takes part in fits |
| **Line** | The transition, upper ← lower. Click it to centre the plot on the line |
| **Observed** | The measured position. You can type a new value |
| **Calculated** | The position calculated with the present constants, or "above J max" |
| **Obs − calc** | Observed minus calculated. Click the heading to sort by size |
| **Unc.** | The standard uncertainty of the observed position. Empty means the **Default uncertainty** of the fit options |
| **Blend** | Tick it for lines that are one unresolved measured feature. Ticked lines at the same observed position are fitted as one observation (see [blends](fitting.md#blended-lines)) |
| **×** | Removes the assignment |

A value of **Obs − calc** much larger than the others usually means a wrong assignment. Click the
row to see it in the plot, then clear **Use** or remove it.

Under the table:

- **Assign automatically…** opens the **Fit** tab with the method **Assign lines automatically,
  then fit** (see [below](#assign-lines-automatically)).
- **Import .lin…** reads assignments from an SPFIT `.lin` file. Choose the unit of its positions
  (MHz by default). The quantum numbers in the file must be those of the model, in the order the
  dialog shows; lines at the same position become blends. Lines that match no level are listed.
- **Remove all** removes every assignment of the selected band.

## Fitting

The **Fit** tab offers three methods in the **Method** menu:

| Method | Use it when |
|---|---|
| **Fit the assigned lines** | You have assigned lines. This is the usual least-squares fit of line positions |
| **Assign lines automatically, then fit** | The simulation is already within a few line widths of the measurement |
| **Fit the whole spectrum** | The constants are only roughly known, or the lines overlap too much to assign |

Tick the constants to fit in the **Constants** table first. The text next to the **Fit** button
says what is missing if the fit cannot run: you need more active lines than fitted constants.
Every result is a proposal: **Accept** applies it, **Discard** throws it away, and **Undo** after
**Accept** restores the old values.

### Fit options

![The options of a line fit](pictures/17-fit-options.png)

For **Fit the assigned lines**, **Options** opens these settings. They are saved with the project.
The ideas behind them are explained in [Fitting and statistics](fitting.md).

| Option | Meaning |
|---|---|
| **Fit to** | **Line positions**, or **Lower-state** or **Upper-state differences** between lines that share a level. Differences depend on one state only, so they fit that state even if the other is perturbed. See [Fitting and statistics](fitting.md) |
| **Default uncertainty** | Uncertainty of lines that have none in **Unc.** Empty: all lines have the relative weight 1, and σ̄ is in the units of the page |
| **Method** | **Levenberg–Marquardt** takes only steps that lower χ²; **Gauss–Newton** takes full steps |
| **Maximum iterations** | Stop after this many steps (default 100) |
| **Outlier threshold** | Lines with a larger absolute Studentised residual are marked as outliers (default 3) |
| **Robust weights** | **None**, **Huber**, **Bisquare** or **Watson**: lower the weight of lines with large residuals, round after round |
| **Tuning constant** | The constant of the robust weights. Empty: 1.345 (Huber), 4.685 (bisquare) or 1 (Watson) |
| **Scale errors by σ̄** | Multiply the errors by σ̄, so that they reflect the scatter of the residuals. Turn it off only if the uncertainties are exact |
| **Treat lines at the same position as blends** | Assignments with exactly the same observed position become one blended observation |
| **Calibrate data** | For each data set: **no**, **offset**, **scale** or **offset and scale**. The fit determines a correction scale × (observed + offset); **Accept** applies it to **Shift** and **Position scale** of the data |
| **Constraints** | **Add constraint** sets a constant from another: constant = factor × source + offset |
| **Priors** | **Add prior** gives a constant a value with an uncertainty, from theory or another experiment. It counts as one more observation |

### The results of a line fit

![Parameters, fit quality and residuals after a line fit](pictures/18-fit-results.png)

![The proposed constants](pictures/4-fit.png)

Above the results, a line gives the number of lines and parameters and σ̄, the standard deviation
of the fit, followed by any warnings. The results are grouped in sections that open and close:

| Section | Contents |
|---|---|
| **Parameters** | Each fitted constant with its value and error in the usual notation, 1.23456(12) = 1.23456 ± 0.00012; the change from the start; the change divided by the error; the t value; and its largest correlation. Constants set by a constraint are listed with their propagated errors |
| **Fit quality** | Number of lines N, parameters P and degrees of freedom; σ̄; unweighted and weighted rms; mean residual; χ²; AIC and BIC; condition number; lines beyond 3σ̄; whether errors are scaled |
| **Residuals** | A plot of Obs − calc against position or upper J, with outliers ringed, and a sortable table with observed, calculated, residual, uncertainty, weighted residual, leverage, Studentised residual and outlier flag. Click a row to see the line in the plot |
| **Correlation matrix** | Correlation coefficients of all pairs of fitted constants, coloured by size |
| **Diagnostics** | Combinations of constants that the lines do not determine, and strongly correlated pairs, with advice |
| **Summary as text** | The whole result as text, with **Copy summary** |

These buttons work on the result:

| Button | Effect |
|---|---|
| **Reject outliers and refit** | Switches off the worst line beyond the outlier threshold and fits again, until no line is beyond it. **Accept** keeps those lines switched off |
| **Round constants** | Rounds each constant to the fewest digits the lines allow, refitting the others (Le Roy's method). **Use rounded values** applies them |
| **Test parameters** | For each fitted constant, whether it is significant; for each constant not fitted, whether it would improve the fit (t value, F-test and ΔBIC) |
| **Term values** | The energy of every assigned upper level as a free parameter, without a model of the upper state. Shows which levels are perturbed |
| **Try other starts** | Fits again from 24 random starting points, to see whether there is another minimum |
| **Check derivatives** | Compares the derivatives used by the fit with finite differences |
| **Predicted uncertainties** | Downloads every line of the band, as CSV, with the uncertainty of its position predicted from this fit |

How to read these numbers is explained in [Fitting and statistics](fitting.md#reading-the-results).

### Fit the whole spectrum

This method needs no assignments.

![Search bounds on the right, with the result below them](pictures/8-profile-fit.png)

1. Tick the constants to fit.
2. Set **Method** to **Fit the whole spectrum**.
3. Check the search bounds (**From** and **To**) of each parameter. specnu suggests 5 % around each
   constant and 2 cm⁻¹ around **Te**, or more for broad lines. The true value must lie between the
   bounds; narrower bounds make the search faster and safer. **Suggest bounds** sets them again
   around the present values.
4. Use **Also fit** to add the temperature, a line width, a dipole component, a spin weight, or the
   weight of a band. Up to 20 parameters can be fitted at once. Keep at least one dipole component
   and one spin weight fixed: a spectrum determines only their ratios.
5. Choose the data set under **Data**, and tick **Visible range only** to use only the part of the
   spectrum that the plot shows.
6. Click **Fit**. Four constants take about 10 seconds; 15 parameters take two to four minutes. You
   can keep working, or click **Cancel**.

specnu then works in three stages, shown under the button:

1. **Search.** Thousands of spectra with constants between the bounds are compared with the
   measured one. The comparison (**Compare by**: **Sinkhorn** or **Wasserstein**) measures how far
   intensity would have to move to turn one spectrum into the other. It therefore notices that a
   line is *near* its peak, where an ordinary least-squares comparison sees nothing until the two
   overlap.
2. **Refine.** The best candidates are fitted to the measured points.
3. **Measure the errors.** Nested sampling maps all values that fit the data, and gives the mean,
   the error and, if there are several solutions, the probability of each.

Check the result as you would any fit:

- **Look at the plot** after **Accept**. **Undo** restores the old values.
- **Change the Seed** and fit again. The seed sets the random numbers: the same seed repeats the
  same search, another seed is an independent check. Both results should agree within the errors.
- **"Ends at one of its bounds"** means the true value may lie outside. Widen the bounds.
- **"Misses the measured one by more than the noise"** means the model lacks something, such as
  lines of another molecule, another line width or temperature. Fit those too, or use **Visible
  range only**.

On real spectra: tried on three jet-cooled spectra of the 2-butoxy and 2-pentoxy radicals, which are
full of overlapping lines, with 15 parameters each, the correlation between calculated and measured
spectrum rose from 0.59–0.73 (constants of earlier line fits) to 0.87–0.91. Several constants ran to
their bounds, and specnu reported it. Treat such a result as a better starting point for assigning
lines, not as final constants.

### Assign lines automatically

![Lines assigned automatically, with how many were expected](pictures/9-automatic.png)

Bring the simulation close to the measurement first, by hand or with a whole-spectrum fit. Then
choose **Assign lines automatically, then fit** and click **Assign**. specnu first improves the
ticked constants on the spectrum itself. It then matches peaks that are mostly due to one line,
fits the constants, and repeats this with more lines and a smaller tolerance. A match that does not
fit in with the others is dropped. Lines you assigned yourself stay as they are.

specnu also tries starting points with the constants of the two states exchanged, because a fit that
begins with equal states can end with the change reversed.

Read the sentence above the result: of the lines that should be visible on their own, nearly all
must have a peak, and many more than would by chance. A warning names strong calculated lines without
a peak: the constants are then probably a wrong solution, however small the residuals are. If the first round finds too few lines, enter
a larger **Tolerance** (empty means four half widths).

In simulated tests with up to 400 foreign lines among 650, no line was assigned wrongly, but fewer
lines were assigned. In real spectra where nearly every peak is a blend, too few lines stand alone;
specnu then says so, improves the constants on the whole spectrum, and assigns only the few clear
lines, or none.

## The Levels tab

![The level table with a filter](pictures/10-levels.png)

Choose **Lower levels**, **Upper levels** or **Lines**. Click a column heading to sort. Click a
level to list its lines, or a line to see it in the plot. **Download** saves all rows that pass the
filter as a tab-separated file.

| Filter | Shows |
|---|---|
| `J<=5 Ka=1` | Rows where both conditions hold |
| `Ka=0..2` | A range |
| `J=3/2` | Half-integer values, also where the column holds 2J |
| `E<100` | Levels below 100, in the units of the page |
| `J''=2 dJ=1` | Lines from J = 2 to J = 3. `'` marks the upper level, `''` the lower level, `d` the change |
| `int>0.1` | Lines stronger than a tenth of the strongest line |

## Set nuclear-spin weights

In a molecule with equivalent nuclei, some levels have more nuclear-spin states than others and are
therefore more populated. Enter the weights in the **Spin weight …** fields among the parameters;
only their ratios matter. Examples:

- Two equivalent hydrogen atoms: 1 and 3. Which levels get which depends on the symmetry of the
  molecule and of the state. For H₂O in its ground state, levels with Ka + Kc even have 1 and the
  others 3.
- A symmetric top with three equivalent protons, such as CH₃F: 4 for A1 and A2 levels, 2 for E
  levels (model **Symmetric top, A or E state**).
- A methoxy-like radical (model **Symmetric top, doublet E state**): 2 for A1 and A2 levels and 1
  for each E level, because the two E levels of a pair are listed separately.
- A linear molecule with two equivalent nuclei without spin, such as ¹⁶O₂: 0 for one of the
  parities.

The weight applies to the lower level of each line and to the partition function. Models without
symmetry classes have no spin weights. The classes of each model are listed in
[Models](models.md#nuclear-spin-weights).

## Molecule types

### A microwave spectrum

Set **Mode** to **Rotational**. Lines then join levels of the lower state, and **Te** and the
excited state are not used. Set **Units** to MHz or GHz.

### A radical

![The spin-rotation example](pictures/6-spin-rotation.png)

Choose **Doublet with spin-rotation**. Most lines split in two, by an amount set by `eaa`, `ebb`
and `ecc`. Try it with `python -m specnu examples/spin-rotation.dat`.

For a radical without a plane of symmetry choose **Doublet, no symmetry**; for two electronic states
close together **Two coupled doublet states**; for a linear radical **Linear molecule, doublet
states**. Triplets and higher spins have the models **… any spin**, and methoxy-like radicals
**Symmetric top, doublet E state**.

![A 2-Pi to 2-Sigma band of a linear radical](pictures/7-linear.png)

### A symmetric top

![A perpendicular band of a symmetric top: one sub-band for each K](pictures/12-symmetric-top.png)

Choose **Symmetric top, A or E state**. The default is a perpendicular band from an A ground state to
an E excited state, with one sub-band for each $K$. For a parallel band, set **E state** of the
excited state to 0 and use the dipole $\mu_a$ instead of $\mu_b$. In an E state, **Azeta** sets how
far the sub-bands move with $K$, by $-2A\zeta k l$. For an oblate top, enter the rotational
constant $C$ in the field **A**.

### Hyperfine structure

![One rotational line split by a 14N nucleus into its F components](pictures/13-hyperfine.png)

For a molecule with one nucleus of spin 1 or more, such as ¹⁴N or ³⁵Cl, choose **Asymmetric top,
quadrupole hyperfine**. Set **Units** to MHz first: the coupling constants **chi_aa** and
**chi_bb-cc** are usually a few MHz. **2I** is twice the nuclear spin: 2 for ¹⁴N, 3 for ³⁵Cl and
³⁷Cl. Every rotational line splits into components labelled with $F$; the strongest follow
$\Delta F = \Delta J$. Use **Rotational** mode and a Doppler width small enough to resolve them.
For up to three nuclei, use **Asymmetric top, hyperfine structure of up to 3 nuclei** (see
[Molecule types](molecule-types.md)).

### Near the symmetric limit

For an asymmetric top close to the symmetric limit ($A \approx B$ or $B \approx C$) choose
**Asymmetric top, S reduction**. It has $d_1$, $d_2$ and $h_1$ to $h_3$ instead of $\delta_J$,
$\delta_K$ and $\phi_J$ to $\phi_K$.

### Starting constants from a calculation

**Ab initio…** in the top bar opens a dialog that calculates rotational constants, dipole
components and quartic distortion constants from a molecular geometry, and writes them into the
ground or excited state of the selected band with **Use these constants**. With **Anharmonic
constants (VPT2)** it also gives ground-state constants, and **Set up this band** simulates a
fundamental band. See
[Ab initio calculations](abinitio.md#in-the-app).

### Find a good starting point

Hold Alt and drag the simulation sideways to move **Te** until the pattern matches, or use the
context menu item **Set Te so … lands here**. Then adjust the constants, starting with the strong
lines.

## Files

### Save and open projects

- **Save** (Ctrl+S) downloads a project file (`.json`) with the constants, bands, settings, fit
  options, measured data and assignments.
- **Open…** reads a project file, or an old SpecView file (see below). You can also drop it on the
  page, or start with `python -m specnu project.json`.

### Export

The **Export** menu offers:

| Item | Contents |
|---|---|
| **Simulated spectrum, visible range** / **full range** | Position and intensity on a grid, as text. The number shows how many points |
| **Line list** | Every calculated line, as CSV: position, intensity, quantum numbers and lower-state energy |
| **Assignments** | The assignments of all bands, as CSV, with calculated positions, residuals, uncertainties and blend flags |
| **Line list, SPCAT .cat** | The JPL and CDMS catalogue format, in MHz. It holds positions below 10⁸ MHz (about 3336 cm⁻¹); for higher positions use HITRAN or ExoMol |
| **Line list, HITRAN** | 160-character HITRAN records, in cm⁻¹ |
| **Line list, ExoMol .states** / **.trans** | ExoMol energy levels and transitions with Einstein A coefficients, in cm⁻¹ |
| **Assignments, SPFIT .lin** | The active assignments as an SPFIT line file, in the units of the page |

The predicted uncertainties of every line are exported by the **Predicted uncertainties** button of
a fit result, and a spectrum of the visible range by the context menu item **Export visible range…**.
The formats are described in [Fitting and statistics](fitting.md#line-list-formats).

### Open an old SpecView file

Click **Open…** and choose a `.svw` or `.asn` file, drop it on the page, or run
`python -m specnu old.svw`. specnu converts the constants, widths, settings and assignments. It then
calculates every assigned level again and compares it with the energy stored in the file.

A message lists what to check: lines that were not found, values that were changed, and differences
between the two programs. Some old SpecView models contain mistakes (listed in
[Models](models.md#old-specview-models)), so a difference does not mean that specnu is wrong. The
measured spectrum is not stored in these files; import it again with **Import data…**. Saving
creates a new `.json` project; the old file is never changed.

### Saved calculations

Slow calculations are stored on your computer, so the same spectrum appears at once next time.
specnu uses at most about 1 GB and removes the least used results first. Click **Saved
calculations** in the bottom bar to see the size or to delete them, or use the terminal:

```
python -m specnu --cache          show the folder and the size
python -m specnu --clear-cache    delete all saved calculations
python -m specnu --no-cache       start without reading or saving any
```

Deleting them is always safe; your projects and data are not stored there.

## Mouse and keyboard

| Key or action | Effect |
|---|---|
| Wheel | Zoom at the pointer. Over the left axis: vertical scale |
| Drag | Move along the spectrum |
| Shift + drag | Zoom to a box |
| Alt + drag | Move **Te** |
| Click a line | List the lines there; choose one, then click its measured peak |
| Double-click, Home | Full range |
| ← → | Move (with Shift: further) |
| + − | Zoom |
| `[` `]` | Previous and next view |
| ↑ ↓ | Go to the next line. While assigning: move the cursor by one pixel (with Shift: 10) |
| Enter | The same as a click at the cursor |
| Right-click, Shift+F10 | The context menu |
| Esc | Cancel |
| ↑ ↓ ← → in the Loomis–Wood plot | Choose the row, move the cursor. Enter assigns the peak there, Delete removes the assignment |
| Two fingers on a touch screen | Zoom |
| Double-click or F2 on a plot tab | Rename it. Delete removes it |
| ↑ ↓ in a value | Change it by the chosen step |
| Ctrl+Z, Ctrl+Y | Undo, redo |
| Ctrl+S | Save the project |

The **?** button above the plot shows this list in the app.

## Troubleshooting

**The browser does not open.** Copy the address from the terminal, including the part after `#`.

**"specnu did not accept this page."** specnu was restarted, and every start has a new address.
Use the address now shown in the terminal.

**"specnu is not responding."** The terminal window was probably closed. Start specnu again and open
your saved project. Work that was not saved is lost.

**The plot is empty.** Click **Full range**. If there are no lines at all, check that at least one
dipole component is not 0.

**"J max is too low".** Raise **J max** until the warning disappears, or lower the temperature.

**"J max … needs about … GB of memory".** The message says which J max would fit. Close other
programs, or lower J max.

**The Fit button is grey.** The text next to it says what is missing. You need more active lines
than fitted constants.

**"Not determined" or "strongly correlated".** The lines cannot tell these constants apart. Fix one
of them, or assign lines with other quantum numbers: $D_K$, for example, needs lines with several
values of $K_a$. **Diagnostics** in the fit result names the combinations.

**A fit says that levels crossed.** Two levels of the same symmetry passed each other while the
constants changed. specnu follows each level by its wave function, so your assignment stays with the
right level, and the new label is used when you accept.

**The fit makes it worse.** Look for a wrong assignment: the row with the largest **Obs − calc**, or
an outlier in **Residuals**. Undo, clear **Use** for that line, and fit again.

**The whole-spectrum fit finds something wrong.** Check temperature and line widths first: they must
be roughly right, or be fitted too. Then narrow the bounds, or fit fewer constants at first.

**A dipole such as m2a has no tick box.** Dipole components change intensities, not positions, so
assigned lines cannot determine them. Add them with **Also fit** in a whole-spectrum fit.

**My old SpecView file is refused.** specnu opens files of every model except SOCJT. See
[Old SpecView models](models.md#old-specview-models).

**It is slow.** Build the compiled code once with `python -m specnu.native.build` (see
[Home: performance](index.md#performance)), and do not set J max higher than needed. A
whole-spectrum fit can take an hour instead of seconds without the compiled code.
`python -m specnu.bench` shows what your computer can do.

**"No module named specnu".** Run `pip install -e .` in the specnu folder first.
