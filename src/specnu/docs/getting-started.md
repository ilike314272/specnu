# Getting started

This tutorial takes about ten minutes. You install specnu, open an example spectrum, assign a few
lines and fit three rotational constants. At the end you will know the basic workflow that every
other page builds on.

The example is a simulated electronic band of an asymmetric top, with noise added. The constants of
its upper state differ slightly from the starting values in the app. Your task is to find them.

## 1. Install

You need [Python](https://www.python.org/downloads/) 3.11 or newer. Open a terminal in the specnu
folder and run:

```
pip install -e .
```

This also installs numpy and scipy if they are missing. specnu needs nothing else.

## 2. Open the example

```
python -m specnu examples/asymmetric-top.dat
```

Your browser opens the app. The terminal shows the address of the page; keep the terminal open
while you work, and press Ctrl+C there to stop specnu.

![The app after opening the example](pictures/1-open.png)

The window has four areas:

| Area | Contents |
|---|---|
| Left sidebar | **Data** (the measured spectrum), **Units** and **Mode**, **Bands**, **Constants** and **Parameters** |
| Centre | The plot, with one tab per measured spectrum above it |
| Right | The **Assignments**, **Fit** and **Levels** tabs |
| Bottom bar | Cursor position, number of lines, rms of the assignments, **Saved calculations** |

In the plot, the measured spectrum is drawn on top and the simulation below it. The short vertical
lines under the simulation (the *sticks*) mark the individual transitions. The two spectra look
alike, but the peaks do not line up everywhere.

**Terms used below.** A *line* is one transition between a lower and an upper energy level. To
*assign* a line means to say which measured peak belongs to which calculated transition. A *fit*
then adjusts the constants until the calculated positions match the measured ones as closely as
possible.

## 3. Assign a line

1. Point at a strong line and turn the mouse wheel to zoom in.
2. Click the **simulated** peak. If several lines are close together, choose one from the list
   that appears.
3. Click the **measured** peak that belongs to it.

![Assigning the line 2(1,2) <- 1(0,1)](pictures/2-assign.png)

While you assign, a bar above the plot names the line. With **Snap to peak** ticked, you do not
have to click exactly: specnu uses the top of the nearest peak. Press Esc to cancel.

You can also right-click a simulated line and choose **Assign line here**.

## 4. Assign more lines

Assign at least five lines, and better ten or more, with different quantum numbers. Each one is
listed on the **Assignments** tab and joined to its measured peak in the plot.

![Twenty assigned lines](pictures/3-assignments.png)

The column **Obs − calc** is the measured position minus the calculated one. If one value is much
larger than the others, the assignment is probably wrong. Click its row to see it in the plot,
clear **Use** to leave it out of the fit, or click **×** to remove it.

## 5. Fit

1. In the **Constants** table, tick the boxes next to **A**, **B** and **C** in the **Excited**
   column. A tick means "fit this constant". Leave **Te** (the band origin) ticked.
2. Open the **Fit** tab. **Method** is **Fit the assigned lines**. Click **Fit**.

![The proposed constants](pictures/4-fit.png)

Nothing has changed yet: the result is a proposal. Read the **Parameters** table and any warning
above it, then click **Accept** to take the new values or **Discard** to keep the old ones.
[Fitting and statistics](fitting.md) explains every number in the result.

## 6. Check the result

![After accepting the fit](pictures/5-accepted.png)

The peaks now line up. The example was made with these values:

| Constant | True value (cm⁻¹) | Fitted value in the picture (cm⁻¹) |
|---|---|---|
| A, excited | 5.585 | 5.58491 ± 0.00018 |
| B, excited | 1.4425 | 1.44268 ± 0.00014 |
| C, excited | 1.1515 | 1.15153 ± 0.00013 |
| Te | 22500.06 | 22500.0593 ± 0.0005 |

Your numbers will differ slightly, because you chose other lines. Click **Save** to download the
project file; **Open…** reads it back later.

## Where to go next

| To | Read |
|---|---|
| Learn every part of the app | [User guide](guide.md) |
| Understand the fit results, weights, blends and outliers | [Fitting and statistics](fitting.md) |
| Choose a model for your molecule | [Models overview](models.md) |
| Predict starting constants from a quantum-chemistry calculation | [Ab initio calculations](abinitio.md) |
| Work from Python scripts or notebooks | [Python interface](python.md) |
