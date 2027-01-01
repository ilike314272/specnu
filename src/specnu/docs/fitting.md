# Fitting and statistics

This page explains how specnu fits molecular constants to assigned line positions, and how to read
every number the fit reports. It also covers weights, blended and correlated lines, constraints and
prior values, robust fits, ill-determined fits, model selection, predicted uncertainties and the
line list formats that specnu reads and writes.

The examples use the Python interface: `specnu.fit` (the line fit and its tools), `specnu.stats`
(the statistics, independent of any molecule) and `specnu.linelists` (file formats). Each example
continues from the previous one, so run them in order. The app runs the same fit and shows the same
numbers (see [The same fit in the app](#the-same-fit-in-the-app)).

For the general principle of the fit (Hellmann-Feynman derivatives, level tracking), see
[How specnu works](how-it-works.md#fitting-assigned-lines).

## What the fit does

Each assigned line $i$ has an observed position $\nu_i^\text{obs}$ and a standard uncertainty
$\sigma_i$. The model gives a calculated position $\nu_i^\text{calc}(\mathbf{p})$ that depends on the
fitted constants $\mathbf{p} = (p_1, \ldots, p_M)$. The fit minimises

$$
\chi^2(\mathbf{p}) = \sum_{i=1}^{N} w_i\, r_i^2, \qquad r_i = \nu_i^\text{obs} - \nu_i^\text{calc}(\mathbf{p}), \qquad w_i = \frac{1}{\sigma_i^2}
$$

over $N$ observations. Dividing each residual by its uncertainty gives the *whitened* problem, in
which every observation has unit variance:

$$
\tilde r_i = \frac{r_i}{\sigma_i}, \qquad \tilde J_{ik} = \frac{1}{\sigma_i}\frac{\partial \nu_i^\text{calc}}{\partial p_k}
$$

The iteration is Levenberg-Marquardt on the singular value decomposition of $\tilde{\mathbf{J}}$.
Every column is first scaled to unit length, so a rotational constant of 1 cm⁻¹ and a distortion
constant of $10^{-9}$ cm⁻¹ are treated alike. Combinations of constants that the lines do not
determine are not changed (see [Ill-determined fits](#ill-determined-fits)). The derivatives are
exact, because the Hamiltonian is linear in its constants.

A first fit: a linear molecule, 25 lines of the R branch of its rotational spectrum, measured with an
uncertainty of 0.0001 cm⁻¹. For an R(J) line, $\nu = 2B(J+1) - 4D(J+1)^3$.

```python
import numpy as np
from specnu.fit import fit_lines
from specnu.models import get_model

model = get_model("linear-singlet")          # constants: Lambda, minus, B, D, H, q, qD
true = np.array([0, 0, 1.92253, 6.12e-6, 0, 0, 0])

rng = np.random.default_rng(1)               # made-up measurements
lines = []
for J in range(25):
    m = J + 1
    nu = 2 * true[2] * m - 4 * true[3] * m**3
    lines.append({"id": f"R{J}", "lower": [J, 1], "upper": [J + 1, 1],
                  "observed": nu + 1e-4 * rng.normal(), "uncertainty": 1e-4})

start = true * [1, 1, 1.0005, 1.1, 1, 1, 1]  # a rough first guess
result = fit_lines(model, mode="rotational", te=0.0,
                   constants={"ground": start, "excited": start},
                   vary=[("ground", "B"), ("ground", "D")], assignments=lines)
print(result.message)
for row in result.statistics["parameters"]:
    print(row["param"], row["text"])
print("sigma =", round(result.sigma, 2))
# Converged after 1 iteration.
# ground B 1.9225309(14)
# ground D 6.1216(16)e-06
# sigma = 0.83
```

`fit_lines` returns a `FitResult`. Its fields `params`, `covariance`, `correlation`, `residuals`,
`chisq`, `rms`, `sigma`, `warnings` and `message` hold the main results; `statistics` holds
everything else described on this page, as plain data that can be saved as JSON
(`result.report()` or `result.to_dict()`).

## The same fit in the app

In the app, the fit runs when you choose **Fit the assigned lines** on the **Fit** tab and click
**Fit**. The settings under **Options** and the columns of the **Assignments** tab correspond to the
Python arguments on this page:

| In the app | Python |
|---|---|
| **Unc.** column of an assignment | `uncertainty` of the assignment |
| **Blend** column | `blend`: ticked lines at the same observed position form one blend |
| **Default uncertainty** | `default_uncertainty` |
| **Method**, **Maximum iterations** | `method`, `max_iterations` |
| **Outlier threshold** | `outlier_threshold` |
| **Robust weights**, **Tuning constant** | `robust`, `robust_tuning` |
| **Scale errors by σ̄** | `scale_errors` |
| **Treat lines at the same position as blends** | `merge_blends` |
| **Calibrate data** | `calibrate` |
| **Constraints**, **Priors** | `constraints`, `priors` |
| **Reject outliers and refit**, **Round constants**, **Test parameters**, **Check derivatives**, **Predicted uncertainties** | `reject_outliers`, `round_and_refit`, `parameter_tests`, `check_derivatives`, `predict_errors` |

The results view shows the numbers described below: **Parameters** and **Fit quality** (see
[Reading the results](#reading-the-results)), **Residuals**, **Correlation matrix** and
**Diagnostics** (see [Ill-determined fits](#ill-determined-fits)). The
[User guide](guide.md#fitting) describes each control.

## Observations and weights

### Uncertainties and weights

Give each line the standard uncertainty of its measured position, in the units of the constants,
as `uncertainty`. The weight is then $w_i = 1/\sigma_i^2$. Alternatively give a relative `weight`.
In the app, a line without an uncertainty has the weight 1 unless **Default uncertainty** is set.

| Given | Weight used |
|---|---|
| `uncertainty` $= u$ | $1/u^2$ |
| `weight` $= w$ and no `default_uncertainty` | $w$ |
| `weight` $= w$ and `default_uncertainty` $= u_0$ | $w/u_0^2$ |
| nothing | 1, or $1/u_0^2$ with `default_uncertainty` |

How to choose the uncertainties:

- Use the real measurement uncertainty: for a resolved line, roughly the line width divided by the
  signal-to-noise ratio, or the stated accuracy of the instrument. It is better to be honest than
  optimistic; the fit will tell you if the numbers are inconsistent (see
  [The standard deviation of the fit](#the-standard-deviation-of-the-fit)).
- When you combine data of different quality (microwave lines good to $10^{-6}$ cm⁻¹ with infrared
  lines good to $10^{-3}$ cm⁻¹), correct uncertainties are essential: with equal weights the
  infrared lines would swamp the microwave lines.
- Multiplying every uncertainty by the same factor changes neither the constants nor their errors
  (in the default convention); it only changes $\bar\sigma$.

**Scaled or absolute errors.** By default the covariance matrix is multiplied by $\bar\sigma^2$, so
the errors reflect the actual scatter of the residuals. This is the usual convention in
high-resolution spectroscopy. With `scale_errors=False` the uncertainties are taken as exact and the
errors are not scaled; use this only when the uncertainties are known to be right, for example
for a Monte Carlo check.

### Blended lines

One observed feature is often two or more transitions that the measurement does not resolve.
Give all of them the same `blend` label, the same observed value and the same uncertainty. The fit
then compares the observed value with the weighted mean of the calculated positions:

$$
\nu^\text{calc}_\text{blend} = \frac{\sum_j b_j\, \nu_j^\text{calc}}{\sum_j b_j}
$$

The blend counts as **one** observation. The weights $b_j$ are the `blend_weight` of each
assignment (default 1). For an intensity-weighted mean, pass the calculated intensities of the
components; they are held fixed during the fit. With `merge_blends=True`, lines with exactly the
same observed value (and data set) become a blend automatically.

The residual table shows one row for the blend, with its mean calculated value and its residual,
and lists the components with their own calculated positions under `components`. The field
`FitResult.residuals` keeps the residual of each component on its own.

### Correlated observations

Positions measured in one scan can share a calibration error, and differences formed from one line
share that line's error. Pass the correlation coefficients as `correlations=[(id_a, id_b, rho),
...]`. The fit builds the covariance matrix of the correlated observations,
$V_{ab} = \rho_{ab}\sigma_a\sigma_b$, factors it as $\mathbf{V} = \mathbf{G}\mathbf{G}^\mathrm{T}$
(Cholesky) and whitens the residuals and derivatives by $\mathbf{G}^{-1}$. For two measurements of
the same quantity with correlation $\rho$, the variance of their mean is $\sigma^2(1+\rho)/2$
instead of $\sigma^2/2$: correlated measurements carry less information than independent ones. A
blend cannot be correlated with another line.

### Calibration of a data set

If the lines of one scan may be shifted or stretched, give their assignments a `data` key and fit
the correction with the molecular constants: `calibrate={"scan2": "offset"}` (or `"scale"`, or
`"both"`). The corrected position is

$$
\nu^\text{corr} = s\,(\nu^\text{obs} + \delta)
$$

with $\delta$ starting at 0 and $s$ at 1. The calibration parameters come last in `params`, with
`state` `"calibration"`. One data set should stay uncalibrated: an offset of every data set is not
separable from the band origin, and a scale of every data set not from the rotational constants.

## Reading the results

### Parameters and their errors

`statistics["parameters"]` has one row per fitted parameter:

| Key | Meaning |
|---|---|
| `value`, `error` | The fitted value and its standard error (one standard deviation) |
| `start`, `change` | The value before the fit and the change |
| `change_over_error` | The change divided by the error. After a converged fit that started from the previous result this should be far below 1 |
| `t` | value / error. Below about 3 the data hardly determine the parameter (see [Model selection](#model-selection)) |
| `text` | Value and error in the usual notation: `1.9225309(14)` means $1.9225309 \pm 0.0000014$ |
| `digits` | Number of digits of the error in `text`: at least 2, more if the rounding sensitivity requires it |
| `sensitivity` | The rounding sensitivity (see [Rounding the constants](#rounding-the-constants)) |
| `largest_correlation` | The other parameter this one is most correlated with, and the coefficient |

The covariance matrix is

$$
\mathrm{cov}(\mathbf{p}) = \bar\sigma^2\, (\tilde{\mathbf{J}}^\mathrm{T}\tilde{\mathbf{J}})^{-1}
$$

and the error of $p_k$ is the square root of its diagonal element. It is calculated from the
singular value decomposition, never by inverting $\tilde{\mathbf{J}}^\mathrm{T}\tilde{\mathbf{J}}$
directly, which would square the condition number.

Errors describe the statistical uncertainty *within the model*. A model that lacks a needed term
(a higher-order distortion constant, a perturbation) gives wrong constants with small errors. Always
look at the residuals as well.

### The standard deviation of the fit

$$
\bar\sigma = \sqrt{\frac{\chi^2}{N - M}}
$$

is dimensionless when the uncertainties are real: it is the typical residual in units of its
uncertainty. $N - M$ is the number of degrees of freedom (`statistics["dof"]`); a blend counts once
and each prior counts as one observation.

- $\bar\sigma \approx 1$: the residuals agree with the stated uncertainties.
- $\bar\sigma \gg 1$: the uncertainties are too small, some lines are misassigned, or the model is
  missing something. Look at the largest residuals first.
- $\bar\sigma \ll 1$: the uncertainties are too large (too pessimistic).

With correct uncertainties, $\bar\sigma^2$ fluctuates around 1 by about $\sqrt{2/(N-M)}$, so
$\bar\sigma = 1.3$ from 20 lines is not alarming, but from 2000 lines it is.

If you gave only relative weights (the app's default), $\bar\sigma$ has the units of the line
positions and equals the weighted root mean square residual corrected for the number of fitted
constants.

Other summary numbers in `statistics`:

| Key | Meaning |
|---|---|
| `rms` | $\sqrt{\frac{1}{N}\sum r_i^2}$ over the lines, unweighted, in the units of the positions |
| `weighted_rms` | $\sqrt{\sum w_i r_i^2 / \sum w_i}$, in the units of the positions |
| `mean_residual` | The mean of $r_i$. Far from 0 (compared with the rms divided by $\sqrt{N}$) points at a missing origin or calibration offset |
| `max_normalised` | The line with the largest $\lvert\tilde r_i\rvert/\bar\sigma$ |
| `n_beyond_3` | How many lines have $\lvert\tilde r_i\rvert/\bar\sigma > 3$. For normally distributed errors expect 0.3 % of the lines |
| `n_lines`, `n_assignments`, `n_blends`, `n_priors`, `n_params`, `dof` | Counts |

### The correlation matrix

$$
\rho_{kl} = \frac{\mathrm{cov}(p_k, p_l)}{\sigma(p_k)\,\sigma(p_l)}
$$

measures how much two fitted constants trade off against each other. $\rho = 0$ means independent;
$\lvert\rho\rvert$ close to 1 means that the lines determine mainly a combination of the two. Some
correlation is natural: $B$ and $D$ of a linear molecule are correlated by about 0.9 with lines of
low J. It matters in two ways:

- A strongly correlated pair ($\lvert\rho\rvert > 0.95$, listed in `statistics["correlated_pairs"]`)
  has errors that are much larger than either would have alone. Quote the constants with enough
  digits: rounding one of them independently can spoil the fit (see
  [Rounding the constants](#rounding-the-constants)).
- Above 0.999 (flagged `nearly_degenerate`) the pair is close to undetermined. Lines of other kinds
  (other $K_a$, other branches, a second isotopologue) separate them; so does fixing one.

To read the matrix, look first at `largest_correlation` in each parameter row. A parameter that is
strongly correlated with a higher-order constant is usually determined by that constant's choice of
value: test whether the higher-order constant is needed (see [Model selection](#model-selection)).

### The residual table

`statistics["residuals"]` has one row per observation (a blend is one row):

| Key | Meaning |
|---|---|
| `ids` | The assignments in this observation |
| `observed`, `calculated`, `residual` | Observed position, calculated position, observed minus calculated |
| `corrected` | The observed position after a fitted calibration |
| `uncertainty` | The uncertainty used, $\sigma_i$ |
| `weighted` | The weighted residual $\tilde r_i = r_i/\sigma_i$ |
| `leverage` | The diagonal element $h_{ii}$ of the hat matrix |
| `studentised` | $t_i = \tilde r_i / (\bar\sigma\sqrt{1-h_{ii}})$ |
| `outlier` | $\lvert t_i\rvert$ above `outlier_threshold` (default 3) |
| `effective_uncertainty`, `robust_weight` | In a robust fit: the uncertainty after reweighting and the factor applied |
| `components` | For a blend: each component's id, calculated position and normalised weight |

The **leverage** is how strongly a line pulls the fit towards itself:

$$
\mathbf{H} = \tilde{\mathbf{J}}\,(\tilde{\mathbf{J}}^\mathrm{T}\tilde{\mathbf{J}})^{-1}\tilde{\mathbf{J}}^\mathrm{T}, \qquad 0 \le h_{ii} \le 1, \qquad \sum_i h_{ii} = M
$$

An average line has $h_{ii} \approx M/N$. A line with $h_{ii}$ close to 1 is alone in determining
some combination of constants: the fit follows it whatever its error, so its residual is small even
if it is misassigned. Such lines deserve a second look, and more lines of the same kind make the fit
safer.

The **Studentised residual** corrects the residual for leverage. High-leverage lines have small
residuals by construction, so $\tilde r_i$ alone would hide them. For a correct fit, $t_i$ is
roughly normally distributed with unit variance: $\lvert t_i\rvert > 3$ happens for about 1 line in
370 by chance, so in a fit of 1000 lines expect two or three.

```python
st = result.statistics
worst = max(st["residuals"], key=lambda r: abs(r["studentised"]))
print(worst["ids"], round(worst["residual"], 6), round(worst["studentised"], 2),
      round(worst["leverage"], 3))
print(st["parameters"][0]["largest_correlation"])
# ['R24'] -0.000217 -3.19 0.33
# {'param': 'ground B', 'with': 'ground D', 'value': 0.9167...}
```

The line R(24) has the largest Studentised residual. It is the highest line measured, so it has a
high leverage (0.33, compared with an average of 2/25): it determines $D$ more than any other line.

## Ill-determined fits

Some combinations of constants may not be determined by the assigned lines: $D_K$ from lines with
$K_a = 0$ only, or $T_e$, $A'$ and $C'$ from lines that all end in the same upper level. specnu
finds them from the singular values $s_j$ of the column-scaled, whitened Jacobian
$\hat{\mathbf{J}} = \tilde{\mathbf{J}}\mathbf{D}^{-1}$, where $D_{kk}$ is the length of column $k$:

$$
\hat{\mathbf{J}} = \mathbf{U}\,\mathrm{diag}(s_1, \ldots, s_M)\,\mathbf{V}^\mathrm{T}
$$

A combination with $s_j < 10^{-8} s_1$ is *undetermined*: the step leaves it alone, the constants it
involves keep one of the many values that fit equally well, and their error is reported as `None`
(not determined). A combination with $s_j < 10^{-3} s_1$ is *nearly degenerate*.

| Key | Meaning |
|---|---|
| `condition_number` | $s_1 / s_\text{min}$ over the determined combinations. Below about $10^4$ is comfortable; above $10^8$ the constants are close to undetermined |
| `rank` | The number of determined combinations |
| `singular_values` | All $s_j / s_1$ |
| `combinations` | Each undetermined or nearly degenerate combination: its relative singular value, whether it was discarded, and the parameters with the largest coefficients in its singular vector |
| `column_scales` | $D_{kk}$ |

The warnings name the affected constants in words. What to do:

1. **Fix** one of the constants in the combination at a sensible value (zero for a distortion
   constant, a value from another study, or a value scaled from a related molecule).
2. **Link** it to another constant with a constraint, for example the same $D_J$ in both states.
3. **Give it a prior**: a value with an uncertainty from theory or another experiment.
4. **Assign other kinds of lines**: other branches, other $K_a$, another band or isotopologue.

Do not quote a value of a constant that the fit reports as not determined or nearly degenerate.

## Constraints and priors

### Constraints

A constraint sets one constant from another:

$$
q = f \cdot p + c
$$

```python
constraints=[{"param": ("excited", "DJ"), "source": ("ground", "DJ")}]                 # equal
constraints=[{"param": ("excited", "B"), "source": ("ground", "B"), "factor": 0.99}]   # ratio
constraints=[{"param": ("excited", "A"), "source": ("ground", "A"), "offset": -0.02}]  # difference
```

The constrained constant is removed from the fitted set (with a warning if it was marked as fitted)
and follows its source at every step. The derivatives pass through the constraint by the chain
rule. A source may be fitted, fixed or itself constrained; circular constraints are rejected. For a
fit of several bands, name constants of the other bands with a third element, the band id.

The constrained constants are listed in `FitResult.derived` with the value, the propagated error

$$
\sigma^2(q) = \mathbf{g}^\mathrm{T}\,\mathrm{cov}(\mathbf{p})\,\mathbf{g}, \qquad g_k = \frac{\partial q}{\partial p_k}
$$

and the constraint (`source`, `factor`, `offset`).

### Priors

A prior is a value of a constant with an uncertainty, from theory or another experiment. It enters
the fit as one more observation:

$$
\chi^2 \to \chi^2 + \frac{(p_k^\text{prior} - p_k)^2}{\sigma_\text{prior}^2}
$$

```python
priors=[{"param": ("ground", "H"), "value": 1.2e-12, "uncertainty": 0.3e-12}]
```

A prior on a constant that the lines determine well has little effect; on an undetermined one it
sets the value and the error. The prior's uncertainty must be on the same scale as the line
uncertainties, so use priors with real `uncertainty` values on the lines. `statistics["priors"]`
shows each prior with the fitted value, the residual and the leverage. A constant whose value comes
mainly from its prior is named in the warnings.

## Robust fitting and outliers

A misassigned line, or an unrecognised blend, can pull all constants away. There are two ways to
deal with such lines: reduce their weight automatically, or remove them one by one.

### Robust weights

With `robust="huber"`, `"bisquare"` or `"watson"` the fit is repeated with weights multiplied by a
factor $\omega_i$ that depends on the scaled residual $u_i = \tilde r_i/s$ (iteratively reweighted
least squares):

$$
\omega_\text{Huber}(u) = \begin{cases} 1 & |u| \le c \\ c/|u| & |u| > c \end{cases} \qquad
\omega_\text{bisquare}(u) = \begin{cases} (1 - u^2/c^2)^2 & |u| < c \\ 0 & |u| \ge c \end{cases} \qquad
\omega_\text{Watson}(u) = \frac{1}{1 + \lambda u^2}
$$

For Huber and bisquare weights, $s$ is a robust scale, $1.4826$ times the median of
$\lvert\tilde r_i\rvert$, and $c$ is 1.345 and 4.685 by default. For Watson-type weights, $s$ is
$\bar\sigma$ of the unweighted residuals and $\lambda = 1$; the effective uncertainty grows in
quadrature with the residual:

$$
\sigma_i^\text{eff} = \sqrt{\sigma_i^2 + \lambda \left(\frac{r_i}{\bar\sigma}\right)^2}
$$

Change the constant with `robust_tuning`. The bisquare weight drops lines far out entirely; Huber and
Watson weights keep them with a small weight. The reweighting stops when no factor changes by more
than $10^{-4}$.

The residual table shows each line's `robust_weight` and `effective_uncertainty`;
`statistics["robust"]` names the method and the number of rounds. $\bar\sigma$ of a robust fit uses
the reduced weights, so it is smaller than that of an ordinary fit to the same lines;
`statistics["sigma_nominal"]` is the value with the original weights.

### Removing outliers

`reject_outliers` fits, removes the line with the largest $\lvert t_i\rvert$ if it exceeds the
threshold, and fits again, until no line exceeds it. It removes one line at a time because a single
bad line can make good lines look bad.

```python
from specnu.fit import reject_outliers

bad = [dict(line) for line in lines]
bad[7]["observed"] += 0.002                  # a misassigned line, 20 sigma off
kw = dict(mode="rotational", te=0.0, constants={"ground": start, "excited": start},
          vary=[("ground", "B"), ("ground", "D")])
plain = fit_lines(model, assignments=bad, **kw)
robust = fit_lines(model, assignments=bad, robust="bisquare", **kw)
print(plain.statistics["outliers"], round(plain.sigma, 1), round(robust.sigma, 2))
clean, dropped = reject_outliers(model, threshold=4.0, assignments=bad, **kw)
print(dropped, round(clean.sigma, 2))
# [['R7']] 4.2 0.59
# ['R7'] 0.84
```

Use robust weights to find suspicious lines, then check each in the spectrum. Do not let an
automatic procedure remove lines without looking at them: a line that does not fit can also be a
sign that the model is incomplete, for example a local perturbation.

## Iteration control

| Option | Default | Meaning |
|---|---|---|
| `method` | `"lm"` | `"lm"`: Levenberg-Marquardt, only steps that lower $\chi^2$. `"gauss-newton"`: full steps without damping |
| `step_scale` | 1 | Multiplies each step; values below 1 help unstable fits |
| `max_iterations` | 100 | Stop after this many steps |
| `tolerance` | $10^{-6}$ | Converged when a further full step would change the calculated lines by less than this fraction of the misfit |

The fit has also converged when three nearly undamped steps in a row lower $\chi^2$ by less than one
part in a million. `statistics["iterations"]` lists each step: $\chi^2$, $\bar\sigma$, the damping
and the largest change of a parameter in units of its error. If the fit does not converge, the
message says so; do not use the values then. Check the assignments and start from better constants.

**Checking derivatives.** `check_derivatives` compares the derivatives that the fit uses with
central finite differences (step $10^{-4}$ relative) and reports the largest relative difference per
parameter. Values of $10^{-6}$ or less are normal; large values mean that a model's derivatives
are wrong or that levels swap within the step.

## Model selection

Should a higher-order constant be fitted? Four numbers help.

**The t value**, $t = p_k/\sigma(p_k)$. A constant with $\lvert t\rvert < 3$ is not significantly
different from zero; unless physics requires it, fix it (usually at zero) and refit (Watson).

**The F-test** for two nested fits, a smaller one with $M_1$ constants and a larger one with
$M_2 > M_1$, to the same $N$ observations:

$$
F = \frac{(\chi^2_1 - \chi^2_2)/(M_2 - M_1)}{\chi^2_2/(N - M_2)}
$$

If the extra constants were really zero, $F$ would follow the F distribution with $M_2 - M_1$ and
$N - M_2$ degrees of freedom. The p-value is the chance of an $F$ this large by accident; below
0.05 (or more strictly 0.01) the extra constants are justified.

**Information criteria** balance the fit quality against the number of constants; only differences
between fits to the same observations mean anything, and the smaller value is better.
`statistics["information"]` has two sets. If the uncertainties are known only up to a common
factor (the usual case), with $k = M + 1$:

$$
\mathrm{AIC} = N\ln\frac{\chi^2}{N} + 2k, \qquad \mathrm{AIC}_\mathrm{c} = \mathrm{AIC} + \frac{2k(k+1)}{N-k-1}, \qquad \mathrm{BIC} = N\ln\frac{\chi^2}{N} + k\ln N
$$

If the uncertainties are true standard deviations (`aic_known` and so on):
$\mathrm{AIC} = \chi^2 + 2M$ and $\mathrm{BIC} = \chi^2 + M\ln N$. BIC penalises extra constants
more than AIC for $N > 7$. A difference of more than about 10 is strong evidence.

`parameter_tests` tries removing each fitted constant (fixing it at its starting value) and adding
each candidate, and reports $t$, $F$, the p-value and the changes of AIC and BIC (larger fit minus
smaller fit: negative favours the larger fit). `compare_fits` does the same for two results.

```python
from specnu.fit import parameter_tests

report = parameter_tests(model, assignments=lines, candidates=[("ground", "H")], **kw)
for t in report["tests"]:
    print(t["action"], t["param"], f"p = {t['p_value']:.2g}", "significant:", t["significant"])
# remove ground B p = 4.4e-51 significant: True
# remove ground D p = 6.2e-45 significant: True
# add ground H p = 0.61 significant: False
```

$H$ is not needed for these lines, as expected: they were made without it.

## Rounding the constants

Published constants are rounded. Because fitted constants are correlated, rounding each to "one
digit more than its error" can degrade the fit badly. The **rounding sensitivity** of a constant
(Watson; Le Roy) is

$$
S_k = \frac{0.1\,\bar\sigma}{M}\left(\frac{1}{N}\sum_{i=1}^{N} \tilde J_{ik}^2\right)^{-1/2}
$$

Rounding every constant by less than its $S_k$ raises $\bar\sigma$ by at most about 10 %. The number
of digits of the error in `text` is $\mathrm{max}\left(2, \lfloor \log_{10}(\sigma_k/S_k)\rfloor + 1\right)$,
enough to quote the value to its sensitivity.

`round_and_refit` applies Le Roy's sequential rounding, which gives shorter numbers: round the
constant with the largest relative error to its sensitivity, fix it, fit the others again (they
absorb the rounding), and repeat.

```python
from specnu.fit import round_and_refit

out = round_and_refit(model, assignments=lines, **kw)
print([v["text"] for v in out["values"]], round(out["sigma_before"], 3),
      round(out["sigma_after"], 3))
# ['0.0000061216', '1.9225309'] 0.832 0.832
```

Quote the rounded values together with the errors from the full fit.

## Predicted uncertainties

The covariance of the fit gives the uncertainty of any calculated line or level:

$$
\sigma^2(\nu) = \sum_{k,l} g_k\, \mathrm{cov}(p_k, p_l)\, g_l, \qquad g_k = \frac{\partial E'}{\partial p_k} - \frac{\partial E''}{\partial p_k}
$$

The correlations matter: for $B$ and $D$ of a linear molecule,
$\sigma^2(\nu_{J+1\leftarrow J}) = (2m)^2\sigma_B^2 + (4m^3)^2\sigma_D^2 - 16m^4\rho\,\sigma_B\sigma_D$
with $m = J+1$. The predictions are reliable within the range of the assigned lines and become
rapidly uncertain beyond it.

```python
from specnu.fit import predict_errors

sigma_nu = predict_errors(result, model, constants={"ground": start},
                          transitions=[([J, 1], [J + 1, 1]) for J in (10, 40, 80)])
print(np.round(sigma_nu * 1e6, 2))
# [  23.05  351.81 3294.76]    (in 1e-6 cm-1)
```

`predict_level_errors` does the same for the energies of levels of one state. A prediction that
depends on an undetermined constant is NaN. Constrained constants count through their constraints.
The result must come from a fit with the same model; the fitted values are put into the constants
you pass.

## Line list formats

`specnu.linelists` reads and writes text in these formats. Readers return lists of dicts; writers
take such lists. The unit of a frequency is not changed.

| Format | Functions | Fields |
|---|---|---|
| SPFIT `.lin` assignments | `read_lin`, `write_lin`, `lin_to_assignments` | Twelve 3-column quantum numbers (upper level, then lower), then frequency, uncertainty and blend weight |
| SPCAT `.cat`, JPL and CDMS catalogues | `read_cat`, `write_cat`, `cat_log_intensity` | Frequency, uncertainty, $\log_{10}$ intensity (nm² MHz), partition-function degrees of freedom, lower-state energy (cm⁻¹), upper degeneracy, species tag, quantum-number format, six quantum numbers per level |
| HITRAN 160-character records | `read_hitran`, `write_hitran` | Molecule, isotopologue, wavenumber, intensity at 296 K, Einstein A, air and self broadening, lower-state energy, temperature exponent, pressure shift, quanta, uncertainty and reference codes, flag, statistical weights |
| ExoMol `.states` / `.trans` | `write_exomol_states`, `write_exomol_trans` (and readers) | States: id, energy, degeneracy, J, uncertainty, labels. Transitions: upper id, lower id, Einstein A, wavenumber |
| CSV | `read_csv`, `write_csv` | A header row; a mapping of column names to fields |

In the catalogue formats, integers too wide for their columns use a letter in the first column:
`A0` is 100, `B5` is 115 and `a0` is −10. The readers and writers handle this. In a `.lin` file,
consecutive lines with the same frequency form a blend; `lin_to_assignments` turns them into a
specnu blend with the file's blend weights. The quantum numbers are passed through unchanged, so
their order must match the model (for example $J, K_a, K_c$ for an asymmetric top).

```python
from specnu import linelists

text = linelists.write_lin([{"upper": line["upper"], "lower": line["lower"],
                             "frequency": line["observed"], "uncertainty": line["uncertainty"]}
                            for line in lines[:2]])
print(text)
again = linelists.lin_to_assignments(linelists.read_lin(text))
print(again[0])
#   1  1  0  1                         3.845070 0.000100 1.0000
#   2  1  1  1                         7.690006 0.000100 1.0000
#
# {'id': 'lin1', 'upper': [1, 1], 'lower': [0, 1], 'observed': 3.84507, 'uncertainty': 0.0001}
```

## The statistics module on its own

`specnu.stats` works on any weighted linear least-squares problem. `linear_fit(design, y, sigma)`
returns the values, errors, covariance, correlation, residuals, leverages, Studentised residuals,
condition number and rounding sensitivities, computed as for the line fit. It is useful, for
example, for fitting a polynomial to the members of a branch. `format_value_error`, `f_test`,
`information_criteria` and `robust_weights` are available as well.

```python
from specnu import stats

x = np.arange(10.0)
fit = stats.linear_fit(np.c_[np.ones_like(x), x], 3 + 0.5 * x + 0.01 * np.cos(x))
print(stats.format_value_error(fit["values"][1], fit["errors"][1]))
# 0.49943(87)
```

## Summary of the Python interface

| Name | What it does |
|---|---|
| `fit_lines(model, *, mode, te, constants, vary, assignments, ...)` | The fit; options `scale_errors`, `default_uncertainty`, `merge_blends`, `correlations`, `constraints`, `priors`, `calibrate`, `robust`, `robust_tuning`, `outlier_threshold`, `method`, `step_scale`, `max_iterations`, `tolerance` |
| `FitResult.statistics`, `FitResult.report()` | All statistics as JSON-safe data |
| `FitResult.derived` | Constrained constants with propagated errors |
| `evaluate_lines(model, **kw)` | Residuals for the constants as given, without fitting |
| `predict_errors`, `predict_level_errors` | Propagated uncertainties of lines and levels |
| `reject_outliers(model, threshold=3, **kw)` | Remove the worst line and refit, until none exceeds the threshold |
| `round_and_refit(model, **kw)` | Sequential rounding to the fewest digits |
| `parameter_tests(model, candidates=..., **kw)`, `compare_fits(a, b)` | Model selection |
| `check_derivatives(model, **kw)` | Analytic against numerical derivatives |

## References

- P. R. Bevington and D. K. Robinson, *Data Reduction and Error Analysis for the Physical Sciences*
  (McGraw-Hill, 2003): weighted least squares, the F-test.
- G. H. Golub and C. F. Van Loan, *Matrix Computations* (Johns Hopkins): the singular value
  decomposition and ill-conditioned problems.
- J. K. G. Watson, J. Mol. Spectrosc. 66, 500 (1977) and in *Vibrational Spectra and Structure*,
  vol. 6 (1977): determinable combinations of constants, rounding.
- R. J. Le Roy, J. Mol. Spectrosc. 191, 223 (1998): parameter rounding sensitivity and sequential
  rounding.
- J. K. G. Watson, J. Mol. Spectrosc. 219, 326 (2003): robust weighting in least-squares fits.
- P. J. Huber, *Robust Statistics* (Wiley, 1981).
- D. L. Albritton, A. L. Schmeltekopf and R. N. Zare, in *Molecular Spectroscopy: Modern Research*,
  vol. II (Academic Press, 1976): correlated observations in spectroscopic fits.
- H. M. Pickett, J. Mol. Spectrosc. 148, 371 (1991): SPFIT and SPCAT, predicted uncertainties.
- H. M. Pickett et al., J. Quant. Spectrosc. Radiat. Transfer 60, 883 (1998): the JPL catalogue.
- H. S. P. Müller et al., J. Mol. Struct. 742, 215 (2005): the CDMS catalogue.
- L. S. Rothman et al., J. Quant. Spectrosc. Radiat. Transfer 96, 139 (2005): HITRAN records.
- J. Tennyson et al., J. Mol. Spectrosc. 327, 73 (2016): the ExoMol format.
