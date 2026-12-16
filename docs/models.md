# Models

Both models use the axis order z = a, x = b, y = c (representation I^r) and Watson's A reduction.
Constants are in the units chosen on the page.

## Asymmetric top

For molecules without electron spin. Name in Python: `asymmetric-top`.

| Constant | Meaning |
|---|---|
| A, B, C | Rotational constants, largest first |
| DJ, DJK, DK | Quartic centrifugal distortion, Δ_J, Δ_JK, Δ_K |
| dJ, dK | Quartic centrifugal distortion, δ_J, δ_K |

    H = (B+C)/2 J² + [A − (B+C)/2] Ja² + (B−C)/4 (J+² + J−²)
        − DJ J⁴ − DJK J² Ja² − DK Ja⁴ − ½ [dJ J² + dK Ja², J+² + J−²]+

Levels are written `J(Ka,Kc)`, and lines as upper <- lower: `2(1,2) <- 1(0,1)`.

## Doublet with spin-rotation

For radicals with one unpaired electron (S = ½), in Hund's case (b). Name in Python:
`spin-rotation`. It has all the constants above, and:

| Constant | Meaning |
|---|---|
| eaa, ebb, ecc | Spin-rotation constants ε_aa, ε_bb, ε_cc |
| eab | Off-diagonal constant, (ε_ab + ε_ba)/2 |

    H = H(asymmetric top, with N for J) + ½ Σ ε_ij (N_i S_j + S_j N_i)

Levels are written `N(Ka,Kc) J=…`, for example `2(1,2) J=5/2`. N is the rotation without the
electron spin, and J = N ± ½. **J max** counts N in this model.

**Coming from SpecView's "Asym.Rotor(&spin-rot.) case B Watson":**

| SpecView | specnu |
|---|---|
| (B+C)/2 = p, A−(B+C)/2 = q, (B−C)/2 = r | A = p + q, B = p + r, C = p − r |
| Dj, Djk, Dk, SDj, SDk | DJ, DJK, DK, dJ, dK |
| Eaa, Ebb, Ecc | eaa, ebb, ecc |
| 1/4(Eab+Eba) | eab = twice this value |
| Weight of a-, b-, c-type | Dipole µa, µb, µc, as the square root of the weight |
| Dz, Dx, D3 | Not available |

SpecView's version leaves out one coupling between neighbouring N, which moves some lines. In the
t-butoxy fit used as a test the shift was up to 0.01 GHz, and the fitted constants agreed within a
small fraction of their errors.

## Intensity and line shape

Intensities are absorption line strengths in cm/molecule, with the dipole in debye:

    S = 8π³/(3hc) · ν · |µ|² · [exp(−E″/kT) − exp(−E′/kT)] / Q

- Q is summed over the calculated rotational levels, so J max must be high enough.
- Nuclear-spin weights, electronic and vibrational factors are not included. Compare relative
  intensities, unless you put them into the dipole.
- a- and b-type amplitudes add before squaring, so the relative sign of µa and µb can matter.
- Each line is a Voigt profile of unit area with the given half widths.

## Fit

The fit minimises Σ w (observed − calculated)² over the active assignments. Quoted errors are one
standard deviation, scaled by √(Σ w r² / (n − p)) for n lines and p constants. SpecView divides by
n, so its errors are slightly smaller.

## How the results are checked

- Asymmetric top: against a separate full-matrix calculation and closed formulas for J = 1.
- CO J = 1–0 intensity: within 3 % of the tabulated value.
- Spin-rotation: energies and line strengths against an independent calculation in Hund's case (a).
- Spin-rotation: a fit of 70 measured t-butoxy lines gives SpecView's constants.
- Fit errors: against the scatter of 2000 simulated noisy data sets.
