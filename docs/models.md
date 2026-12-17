# Models

- [Asymmetric top](#asymmetric-top)
- [Doublet with spin-rotation](#doublet-with-spin-rotation)
- [Doublet, no symmetry](#doublet-no-symmetry)
- [Two coupled doublet states](#two-coupled-doublet-states)
- [Linear molecule, doublet states](#linear-molecule-doublet-states)
- [Old SpecView models](#old-specview-models)
- [Intensity and line shape](#intensity-and-line-shape), [Fit](#fit),
  [How the results are checked](#how-the-results-are-checked)

The models of nonlinear molecules use the axis order z = a, x = b, y = c (representation I^r) and
Watson's A reduction. Constants are in the units chosen on the page.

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
| Dz, Dx, D3 | Use the model below |

SpecView's version leaves out one coupling between neighbouring N, which moves some lines. In the
t-butoxy fit used as a test the shift was up to 0.01 GHz, and the fitted constants agreed within a
small fraction of their errors.

## Doublet, no symmetry

For radicals without a plane of symmetry, where all six spin-rotation constants count. Name in
Python: `spin-rotation-c1`. It has all the constants above, and:

| Constant | Meaning |
|---|---|
| ebc, eac | Off-diagonal constants, (ε_bc + ε_cb)/2 and (ε_ac + ε_ca)/2 |
| Dz, Dx, D3 | Torsion-rotation terms Dz N_a + Dx N_b + D3 N_a³ |

With ebc, eac, Dz, Dx and D3 all 0 the energies are those of **Doublet with spin-rotation**, which is
faster. Without symmetry nothing but the energy order tells Ka and Kc apart, so a few close levels
can have Ka or Kc exchanged compared with that model.

## Two coupled doublet states

For radicals with two electronic states so close that rotation mixes them, such as alkoxy radicals.
Name in Python: `coupled-states`. Each state has the constants of a doublet, A to eac. The others are:

| Constant | Meaning |
|---|---|
| states | 1 or 2. With 1 this is a plain doublet, as for a ground state. Not fitted |
| dE | Energy of state 2 minus state 1, without spin-orbit coupling |
| Ga, Gb, Gc | Coriolis coupling, A ζ_t, B ζ_t, C ζ_t along a, b, c |
| aa, ab, ac | Spin-orbit coupling aζ_e d along a, b, c |
| A2-A … eac2-eac | Constant of state 2 minus that of state 1 |
| m2a, m2b, m2c | Dipole to or from state 2, in debye. µa, µb, µc belong to state 1. Not fitted |

    H = H1 ⊕ (H2 + dE) + L (−2 Σ G_g N_g + Σ a_g S_g),   L = [[0, −i], [i, 0]] between the states

Levels are written `State N(Ka,Kc) J=…`. State 1 is the half of the levels with the lower
electronic energy. If spin-orbit coupling and dE are 0, the states cannot be told apart and this
label means little.

## Linear molecule, doublet states

For linear radicals such as OH or NO. Name in Python: `linear-doublet`.

| Constant | Meaning |
|---|---|
| Lambda | 0, 1, 2 for a Σ, Π, Δ state. Not fitted |
| minus | 1 for a Σ⁻ state, otherwise 0. Not fitted |
| B, D, H | Rotational constant and centrifugal distortion |
| gamma | Spin-rotation |
| Aso | Spin-orbit coupling A. Negative for an inverted state |
| p, q | Λ doubling of a Π state |

    H = B N² − D N⁴ + H N⁶ + γ N·S + A L_z S_z − (p+2q)/2 (J+ S+ + J− S−) + q/2 (J+² + J−²)

N² contains Λ², so other programs that use N² − Λ² give a slightly different Te and B. Levels are
written `N e J=…` or `N f J=…`. µa is the dipole for ΔΛ = 0, and µb the one for ΔΛ = ±1; µc is not
used.

## Old SpecView models

| SpecView model | Opens as |
|---|---|
| Asym.Rotor(&spin-rot.), …case B Watson, …no Eab | Doublet with spin-rotation; Doublet, no symmetry if Dz, Dx or D3 is used |
| Asym.Rotor(&spin-rot. C1 symmetry)…, also sym and ABC | Doublet, no symmetry |
| Sandhya Watson, AsySRcomplex | Doublet, no symmetry |
| AsySRcomplex2stsMulti | Two coupled doublet states. Not its state type AsyMulti |
| Linear Doublet, Linear(S=1/2) | Linear molecule, doublet states |
| Methoxy, SOCJT, multistate, singlet and triplet linear, Asym.Rotor&JT | Cannot be opened |

Only document files (`.svw`) and assignment lists (`.asn`) can be opened.

The energies stored in the file decide how the constants are read and which level a line belongs to.
If the old program's energies were wrong, specnu keeps the assignment and says how large the
difference is. Known mistakes of the old programs:

- **C1 symmetry** and **case B Watson**: one coupling between neighbouring N is missing. In the files
  tested, levels move by up to 0.15 GHz without eab and 1.9 GHz with it.
- **AsySRcomplex2stsMulti**: the off-diagonal spin-rotation constants act wrongly. Without them it
  agrees with specnu to 13 digits.
- **Linear** models: the sign of gamma is wrong in part of the levels, and so is the Λ doubling.

Details are in [the notes for developers](agents/08-reference-models.md).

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
- Line strengths of all models: the sum over all lines from one level.
- CO J = 1–0 intensity: within 3 % of the tabulated value.
- Spin-rotation: energies and line strengths against an independent calculation in Hund's case (a).
- Spin-rotation: a fit of 70 measured t-butoxy lines gives SpecView's constants.
- Doublet, no symmetry: the same energies as the spin-rotation model, and no change when the axes are
  renamed in any of the six ways.
- Coupled states: against SpecView's compiled program wherever that one is right.
- Linear molecules: the Λ doubling of OH comes out at 1665.2 MHz with literature constants (measured:
  1665 and 1667 MHz).
- Compiled code: against the numpy version, for every model.
- Fit errors: against the scatter of 2000 simulated noisy data sets.
