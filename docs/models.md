# Models

- [Asymmetric top](#asymmetric-top)
- [Doublet with spin-rotation](#doublet-with-spin-rotation)
- [Doublet, no symmetry](#doublet-no-symmetry)
- [Two coupled doublet states](#two-coupled-doublet-states)
- [Linear molecule, singlet states](#linear-molecule-singlet-states)
- [Linear molecule, doublet states](#linear-molecule-doublet-states)
- [Asymmetric top, any spin](#asymmetric-top-any-spin)
- [Linear molecule, any spin](#linear-molecule-any-spin)
- [Symmetric top, doublet E state](#symmetric-top-doublet-e-state)
- [Several bands](#several-bands)
- [What is missing](#what-is-missing)
- [Old SpecView models](#old-specview-models)
- [Nuclear-spin weights](#nuclear-spin-weights)
- [Intensity and line shape](#intensity-and-line-shape), [Fit](#fit), [Whole-spectrum fit](#whole-spectrum-fit),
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
| HJ, HJK, HKJ, HK | Sextic distortion, Φ_J, Φ_JK, Φ_KJ, Φ_K |
| hJ, hJK, hK | Sextic distortion, φ_J, φ_JK, φ_K |

    H = (B+C)/2 J² + [A − (B+C)/2] Ja² + (B−C)/4 (J+² + J−²)
        − DJ J⁴ − DJK J² Ja² − DK Ja⁴ − ½ [dJ J² + dK Ja², J+² + J−²]+
        + HJ J⁶ + HJK J⁴ Ja² + HKJ J² Ja⁴ + HK Ja⁶ + ½ [hJ J⁴ + hJK J² Ja² + hK Ja⁴, J+² + J−²]+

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
| eta, etaK, aD | Change of the Coriolis and spin-orbit coupling with rotation, along a |
| h1, h2, e1, e2a, e2b, h1N … h4 | Terms left by vibronic and spin-orbit coupling. See the symmetric top below |
| Dz, Dx, D3 | Torsion-rotation, as in **Doublet, no symmetry**, the same for both states |
| A2-A … eac2-eac | Constant of state 2 minus that of state 1 |
| m2a, m2b, m2c | Dipole to or from state 2, in debye. µa, µb, µc belong to state 1. Only a whole-spectrum fit can fit them |

    H = H1 ⊕ (H2 + dE) + L (−2 Σ G_g N_g + Σ a_g S_g),   L = [[0, −i], [i, 0]] between the states

Levels are written `State N(Ka,Kc) J=…`. State 1 is the half of the levels with the lower
electronic energy. If spin-orbit coupling and dE are 0, the states cannot be told apart and this
label means little.

## Linear molecule, singlet states

For closed-shell linear molecules such as CO, CO₂ or C₃, and their bending levels. Name in Python:
`linear-singlet`.

| Constant | Meaning |
|---|---|
| Lambda | 0, 1, 2 for a Σ, Π, Δ state, or the l of a bending level. Not fitted |
| minus | 1 for a Σ⁻ state, otherwise 0. Not fitted |
| B, D, H | Rotational constant and centrifugal distortion |
| q, qD | Splitting of e and f levels, and its change with J. Not for Σ states |

    E = B x − D x² + H x³ ± ½ (q x + qD x²),   x = J(J+1),   + for e, − for f

Levels are written `J=…e` or `J=…f`. µa is the dipole for ΔΛ = 0, and µb the one for ΔΛ = ±1; µc is not
used. Add one [band](#several-bands) for each vibrational level.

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

## Asymmetric top, any spin

For triplet states and higher spins. Name in Python: `asymmetric-multiplet`. It has the constants of
**Doublet, no symmetry** except Dz, Dx and D3, and:

| Constant | Meaning |
|---|---|
| mult | 2S+1: 1 for a singlet, 2 for a doublet, 3 for a triplet. Not fitted |
| Dss, Ess | Spin-spin coupling (zero-field splitting) D and E, with D along a |

    H = H(doublet, with any S) + Dss (S_a² − S²/3) + Ess (S_b² − S_c²)

Lines need the same multiplicity in both states.

## Linear molecule, any spin

For triplets such as O₂, and higher spins. Name in Python: `linear-multiplet`. It has the constants of
**Linear molecule, doublet states**, and:

| Constant | Meaning |
|---|---|
| mult | 2S+1. Not fitted |
| lambda, lambdaD | Spin-spin coupling, and its change with N² |
| o | Λ doubling of a Π state, from triplets on |

    H = B N² − D N⁴ + H N⁶ + γ N·S + A L_z S_z + ⅔ λ (3 S_z² − S²) + ⅓ λ_D {3 S_z² − S², N²}
        + ½ (o+p+q)(S+² + S−²) − ½ (p+2q)(J+ S+ + J− S−) + ½ q (J+² + J−²)

Programs differ in how they define λ_D. specnu uses the anticommutator shown.

## Symmetric top, doublet E state

For radicals with threefold symmetry in a degenerate state, such as methoxy CH₃O. Name in Python:
`symmetric-top-e`.

| Constant | Meaning |
|---|---|
| E | 1 for a ²E state, 0 for a ²A1 state. Not fitted |
| A, B | Rotational constants along and across the symmetry axis |
| DN, DNK, DK | Quartic distortion |
| eaa, ebc | Spin-rotation along and across the axis |
| Aso | Spin-orbit coupling a ζ_e d |
| Azt | Coriolis coupling A ζ_t |
| eta, etaK, aD | Change of the Coriolis and spin-orbit coupling with rotation |
| h1, h2 | Coupling of the two halves of the E state by rotation |
| h1N, h2N, h1K, h2K | Their change with N and K |
| h4 | Coupling of the two halves that changes K by 4 |
| e1, e2a, e2b | Coupling of the two halves with the electron spin |
| HN, HNK, HKN, HK | Sextic distortion |

The formula is at the top of
[`multiplet.py`](../src/specnu/models/multiplet.py). h1, h2, e1, e2a and e2b are all the terms of second
order that the symmetry allows; h1N to h4 are some of fourth order. Vibronic levels themselves are not calculated: specnu has no Jahn-Teller program
(SOCJT). Levels are written `N=… K=… Sym J=…` with the symmetry A1, A2 or E.

## Several bands

Up to 50 bands, each with its own model and constants, are added to one spectrum. The intensity of a line is
multiplied by

    weight · exp(−energy/kT) · Q_band / Q_species

where Q_band is the partition function of the band's own lower state and Q_species is the sum of
exp(−energy/kT) · Q_band over all different lower states of its species. Bands whose lower states are the
same in every constant, energy and spin weight count once in this sum. So two bands from one ground state
do not halve each other, while a hot band takes population from the cold one.

A vibrational level counts only if some band starts from it. If you leave out a level with much population, all
bands of this species come out too strong by the same factor, which a comparison of shapes does not notice.

The bands do not disturb each other: there is no coupling between their levels. Use **Two coupled doublet
states** for that.

## What is missing

- **SOCJT** and other vibronic calculations, left out on purpose.
- **Hyperfine structure.** Only its effect on intensities, the spin weights, is included.
- **Internal rotation** (torsion) beyond Dz, Dx and D3, and Watson's S reduction.
- Coupling between more than two electronic states, or between bands.
- Dispersion line shapes, line mixing, Dicke narrowing, and pressure broadening that depends on Ka.
- More than 20 parameters in one whole-spectrum fit.

No quantum-chemistry program is needed. Calculated constants from one are good starting values: type
them in, and use their expected error as search bounds.

## Old SpecView models

| SpecView model | Opens as |
|---|---|
| Asym.Rotor(&spin-rot.), …case B Watson, …no Eab | Doublet with spin-rotation; Doublet, no symmetry if Dz, Dx or D3 is used |
| Asym.Rotor(&spin-rot. C1 symmetry)…, also sym and ABC | Doublet, no symmetry |
| Sandhya Watson, AsySRcomplex | Doublet, no symmetry |
| AsySRcomplex2stsMulti | Two coupled doublet states. Its state type AsyMulti becomes one band for each level |
| Asym.Rotor&JT | Two coupled doublet states |
| Linear singlets, also multistate | Linear molecule, singlet states, with one band for each vibrational level |
| Linear Doublet, Linear(S=1/2) | Linear molecule, doublet states |
| Methoxy (Liu), All Methoxy | Symmetric top, doublet E state; Two coupled doublet states if it has asymmetry constants |
| Diatomic Triplet Sigma | Linear molecule, any spin |
| SOCJT | Cannot be opened |

Only document files (`.svw`) and assignment lists (`.asn`) can be opened.

The energies stored in the file decide how the constants are read and which level a line belongs to.
If the old program's energies were wrong, specnu keeps the assignment and says how large the
difference is. Known mistakes of the old programs:

- **C1 symmetry** and **case B Watson**: one coupling between neighbouring N is missing. In the files
  tested, levels move by up to 0.15 GHz without eab and 1.9 GHz with it.
- **AsySRcomplex2stsMulti**: the off-diagonal spin-rotation constants act wrongly. Without them it
  agrees with specnu to 13 digits.
- **Linear** models: the sign of gamma is wrong in part of the levels, and so is the Λ doubling.
- **Linear singlets**: intensities were multiplied by 2J′+1 once too often. Positions are right.

Details are in [the notes for developers](agents/08-reference-models.md).

## Nuclear-spin weights

Equivalent nuclei make some levels more populated than others. Each model with symmetry sorts its levels into
classes, and each class has a weight, 1 at the start:

| Model | Classes |
|---|---|
| Asymmetric top, Doublet with spin-rotation | Ka and Kc even or odd: ee, eo, oe, oo |
| Linear molecules, singlet states too | Total parity + and − |
| Symmetric top, doublet E state | A1 and A2 levels, E levels |
| The other models | None: without symmetry no level has a class |

The weight multiplies the population of the lower level, also in Q. Doubling all weights changes
nothing. [Examples](guide.md#set-nuclear-spin-weights) are in the guide.

## Intensity and line shape

Intensities are absorption line strengths in cm/molecule, with the dipole in debye:

    S = 8π³/(3hc) · ν · |µ|² · [exp(−E″/kT) − exp(−E′/kT)] / Q

- Q is summed over the calculated rotational levels, so J max must be high enough.
- Electronic and vibrational factors are not included. Compare relative
  intensities, unless you put them into the dipole.
- a- and b-type amplitudes add before squaring, so the relative sign of µa and µb can matter.
- Each line is a Voigt profile of unit area with the given half widths. The Doppler width is the same for all
  lines. The Lorentz half width can depend on J′, the J of the upper level:

      Lorentz HWHM + (Lorentz × J′) · J′ + (Lorentz × J′(J′+1)) · J′(J′+1)

  This describes, for instance, predissociation that gets faster with rotation. Values below 0 count as 0.
- **Saturation.** With G = saturation · (line strength in D²)/(number of M components of the lower level), the
  Lorentz half width grows by √(1 + G) and the area drops by √(1 + G). This is the steady state of a
  two-level system, so strong lines get broad and flat. If other effects limit the signal, such as optical pumping
  between M components, treat the number as empirical.

## Fit

The fit minimises Σ w (observed − calculated)² over the active assignments. Quoted errors are one
standard deviation, scaled by √(Σ w r² / (n − p)) for n lines and p constants. SpecView divides by
n, so its errors are slightly smaller.

**Level tracking.** An assignment belongs to a level, not to its name. When constants change, two levels
can come close and exchange their names. Between two steps of the fit, specnu finds each level again by
the overlap of its wave function with the old one. If names changed, the result says so.

## Whole-spectrum fit

- **Parameters.** All constants, Te, temperature, line widths, saturation, dipoles of every state, spin weights,
  and weight and energy of a band: at most 20 at once. The overall height is always free, so one dipole
  or weight must stay fixed.
- **Search.** 30,000 trial spectra at most, by differential evolution on four islands. The loss is the
  debiased, unbalanced Sinkhorn divergence with the distance |ν − ν′| as cost, or the Wasserstein-1
  distance. Its blur shrinks from broad to about one line width. Te is found by correlation.
- **Refinement.** Least squares on smoothed spectra with less and less smoothing. Height and baseline are not
  searched: the best height is calculated for every trial.
- **Automatic assignment** compares peaks of the calculated spectrum with peaks of the measured one. A peak
  counts if one line makes up at least 60 % of it; the shift by its neighbours is calculated and corrected. Each
  match gets a probability from its residual, and only those above 0.9 are kept. If the constants
  fitted to the lines describe the whole spectrum clearly worse than a fit to the spectrum does, the
  latter are used and specnu tells you.
- **Errors.** Nested sampling (one ellipsoid, 300 live points) around each good solution. The noise is
  unknown and integrated out. Neighbouring points that are not independent count less.
- **Limits.** The errors describe the noise. They do not cover a wrong model or lines of another
  molecule. The search can miss the best solution if many constants have wide bounds; a second seed is a
  cheap test.

## How the results are checked

- Asymmetric top: against a separate full-matrix calculation and closed formulas for J = 1.
- Line strengths of all models: the sum over all lines from one level.
- Sextic distortion and the terms h1N to h4: against matrices built in another way.
- Linear molecule, singlet states: 93 and 139 lines of old ZnEt files, and 19 bands of C₃, at the stored
  positions.
- Several bands: against single spectra added with weights calculated by hand.
- Line widths and saturation: the compiled code against numpy, for every model.
- CO J = 1–0 intensity: within 3 % of the tabulated value.
- Spin-rotation: energies and line strengths against an independent calculation in Hund's case (a).
- Spin-rotation: a fit of 70 measured t-butoxy lines gives SpecView's constants.
- Doublet, no symmetry: the same energies as the spin-rotation model, and no change when the axes are
  renamed in any of the six ways.
- Coupled states: against SpecView's compiled program wherever that one is right.
- Linear molecules: the Λ doubling of OH comes out at 1665.2 MHz with literature constants (measured:
  1665 and 1667 MHz).
- Linear molecule, any spin: the measured microwave lines of O₂, and the same energies as the doublet model.
- Any spin: with mult 1 and 2 the same energies as the singlet and doublet models.
- Symmetric top: threefold symmetry of all terms, and the energies stored in old Methoxy files.
- Automatic assignment: 18 simulated spectra with noise and up to 400 foreign lines, no wrong line.
- Measured spectra: whole-spectrum fits of three crowded radical spectra. See
  [the guide](guide.md#fit-the-whole-spectrum) for the outcome.
- Whole-spectrum fit: 150 simulated spectra with noise. The true constants scatter around the result as
  the quoted errors say (within 10 %).
- Sinkhorn divergence, spectra in batches, nested sampling: against numpy, the normal simulation, and
  integrals known exactly.
- Compiled code: against the numpy version, for every model.
- Fit errors: against the scatter of 2000 simulated noisy data sets.
