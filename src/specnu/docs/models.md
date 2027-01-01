# Models overview

A *model* turns the constants of a molecule into energy levels and line strengths. Choose it in the
**Model** menu of the app, or by its id in Python, for example `Session("symmetric-top")`. specnu
has 43 models. This page lists them all, explains the conventions they share, and gives the
Hamiltonians of the classic effective-Hamiltonian models. The other families have their own pages.

## Which model for my molecule?

| Molecule | Start with |
|---|---|
| Closed-shell asymmetric top (H₂O, SO₂, most organic molecules) | `asymmetric-top`; near the symmetric limit `asymmetric-top-s` |
| Closed-shell symmetric top (CH₃F, NH₃ without inversion) | `symmetric-top` |
| NH₃ and other XY₃ molecules with resolved inversion doubling | `symmetric-top-inversion` |
| Molecule with a methyl rotor (acetaldehyde) | `internal-rotor` |
| Tetrahedral spherical top (CH₄, SiH₄, CF₄) | `spherical-top` or `spherical-top-f2` |
| Octahedral spherical top (SF₆, UF₆) | `spherical-top-oh` or `spherical-top-oh-f1u` |
| CH₄-like or SF₆-like molecules with interacting bands | `spherical-top-polyad`, `spherical-top-oh-polyad` |
| Closed-shell linear molecule (CO, OCS, HCN, C₃) | `linear-singlet` |
| Radical with one unpaired electron | `spin-rotation`, or `spin-rotation-c1` without a plane of symmetry |
| Linear radical (OH, NO, CN) | `linear-doublet` |
| Triplets and higher spins (O₂, triplet carbenes) | `linear-multiplet`, `asymmetric-multiplet` |
| Methoxy and other ²E symmetric tops | `symmetric-top-e` |
| Two close electronic states (alkoxy radicals) | `coupled-states` |
| Perturbed electronic states of a diatomic (²Σ ~ ²Π, singlet ~ triplet) | `linear-coupled` |
| Resolved nuclear quadrupole hyperfine structure | `asymmetric-top-quadrupole` (one nucleus), `asymmetric-top-hyperfine` or `linear-hyperfine` (up to three) |
| Hyperfine structure of a radical | `linear-hyperfine-open`, `asymmetric-top-radical-hyperfine` |
| Molecules in an electric or magnetic field | `asymmetric-top-field`, `linear-field`, `linear-doublet-field` |
| Raman or two-photon spectra | `linear-raman`, `symmetric-top-raman`, `asymmetric-top-raman` |
| Bands perturbed by Fermi or Coriolis resonance | `linear-polyad`, `symmetric-top-polyad`, `asymmetric-top-polyad` |
| Atoms and atomic ions | `atom`, `atom-field` |
| A diatomic or triatomic molecule from its potential | `diatomic-morse` and the other `diatomic-…` models, `triatomic-pes` |

## All models

Most models are *effective Hamiltonians*: they describe the levels of one vibronic state with
rotational, distortion and coupling constants. The last family instead solves the Schrödinger
equation on a potential-energy curve or surface.

**Closed-shell molecules**

| Id | Name in the menu | Use |
|---|---|---|
| `asymmetric-top` | [Asymmetric top](#asymmetric-top) | Watson A reduction, quartic and sextic distortion |
| `asymmetric-top-s` | [Asymmetric top, S reduction](#asymmetric-top-s-reduction) | Watson S reduction, for near-symmetric tops |
| `symmetric-top` | [Symmetric top, A or E state](#symmetric-top-a-or-e-state) | Parallel and perpendicular bands, first-order Coriolis coupling |
| `linear-singlet` | [Linear molecule, singlet states](#linear-molecule-singlet-states) | Σ, Π, Δ states and bending levels, with e/f doubling |
| `spherical-top` | [Spherical top (Td), ground state](spherical-tops.md) | Tetrahedral tensor splittings and the pure rotational spectrum |
| `spherical-top-f2` | [Spherical top (Td), ground state and F2 fundamental](spherical-tops.md) | A triply degenerate fundamental such as CH₄ ν₃ or ν₄ |
| `spherical-top-oh` | [Spherical top (Oh), ground state](spherical-tops.md#octahedral-molecules-xy6) | XY₆ ground-state levels and isotropic Raman bands |
| `spherical-top-oh-f1u` | [Spherical top (Oh), ground state and F1u fundamental](spherical-tops.md#octahedral-molecules-xy6) | An F1u fundamental such as SF₆ ν₃ |

**Large-amplitude motion**

| Id | Name in the menu | Use |
|---|---|---|
| `symmetric-top-inversion` | [Symmetric top with inversion (NH3)](large-amplitude.md#symmetric-top-with-inversion) | Inversion, rotation–inversion and vibration–inversion spectra of XY₃ molecules |
| `internal-rotor` | [Asymmetric top with a methyl internal rotor](large-amplitude.md#asymmetric-top-with-a-methyl-internal-rotor) | A and E levels of a molecule with one threefold rotor, in the rho-axis system |

**Molecules with electron spin**

| Id | Name in the menu | Use |
|---|---|---|
| `spin-rotation` | [Doublet with spin-rotation](#doublet-with-spin-rotation) | Asymmetric-top radicals in Hund's case (b), with a plane of symmetry |
| `spin-rotation-c1` | [Doublet, no symmetry](#doublet-no-symmetry) | The same without symmetry: all six spin-rotation constants |
| `coupled-states` | [Two coupled doublet states](#two-coupled-doublet-states) | Two close electronic states mixed by rotation and spin-orbit coupling |
| `linear-doublet` | [Linear molecule, doublet states](#linear-molecule-doublet-states) | ²Σ, ²Π, ²Δ states with spin-orbit coupling and Λ doubling |
| `asymmetric-multiplet` | [Asymmetric top, any spin](#asymmetric-top-any-spin) | Triplets and higher multiplicities, with spin-spin coupling |
| `linear-multiplet` | [Linear molecule, any spin](#linear-molecule-any-spin) | Linear molecules with S ≥ 1, such as O₂ |
| `linear-multiplet-m1` | [Linear molecule, any spin, magnetic dipole transitions](molecule-types.md#magnetic-dipole-spectra-of-linear-molecules) | The microwave and far-infrared lines of O₂ |
| `linear-coupled` | [Linear molecule, interacting electronic states](molecule-types.md#interacting-electronic-states-of-linear-molecules) | Perturbations between up to three states of any spin and Λ |
| `symmetric-top-e` | [Symmetric top, doublet E state](#symmetric-top-doublet-e-state) | Methoxy-type ²E radicals |

**Hyperfine structure**

| Id | Name in the menu | Use |
|---|---|---|
| `asymmetric-top-quadrupole` | [Asymmetric top, quadrupole hyperfine](#asymmetric-top-quadrupole-hyperfine) | One quadrupolar nucleus, first order |
| `asymmetric-top-hyperfine` | [Asymmetric top, hyperfine structure of up to 3 nuclei](molecule-types.md#hyperfine-structure-of-several-nuclei) | Quadrupole, spin-rotation and spin-spin coupling of up to three nuclei |
| `linear-hyperfine` | [Linear molecule, hyperfine structure of up to 3 nuclei](molecule-types.md#hyperfine-structure-of-several-nuclei) | The same for linear molecules |
| `linear-hyperfine-open` | [Linear molecule, any spin, hyperfine structure of one nucleus](molecule-types.md#open-shell-linear-molecules-with-hyperfine-structure) | OH, NO, CN and other open shells: Frosch–Foley constants, quadrupole coupling |
| `asymmetric-top-radical-hyperfine` | [Asymmetric-top radical, hyperfine structure of one nucleus](molecule-types.md#asymmetric-top-radicals-with-hyperfine-structure) | Fermi contact, dipolar, quadrupole and spin-rotation coupling in HO₂, NH₂, … |

**Electric and magnetic fields**

| Id | Name in the menu | Use |
|---|---|---|
| `asymmetric-top-field` | [Asymmetric top in an electric or magnetic field](molecule-types.md#stark-and-zeeman-effects) | Stark and rotational Zeeman effect, levels resolved in M |
| `linear-field` | [Linear molecule (singlet) in an electric or magnetic field](molecule-types.md#stark-and-zeeman-effects) | Σ, Π and Δ states in a field |
| `linear-doublet-field` | [2-Sigma linear molecule in a magnetic or electric field](molecule-types.md#stark-and-zeeman-effects) | ²Σ molecules up to the Paschen–Back regime |

**Raman and two-photon spectra**

| Id | Name in the menu | Use |
|---|---|---|
| `linear-raman` | [Linear molecule, Raman or two-photon](molecule-types.md#raman-and-two-photon-transitions) | O, P, Q, R and S branches of linear molecules |
| `symmetric-top-raman` | [Symmetric top, Raman or two-photon](molecule-types.md#raman-and-two-photon-transitions) | The same for symmetric tops |
| `asymmetric-top-raman` | [Asymmetric top, Raman or two-photon](molecule-types.md#raman-and-two-photon-transitions) | The same for asymmetric tops |

**Interacting vibrational states**

| Id | Name in the menu | Use |
|---|---|---|
| `linear-polyad` | [Linear molecule, interacting vibrational states](molecule-types.md#rovibrational-polyads) | Up to three states with Fermi and Coriolis coupling, ℓ-type doubling, Herman–Wallis factors |
| `symmetric-top-polyad` | [Symmetric top, interacting vibrational states](molecule-types.md#rovibrational-polyads) | A and E states with Fermi and Coriolis coupling |
| `spherical-top-polyad` | [Spherical top (Td), interacting vibrational states](spherical-tops.md#interacting-vibrational-states-polyads) | Up to four states of any species, such as ν₂ and ν₄ of CH₄ |
| `spherical-top-oh-polyad` | [Spherical top (Oh), interacting vibrational states](spherical-tops.md#interacting-vibrational-states-polyads) | The same for octahedral molecules |
| `asymmetric-top-polyad` | [Asymmetric top, interacting vibrational states](molecule-types.md#asymmetric-top-polyads) | Up to three states with Fermi and a-, b-, c-type Coriolis coupling |

**Atoms**

| Id | Name in the menu | Use |
|---|---|---|
| `atom` | [Atom, fine and hyperfine structure](molecule-types.md#atoms) | LS terms with electric and magnetic dipole lines |
| `atom-field` | [Atom in a magnetic field (M resolved)](molecule-types.md#atoms) | Zeeman and Paschen–Back effect |

**From a potential-energy curve or surface**

| Id | Name in the menu | Use |
|---|---|---|
| `diatomic-morse` | [Diatomic, Morse potential](rovibrational.md#diatomic-molecules) | All bands of a diatomic from $\omega_e$, $\omega_e x_e$ and $B_e$ |
| `diatomic-dunham` | [Diatomic, Dunham potential expansion](rovibrational.md#diatomic-molecules) | A Dunham polynomial potential |
| `diatomic-spf` | [Diatomic, Simons–Parr–Finlan expansion](rovibrational.md#diatomic-molecules) | A Simons–Parr–Finlan polynomial potential |
| `diatomic-emo` | [Diatomic, extended Morse potential](rovibrational.md#diatomic-molecules) | A Morse potential with a variable exponent |
| `diatomic-lj` | [Diatomic, Lennard-Jones potential](rovibrational.md#diatomic-molecules) | Van der Waals dimers |
| `triatomic-pes` | [Triatomic, variational from a potential surface](rovibrational.md#triatomic-molecules) | Vibration and rotation of an A–B–C molecule together |

## Conventions

- **Units.** Energy constants are in the units chosen on the page: cm⁻¹, MHz or GHz. Changing the
  units converts them. Dipole components are in debye. Some constants are whole numbers that choose
  what is calculated (a spin, a number of states); they have no tick box and are never fitted. A few
  models have dimensionless or geometric constants (kind "parameter") that are fitted but not
  converted.
- **Axes.** The models of nonlinear molecules use the axis order $z = a$, $x = b$, $y = c$
  (representation $I^r$).
- **Notation.** Below, $x = J(J+1)$, $J_\pm = J_x \pm i J_y$ are the ladder operators in the
  molecule-fixed frame, and $[A, B]_+ = AB + BA$ is the anticommutator. Each model's formula is also
  written at the top of its Python file in `src/specnu/models`.
- **Labels.** Lines are written upper ← lower, for example `2(1,2) <- 1(0,1)`.
- **Bands.** In **Electronic** mode a band joins a lower state (**Ground** column) and an upper state
  (**Excited** column), and the band origin **Te** is added to every line. In **Rotational** mode
  all lines lie within the lower state.

## Closed-shell molecules

### Asymmetric top

For molecules without electron spin. Name in Python: `asymmetric-top`.

| Constant | Meaning |
|---|---|
| A, B, C | Rotational constants, largest first |
| DJ, DJK, DK | Quartic centrifugal distortion, $\Delta_J$, $\Delta_{JK}$, $\Delta_K$ |
| dJ, dK | Quartic centrifugal distortion, $\delta_J$, $\delta_K$ |
| HJ, HJK, HKJ, HK | Sextic distortion, $\Phi_J$, $\Phi_{JK}$, $\Phi_{KJ}$, $\Phi_K$ |
| hJ, hJK, hK | Sextic distortion, $\phi_J$, $\phi_{JK}$, $\phi_K$ |

Watson's A-reduced Hamiltonian:

$$
\begin{aligned}
H ={}& \tfrac{B+C}{2} J^2 + \left(A - \tfrac{B+C}{2}\right) J_a^2 + \tfrac{B-C}{4}\left(J_+^2 + J_-^2\right) \\
& - \Delta_J J^4 - \Delta_{JK} J^2 J_a^2 - \Delta_K J_a^4 - \tfrac{1}{2}\left[\delta_J J^2 + \delta_K J_a^2,\; J_+^2 + J_-^2\right]_+ \\
& + \Phi_J J^6 + \Phi_{JK} J^4 J_a^2 + \Phi_{KJ} J^2 J_a^4 + \Phi_K J_a^6 + \tfrac{1}{2}\left[\phi_J J^4 + \phi_{JK} J^2 J_a^2 + \phi_K J_a^4,\; J_+^2 + J_-^2\right]_+
\end{aligned}
$$

$H$ couples $K$ only to $K \pm 2$ and does not change under $K \to -K$, so each $J$ falls into four
Wang blocks built from $(|K\rangle \pm |{-K}\rangle)/\sqrt{2}$. Each block is tridiagonal and is solved
on its own, which also makes the labels $K_a$, $K_c$ exact.

Levels are written `J(Ka,Kc)`, and lines as upper <- lower: `2(1,2) <- 1(0,1)`. The dipole components
$\mu_a$, $\mu_b$, $\mu_c$ give a-, b- and c-type lines.

### Asymmetric top, S reduction

The same molecule with Watson's S reduction, the better choice close to the symmetric limit, where
$\delta_K$ of the A reduction cannot be determined. Name in Python: `asymmetric-top-s`. It has A to DK
and HJ to HK of the A reduction, and:

| Constant | Meaning |
|---|---|
| d1, d2 | Quartic distortion $d_1$, $d_2$ |
| h1, h2, h3 | Sextic distortion $h_1$, $h_2$, $h_3$ |

$$
\begin{aligned}
H ={}& H_\text{rigid} - D_J J^4 - D_{JK} J^2 J_a^2 - D_K J_a^4 + d_1 J^2\left(J_+^2 + J_-^2\right) + d_2\left(J_+^4 + J_-^4\right) \\
& + H_J J^6 + H_{JK} J^4 J_a^2 + H_{KJ} J^2 J_a^4 + H_K J_a^6 + h_1 J^4\left(J_+^2 + J_-^2\right) + h_2 J^2\left(J_+^4 + J_-^4\right) + h_3\left(J_+^6 + J_-^6\right)
\end{aligned}
$$

$H$ now couples $K$ to $K \pm 4$ and $K \pm 6$ as well, but still not different Wang blocks, so the
labels stay exact. With $d_2 = h_2 = h_3 = 0$ the two reductions agree when $d_1 = -\delta_J$ and
$h_1 = \phi_J$, which the tests check. Labels and dipoles are as for the asymmetric top.

### Asymmetric top, quadrupole hyperfine

An asymmetric top with one nucleus of spin $I \ge 1$, such as ¹⁴N ($I = 1$) or ³⁵Cl ($I = 3/2$).
Name in Python: `asymmetric-top-quadrupole`. It has all the constants of the
[asymmetric top](#asymmetric-top), and:

| Constant | Meaning |
|---|---|
| chi_aa | Quadrupole coupling $\chi_{aa} = eQq_{aa}$ |
| chi_bb-cc | $\chi_{bb} - \chi_{cc}$ |
| 2I | Twice the nuclear spin, 2 to 9. Not fitted |

The nuclear spin couples to the rotation, $\mathbf{F} = \mathbf{J} + \mathbf{I}$. Within one $J$ the
quadrupole energy is

$$
H_Q = \frac{Y(J,I,F)}{J(J+1)}\left[\chi_{aa}\left(3J_a^2 - J^2\right) + \left(\chi_{bb} - \chi_{cc}\right)\left(J_b^2 - J_c^2\right)\right]
$$

with Casimir's function

$$
Y(J,I,F) = \frac{\tfrac{3}{4} C(C+1) - I(I+1)\,J(J+1)}{2I(2I-1)(2J-1)(2J+3)}, \qquad C = F(F+1) - I(I+1) - J(J+1).
$$

For a symmetric top this is the familiar $\chi_{aa}\left[3K^2/J(J+1) - 1\right] Y$. $H_Q$ has the
form of a rigid rotor, so every $(J, F)$ is an asymmetric top with slightly shifted $A$, $B$, $C$ and is
solved exactly. **Left out:** elements between different $J$, which are second order in
$\chi$ divided by the spacing of rotational levels, and $\chi_{ab}$.

Line strengths follow from the rotational ones with a 6j symbol:

$$
S(J F \to J' F') = (2F+1)(2F'+1)\begin{Bmatrix} J & F & I \\ F' & J' & 1 \end{Bmatrix}^{2} S(J \to J').
$$

They add up to $(2I+1)\,S(J \to J')$, and every level counts $2F+1$ times in the partition function,
so the whole band is as strong as without the nucleus. Levels are written `J(Ka,Kc) F=…`; the level
table has a column F. Switch the units to MHz: $\chi$ is usually a few MHz.

### Symmetric top, A or E state

Closed-shell symmetric tops such as CH₃F or NH₃ without inversion, in a non-degenerate (A) or a
degenerate (E) vibronic state. Name in Python: `symmetric-top`.

| Constant | Meaning |
|---|---|
| B | Rotational constant perpendicular to the axis |
| A | Rotational constant about the symmetry axis: $A$ for a prolate, $C$ for an oblate top |
| DJ, DJK, DK | Quartic distortion $D_J$, $D_{JK}$, $D_K$ |
| HJ, HJK, HKJ, HK | Sextic distortion |
| Azeta | First-order Coriolis coupling $A\zeta$ of an E state |
| etaJ, etaK | Its change with rotation, $\eta_J$, $\eta_K$ |
| E state | 1 for an E state, 0 for an A state. Not fitted |

The Hamiltonian is diagonal in $|J\,k\,l\rangle$, with $k$ the signed projection of $J$ on the axis and
$l = 0$ in an A state, $\pm 1$ in an E state:

$$
\begin{aligned}
E(J,k,l) ={}& B\,J(J+1) + (A - B)\,k^2 - D_J J^2(J+1)^2 - D_{JK} J(J+1)\,k^2 - D_K k^4 \\
& + H_J J^3(J+1)^3 + H_{JK} J^2(J+1)^2 k^2 + H_{KJ} J(J+1)\,k^4 + H_K k^6 \\
& + \left(-2A\zeta + \eta_J J(J+1) + \eta_K k^2\right) k\,l
\end{aligned}
$$

$|k\,l\rangle$ and $|{-k}\,{-l}\rangle$ have the same energy. The levels are their sum and difference,
$(|k\,l\rangle + p\,|{-k}\,{-l}\rangle)/\sqrt{2}$ with $p = \pm 1$, so each line appears once per
member of a pair. Levels are written `J(K)+` in an A state and `J(K,l=+1)-` in an E state, where
$K = |k|$ and $l$ belongs to the member with $k \ge 0$.

**Transitions.** $\mu_a$, along the axis, gives a parallel band: $\Delta k = 0$, $\Delta l = 0$.
$\mu_b$ gives a perpendicular band between an A and an E state: $\Delta k = \Delta l = \pm 1$, with
$\mu_b = \langle l = \pm 1|\mu_{\pm 1}|l = 0\rangle$. Perpendicular bands between two E states are not
included. The default is a perpendicular band from an A ground state to an E excited state; set
**E state** of the excited state to 0 and use $\mu_a$ for a parallel band.

**Spin weights.** Levels with $k - l$ not divisible by 3 are E levels. The others are A1 or A2 by
$p\,(-1)^J$. For three equivalent protons A1 and A2 both have weight 4 and E has weight 2.

### Linear molecule, singlet states

For closed-shell linear molecules such as CO, CO₂ or C₃, and their bending levels. Name in Python:
`linear-singlet`.

| Constant | Meaning |
|---|---|
| Lambda | 0, 1, 2 for a Σ, Π, Δ state, or the $l$ of a bending level. Not fitted |
| minus | 1 for a Σ⁻ state, otherwise 0. Not fitted |
| B, D, H | Rotational constant and centrifugal distortion |
| q, qD | Splitting of e and f levels, and its change with J. Not for Σ states |

$$
E = B x - D x^2 + H x^3 \pm \tfrac{1}{2}\left(q x + q_D x^2\right), \qquad x = J(J+1), \quad + \text{ for } e,\; - \text{ for } f
$$

Levels are written `J=…e` or `J=…f`. $\mu_a$ is the dipole for $\Delta\Lambda = 0$ and $\mu_b$ the one for
$\Delta\Lambda = \pm 1$; $\mu_c$ is not used. Add one [band](#several-bands) for each vibrational level.

### Spherical tops

Molecules such as CH₄, SiH₄ and CF₄ ($T_d$) or SF₆ ($O_h$). The models are described in full on
[their own page](spherical-tops.md):

- `spherical-top`: the ground vibrational state, with the tetrahedral splitting terms $D_t$, $H_{4t}$ and $H_{6t}$.
  In rotational mode it gives the weak pure-rotation spectrum.
- `spherical-top-f2`: a triply degenerate (F₂) fundamental such as ν₃ or ν₄, with Coriolis coupling $B\zeta$
  and the rank-2 tensor terms.
- `spherical-top-oh` and `spherical-top-oh-f1u`: the same for octahedral molecules, with $g$ and $u$ levels,
  their own selection rules and spin weights.
- `spherical-top-polyad` and `spherical-top-oh-polyad`: up to four interacting vibrational states.

Levels are labelled by $J$, the cubic species $C$ (A1, A2, E, F1, F2) and a counter $n$.

## Molecules with electron spin

### Doublet with spin-rotation

For radicals with one unpaired electron ($S = \tfrac{1}{2}$), in Hund's case (b). Name in Python:
`spin-rotation`. It has all the constants of the asymmetric top, and:

| Constant | Meaning |
|---|---|
| eaa, ebb, ecc | Spin-rotation constants $\varepsilon_{aa}$, $\varepsilon_{bb}$, $\varepsilon_{cc}$ |
| eab | Off-diagonal constant, $(\varepsilon_{ab} + \varepsilon_{ba})/2$ |

$$
H = H_\text{asymmetric top}(\mathbf{N}) + \frac{1}{2}\sum_{i,j} \varepsilon_{ij}\left(N_i S_j + S_j N_i\right)
$$

Levels are written `N(Ka,Kc) J=…`, for example `2(1,2) J=5/2`. $N$ is the rotation without the
electron spin, and $J = N \pm \tfrac{1}{2}$. **J max** counts $N$ in this model.

**Coming from SpecView's "Asym.Rotor(&spin-rot.) case B Watson":**

| SpecView | specnu |
|---|---|
| (B+C)/2 = p, A−(B+C)/2 = q, (B−C)/2 = r | A = p + q, B = p + r, C = p − r |
| Dj, Djk, Dk, SDj, SDk | DJ, DJK, DK, dJ, dK |
| Eaa, Ebb, Ecc | eaa, ebb, ecc |
| 1/4(Eab+Eba) | eab = twice this value |
| Weight of a-, b-, c-type | Dipole µa, µb, µc, as the square root of the weight |
| Dz, Dx, D3 | Use the model below |

SpecView's version leaves out one coupling between neighbouring $N$, which moves some lines. In the
t-butoxy fit used as a test the shift was up to 0.01 GHz, and the fitted constants agreed within a
small fraction of their errors.

### Doublet, no symmetry

For radicals without a plane of symmetry, where all six spin-rotation constants count. Name in
Python: `spin-rotation-c1`. It has all the constants above, and:

| Constant | Meaning |
|---|---|
| ebc, eac | Off-diagonal constants, $(\varepsilon_{bc} + \varepsilon_{cb})/2$ and $(\varepsilon_{ac} + \varepsilon_{ca})/2$ |
| Dz, Dx, D3 | Torsion-rotation terms $D_z N_a + D_x N_b + D_3 N_a^3$ |

With ebc, eac, Dz, Dx and D3 all 0 the energies are those of **Doublet with spin-rotation**, which is
faster. Without symmetry nothing but the energy order tells $K_a$ and $K_c$ apart, so a few close levels
can have them exchanged compared with that model.

### Two coupled doublet states

For radicals with two electronic states so close that rotation mixes them, such as alkoxy radicals.
Name in Python: `coupled-states`. Each state has the constants of a doublet, A to eac. The others are:

| Constant | Meaning |
|---|---|
| states | 1 or 2. With 1 this is a plain doublet, as for a ground state. Not fitted |
| dE | Energy of state 2 minus state 1, without spin-orbit coupling |
| Ga, Gb, Gc | Coriolis coupling, $A\zeta_t$, $B\zeta_t$, $C\zeta_t$ along a, b, c |
| aa, ab, ac | Spin-orbit coupling $a\zeta_e d$ along a, b, c |
| eta, etaK, aD | Change of the Coriolis and spin-orbit coupling with rotation, along a |
| h1, h2, e1, e2a, e2b, h1N … h4 | Terms left by vibronic and spin-orbit coupling. See the symmetric top below |
| Dz, Dx, D3 | Torsion-rotation, as in **Doublet, no symmetry**, the same for both states |
| A2-A … eac2-eac | Constant of state 2 minus that of state 1 |
| m2a, m2b, m2c | Dipole to or from state 2, in debye. µa, µb, µc belong to state 1. Only a whole-spectrum fit can fit them |

$$
H = \begin{pmatrix} H_1 & 0 \\ 0 & H_2 + \Delta E \end{pmatrix} + L\left(-2\sum_g G_g N_g + \sum_g a_g S_g\right), \qquad L = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}
$$

Levels are written `State N(Ka,Kc) J=…`. State 1 is the half of the levels with the lower
electronic energy. If spin-orbit coupling and dE are 0, the states cannot be told apart and this
label means little.

### Linear molecule, doublet states

For linear radicals such as OH or NO. Name in Python: `linear-doublet`.

| Constant | Meaning |
|---|---|
| Lambda | 0, 1, 2 for a Σ, Π, Δ state. Not fitted |
| minus | 1 for a Σ⁻ state, otherwise 0. Not fitted |
| B, D, H | Rotational constant and centrifugal distortion |
| gamma | Spin-rotation $\gamma$ |
| Aso | Spin-orbit coupling $A$. Negative for an inverted state |
| p, q | Λ doubling of a Π state |

$$
H = B N^2 - D N^4 + H N^6 + \gamma\,\mathbf{N}\cdot\mathbf{S} + A L_z S_z - \tfrac{p+2q}{2}\left(J_+ S_+ + J_- S_-\right) + \tfrac{q}{2}\left(J_+^2 + J_-^2\right)
$$

$N^2$ contains $\Lambda^2$, so programs that use $N^2 - \Lambda^2$ give a slightly different Te and B.
Levels are written `N e J=…` or `N f J=…`. $\mu_a$ is the dipole for $\Delta\Lambda = 0$ and $\mu_b$ the
one for $\Delta\Lambda = \pm 1$; $\mu_c$ is not used.

### Asymmetric top, any spin

For triplet states and higher spins. Name in Python: `asymmetric-multiplet`. It has the constants of
**Doublet, no symmetry** except Dz, Dx and D3, and:

| Constant | Meaning |
|---|---|
| mult | $2S+1$: 1 for a singlet, 2 for a doublet, 3 for a triplet. Not fitted |
| Dss, Ess | Spin-spin coupling (zero-field splitting) $D$ and $E$, with $D$ along a |

$$
H = H_\text{doublet}(S) + D\left(S_a^2 - \tfrac{1}{3} S^2\right) + E\left(S_b^2 - S_c^2\right)
$$

Lines need the same multiplicity in both states.

### Linear molecule, any spin

For triplets such as O₂, and higher spins. Name in Python: `linear-multiplet`. It has the constants of
**Linear molecule, doublet states**, and:

| Constant | Meaning |
|---|---|
| mult | $2S+1$. Not fitted |
| lambda, lambdaD | Spin-spin coupling $\lambda$, and its change with $N^2$ |
| o | Λ doubling of a Π state, from triplets on |

$$
\begin{aligned}
H ={}& B N^2 - D N^4 + H N^6 + \gamma\,\mathbf{N}\cdot\mathbf{S} + A L_z S_z + \tfrac{2}{3}\lambda\left(3S_z^2 - S^2\right) + \tfrac{1}{3}\lambda_D\left[3S_z^2 - S^2,\; N^2\right]_+ \\
& + \tfrac{1}{2}(o+p+q)\left(S_+^2 + S_-^2\right) - \tfrac{1}{2}(p+2q)\left(J_+ S_+ + J_- S_-\right) + \tfrac{1}{2} q\left(J_+^2 + J_-^2\right)
\end{aligned}
$$

Programs differ in how they define $\lambda_D$. specnu uses the anticommutator shown.

### Symmetric top, doublet E state

For radicals with threefold symmetry in a degenerate state, such as methoxy CH₃O. Name in Python:
`symmetric-top-e`.

| Constant | Meaning |
|---|---|
| E | 1 for a ²E state, 0 for a ²A1 state. Not fitted |
| A, B | Rotational constants along and across the symmetry axis |
| DN, DNK, DK | Quartic distortion |
| eaa, ebc | Spin-rotation along and across the axis |
| Aso | Spin-orbit coupling $a\zeta_e d$ |
| Azt | Coriolis coupling $A\zeta_t$ |
| eta, etaK, aD | Change of the Coriolis and spin-orbit coupling with rotation |
| h1, h2 | Coupling of the two halves of the E state by rotation |
| h1N, h2N, h1K, h2K | Their change with N and K |
| h4 | Coupling of the two halves that changes K by 4 |
| e1, e2a, e2b | Coupling of the two halves with the electron spin |
| HN, HNK, HKN, HK | Sextic distortion |

The leading terms in the basis of the two halves $|\Lambda = \pm 1\rangle$ are

$$
H = H_\text{rot}(\mathbf{N}) + \varepsilon_{aa} N_a S_a + \varepsilon_{bc}\left(N_b S_b + N_c S_c\right) + a\zeta_e d\, L_z S_z - 2A\zeta_t\, L_z N_z + h_1\left(\ldots\right) + \ldots
$$

The full formula, with every term of second order that the symmetry allows ($h_1$, $h_2$, $e_1$,
$e_{2a}$, $e_{2b}$) and some of fourth order ($h_{1N}$ to $h_4$), is at the top of
[`multiplet.py`](../models/multiplet.py). Vibronic levels themselves are not calculated: specnu has no
Jahn-Teller program (SOCJT). Levels are written `N=… K=… Sym J=…` with the symmetry A1, A2 or E.

## Features common to all models

### Intensity and line shape

Intensities are absorption line strengths in cm/molecule, with the dipole in debye:

$$
S = \frac{8\pi^3}{3hc}\,\nu\,\left|\mu\right|^2 \frac{\exp(-E''/kT) - \exp(-E'/kT)}{Q}, \qquad Q = \sum_\text{levels} g\,(2J+1)\,\exp(-E/kT)
$$

$|\mu|^2$ is the line strength in D², summed over the $M$ components of both levels, and $g$ the
nuclear-spin weight.

- Q is summed over the calculated rotational levels, so J max must be high enough.
- Electronic and vibrational factors are not included. Compare relative
  intensities, unless you put them into the dipole.
- a- and b-type amplitudes add before squaring, so the relative sign of µa and µb can matter.
- Each line is a Voigt profile of unit area with the given half widths. The Doppler width is the same for all
  lines. The Lorentz half width can depend on J′, the J of the upper level:

  $$
  \gamma_L = \gamma_0 + \gamma_1 J' + \gamma_2 J'(J'+1)
  $$

  with $\gamma_0$ the field **Lorentz HWHM**, $\gamma_1$ **Lorentz × J′** and $\gamma_2$
  **Lorentz × J′(J′+1)**. This describes, for instance, predissociation that gets faster with rotation. Values below 0 count as 0.
- **Saturation.** With $G$ = saturation × (line strength in D²)/(number of $M$ components of the lower
  level), the Lorentz half width grows by $\sqrt{1+G}$ and the area drops by $\sqrt{1+G}$. This is the steady state of a
  two-level system, so strong lines get broad and flat. If other effects limit the signal, such as optical pumping
  between M components, treat the number as empirical.

### Nuclear-spin weights

Equivalent nuclei make some levels more populated than others. Each model with symmetry sorts its levels into
classes, and each class has a weight, 1 at the start:

| Models | Classes |
|---|---|
| Asymmetric tops (both reductions, hyperfine, radical hyperfine, field and Raman versions), Doublet with spin-rotation | Ka and Kc even or odd: ee, eo, oe, oo |
| Asymmetric top, interacting vibrational states | ee, eo, oe, oo in a totally symmetric state; the species of the other states (`sym1` to `sym3`) move their classes |
| Symmetric top, A or E state; Symmetric top, Raman | A1, A2 and E levels |
| Symmetric top, doublet E state | A1 and A2 levels, E levels |
| Symmetric top with inversion | A1, A2 and E levels; set to the NH₃ values 0 : 4 : 1 when the model is chosen |
| Asymmetric top with a methyl internal rotor | A and E levels; they weigh the same for CH₃ |
| Spherical tops (Td) | A, E and F levels; set to the CH₄ values 5 : 2 : 3 when the model is chosen |
| Spherical tops (Oh) | A1, A2, E and F levels; set to the SF₆ values 2 : 10 : 8 : 6 when the model is chosen |
| Linear molecules (singlet, doublet, any spin, magnetic dipole, field, polyad, interacting electronic states, any spin with hyperfine structure) | Total parity + and − |
| Linear molecule, hyperfine and Raman; diatomic models from a potential | Even and odd J |
| Triatomic from a potential | Symmetric or antisymmetric under exchange of the end atoms |
| Doublet, no symmetry; Two coupled doublet states; Asymmetric top, any spin; Symmetric top polyad | None: without symmetry no level has a class |

The weight multiplies the population of the lower level, also in Q. Doubling all weights changes
nothing. [Examples](guide.md#set-nuclear-spin-weights) are in the guide.

### Several bands

Up to 50 bands, each with its own model and constants, are added to one spectrum. The intensity of a line is
multiplied by

$$
w\,\exp(-E_\text{band}/kT)\,\frac{Q_\text{band}}{Q_\text{species}}
$$

where $w$ is the band's weight, $E_\text{band}$ its energy, $Q_\text{band}$ the partition function of its
own lower state and $Q_\text{species}$ the sum of $\exp(-E/kT)\,Q$ over all different lower states of its
species. Bands whose lower states are the
same in every constant, energy and spin weight count once in this sum. So two bands from one ground state
do not halve each other, while a hot band takes population from the cold one.

A vibrational level counts only if some band starts from it. If you leave out a level with much population, all
bands of this species come out too strong by the same factor, which a comparison of shapes does not notice.

The bands do not disturb each other: there is no coupling between their levels. Use **Two coupled doublet
states** for that.

## What is missing

- **SOCJT** and other vibronic (Jahn–Teller) calculations, left out on purpose.
- **Magnetic hyperfine structure of radicals** (Fermi contact and dipolar terms), and hyperfine
  structure in an external field.
- **Internal rotation** (torsion) beyond the terms Dz, Dx and D3.
- Perpendicular bands between two E states of a symmetric top.
- Coupling between more than two electronic states, and between different bands.
- Dispersion line shapes, line mixing, Dicke narrowing, and pressure broadening that depends on Ka.
- More than 20 parameters in one whole-spectrum fit.

Electronic-structure calculations for starting constants are available in specnu itself: see
[Ab initio calculations](abinitio.md).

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

The details are in the design notes, [`docs/agents/08-reference-models.md`](../../../docs/agents/08-reference-models.md).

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
