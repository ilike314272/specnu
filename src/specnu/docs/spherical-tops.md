# Spherical tops

Models for tetrahedral molecules of type XY₄, such as CH₄, SiH₄, GeH₄, CF₄ and CD₄, and for
octahedral molecules of type XY₆, such as SF₆ and UF₆. They compute the ground-state rotational
levels, the levels of a triply degenerate fundamental ($F_2$ or $F_{1u}$) such as $\nu_3$ or $\nu_4$,
the infrared band between the two, and the weak pure rotational spectrum that centrifugal distortion
induces in the ground state of XY₄. The sections up to [Limitations](#limitations) describe the
tetrahedral models in detail; [Octahedral molecules](#octahedral-molecules-xy6) lists what differs
for XY₆.

| Model | Name in Python | Use it for |
|---|---|---|
| Spherical top (Td), ground state | `spherical-top` | Ground-state levels and the pure rotational spectrum |
| Spherical top (Td), ground state and F2 fundamental | `spherical-top-f2` | An $F_2$ fundamental band, for example CH₄ $\nu_3$ near 3019 cm⁻¹ or $\nu_4$ near 1311 cm⁻¹ |
| Spherical top (Oh), ground state | `spherical-top-oh` | Ground-state levels of XY₆ and the Raman Q branch of an $A_{1g}$ band ($\nu_1$) |
| Spherical top (Oh), ground state and F1u fundamental | `spherical-top-oh-f1u` | An $F_{1u}$ fundamental, for example SF₆ $\nu_3$ near 948 cm⁻¹ |
| Spherical top (Td), interacting vibrational states | `spherical-top-polyad` | Up to four interacting states of any species, such as the $\nu_2/\nu_4$ dyad of CH₄ |
| Spherical top (Oh), interacting vibrational states | `spherical-top-oh-polyad` | The same for XY₆ |

In Python the classes are `SphericalTopGround` and `SphericalTopF2` in
`specnu.models.spherical_top`, and `SphericalTopOh` and `SphericalTopF1u` in
`specnu.models.spherical_top_oh`; the last two are in `specnu.models.spherical_polyad`. The group theory they rest on is in `specnu.models.tensorial`.

## When to use them

Use these models for a molecule whose three moments of inertia are equal and whose point group is
$T_d$. A symmetric-top or asymmetric-top model cannot describe such a molecule: its levels are
classified by the species of the tetrahedral group, not by $K$, and the small splittings of each
$J$ manifold come from tensor terms that have no counterpart in those models.

Except in the two models for [interacting states](#interacting-vibrational-states-polyads), a
band uses one vibrational state in the lower level and one in the upper level. The default
band is a fundamental: the ground state below, with **F2 state** = 0, and the $F_2$ state above,
with **F2 state** = 1. The band origin $\nu_0$ is the band's **Te**. For a pure rotational spectrum,
use either model in the *rotational* mode, with $\mu_a$ set to the distortion dipole.

## Energy levels

With $X = J(J+1)$, the ground-state Hamiltonian is

$$
H_0 = B\,X - D\,X^2 + H\,X^3 + D_t\,T_4 + H_{4t}\,X\,T_4 + H_{6t}\,T_6 .
$$

$T_4$ and $T_6$ are the cubic invariants of rank 4 and 6. They are built from the molecule-fixed
angular momentum, with $z$ along one of the three $S_4$ axes:

$$
T_4 = \frac{O_4}{20} = J_x^4 + J_y^4 + J_z^4 - \frac{X\,(3X - 1)}{5},
\qquad
T_6 = \frac{O_6}{1848} .
$$

Here $O_4 = O_4^0 + 5\,O_4^4$ and $O_6 = O_6^0 - 21\,O_6^4$ are the Stevens combinations of the
crystal-field literature. The leading (classical) term of $T_6$ is $J_x^2 J_y^2 J_z^2$; the rest are
products of $J^2$ with lower invariants. Both $T_4$ and $T_6$ have zero trace within each $J$. The
tensor terms therefore split a $J$ manifold without moving its centre of gravity.

In the $F_2$ vibrational state the same terms act on the total angular momentum $\mathbf{J}$, and the
vibration adds

$$
H_1 = H_0 - 2B\zeta\;\mathbf{J}\cdot\mathbf{l} + \eta_J\,X\;\mathbf{J}\cdot\mathbf{l}
 + T_E \sum_{a} L_{aa} J_{aa} + T_F \sum_{a \ne b} L_{ab} J_{ab} .
$$

- $\mathbf{l}$ is the vibrational angular momentum of the triply degenerate mode ($l = 1$).
- $L_{ab}$ and $J_{ab}$ are the symmetric, traceless rank-2 tensors built from $\mathbf{l}$ and $\mathbf{J}$:
  $J_{ab} = \frac{1}{2}(J_a J_b + J_b J_a) - \frac{1}{3}\delta_{ab}X$, and the same for $L_{ab}$ with
  $l^2 = 2$.
- The $T_E$ term has species $E$ and the $T_F$ term species $F_2$ in the cubic group. With
  $T_E = T_F$ the two add up to the rotationally invariant scalar product of the two tensors.

The Coriolis constant is entered as the product $B\zeta$. This keeps the energies linear in the
constants, which the fits need.

**How the matrix is solved.** The Hamiltonian is built in the product basis
$|m\rangle|J\,k\rangle$, where $m = -1, 0, 1$ labels the vibrational components and $k$ is the
projection of $\mathbf{J}$ on the molecule-fixed $z$ axis. Projection operators of the 24 rotations
of the cube then pick out the symmetry species. They are formed from the Wigner rotation matrices of
the group elements, which specnu computes from the angular-momentum matrices. Each $(J, C)$ is one
block and is diagonalized numerically. Nothing is taken from tables of coupling coefficients.

### First-order structure of the F2 state

When only $B$ and $B\zeta$ are set, $\mathbf{J}$ and $\mathbf{l}$ couple to a rotational angular
momentum $R = J-1, J, J+1$, and

$$
\mathbf{J}\cdot\mathbf{l} = \frac{X + 2 - R(R+1)}{2}
= \begin{cases} J + 1 & R = J - 1 \quad (F^{+}) \\ 1 & R = J \quad (F^{0}) \\ -J & R = J + 1 \quad (F^{-}) \end{cases}
$$

$F^{-}$ alone exists at $J = 0$; $F^{-}$ and $F^{0}$ exist at $J = 1$. The sublevel with
rotational angular momentum $R$ contains the species of $D^{(R)}$ multiplied by $A_2$. At $J = 1$, for
example, $R = 0$ gives $A_2$, $R = 1$ gives $F_2$, and $R = 2$ gives $E + F_1$.

`SphericalTopF2().sublevel(levels)` returns the dominant $R$ of every level of the $F_2$ state.

## Constants

All energies are in the units of the session (cm⁻¹ by default). Every constant belongs to one
vibrational state: the ground-state and excited-state columns of a band hold separate values.

| Constant | Term in $H$ | Meaning |
|---|---|---|
| B | $B\,X$ | Rotational constant |
| D | $-D\,X^2$ | Quartic centrifugal distortion |
| H | $H\,X^3$ | Sextic centrifugal distortion |
| Dt | $D_t\,T_4$ | Quartic tensor constant |
| H4t | $H_{4t}\,X\,T_4$ | Sextic tensor constant of rank 4 |
| H6t | $H_{6t}\,T_6$ | Sextic tensor constant of rank 6 |
| Bzeta | $-2B\zeta\;\mathbf{J}\cdot\mathbf{l}$ | First-order Coriolis constant $B\zeta$ of the $F_2$ state (`spherical-top-f2` only) |
| etaJ | $\eta_J\,X\;\mathbf{J}\cdot\mathbf{l}$ | Centrifugal change of the Coriolis term (`spherical-top-f2` only) |
| T_E, T_F | see $H_1$ | Rank-2 vibration–rotation tensor terms, $E$ and $F_2$ parts (`spherical-top-f2` only) |
| F2 state | — | 1 for the $F_2$ vibrational state, 0 for the ground state. Not fitted |
| 2I | — | Twice the nuclear spin of the Y atoms: 1 for H or F, 2 for D. Used only to suggest spin weights. Not fitted |

The defaults are $B = 5.2410$ and $D = 1.11\times10^{-4}$ cm⁻¹, close to the ground state of ¹²CH₄.
The excited state starts with $B\zeta = 0.288$ cm⁻¹, which is $B\zeta_3$ with $\zeta_3 \approx 0.055$.
The tensor constants start at zero. Take their values from the literature for your molecule.

### Other conventions

Published parameters use several normalizations. The ones below follow from the definitions on this
page and were checked numerically (`tests/test_spherical_top.py`).

- **Tensorial parameters.** Write $R^{\Omega(K,A_1)}$ for the recursively coupled product of $K$
  molecule-fixed $J^{(1)}$ operators, oriented with the normalized $A_1$ combinations
  $\sqrt{7/12}\,R^{(4)}_0 + \sqrt{5/24}\,(R^{(4)}_4 + R^{(4)}_{-4})$ and
  $\sqrt{1/8}\,R^{(6)}_0 - \sqrt{7/16}\,(R^{(6)}_4 + R^{(6)}_{-4})$, and multiplied by
  $(J^2)^{(\Omega-K)/2}$. Then $O_4 = 4\sqrt{30}\,R^{4(4,A_1)}$ and $O_6 = 8\sqrt{462}\,R^{6(6,A_1)}$,
  so that

  $$
  t_{4(4,A_1)} = \frac{\sqrt{30}}{5}\,D_t, \qquad
  t_{6(4,A_1)} = \frac{\sqrt{30}}{5}\,H_{4t}, \qquad
  t_{6(6,A_1)} = \frac{\sqrt{462}}{231}\,H_{6t} .
  $$

  With the scalar normalization $\beta = (-\sqrt{3}/4)^{\Omega/2}$ and $[J\otimes J]^{(0)} = -J^2/\sqrt{3}$,
  the scalar terms are $t_{2(0,A_1)} = 4B$, $t_{4(0,A_1)} = -16D$ and $t_{6(0,A_1)} = 64H$.
  Phase conventions differ between published coefficient tables, so check the sign of one
  parameter against a known splitting before converting a whole parameter set.
- **Classical $D_t$.** Some papers multiply a differently normalized quartic operator by their
  $D_t$. Convert by matching one splitting: in this model the $E$ level of $J = 2$ lies $6D_t$
  above the $F_2$ level, and the $J = 3$ levels $A_2$, $F_2$, $F_1$ lie at $-36D_t$, $-6D_t$, $+18D_t$
  relative to their centre.

## Level labels

A level is written `J C n`, for example `5 F1 2`, with ` (F2)` added in the $F_2$ vibrational state.
$C$ is the species $A_1, A_2, E, F_1$ or $F_2$, and $n$ numbers the levels of one $J$ and species
from the lowest, starting at 1. In tables and project files the quantum numbers are

| Column | Meaning |
|---|---|
| J | Total angular momentum |
| C | Species: 0 = $A_1$, 1 = $A_2$, 2 = $E$, 3 = $F_1$, 4 = $F_2$ |
| n | Rank by energy within $(J, C)$ |
| v | 0 for the ground state, 1 for the $F_2$ state |

**Degenerate components.** An $E$ level has two components and an $F$ level three, all with the same
energy. The model keeps one component of each level; a level `J C n` stands for all of them. Its
intensity and its share of the partition function include the other components through the nuclear
spin weight, as described below.

## Selection rules and intensities

The space-fixed dipole moment has species $A_2$ in $T_d(M)$. Lines therefore connect

$$
A_1 \leftrightarrow A_2, \qquad E \leftrightarrow E, \qquad F_1 \leftrightarrow F_2, \qquad \Delta J = 0, \pm 1 .
$$

Two dipole constants of the band are used. Both are in debye.

| Dipole | Drives | Operator |
|---|---|---|
| $\mu_b$ | The $F_2$ fundamental | $\mu_Z = \mu_b \sum_a \lambda_{Za}\, q_a$, where $\mu_b = \langle v{=}1, z|\mu_z|0\rangle$ is the moment of one component |
| $\mu_a$ | The pure rotational spectrum within one vibrational state | $\mu_Z = \theta \sum_a \lambda_{Za}\,\{J_b, J_c\}$, with $\theta = \mu_a$ and $a, b, c$ cyclic |

$\lambda_{Za}$ are the direction cosines. The strengths are computed from their matrix elements
in the symmetry-adapted bases; no Hönl–London table is used. Transitions within the $F_2$ state
(hot bands) are not included.

**Branch strengths.** At lowest order ($R$ conserved, so $R(J'')$ reaches $F^{+}$, $Q(J'')$ reaches
$F^{0}$ and $P(J'')$ reaches $F^{-}$), the strengths of all lines from the ground-state levels of
one $J$, summed over all their components, are

$$
S_R = \mu_b^2\,(2J+1)(2J+3), \qquad S_Q = \mu_b^2\,(2J+1)^2, \qquad S_P = \mu_b^2\,(2J+1)(2J-1) .
$$

Their sum, $3\mu_b^2(2J+1)^2$, holds whatever the tensor terms. The positions are

$$
\begin{aligned}
R(J) &= \tilde\nu_0 + 2B(1-\zeta)(J+1), \\
Q(J) &= \tilde\nu_0, \\
P(J) &= \tilde\nu_0 - 2B(1-\zeta)\,J,
\end{aligned}
\qquad \tilde\nu_0 = \nu_0 - 2B\zeta ,
$$

when $B$ is the same in both states. The line spacing is $2B(1-\zeta)$: 9.905 cm⁻¹ for CH₄ $\nu_3$
($\zeta_3 \approx 0.055$) and 5.817 cm⁻¹ for $\nu_4$ ($\zeta_4 \approx 0.445$). The sum rule
$\zeta_3 + \zeta_4 = \frac{1}{2}$ holds for XY₄ molecules. The tensor terms split each line into the
multiplets typical of spherical-top bands.

## Nuclear-spin weights

The models have three spin classes, A ($A_1$ and $A_2$), E and F ($F_1$ and $F_2$). For XY₄ in
$T_d(M)$ both members of each pair always have the same weight. Set the weights in the
**Spin weight A**, **Spin weight E** and **Spin weight F** fields among the parameters. The weight of a class is the number of nuclear-spin states
that go with one whole level, including its degenerate components:

| Molecule | Y spin | 2I | A | E | F |
|---|---|---|---|---|---|
| ¹²CH₄, ¹³CH₄, SiH₄, CF₄ | 1/2 | 1 | 5 | 2 | 3 |
| CD₄ | 1 | 2 | 15 | 12 | 18 |
| No spin statistics | — | — | 1 | 2 | 3 |

With these weights, the partition function is $Q = \sum g_C\,(2J+1)\,e^{-E/kT}$ over the levels, and
the strength of a line is $g_{C''}$ times that of one component. The last row counts every
rotational state once. When you choose one of these models, specnu sets the weights to the CH₄
values 5 : 2 : 3. For another molecule, change them in these fields (or `params.spin_1` to
`spin_3` in Python). Do not use 1 : 1 : 1: that would count an $E$ or $F$ level as one state.

`SphericalTopF2().spin_weights_for(constants)` returns the weights (A, E, F) for the spin in the
constant **2I**. `specnu.models.tensorial.spin_weights_td(two_i)` gives all five, and
`spin_weights_oh(two_i)` gives those of an octahedral XY₆ molecule in $O$ labels (for ³²SF₆:
$A_1{:}A_2{:}E{:}F_1{:}F_2 = 2{:}10{:}8{:}6{:}6$). Both follow from the characters of the ligand
permutations, as in Bunker and Jensen.

## Octahedral molecules (XY6)

The rotations of an octahedron form the group $O$, which has the same structure as $T_d$, and $T_4$ and
$T_6$ are its invariants too. `spherical-top-oh` and `spherical-top-oh-f1u` therefore use the
Hamiltonian and the constants given above, with **F1u state** in the place of **F2 state**. The
differences are:

- **Labels.** Levels carry the $O_h$ species: `5 F1g 2` in the ground state, `5 F1u 2` in the $F_{1u}$
  state. All rotational functions are gerade, so $g$ or $u$ is the parity of the vibrational state. The
  sublevel $R$ of the $F_{1u}$ state holds the species of $D^{(R)}$ itself, not multiplied by $A_2$.
- **Selection rules.** The space-fixed dipole has species $A_{1u}$:

  $$
  C_g \leftrightarrow C_u \quad \text{with the same } C, \qquad \Delta J = 0, \pm 1 .
  $$

  The branch strengths and line positions are those of an $F_2$ band. $\mu_b$ is the transition moment
  of one component.
- **No pure rotational spectrum.** A dipole needs $g \leftrightarrow u$, so even the
  distortion-induced spectrum of XY₄ is absent. In *rotational* mode these models give no lines.
  For the same reason `spherical-top-oh` starts without lines: set $\mu_a$ for the Raman branch below, or
  choose `spherical-top-oh-f1u` for an infrared band.
- **Raman.** Between two gerade states, $\mu_a$ is the isotropic transition polarizability. It gives the
  Q branch of a totally symmetric band such as $\nu_1$ ($\Delta J = 0$, $C \leftrightarrow C$) with the
  strength $(2J+1)\mu_a^2$.
- **Spin weights.** A rotation by 90° exchanges the ligands by an odd permutation, so $A_1$ and $A_2$
  differ. There are four classes:

| Ligand spin | 2I | A1 | A2 | E | F ($F_1$ and $F_2$) |
|---|---|---|---|---|---|
| 1/2 (SF₆, UF₆, WF₆) | 1 | 2 | 10 | 8 | 6 |
| No spin statistics | — | 1 | 1 | 2 | 3 |

specnu sets the weights 2 : 10 : 8 : 6 when you choose one of these models.
`SphericalTopF1u().spin_weights_for(constants)` gives them for another ligand spin **2I**. Nuclei with
spin 0 leave only the $A_1$ levels.

The default constants are rough values for ³²SF₆: $B = 0.0911$ and $B\zeta = 0.063$ cm⁻¹. The small
default **Dt** only keeps levels of the same species apart; it is not a measured value. Heavy molecules
populate high $J$ at room temperature: check the J max warning.

```python
from specnu.session import Session

s = Session("spherical-top-oh-f1u")
s.update({"te": 948.1, "params": {"jmax": 25, "temperature": 30.0, "mu_b": 0.4}})
r = s.simulate()
q = s.line(int(r.lines.intensity.argmax()))
print(len(r.lines), q["label"], round(q["freq"], 4))
```

`tests/test_spherical_top_oh.py` derives the spin weights from the 48 operations of $O_h$ acting on the
six ligands, and compares energies and strengths with the diagonalization of the full matrices, summed
over all degenerate components.

## Interacting vibrational states (polyads)

The fundamentals, overtones and combinations of a spherical top come in groups of close levels, the
polyads: in CH₄, $\nu_4$ ($F_2$) and $\nu_2$ ($E$) form the *dyad* near 1310 to 1530 cm⁻¹. Coriolis and
Fermi interactions mix their levels, shift them, and give intensity to states that have none of
their own. `spherical-top-polyad` and `spherical-top-oh-polyad` hold up to four such states on each
side of a band and diagonalize them together.

Each state $i$ has a species **sym**$i$ (0 = $A_1$, 1 = $A_2$, 2 = $E$, 3 = $F_1$, 4 = $F_2$), a term value
**G**$i$ relative to **Te**, and the constants **B**$i$, **D**$i$, **H**$i$, **Dt**$i$, **H4t**$i$ and
**H6t**$i$ as above. $F$ states also have **Bzeta**$i$, **etaJ**$i$, **T_E**$i$ and **T_F**$i$ with the
meaning they have in `spherical-top-f2`. An $E$ state has

$$
T_E \sum_{s} S_s^{(E)} J_s^{(E)} + T_3\, S^{(A_2)}\, Q_{xyz} ,
$$

a second-order and a third-order splitting. Constants that do not apply to the species have no effect.

Two states $i < j$ interact through

$$
\langle i|H|j\rangle = (W + W_J X)\,\delta_{ij}^{\text{species}}
 + X_{ij}\; i \sum_{s} V_s^{(F_1)} J_s
 + Z_E \sum_{s} V_s^{(E)} J_s^{(E)} + Z_F \sum_{s} V_s^{(F_2)} J_s^{(F_2)} .
$$

| Constant | Interaction | Acts between |
|---|---|---|
| W, WJ | Fermi (anharmonic) | States of the same species |
| X | First-order Coriolis | $E$–$F_1$, $E$–$F_2$, $F$–$F$, $A_1$–$F_1$, $A_2$–$F_2$ |
| ZE | Second order, rank 2, species $E$ | $A$–$E$, $E$–$E$, $F$–$F$ |
| ZF | Second order, rank 2, species $F_2$ | $A_1$–$F_2$, $A_2$–$F_1$, $E$–$F$, $F$–$F$ |

The names end in the numbers of the two states, for example **X12**. The rotational operators are
$J_s^{(F_2)} = (J_y J_z + J_z J_y)/\sqrt{2}$ and its cyclic versions, and
$J_s^{(E)} = (2J_z^2 - J_x^2 - J_y^2)/\sqrt{6}$, $(J_x^2 - J_y^2)/\sqrt{2}$. $Q_{xyz}$ is the
symmetrized product $J_x J_y J_z$. $V_s^{(C)}$ is the vibrational operator $|i\rangle\langle j|$ coupled
to component $s$ of species $C$, normalized so that its squared elements add up to 1. For a pair
$E$–$F_2$ the largest element of $V_z^{(F_1)}$ is therefore 1, and in the harmonic approximation two
fundamentals have $|X_{ij}| = 2B\,|\zeta_{ij}|\,\Omega$ with
$\Omega = \frac{1}{2}\left(\sqrt{\omega_i/\omega_j} + \sqrt{\omega_j/\omega_i}\right)$, where
$\zeta_{ij}$ is the Coriolis constant between the component of $E$ and the $z$ component of $F_2$ that
$J_z$ connects. The sign of an interaction constant is the relative phase of two states. Reversing it
changes no energy, unless three states interact in a ring.

**Labels.** A level is `J C n [state]`, for example `6 F1 3 [2]`: $n$ numbers the levels of one $J$ and
species by energy over all states, and the state is the one with the largest share. Each state is
given as many levels as it has without the interactions. `shares(levels)` returns the shares. In a fit
the levels are followed by their eigenvectors.

**Intensities.** The lower side of the band holds one state, normally the ground state. Each upper state
has its own transition moment, $\mu_b$ for state 1 and **m2**, **m3**, **m4** for the others, in debye.
The amplitudes of all states add, with their signs. Only states with the species of the dipole ($F_2$ in
$T_d$, $F_{1u}$ in $O_h$) have a moment from the ground state: $\nu_2$ of CH₄ gets its whole intensity
through **X12**.

**Parity in $O_h$.** Gerade and ungerade states never interact, so all states on one side of a band
have the same parity. The dipole joins a gerade and an ungerade side, with the same $C$.

The model starts with a dyad that resembles CH₄; **X12** is an illustrative value.

```python
import numpy as np
from specnu.session import Session

s = Session("spherical-top-polyad")
s.update({"te": 1310.8, "params": {"jmax": 12, "temperature": 200.0, "mu_b": 0.05}})
r = s.simulate()
nu2 = r.upper.qn[r.lines.upper, 3] == 2
print(f"{nu2.sum()} lines of nu2 carry {r.lines.intensity[nu2].sum() / r.lines.intensity.sum():.1%}")
```

A larger polyad needs a version of the model with more states, up to nine. This one fits the pentad of
CH₄ ($\nu_1$; $\nu_3$; $2\nu_2$: $A_1 + E$; $\nu_2 + \nu_4$: $F_1 + F_2$; $2\nu_4$: $A_1 + E + F_2$):

```python
from specnu import register_model
from specnu.models.spherical_polyad import SphericalTopPolyad

register_model(SphericalTopPolyad(9, "ch4-pentad"))
s = Session("ch4-pentad")
```

`tests/test_spherical_polyad.py` checks the coupling operators against the character table and the 24
rotations; the energies against the full matrices without symmetry, where every $E$ level appears
twice and every $F$ level three times to $10^{-10}$ cm⁻¹; states without interactions against
`spherical-top-f2` and `spherical-top-oh-f1u`; an $E$ and an $F_2$ state that together form an angular
momentum $L = 2$ against the closed form of $\mathbf{J}\cdot\mathbf{L}$; and the strengths, including
the interference of two moments, against sums over all degenerate components.

## Less symmetric relatives: C3v, C4v, C2v, D2h

The XTDS program suite treats molecules that are close to a spherical top, or derived from one, with
separate packages that use tensor operators of the cubic group. specnu has no separate models for
them. Its symmetric-top and asymmetric-top models describe the same molecules in the usual
constants:

| XTDS package | Molecules | Use in specnu | What agrees | What is missing |
|---|---|---|---|---|
| STDS, TTDS ($T_d$) | CH₄, SiH₄, CF₄ | `spherical-top`, `spherical-top-f2`, `spherical-top-polyad` | The same operators to the orders given on this page, with [other normalizations](#other-conventions) | Higher orders, hot bands between polyads, Raman and Stark spectra |
| HTDS ($O_h$) | SF₆, UF₆ | `spherical-top-oh`, `spherical-top-oh-f1u`, `spherical-top-oh-polyad` | As for $T_d$ | As for $T_d$ |
| C3vTDS | CH₃D, CH₃F, CH₃Cl | `symmetric-top`, `symmetric-top-polyad` | All terms diagonal in $k$, Fermi, $x$–$y$ Coriolis and $\ell$-type interactions | Operators with $\Delta k = \pm 3$, which a tetrahedral expansion contains |
| C3vsTDS | The same with half-integer $J$ | `symmetric-top-e` | $^2E$ and $^2A_1$ states with spin–orbit, Coriolis and Jahn–Teller terms | It is a different parametrization, not the same model |
| C4vTDS | SF₅Cl, WF₅Cl | `symmetric-top`; `asymmetric-top-s` with $B = C$ for the $\Delta k = \pm 4$ terms $d_2$, $h_2$ | Non-degenerate states: exact to fourth order, and the rank-4 sextic terms | Degenerate ($E$) states with $d_2$; $T_6$ |
| C2vTDS | SO₂F₂, CH₂D₂, CH₂Cl₂ | `asymmetric-top`, `asymmetric-top-s`, `asymmetric-top-polyad` | The levels of an isolated state to the same order, in Watson's constants | A one-to-one relation of the constants: a reduction removes combinations that the tensor form keeps |
| D2hTDS | C₂H₄ | `asymmetric-top`, `asymmetric-top-s`, `asymmetric-top-polyad` | As for C₂ᵥ, in the $I^r$ representation | Representations $II^r$ and $III^r$, the polarizability part of the Stark effect |

Set the nuclear-spin weights through the spin classes of the symmetric-top and asymmetric-top models.

**Tetrahedral constants in a Watson S reduction.** With the $a$ axis along a fourfold axis of the cube,

$$
T_4 = \tfrac{1}{20}\left[35 J_z^4 - 30 X J_z^2 + 25 J_z^2 + 3X^2 - 6X\right] + \tfrac{1}{8}\left(J_+^4 + J_-^4\right) .
$$

So a spherical top with $B$, $D$, $D_t$, $H$ and $H_{4t}$ has exactly the levels of `asymmetric-top-s` with

| S-reduced constant | Value | S-reduced constant | Value |
|---|---|---|---|
| $B = C$ | $B - \frac{3}{10} D_t$ | $d_2$ | $\frac{1}{8} D_t$ |
| $A$ | $B + \frac{19}{20} D_t$ | $H_J$ | $H + \frac{3}{20} H_{4t}$ |
| $D_J$ | $D - \frac{3}{20} D_t + \frac{3}{10} H_{4t}$ | $H_{JK}$ | $-\frac{3}{2} H_{4t}$ |
| $D_{JK}$ | $\frac{3}{2} D_t - \frac{5}{4} H_{4t}$ | $H_{KJ}$ | $\frac{7}{4} H_{4t}$ |
| $D_K$ | $-\frac{7}{4} D_t$ | $h_2$ | $\frac{1}{8} H_{4t}$ |

If $x$ and $y$ lie along twofold axes instead, as in XY₂Z₂ molecules, $d_2$ and $h_2$ change sign. The
part of a measured set $D_{JK}, D_K, d_2$ of a quasi-spherical top that follows the ratio
$12 : -14 : 1$ is its $D_t$. $H_{6t}$ has no S-reduced counterpart. In the A reduction there is no
$\Delta K = 4$ term, and the reduction fails for a spherical top.

**Along a threefold axis**, as in XY₃Z, the terms of $D_t T_4$ that are diagonal in $k$ are those of a
symmetric top with

$$
D_J = \tfrac{1}{10} D_t, \quad D_{JK} = -D_t, \quad D_K = \tfrac{7}{6} D_t, \quad
\Delta B = \tfrac{1}{5} D_t, \quad \Delta(A - B) = -\tfrac{5}{6} D_t ,
$$

and the rest is $\frac{\sqrt 2}{6} D_t\,[J_z, J_+^3 + J_-^3]_+$ up to a phase, which `symmetric-top`
leaves out. Its effect is of second order, $D_t^2/(A - B)$, and grows without limit as the top becomes
spherical.

```python
from specnu.models.spherical_top import s_reduced_constants, trigonal_constants

print(s_reduced_constants(B=5.2410, D=1.11e-4, Dt=4.4e-6))
print(trigonal_constants(4.4e-6))
```

`tests/test_spherical_relations.py` verifies both relations on the levels up to $J = 12$.

## Examples in Python

Levels of the ground state of CH₄ with a quartic tensor term:

```python
import numpy as np
from specnu.models.spherical_top import SphericalTopGround

m = SphericalTopGround()
c = np.array([5.2410, 1.11e-4, 0.0, 4.4e-6, 0.0, 0.0, 1])   # B, D, H, Dt, H4t, H6t, 2I
levels = m.levels(c, jmax=10)
for qn, e in zip(levels.qn[:8], levels.energy[:8]):
    print(m.format_qn(qn), round(e, 6))
```

A $\nu_3$-like band in a session:

```python
from specnu.session import Session

s = Session("spherical-top-f2")
s.update({"te": 3019.5,
          "constants": {"excited": {"B": 5.19, "Bzeta": 0.29, "T_E": 0.02}},
          "params": {"jmax": 20, "temperature": 296.0, "mu_b": 0.05,
                     "spin_1": 5, "spin_2": 2, "spin_3": 3}})
result = s.simulate()
print(len(result.lines), "lines")
```

The pure rotational spectrum of the ground state uses the rotational mode and $\mu_a$:

```python
s = Session("spherical-top-f2")
s.update({"mode": "rotational", "constants": {"ground": {"Dt": 4.4e-6}},
          "params": {"jmax": 15, "temperature": 150.0, "mu_a": 2e-5}})
```

## Limitations

- The polyad models have the operators listed above and no others: the couplings go to second order
  in $J$, and the state constants are not tied between polyads (a global analysis of several polyads
  carries the constants of the lower ones over to the higher ones).
- No hot bands between two polyads. No transitions within the $F_2$ state, no Raman or Stark spectra, and only the lowest-order
  dipole operators.
- Tensor terms up to sixth order in the ground state, and the rank-2 vibration–rotation terms in
  the $F_2$ state. Further operators can be added to `_full_ops` in
  `specnu/models/spherical_top.py`: each one is a matrix in the product basis.
- The numbering $n$ follows the energy. If two levels of the same $J$ and species come close, the
  labels follow the order of the energies, not the character of the wavefunctions.
- The first calculation up to $J = 60$ takes about 0.5 s for the ground state and 1.5 s for the
  $F_2$ state; later ones reuse the symmetry-adapted bases.

## How the models are checked

`tests/test_spherical_top.py` checks:

- the character table, the representations and the content of $D^{(J)}$ against the character
  formula for $J = 0$ to 12;
- that $O_4$, $O_6$ and the $F_2$-state operators commute with all 24 group elements, the
  eigenvalues of $O_4$ and $O_6$ per species against exact values, and their zero traces;
- the scalar limit $E = BX - DX^2$ with the degeneracy $2J+1$, and the ground-state values
  $E(J{=}1) \approx 10.4816$ and $E(J{=}2) \approx 31.442$ cm⁻¹ for CH₄;
- repeated species against direct diagonalization of the full $(2J+1)$ matrix;
- the $F_2$-state energies, sublevel species and branch positions against the closed forms above,
  and the branch strengths and their sum rule;
- that one component per level gives the same strengths as the sum over all components divided by
  $d_C$, including tensor terms, and that the dipole has no matrix elements outside $C \otimes A_2$;
- the spin weights 5:2:3, 15:12:18 and 2:10:8:6:6, and $Q$ at 296 K against the classical limit
  $\frac{16}{12}\sqrt{\pi}\,(kT/B)^{3/2}$ to 3 %;
- derivatives against finite differences, the batch matrices, and a fit that recovers the constants
  of a synthetic band.

## References

- J.-P. Champion, M. Loëte, G. Pierre, "Spherical top spectra", in *Spectroscopy of the Earth's
  Atmosphere and Interstellar Medium*, K. N. Rao and A. Weber (eds.), Academic Press (1992) 339–422.
- J. Moret-Bailly, *Cah. Phys.* 15 (1961) 237; *J. Mol. Spectrosc.* 15 (1965) 344.
- K. T. Hecht, *J. Mol. Spectrosc.* 5 (1960) 355 and 390.
- H. A. Jahn, *Proc. R. Soc. A* 168 (1938) 469.
- V. Boudon et al., "Symmetry-adapted tensorial formalism to model rovibrational and rovibronic
  spectra of molecules pertaining to various point groups", *J. Mol. Spectrosc.* 228 (2004) 620–634.
- P. R. Bunker, P. Jensen, *Molecular Symmetry and Spectroscopy*, 2nd ed., NRC Research Press (1998).
- G. Herzberg, *Infrared and Raman Spectra of Polyatomic Molecules*, Van Nostrand (1945).
- K. R. Lea, M. J. M. Leask, W. P. Wolf, *J. Phys. Chem. Solids* 23 (1962) 1381;
  M. T. Hutchings, *Solid State Phys.* 16 (1964) 227.
