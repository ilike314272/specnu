# Spherical tops

Models for tetrahedral molecules of type XY₄, such as CH₄, SiH₄, GeH₄, CF₄ and CD₄. They compute the
ground-state rotational levels, the levels of a triply degenerate ($F_2$) fundamental such as
$\nu_3$ or $\nu_4$, the infrared band between the two, and the weak pure rotational spectrum that
centrifugal distortion induces in the ground state.

| Model | Name in Python | Use it for |
|---|---|---|
| Spherical top (Td), ground state | `spherical-top` | Ground-state levels and the pure rotational spectrum |
| Spherical top (Td), ground state and F2 fundamental | `spherical-top-f2` | An $F_2$ fundamental band, for example CH₄ $\nu_3$ near 3019 cm⁻¹ or $\nu_4$ near 1311 cm⁻¹ |

In Python the classes are `SphericalTopGround` and `SphericalTopF2` in
`specnu.models.spherical_top`. The group theory they rest on is in `specnu.models.tensorial`.

## When to use them

Use these models for a molecule whose three moments of inertia are equal and whose point group is
$T_d$. A symmetric-top or asymmetric-top model cannot describe such a molecule: its levels are
classified by the species of the tetrahedral group, not by $K$, and the small splittings of each
$J$ manifold come from tensor terms that have no counterpart in those models.

Each band uses one vibrational state in the lower level and one in the upper level. The default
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

- One vibrational state per band. Polyads (the dyad, pentad and higher polyads of CH₄) and the
  interactions between their levels are not modelled.
- No transitions within the $F_2$ state, no Raman or Stark spectra, and only the lowest-order
  dipole operators.
- Tensor terms up to sixth order in the ground state, and the rank-2 vibration–rotation terms in
  the $F_2$ state. Further operators can be added to `_full_ops` in
  `specnu/models/spherical_top.py`: each one is a matrix in the product basis.
- No octahedral (XY₆) model yet; only its spin weights are available.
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
