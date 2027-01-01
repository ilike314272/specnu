# Molecule types: hyperfine structure, fields, Raman and polyads

This page describes the models that extend the classic models of the [Models overview](models.md):
hyperfine structure of closed and open shells, molecules in static fields, Raman and magnetic dipole
spectra, interacting vibrational and electronic states, and atoms.

| Model id | Python class | Use it for |
|---|---|---|
| `asymmetric-top-hyperfine` | `HyperfineTop` | Resolved hyperfine structure of up to three nuclei in an asymmetric (or symmetric) top |
| `linear-hyperfine` | `HyperfineLinear` | The same for a closed-shell linear molecule |
| `asymmetric-top-field` | `StarkZeemanTop` | An asymmetric or symmetric top in a static electric or magnetic field, resolved by $M$ |
| `linear-field` | `StarkZeemanLinear` | A singlet linear molecule ($\Sigma^+$, $\Pi$, $\Delta$) in a field |
| `linear-doublet-field` | `StarkZeemanDoublet` | A $^2\Sigma$ linear molecule in a magnetic or electric field |
| `linear-raman`, `symmetric-top-raman`, `asymmetric-top-raman` | `RamanLinear`, `RamanSymmetricTop`, `RamanAsymmetricTop` | Rotational and vibrational Raman spectra, two-photon transitions |
| `linear-polyad` | `LinearPolyad` | Rovibrational bands of linear molecules with Fermi and Coriolis resonances, $\ell$-type doubling and Herman–Wallis factors |
| `symmetric-top-polyad` | `SymmetricTopPolyad` | Rovibrational bands of symmetric tops with interacting A and E vibrational states |
| `asymmetric-top-polyad` | `AsymmetricPolyad` | Up to three vibrational states of an asymmetric top with Fermi and $a$-, $b$-, $c$-type Coriolis interactions |
| `linear-hyperfine-open` | `LinearOpenHyperfine` | Hyperfine structure of one nucleus in a linear radical or multiplet of any $S$ and $\Lambda$ |
| `linear-coupled` | `LinearCoupled` | Two or three electronic states of a linear molecule with spin–orbit, $L$-uncoupling and homogeneous interactions |
| `asymmetric-top-radical-hyperfine` | `RadicalHyperfine` | Hyperfine structure of one nucleus in an asymmetric-top radical (doublet, triplet, …) |
| `linear-multiplet-m1` | `LinearMagneticDipole` | Magnetic dipole spectra of linear molecules with spin, such as O₂ |
| `atom`, `atom-field` | `Atom`, `AtomField` | Fine and hyperfine structure of atoms, without and with a magnetic field |

All of them follow the same rules as the other models: energies are in the units of the
constants, the Hamiltonian is linear in the energy constants (so the least-squares fit and the
whole-spectrum fit work unchanged), and each one has been checked against an independent
calculation, listed under *Validation* in each section. The source files are
[`models/hyperfine.py`](../models/hyperfine.py), [`models/fields.py`](../models/fields.py),
[`models/raman.py`](../models/raman.py), [`models/rovib_bands.py`](../models/rovib_bands.py),
[`models/asymmetric_polyad.py`](../models/asymmetric_polyad.py), [`models/linear_open.py`](../models/linear_open.py),
[`models/linear_coupled.py`](../models/linear_coupled.py), [`models/radical_hyperfine.py`](../models/radical_hyperfine.py),
[`models/magnetic_dipole.py`](../models/magnetic_dipole.py) and [`models/atoms.py`](../models/atoms.py);
the angular-momentum coefficients they share are in [`models/angular.py`](../models/angular.py).

The Python examples on this page call the models directly, without a `Session`. In the app, choose
the model in the **Model** menu as usual.

## Hyperfine structure of several nuclei

### What it is

Nuclei with a spin $I \ge 1$ have an electric quadrupole moment that couples to the electric field
gradient of the molecule; every nucleus with a spin also couples to the rotation through its
magnetic moment (nuclear spin–rotation), and pairs of nuclei couple to each other. Each rotational
level then splits into hyperfine components labelled by $F$. These models handle up to three
nuclei, in any combination of spins.

### Coupling scheme and Hamiltonian

The nuclei are coupled one after the other:

$$\mathbf{F}_1 = \mathbf{J} + \mathbf{I}_1, \qquad \mathbf{F}_2 = \mathbf{F}_1 + \mathbf{I}_2, \qquad \mathbf{F} = \mathbf{F}_2 + \mathbf{I}_3 .$$

Put the nucleus with the largest coupling first: the order changes only the labels, not the
energies, because the whole matrix of each $F$ is diagonalised. The Hamiltonian is

$$H = H_\text{rot} + \sum_n \left[ H_Q(n) + H_\text{SR}(n) \right] + \sum_{i<j} J_{ij}\,\mathbf{I}_i\cdot\mathbf{I}_j ,$$

where $H_\text{rot}$ is the Watson A-reduced Hamiltonian of the asymmetric top (or
$BJ(J+1) - DJ^2(J+1)^2 + HJ^3(J+1)^3$ for a linear molecule),

$$H_Q(n) = \mathbf{T}^2(\nabla E_n)\cdot\mathbf{T}^2(Q_n), \qquad H_\text{SR}(n) = \sum_{g=a,b,c} C_{gg}(n)\, I_{n,g} J_g .$$

The matrix elements in the coupled basis $|J\tau; F_1 F_2 F\rangle$ follow from the reduced matrix
elements of each operator and the standard recoupling formulas (Zare, eqs. 5.72–5.74), for
example

$$\langle j_1' j_2; J|\mathbf{T}^k(1)\cdot\mathbf{U}^k(2)|j_1 j_2; J\rangle = (-1)^{j_1+j_2+J} \begin{Bmatrix} J & j_2 & j_1' \\ k & j_1 & j_2 \end{Bmatrix} \langle j_1'\|T^k\|j_1\rangle \langle j_2\|U^k\|j_2\rangle ,$$

applied level by level through $F_1$, $F_2$ and $F$. The quadrupole operator also connects $J$ with
$J\pm1$ and $J\pm2$; these elements are included. A first-order variant that keeps only the
elements within each $J$ is available in Python as `HyperfineTop(cross_j=False)` (model name
`asymmetric-top-hyperfine-first-order`); for one nucleus it gives exactly the
`asymmetric-top-quadrupole` model.

For one nucleus and within one $J$ of a symmetric top the quadrupole energy is the familiar

$$E_Q = \chi_{aa} \left[ \frac{3K^2}{J(J+1)} - 1 \right] \frac{\frac{3}{4} C(C+1) - I(I+1)J(J+1)}{2I(2I-1)(2J-1)(2J+3)}, \qquad C = F(F+1) - I(I+1) - J(J+1).$$

### Constants

Asymmetric top (`asymmetric-top-hyperfine`): the 15 rotational constants of the asymmetric top
($A$, $B$, $C$, quartic and sextic distortion), then for each nucleus $n = 1, 2, 3$:

| Constant | Meaning |
|---|---|
| `2I_n` | Twice the spin of nucleus $n$ (2 for ¹⁴N, 3 for ³⁵Cl, 1 for ¹H); 0 if there is no such nucleus. A whole number, never fitted |
| `chi_aa_n` | Quadrupole coupling $\chi_{aa} = eQq_{aa}$ (energy units) |
| `chi_bb-cc_n` | $\chi_{bb} - \chi_{cc}$ |
| `chi_ab_n` | Off-diagonal quadrupole coupling $\chi_{ab}$ |
| `C_aa_n`, `C_bb_n`, `C_cc_n` | Nuclear spin–rotation tensor |

and the scalar spin–spin couplings `J12`, `J13`, `J23`. Nuclei must be given in order: a nucleus
with spin 0 cannot come before one with a spin. A nucleus with $I = 1/2$ has no quadrupole
moment, so its $\chi$ constants have no effect.

Linear molecule (`linear-hyperfine`): `B`, `D`, `H`, and for each nucleus `2I_n`, `eQq_n` and
`C_n` (spin–rotation $C_I\,\mathbf{I}\cdot\mathbf{J}$), then `J12`, `J13`, `J23`.

### Levels and labels

Levels are labelled $J$, $K_a$, $K_c$, $2F_1$, $2F_2$, $2F$ (the doubled values are whole numbers).
With fewer than three nuclei the unused columns repeat $F$. The labels come from the largest
overlap with the states without hyperfine structure, one label per level. `Levels.J` holds $F$, so
the partition function counts $2F+1$ states per level and the band keeps its total intensity.
Blocks are one per $F$ and per parity of $K_c$; all terms, $\chi_{ab}$ included, keep that parity.

### Selection rules and intensities

$\Delta F = 0, \pm1$ (not $0 \leftrightarrow 0$) with the rotational selection rules of the
$a$-, $b$- and $c$-type dipole. The strength is $|\langle \text{upper}\|\mu\|\text{lower}\rangle|^2$
with the reduced matrix element carried through the coupling levels, so mixing of $J$ or $F_1$
makes components interfere correctly. The components of one rotational line add up to
$(2I_1+1)(2I_2+1)(2I_3+1)$ times its strength without hyperfine structure.

### Example

```python
import numpy as np
from specnu.core.simulate import line_list
from specnu.models.hyperfine import HyperfineTop

model = HyperfineTop()
names = [c.name for c in model.constants]
c = np.array([k.default for k in model.constants], float)
values = {"A": 0.6, "B": 0.15, "C": 0.12,                       # cm-1
          "2I_1": 2, "chi_aa_1": -1.3e-4, "chi_bb-cc_1": -0.2e-4,   # 14N
          "2I_2": 3, "chi_aa_2": 2.5e-3, "chi_bb-cc_2": 0.8e-3}     # 35Cl
for name, value in values.items():
    c[names.index(name)] = value
levels = model.levels(c, 6)
lines = line_list(model, levels, levels, origin=0.0, temperature=5.0, dipole=(1.0, 0.0, 0.0),
                  units="cm-1", cutoff=1e-3)
print(len(levels), "levels,", len(lines), "lines")
print(model.format_qn(levels.qn[0]))
```

### Validation

- A brute-force calculation in the uncoupled, $M$-resolved basis
  $|J K M_J\rangle|I_1 m_1\rangle|I_2 m_2\rangle$, with every operator written out in the lab frame,
  gives the same eigenvalues for two nuclei with quadrupole ($\chi_{ab}$ included), anisotropic
  spin–rotation and spin–spin coupling, with and without the elements between different $J$.
- With one nucleus and `cross_j=False`, the levels, labels and line list equal those of
  `asymmetric-top-quadrupole`.
- The linear-molecule quadrupole energies follow $-eQq\,Y(J,I,F)$; isotropic spin–rotation gives
  $\frac{1}{2} C[F(F+1) - I(I+1) - J(J+1)]$.
- Without couplings every rotational level has total degeneracy $(2J+1)\prod(2I_n+1)$; the
  hyperfine strengths obey the sum rules above; derivatives match central differences.

### Limitations

- Nuclear spin–rotation is kept within each $J$ (its $\Delta J = \pm1$ elements are negligible in
  practice). The tensor (dipolar) spin–spin coupling, $\chi_{ac}$ and $\chi_{bc}$ (which make the
  matrix complex) and open-shell hyperfine terms (Fermi contact, dipolar) are not included.
- Identical nuclei are coupled sequentially, not first to a total spin $I_{12}$, so the
  permutation symmetry is not used to label levels.
- Levels near $J_\text{max}$ miss the couplings to $J_\text{max}+1$ and $J_\text{max}+2$; set
  $J_\text{max}$ two above the highest $J$ of interest.

## Stark and Zeeman effects

### What it is

In a static field along the space-fixed $Z$ axis, $M$ (the projection of the total angular
momentum on $Z$) stays a good quantum number but $J$ does not. These models solve one block per
$M$ that contains every $J$ from $|M|$ to $J_\text{max}$, with the field terms written out between
all of them. They give both the low-field (first- and second-order) limits and the strong-field
behaviour, such as the Paschen–Back regime of a $^2\Sigma$ molecule.

### Hamiltonian

$$H_S = -\mathbf{E}\cdot\mathbf{\mu} = -\sum_g (\mu_g E)\,\phi_{Zg}, \qquad H_Z = -\mu_N B \sum_g g_{gg}\,\frac{1}{2}\left(\phi_{Zg} J_g + J_g \phi_{Zg}\right)$$

for a closed-shell molecule, where $\phi_{Zg}$ is the direction cosine between $Z$ and the
molecular axis $g$. With wavefunctions $D^{J*}_{MK}$,

$$\langle J' K' M|\phi_{Zg}|J K M\rangle = \langle J' K'\|\phi_g\|J K\rangle\, \frac{\langle J M; 1\,0|J' M\rangle}{\sqrt{2J'+1}} .$$

The linear singlet model adds the orbital term $g_L\mu_B B\,L_Z$ for $\Lambda > 0$, and the
$^2\Sigma$ model uses the basis $|N M_N\rangle|S M_S\rangle$ with

$$H = BN^2 - DN^4 + \gamma\,\mathbf{N}\cdot\mathbf{S} + g_S\mu_B B\,S_Z - g_r\mu_N B\,N_Z - \mu E\,\phi_{Zz} .$$

### Field strength as a constant

The field enters only through the products $\mu_g E$ and $g\mu B$, which are the constants of the
models, in energy units. This keeps $H$ linear in the constants, so a fit can determine $\mu E$
(and hence $\mu$ at a known field). The helper functions convert:

$$\mu E\,[\text{MHz}] = 0.503412\,\mu\,[\text{D}]\; E\,[\text{V/cm}], \qquad \mu_N B/h = 7.6226\ \text{MHz/T}, \qquad \mu_B B/h = 13996.2\ \text{MHz/T}.$$

```python
from specnu.models.fields import stark_energy, zeeman_energy

print(stark_energy(0.71519, 1000.0, "MHz"))         # OCS at 1 kV/cm
print(zeeman_energy(2.0023, 0.1, "cm-1", "bohr"))   # electron spin at 0.1 T
```

### Constants

| Model | Constants |
|---|---|
| `asymmetric-top-field` | 15 rotational constants; `muE_a`, `muE_b` (Stark energies $\mu_a E$, $\mu_b E$); `gB_aa`, `gB_bb`, `gB_cc` (rotational Zeeman energies $g_{gg}\mu_N B$); `polarisation` |
| `linear-field` | `Lambda` (0, 1 or 2); `B`, `D`, `H`; `q`, `qD` ($\Lambda$ doubling, $e$ and $f$ split by $qJ(J+1) + q_DJ^2(J+1)^2$); `muE`; `gB_r` ($g_r\mu_N B$); `gB_L` ($g_L\mu_B B$); `polarisation` |
| `linear-doublet-field` | `B`, `D`, `gamma`; `muE`; `gB_S` ($g_S\mu_B B$, $g_S = 2.0023$); `gB_N` ($g_r\mu_N B$); `polarisation` |

`polarisation` selects the radiation: 0 parallel to the static field ($\pi$, $\Delta M = 0$),
1 perpendicular ($\sigma$, $\Delta M = \pm1$), 2 both.

### Levels, labels and intensities

Levels are labelled $J, K_a, K_c, M$ (asymmetric top), $J$, $e/f$, $M$ (linear) or $N, 2J, 2M$
($^2\Sigma$), from the largest overlap with the field-free states. Every level is a single $M$
state, so `Levels.J` is 0 and the partition function counts each $M$ state once — the same total
as the field-free model. The strengths are scaled by 3 ($\pi$) and $3/2$ ($\sigma$) so that the $M$
components of a line add up to its field-free strength for every polarisation.

For a symmetric top the first-order Stark shift is

$$\Delta E = -\frac{\mu E\,K M}{J(J+1)},$$

and for a linear molecule the second-order shift is

$$\Delta E = \frac{(\mu E)^2}{2B}\,\frac{J(J+1) - 3M^2}{J(J+1)(2J-1)(2J+3)} \quad (J>0), \qquad \Delta E = -\frac{(\mu E)^2}{6B} \quad (J=0).$$

### Example

```python
import numpy as np
from specnu.models.fields import StarkZeemanLinear, stark_energy

model = StarkZeemanLinear()
names = [c.name for c in model.constants]
c = np.array([k.default for k in model.constants], float)
c[names.index("B")] = 6081.49                           # OCS, MHz
c[names.index("muE")] = stark_energy(0.71519, 2000.0)   # 2 kV/cm
levels = model.levels(c, 8)
for qn, e in zip(levels.qn[:4], levels.energy[:4]):
    print(model.format_qn(qn), round(e, 4))
```

### Validation

- Zero field reproduces the field-free models (`asymmetric-top`, `linear-singlet`,
  `linear-doublet`): every level $(2J+1)$ times, and the merged line list with the same intensities,
  for each polarisation.
- Low-field Stark shifts agree with the two formulas above; an isotropic $g$ tensor gives exactly
  $-g\mu_N BM$ for any asymmetric top; an anisotropic one gives
  $-\mu_N BM\sum_g g_{gg}\langle J_g^2\rangle/[J(J+1)]$ at low field.
- The $^2\Sigma$ model gives $g_J = g_S[J(J+1) - N(N+1) + \frac{3}{4}]/[2J(J+1)]$ at low field and the
  Paschen–Back limit at high field.

### Limitations

- Only $\mu_a$ and $\mu_b$ Stark terms (a $\mu_c$ component would make the matrix complex);
  choose the axes so that the dipole lies in the $ab$ plane.
- No electron-spin Zeeman effect for non-linear molecules and no nuclear hyperfine structure in a
  field.
- `Levels.J` is 0 for these models, and the rotational $J$ is kept in `Levels.rotation`. The
  line widths that grow with $J'$ and the check that $J_\text{max}$ is high enough use it. Levels
  near $J_\text{max}$ miss the mixing with $J_\text{max}+1$.
- The compiled line-list kernel does not handle $M$-resolved levels, so these models use the numpy
  code, which is slower for a large $J_\text{max}$.

## Raman and two-photon transitions

### What it is

In a Raman transition, and in a two-photon transition, the transition operator is the
polarisability tensor instead of the dipole moment. It has an isotropic (rank 0) part, which gives
only $\Delta J = 0$, and an anisotropic (rank 2) part, which gives $\Delta J = 0, \pm1, \pm2$: the
$O$, $P$, $Q$, $R$ and $S$ branches.

### Transition operator

In the molecule-fixed frame ($z = a$, $x = b$, $y = c$):

$$\alpha^{(0)} = -\sqrt{3}\,\bar\alpha, \qquad \alpha^{(2)}_0 = \sqrt{\frac{2}{3}}\,\gamma, \qquad \alpha^{(2)}_{\pm2} = \frac{1}{2}\,\delta,$$

with $\bar\alpha = (\alpha_{aa}+\alpha_{bb}+\alpha_{cc})/3$, $\gamma = \alpha_{aa} - (\alpha_{bb}+\alpha_{cc})/2$
and $\delta = \alpha_{bb} - \alpha_{cc}$. For a vibrational band these are the polarisability
derivatives times the vibrational matrix element. In a band, the dipole inputs are reused:
**$\mu_a$ is $\bar\alpha$, $\mu_b$ is $\gamma$ and $\mu_c$ is $\delta$**.

With $S_k = \sum_{M,M',p}|\langle f|\alpha^{(k)}_p|i\rangle|^2$ a line scatters

$$I = P_0 S_0 + P_2 S_2 ,$$

where the factors depend on the polarisations of the two photons (the `geometry` constant):

| `geometry` | Arrangement | $P_0$ | $P_2$ |
|---|---|---|---|
| 0 | Parallel polarisations; also two-photon absorption with one linear polarisation | $1/3$ | $2/15$ |
| 1 | Perpendicular polarisations | 0 | $1/10$ |
| 2 | 90° scattering, polarised laser, no analyser | $1/3$ | $7/30$ |
| 3 | 90° scattering, unpolarised laser, no analyser | $1/6$ | $13/60$ |
| 4 | The two invariants, unweighted ($S_0 + S_2$) | 1 | 1 |

Summed over the rotational structure, geometries 0 and 1 give the classical
$(45\bar\alpha^2 + 4\gamma^2)/45$ and $3\gamma^2/45$, and the depolarisation ratio

$$\rho = \frac{3\gamma^2}{45\bar\alpha^2 + 4\gamma^2} \quad\text{(polarised laser)}, \qquad \rho_n = \frac{6\gamma^2}{45\bar\alpha^2 + 7\gamma^2} \quad\text{(unpolarised)} .$$

For a symmetric top the rank-2 strength of a line is $(2J+1)\,b_{J,K}^{J'}|\alpha^{(2)}_0|^2$ with the
Placzek–Teller coefficients, for example

$$b_{J,K}^{J+2} = \frac{3[(J+1)^2 - K^2][(J+2)^2 - K^2]}{2(J+1)(J+2)(2J+1)(2J+3)} .$$

### Constants and labels

The rotational constants and labels are those of `linear-singlet` ($B$, $D$, $H$, $\Sigma$ states
only), `symmetric-top` (A vibronic states; $B$, $A$, quartic and sextic distortion) and
`asymmetric-top`, plus `geometry`. Nuclear-spin weights work as usual; for a homonuclear linear
molecule give the weights of even and odd $J$ (for ¹⁴N₂, 6 and 3).

### Raman intensities

In the app a Raman band is drawn like an absorption band: each line is weighted by its frequency
and the population difference. The function `raman_lines` gives the Raman intensities proper,

$$I = (\tilde\nu_\text{laser} - \Delta\tilde\nu)^4\; \frac{g\,e^{-E_\text{initial}/kT}}{Q}\; (P_0S_0 + P_2S_2),$$

for both Stokes (positive shift) and anti-Stokes (negative shift) lines. The fourth power can be
switched off with `fourth_power=False`.

```python
import numpy as np
from specnu.models.raman import RamanLinear, raman_lines

model = RamanLinear()
c = np.array([1.98957, 5.76e-6, 0.0, 0])               # 14N2: B, D, H, geometry 0
levels = model.levels(c, 30)
spin = np.array([6.0, 3.0])[model.spin_class(levels)]  # even J : odd J = 2 : 1
lines = raman_lines(model, levels, levels, laser=18797.0, temperature=295.0, units="cm-1",
                    polarisability=model.dipole((0.0, 1.0, 0.0), c, c), spin=spin)
strongest = lines.freq[np.argmax(lines.intensity)]
print(len(lines), "lines; strongest at", round(strongest, 3), "cm-1")
```

### Validation

- Placzek–Teller coefficients for linear molecules and for symmetric tops ($\Delta J = 0, 1, 2$)
  against the closed formulas.
- The sums over final states: $\sum_f S_0 = 3\bar\alpha^2(2J+1)$ and
  $\sum_f S_2 = (\frac{2}{3}\gamma^2 + \frac{1}{2}\delta^2)(2J+1)$.
- The depolarisation ratios above, for linear, symmetric and asymmetric tops.
- The 2 : 1 intensity alternation of ¹⁴N₂ and the Stokes/anti-Stokes ratio
  $e^{-\Delta E/kT}[(\tilde\nu_0+\Delta)/(\tilde\nu_0-\Delta)]^4$.

### Limitations

- Degenerate (E) vibronic states of symmetric tops, the rank-1 (antisymmetric) part of the
  transition tensor and circularly polarised two-photon excitation are not included.
- In `raman_lines` the partition function counts the lower-state levels only.

## Rovibrational polyads

### What it is

A vibrational band often ends on a state that is in resonance with another: a Fermi dyad, a
Coriolis-coupled pair, or a $\Sigma$–$\Pi$ pair in a linear molecule. These models hold up to three
vibrational states on each side of a band, diagonalised together. Each state has its own band
origin and rotational constants; the interactions mix them, and the intensity is shared between
the mixed states through their eigenvectors (intensity borrowing).

Use the model for both the lower and the upper state of a band: set `states` to 1 for the lower
state (for example the ground state) and to 2 or 3 for the upper polyad. The band origin (Te in
the app) is added to all upper states; their term values $G_i$ are measured from it.

### Linear molecules: `linear-polyad`

Each state $i$ has a vibrational angular momentum $\ell_i$ = 0 ($\Sigma^+$), 1 ($\Pi$) or 2
($\Delta$). With $x = J(J+1)$ and $y = x - \ell_i^2$:

$$\langle i|H|i\rangle = G_i + B_i y - D_i y^2 + H_i y^3 \pm \frac{1}{2}(q_i x + q_{J,i} x^2) \quad (\pm \text{ for } e/f,\ \ell_i = 1),$$

$$\langle i|H|j\rangle = W_{ij} + W_{J,ij}\,x \quad (\ell_i = \ell_j), \qquad \langle i|H|j\rangle = X_{ij}\sqrt{x - \ell(\ell+1)}\ \ (\times\sqrt{2} \text{ if } \ell = 0) \quad (|\ell_i - \ell_j| = 1),$$

with $\ell = \min(\ell_i, \ell_j)$. The Coriolis ($\ell$-uncoupling) term couples a $\Sigma^+$ state
only to the $e$ levels of a $\Pi$ state.

| Constant | Meaning |
|---|---|
| `states` | Number of vibrational states, 1 to 3 |
| `G1`…`G3` | Term values |
| `B1`…, `D1`…, `H1`… | Rotational constants and distortion of each state |
| `l1`…`l3` | Vibrational angular momentum $\ell$ (0, 1, 2) |
| `q1`…, `qJ1`… | $\ell$-type doubling of $\Pi$ states |
| `w1`…`w3` | Relative transition moment of each state (dimensionless, fitted only to a whole spectrum) |
| `W12`, `W13`, `W23`; `WJ12`… | Fermi interaction and its $J(J+1)$ dependence |
| `X12`, `X13`, `X23` | Coriolis interaction between states whose $\ell$ differs by 1 |
| `HW1`, `HW2`, `HWQ` | Herman–Wallis coefficients |

The transition moment between lower state $a$ and upper state $b$ is $\mu\,w_a w_b$, with
$\mu = \mu_a$ for $\Delta\ell = 0$ (parallel) and $\mu_b$ for $\Delta\ell = \pm1$ (perpendicular;
the convention of `linear-singlet`). The Herman–Wallis factor multiplies the amplitude:
$1 + \text{HW1}\,m + \text{HW2}\,m^2$ in the $P$ and $R$ branches ($m = -J''$ or $J''+1$) and
$1 + \text{HWQ}\,J''(J''+1)$ in the $Q$ branch, so line strengths scale with the Herman–Wallis
$F$ factor $(1 + C_1m + C_2m^2)^2$. These constants are taken from the upper state.

Levels are labelled by the state with the largest share, $J$ and $e/f$.

### Symmetric tops: `symmetric-top-polyad`

Each state is non-degenerate (A, $\ell = 0$) or degenerate (E, $\ell = \pm1$), in the basis
$|i; J k \ell\rangle$:

$$\langle i k \ell|H|i k \ell\rangle = G_i + B_i x + (A_i - B_i)k^2 - D_{J,i}x^2 - D_{JK,i}xk^2 - D_{K,i}k^4 - 2A\zeta_i\,k\ell ,$$

$$\langle i, k+2, \ell+2|H|i k \ell\rangle = \frac{1}{2} q_i\sqrt{[x - k(k+1)][x - (k+1)(k+2)]}, \qquad \langle e, k\pm1, \pm1|H|a, k, 0\rangle = X_{ae}\sqrt{x - k(k\pm1)},$$

and the Fermi term $W_{ij}$ between states of the same type. Every term keeps $g = k - \ell$; the
levels are solved in blocks of $J$ and $g$, and for $g = 0$ in blocks of the symmetric and
antisymmetric combinations ($p = \pm1$). Labels are the state, $J$, $k$ and $\ell$ of the largest
component and $p$ ($p = 0$ when $g \ne 0$). The $q$ term splits the $k\ell = +1$, $K = 1$ levels
of an E state by $qJ(J+1)$. Parallel bands (same type) use $\mu_a$, perpendicular bands (A with E,
$\Delta k = \Delta\ell = \pm1$) use $\mu_b$, as in `symmetric-top`.

Constants per state: `G`, `B`, `A`, `DJ`, `DJK`, `DK`, `E` (0 for A, 1 for E), `Azeta`, `q`, `w`;
interactions `W12`… (Fermi) and `X12`… ($x$-$y$ Coriolis between an A and an E state).

### Example

```python
import numpy as np
from specnu.core.simulate import line_list
from specnu.models.rovib_bands import LinearPolyad

model = LinearPolyad()
names = [c.name for c in model.constants]

def constants(**values):
    c = np.array([k.default for k in model.constants], float)
    for name, value in values.items():
        c[names.index(name)] = value
    return c

ground = constants(states=1, B1=0.3902)
dyad = constants(states=2, B1=0.3872, G2=-3.0, B2=0.3900, W12=2.5, w2=0.0)   # a Fermi dyad
lower, upper = model.levels(ground, 40), model.levels(dyad, 40)
lines = line_list(model, lower, upper, origin=1388.0, temperature=296.0,
                  dipole=model.dipole((0.1, 0.0, 0.0), ground, dyad), units="cm-1", cutoff=1e-3)
print(len(lines), "lines in the two bands of the dyad")
```

### Validation

- Without interactions the bands equal those of `linear-singlet` and `symmetric-top`.
- Two-level Fermi mixing agrees with $\frac{1}{2}(E_1+E_2) \pm \sqrt{\frac{1}{4}(E_1-E_2)^2 + W^2}$, and
  the bright-state strength is shared as $\cos^2\theta : \sin^2\theta$ with $\tan 2\theta = 2W/(E_2-E_1)$.
- $\ell$-type doubling $qJ(J+1)$ in $\Pi$ and E states; $\Sigma$–$\Pi$ Coriolis mixing agrees with the
  $2\times2$ matrix and leaves the $f$ levels alone; the symmetric-top blocks reproduce the
  eigenvalues of the full matrix of each $J$.
- With only HW1, $R(m)/P(m) = (1+C_1m)^2/(1-C_1m)^2$ at equal $|m|$.

### Limitations

- At most three states per side; hot bands start from the lower states in the same model.
- Symmetric tops: no Herman–Wallis factors, no E–E perpendicular bands, no $\Delta k = \pm3$
  terms and no nuclear-spin classes.
- For asymmetric tops use `asymmetric-top-polyad`, below; for two coupled doublet states
  `coupled-states`.
- The linear and the symmetric-top model compute line strengths without the compiled line-list kernel, because the
  weights $w_i$ multiply each other; large $J_\text{max}$ is therefore slower than for the other
  models.

## Asymmetric-top polyads

### What it is

`asymmetric-top-polyad` treats up to three vibrational states of an asymmetric top that perturb each
other, such as $\nu_1$, $2\nu_2$ and $\nu_3$ of a bent triatomic molecule. Each state has its own
term value, rotational constants and quartic distortion constants, and any pair of states can have
Fermi (anharmonic) and Coriolis interactions. All functions of one $J$ are diagonalised together, so
resonances between distant $K_a$ are included.

### Hamiltonian

State $i$ has the term value $G_i$ plus the Watson A-reduced Hamiltonian of
[`asymmetric-top`](models.md#asymmetric-top), up to quartic terms. Two states $i < j$ are connected by

$$\langle i|H|j\rangle = W + W_J\mathbf{J}^2 + W_K J_a^2 + W_{bc}(J_b^2 - J_c^2) + H_a + H_b + H_c ,$$

$$H_a = iG_aJ_a + F_{bc}(J_bJ_c + J_cJ_b), \quad H_b = iG_bJ_b + F_{ac}(J_aJ_c + J_cJ_a), \quad H_c = iG_cJ_c + F_{ab}(J_aJ_b + J_bJ_a),$$

where the molecule-fixed components obey $[J_a, J_b] = -iJ_c$. The Coriolis constants are related to the
zeta constants of a harmonic force field by $G_a = -2A\,\zeta^a_{ij}\,\Omega_{ij}$ with
$\Omega_{ij} = \frac{1}{2}\left(\sqrt{\omega_i/\omega_j} + \sqrt{\omega_j/\omega_i}\right)$, and likewise
for $b$ and $c$; the overall sign depends on the phases of the normal coordinates.

Use the terms that symmetry allows: Fermi terms between states of the same species, and the terms of
one axis between states whose species differ by the species of the rotation about that axis. In a bent
$XY_2$ molecule of $C_{2v}$ symmetry with $b$ as the twofold axis, $\nu_1$ and $2\nu_2$ have a Fermi interaction and both have
a $c$-type Coriolis interaction with $\nu_3$.

### Constants

| Constant | Meaning |
|---|---|
| `states` | Number of vibrational states, 1 to 3 |
| `G1`…`G3` | Term values |
| `A1`, `B1`, `C1`, `DJ1`, `DJK1`, `DK1`, `dJ1`, `dK1`, … | Rotational and quartic constants of each state |
| `sym1`…`sym3` | Species of the state: 0 totally symmetric, or 1, 2, 3 if it transforms like $J_a$, $J_b$, $J_c$. It changes only the nuclear-spin classes |
| `W12`, `WJ12`, `WK12`, `Wbc12`, … | Fermi interaction and its dependence on $J$ and $K$ |
| `Ga12`, `Gb12`, `Gc12`, … | First-order Coriolis constants |
| `Fbc12`, `Fac12`, `Fab12`, … | Second-order Coriolis constants about $a$, $b$ and $c$ |
| `m2a`, `m2b`, `m2c`, `m3a`, … | Transition dipole of states 2 and 3 in debye |

### Labels and intensities

Levels are labelled by the state, $J$, $K_a$ and $K_c$ of the unperturbed level with the largest share, and by
`Sym`, the symmetry class: 0 for $ee$, 1 for $eo$, 2 for $oe$ and 3 for $oo$ of $K_aK_c$ in a totally
symmetric state. The species of the other states moves the classes accordingly, so that the
nuclear-spin weights of, for example, H₂O (3 : 1) are right in all states.

Set `states` to 1 on one side of the band and to 2 or 3 on the other. State 1 then has the transition
dipole $\mu_a, \mu_b, \mu_c$ of the band and states 2 and 3 their own, `m2a` and so on. The amplitudes add up,
so borrowed intensity and the interference of two bright states come out of the eigenvectors; the
relative signs of the dipoles and of the coupling constants matter. With several states on both sides,
or in a rotational spectrum, state $i$ goes to state $i$ with the dipole of the band.

### Example

```python
import numpy as np
from specnu.core.simulate import line_list
from specnu.models import get_model

model = get_model("asymmetric-top-polyad")
names = [c.name for c in model.constants]

def constants(**values):
    c = np.zeros(len(names))
    for name, value in values.items():
        c[names.index(name)] = value
    return c

ground = constants(states=1, A1=2.03, B1=0.344, C1=0.294)
# nu1 (b-type) and nu3 (a-type), 30 cm-1 apart and coupled about the c axis
pair = constants(states=2, A1=2.03, B1=0.342, C1=0.293, G2=30.0, A2=2.01, B2=0.343, C2=0.293,
                 sym2=3, Gc12=0.3, m2a=0.2)
lower, upper = model.levels(ground, 20), model.levels(pair, 20)
lines = line_list(model, lower, upper, origin=1150.0, temperature=50.0,
                  dipole=model.dipole((0.0, 0.1, 0.0), ground, pair), units="cm-1", cutoff=1e-3)
print(len(lines), "lines in the two bands")
```

### Validation

- Without interactions: the energies, labels and line lists of `asymmetric-top`.
- With all interactions of three states at once: the eigenvalues of complex matrices written out in the
  basis $|K\rangle$, to $10^{-11}$.
- Two equal states coupled by $F_{ab}$ alone are two rigid rotors with the off-diagonal inertial terms
  $\pm F_{ab}$; the energies are those of the rotor in its principal axes. The same for $F_{ac}$, $F_{bc}$ and $W_{bc}$.
- A triply degenerate state of a spherical top, written as three states with Coriolis coupling
  about all three axes, has the energies $BJ(J+1) + B\zeta[R(R+1) - J(J+1) - 2]$ with $R = J, J\pm1$, and its
  band has only the lines with $R' = J''$. This fixes the relative signs of dipoles and couplings.
- The strengths from one lower level add up to $(2J+1)\sum_i|\mu_i|^2$.

### Limitations

- At most three states per side and no sextic distortion. Hot bands between two polyads have only the
  transitions from state $i$ to state $i$.
- With three states of different dipole on one side, the whole-spectrum fit calculates its trial spectra
  one by one instead of in a compiled batch.

## Open-shell linear molecules with hyperfine structure

### What it is

`linear-hyperfine-open` describes one electronic state of a linear molecule with any spin $S$ and any
$\Lambda$, and the hyperfine structure of one nucleus: OH, NO, CN, CH, $^2\Sigma$ radicals, or O₂ with
one ¹⁷O. Spin–orbit, spin–rotation, spin–spin and $\Lambda$-doubling terms are those of
[`linear-multiplet`](models.md#linear-molecule-any-spin), so Hund's cases (a) and (b) and everything
between them are covered.

### Hamiltonian

With $\mathbf{F} = \mathbf{J} + \mathbf{I}$ and components along the molecular axes,

$$H_\text{hfs} = a\,I_zL_z + b_F\,\mathbf{I}\cdot\mathbf{S} + \frac{c}{3}(3I_zS_z - \mathbf{I}\cdot\mathbf{S}) + \frac{d}{2}\left(S_+I_+e^{-2i\phi} + S_-I_-e^{2i\phi}\right) + c_I\,\mathbf{I}\cdot\mathbf{N}$$

$$\qquad + \frac{eQq_0}{4I(2I-1)}(3I_z^2 - \mathbf{I}^2) + \frac{eQq_2}{8I(2I-1)}\left(I_+^2e^{-2i\phi} + I_-^2e^{2i\phi}\right).$$

These are the constants of Frosch and Foley (1952), with the Fermi contact constant
$b_F = b + c/3$ in place of their $b$. In terms of the unpaired electron, with
$K = g_Sg_N\mu_B\mu_N\langle r^{-3}\rangle\,\mu_0/4\pi$,

$$c = \frac{3}{2}K\langle 3\cos^2\theta - 1\rangle, \qquad d = \frac{3}{2}K\langle\sin^2\theta\rangle ,$$

so $d$ is positive in OH. The terms with $e^{\pm2i\phi}$ connect $\Lambda = 1$ with $\Lambda = -1$ and give the
two $\Lambda$-doublet components different hyperfine splittings. All elements between different $J$ and
different $\Omega$ are included.

### Constants

| Constant | Meaning |
|---|---|
| `mult`, `Lambda`, `minus` | Multiplicity $2S+1$; $\Lambda$; 1 for a $\Sigma^-$ state |
| `B`, `D`, `H`, `gamma`, `lambda`, `lambdaD`, `Aso`, `o`, `p`, `q` | As in `linear-multiplet` |
| `2I` | Twice the nuclear spin (1 for ¹H, 2 for ¹⁴N, 5 for ¹⁷O) |
| `a`, `bF`, `c`, `d` | Magnetic hyperfine constants |
| `cI` | Nuclear spin–rotation |
| `eQq0`, `eQq2` | Quadrupole coupling |
| `M1` | 0 for electric dipole, 1 for magnetic dipole transitions. Taken from the lower state |

The same constants are used in both states; give both the same `mult` and `2I`.

### Labels and intensities

Levels are labelled $N$, $e/f$, $2J$ and $2F$ of the state without hyperfine structure that has the
largest share. For a $^2\Pi$ state $N = J - \frac{1}{2}$ is the lower and $N = J + \frac{1}{2}$ the higher of the two
spin components. Blocks are one per $F$ and total parity, and the two parities are the
nuclear-spin classes.

For electric dipole transitions $\mu_a$ is the dipole for $\Delta\Lambda = 0$ and $\mu_b$ the one for
$\Delta\Lambda = \pm1$. With `M1` = 1 the operator is the magnetic moment $\mu_a\mu_B(\mathbf{L} + g_S\mathbf{S})$ of
the state itself: set $\mu_a = 1$ for the full strength ($\mu_B$ = 0.009274 D). See also
[magnetic dipole spectra](#magnetic-dipole-spectra-of-linear-molecules).

### Example

The $\Lambda$ doublet of OH at 1.6 GHz, with rounded constants:

```python
import numpy as np
from specnu.core.simulate import line_list
from specnu.models import get_model

model = get_model("linear-hyperfine-open")
names = [c.name for c in model.constants]
c = np.zeros(len(names))
w = 29979.2458                                          # cm-1 to MHz
for name, value in {"mult": 2, "Lambda": 1, "2I": 1, "B": 18.535 * w, "D": 1.909e-3 * w, "Aso": -139.05 * w,
                    "gamma": -0.119 * w, "p": 0.235 * w, "q": -0.0387 * w,
                    "a": 86.1, "bF": -73.2, "c": 130.6, "d": 56.7}.items():
    c[names.index(name)] = value
levels = model.levels(c, 6)
lines = line_list(model, levels, levels, origin=0.0, temperature=50.0, units="MHz", cutoff=0.0,
                  dipole=model.dipole((1.66, 0.0, 0.0), c, c))
for k in np.flatnonzero((lines.freq > 1550) & (lines.freq < 1800)):
    print(round(lines.freq[k], 1), model.format_qn(levels.qn[lines.lower[k]]), "->",
          model.format_qn(levels.qn[lines.upper[k]]))
```

### Validation

- A model without any of this algebra, one $p$ electron with spin on a rigid rotor in the uncoupled
  basis $|RM_R\rangle|lm_l\rangle|SM_S\rangle|IM_I\rangle$ with all operators in laboratory components, gives the same
  energies for each $F$ and parity to $10^{-12}$: $^2\Sigma$, $^3\Sigma$, $^1\Pi$, $^2\Pi$ and $^3\Pi$ states
  with all hyperfine terms. This also fixes the signs of $d$ and $eQq_2$.
- The observed $\Lambda$-doublet lines of OH ($J = 3/2$: 1612.231, 1665.402, 1667.359 and
  1720.530 MHz; $J = 1/2$: 4660.242, 4750.656 and 4765.562 MHz): the hyperfine shifts between them agree within
  0.6 MHz with the rounded constants above.
- Without the nucleus every level of `linear-multiplet`; for a closed shell the levels of `linear-hyperfine`.
- The strengths from one level add up to $(2F+1)\mu^2$, or for magnetic dipole transitions of a $\Sigma$ state to
  $(2F+1)\,g_S^2S(S+1)\mu_B^2$.

### Limitations

- One nucleus, and no centrifugal distortion of the hyperfine constants.
- $\Lambda$ doubling, $d$ and $eQq_2$ are for $\Pi$ states only.
- Levels with $J$ above $J_\text{max}$ are left out, so the highest $F$ miss their couplings; $J_\text{max}$ must
  be at least $S$.

## Interacting electronic states of linear molecules

### What it is

Perturbations between close electronic states are the classic problem of diatomic spectroscopy: lines
of one state are pushed away where its rotational levels cross those of another, and the other state
borrows intensity. `linear-coupled` diagonalises two or three electronic states together, each with
its own multiplicity, $\Lambda$ and constants. Typical cases are $^2\Sigma^+ \sim {}^2\Pi$ (CN, CO⁺), $^1\Pi \sim {}^3\Sigma^-$
and $^1\Pi \sim {}^3\Pi$ (CO), and a $\Pi$ state with $\Lambda$ doubling caused by a known $\Sigma$ state.

### Hamiltonian

Every state $i$ has the Hamiltonian of [`linear-multiplet`](models.md#linear-molecule-any-spin) and a
term value $T_i$. Between two states there can be three interactions.

**Homogeneous** (equal $S$ and $\Lambda$): $W + W_N\mathbf{N}^2$.

**Spin–orbit** ($\Delta\Omega = 0$; $\Delta S = 0, \pm1$; $\Delta\Lambda = -\Delta\Sigma = 0, \pm1$). The dependence on $\Sigma$
follows from the Wigner–Eckart theorem,

$$\langle\Lambda+q; S', \Sigma-q|H_\text{SO}|\Lambda; S\Sigma\rangle = \text{SO}\;\frac{\langle S\Sigma; 1, -q|S', \Sigma-q\rangle}{\max_\Sigma|\langle S\Sigma; 1, -q|S', \Sigma-q\rangle|} ,$$

so that `SO` is the largest matrix element between two functions of definite $\Lambda$ and $\Sigma$. All
elements have the sign of `SO`, except for $\Delta S = \Delta\Lambda = 0$, where they are $\text{SO}\,\Sigma/S$ for $\Lambda > 0$.
For $^2\Pi_{1/2} \sim {}^2\Sigma^+$, `SO` is the usual $\frac{1}{2}\langle AL_+\rangle$.

**$L$-uncoupling** (equal $S$, $\Delta\Lambda = \pm1$):

$$H_\text{LU} = -\text{LU}\,(N_+l_- + N_-l_+), \qquad \mathbf{N} = \mathbf{J} - \mathbf{S} ,$$

where $l_\pm$ has unit elements, so `LU` is $\langle BL_+\rangle$. It connects $\Omega$ with $\Omega\pm1$ through $J_\mp$, with
the element $-\text{LU}\sqrt{J(J+1) - \Omega(\Omega+1)}$, and functions of equal $\Omega$ through $S_\mp$.

For a $p$ electron (pure precession, $L = 1$) $\text{LU} = \sqrt{2}B$ and, in a doublet, $\text{SO} = A/\sqrt{2}$. The
selection rules between $\Sigma^+$ and $\Sigma^-$ states and the separation of $e$ and $f$ levels are built in: for
example, spin–orbit coupling connects $^3\Sigma^-$ with $^1\Sigma^+$ but not $^3\Sigma^+$ with $^1\Sigma^+$.

### Constants

| Constant | Meaning |
|---|---|
| `states` | Number of electronic states, 1 to 3 |
| `mult1`, `Lambda1`, `minus1`, … | Multiplicity, $\Lambda$, and 1 for a $\Sigma^-$ state |
| `T1`, `B1`, `D1`, `H1`, `gamma1`, `lambda1`, `lambdaD1`, `Aso1`, `o1`, `p1`, `q1`, … | Constants of each state |
| `SO12`, `SO13`, `SO23` | Spin–orbit interaction |
| `LU12`, `LU13`, `LU23` | $L$-uncoupling interaction |
| `W12`, `WN12`, … | Homogeneous interaction and its $N^2$ dependence |
| `m2`, `m3` | Transition dipole of states 2 and 3 in debye |

If a $\Sigma$ state that causes $\Lambda$ doubling is included explicitly, leave its share out of `p` and `q`.

### Labels and intensities

Levels are labelled by the state, $N$, $e/f$ and $2J$ of the unperturbed level with the largest share. Near a
crossing the shares are almost equal and labels can change hands; the fit follows the levels by their
eigenvectors.

Set `states` to 1 on the side without perturbation. Transitions keep the spin. State 1 has the dipole $\mu_a$
($\Delta\Lambda = 0$) or $\mu_b$ ($\Delta\Lambda = \pm1$) of the band, states 2 and 3 have `m2` and `m3`, which are parallel or
perpendicular as their $\Lambda$ asks. The amplitudes add up: with `m2` = 0 state 2 has only borrowed intensity.
With several states on both sides, state $i$ goes to state $i$ with the dipole of the band.

### Example

A $^2\Pi$ state crossed by the levels of a $^2\Sigma^+$ state, seen from a $^2\Sigma^+$ ground state:

```python
import numpy as np
from specnu.core.simulate import line_list
from specnu.models import get_model

model = get_model("linear-coupled")
names = [c.name for c in model.constants]

def constants(**values):
    c = np.array([1.0 if k.name.startswith("mult") else 0.0 for k in model.constants])
    for name, value in values.items():
        c[names.index(name)] = value
    return c

ground = constants(states=1, mult1=2, B1=1.89)
mixed = constants(states=2, mult1=2, Lambda1=1, B1=1.70, Aso1=-52.0,
                  mult2=2, Lambda2=0, B2=1.95, T2=-60.0, SO12=8.0, LU12=1.0)
lower, upper = model.levels(ground, 25), model.levels(mixed, 25)
lines = line_list(model, lower, upper, origin=9100.0, temperature=300.0, units="cm-1", cutoff=1e-3,
                  dipole=model.dipole((0.0, 1.0, 0.0), ground, mixed))
borrowed = upper.qn[lines.upper, 0] == 2
print(len(lines), "lines,", borrowed.sum(), "of them borrowed by the Sigma state")
```

### Validation

- A $p$ electron with spin on a rigid rotor, in the uncoupled basis $|RM_R\rangle|lm_l\rangle|SM_S\rangle$: $B\mathbf{R}^2 +
  A\,\mathbf{l}\cdot\mathbf{s} + E\,|\Sigma\rangle\langle\Sigma| + \gamma\,\mathbf{N}\cdot\mathbf{S}$ has the energies of a $\Sigma^+ \sim \Pi$ pair with the
  constants given above, to $10^{-11}$, for $S = 0$ to $\frac{3}{2}$.
- Two electrons, one of them with $l = 1$ and the coupling $A\,\mathbf{l}\cdot\mathbf{s}_1$: three states at a time of
  $^1\Sigma^+$, $^1\Pi$, $^3\Sigma^+$ and $^3\Pi$, which checks singlet–triplet coupling and the relative signs of all terms.
- An $s \to p$ transition of an electron on a rotor leaves the rotor alone: only lines with $R' = N''$ have
  strength. This checks the signs between the dipoles and the interactions.
- Without interactions, every level of `linear-multiplet`; the strengths from one level add up to
  $(2J+1)\mu^2$ for a parallel and $2(2J+1)\mu^2$ for a perpendicular moment.

### Limitations

- At most three states, without hyperfine structure. Interactions that change $\Lambda$ by 2 and spin–spin coupling between
  different states are not included.
- Vibrational levels are separate states: give each interacting vibrational level as its own state, with
  the overlap integral included in `SO` and `LU`.

## Asymmetric-top radicals with hyperfine structure

### What it is

`asymmetric-top-radical-hyperfine` describes a radical such as HO₂, NH₂, NO₂, HCO or vinyl with the hyperfine
structure of one nucleus. The electron spin is an input, so triplets such as CH₂ work as well. The
fine structure is that of [`asymmetric-multiplet`](models.md#asymmetric-top-any-spin): Watson's A reduction and the
full symmetric spin-rotation tensor.

### Hamiltonian

With $\mathbf{N} = \mathbf{J} - \mathbf{S}$, $\mathbf{F} = \mathbf{J} + \mathbf{I}$ and $g, h = a, b, c$,

$$H_\text{hfs} = a_F\,\mathbf{I}\cdot\mathbf{S} + \sum_{gh} T_{gh}\,I_gS_h + \frac{1}{2}\sum_g C_{gg}(I_gN_g + N_gI_g) + \sum_{gh}\frac{\chi_{gh}\,I_gI_h}{2I(2I-1)} .$$

$T$ (electron–nuclear dipolar) and $\chi$ (quadrupole) are symmetric and traceless; $T_{aa}$, $T_{bb} - T_{cc}$ and $T_{ab}$
determine the part of $T$ that a planar molecule can have. All elements between different $J$ are included. In
the linear limit $b_F = a_F$, $c = \frac{3}{2}T_{aa}$ and $eQq_0 = \chi_{aa}$.

### Constants

| Constant | Meaning |
|---|---|
| `mult` | Multiplicity $2S+1$: 2 for a doublet |
| `A`, `B`, `C`, `DJ` … `hK` | Rotational constants, quartic and sextic distortion |
| `eaa`, `ebb`, `ecc`, `eab`, `ebc`, `eac` | Spin-rotation |
| `Dss`, `Ess` | Spin–spin coupling, from triplets on |
| `2I` | Twice the nuclear spin |
| `aF` | Fermi contact constant |
| `Taa`, `Tbb-cc`, `Tab` | Dipolar tensor: $T_{aa}$, $T_{bb} - T_{cc}$, $T_{ab}$ |
| `chi_aa`, `chi_bb-cc`, `chi_ab` | Quadrupole tensor, for $I \ge 1$ |
| `C_aa`, `C_bb`, `C_cc` | Nuclear spin–rotation |

Give both states the same `mult` and `2I`.

### Labels and intensities

Levels are labelled $N$, $K_a$, $K_c$, $2J$ and $2F$ of the level without hyperfine structure that has the largest
share. The selection rules are $\Delta F = 0, \pm1$ with those of the $a$-, $b$- and $c$-type dipole. The
components of one fine-structure line add up to $2I+1$ times its strength. The four nuclear-spin classes are exact as long
as `eab`, `ebc`, `eac`, `Tab` and `chi_ab` are 0.

### Example

```python
import numpy as np
from specnu.core.simulate import line_list
from specnu.models import get_model

model = get_model("asymmetric-top-radical-hyperfine")
names = [c.name for c in model.constants]
c = np.zeros(len(names))
for name, value in {"mult": 2, "2I": 1, "A": 20.36, "B": 1.12, "C": 1.06, "eaa": -1.65, "ebb": -0.014,
                    "aF": -9.0e-4, "Taa": -2.8e-4, "Tbb-cc": 6.0e-4}.items():      # roughly HO2, in cm-1
    c[names.index(name)] = value
levels = model.levels(c, 6)
lines = line_list(model, levels, levels, origin=0.0, temperature=30.0, units="cm-1", cutoff=1e-4,
                  dipole=(1.4, 1.5, 0.0))
print(len(levels), "levels,", len(lines), "lines;", model.format_qn(levels.qn[0]))
```

### Validation

- All terms at once in the uncoupled basis $|NKM_N\rangle|SM_S\rangle|IM_I\rangle$, with spins in laboratory components and
  direction cosines as matrices: the same energies to $10^{-11}$ for $S = \frac{1}{2}$ and 1, $I = \frac{1}{2}$ and 1.
- Without the nucleus every level of `asymmetric-multiplet`; for a closed shell the quadrupole energies of
  `asymmetric-top-hyperfine`; for a very large $A$ the $K_a = 0$ levels of `linear-hyperfine-open`.
- The strengths add up to $(2F+1)|\mu|^2$, and to $2I+1$ times those of `asymmetric-multiplet` within each line.
  With a Fermi contact interaction alone, $\mathbf{S} + \mathbf{I}$ is conserved and no line changes it.

### Limitations

- One nucleus. $T_{ac}$, $T_{bc}$, $\chi_{ac}$ and $\chi_{bc}$, which a molecule without a plane of symmetry can have, and the centrifugal
  distortion of the hyperfine constants are not included.
- Each $F$ block holds $2I+1$ values of $J$; the highest $F$ miss those above $J_\text{max}$.

## Magnetic dipole spectra of linear molecules

### What it is

O₂ has no electric dipole moment. Its 60 GHz band, the 118.75 GHz line and the lines in the submillimetre range are
magnetic dipole transitions within the ground state $X\,^3\Sigma_g^-$. `linear-multiplet-m1` has the levels and constants of
[`linear-multiplet`](models.md#linear-molecule-any-spin) with this transition operator. For O₂ with one ¹⁷O use
`linear-hyperfine-open` with `M1` = 1.

### Transitions

The operator is the magnetic moment of the state itself, $\mu_a\mu_B(\mathbf{L} + g_S\mathbf{S})$ with $g_S = 2.00232$.
Set $\mu_a = 1$ for its full strength; $\mu_b$ and $\mu_c$ are not used. Strengths are in D² like those of
electric dipole lines ($\mu_B$ = 0.009274 D), so the intensities are on the same absolute scale. The parity does not change:
$\Delta J = 0$ connects $e$ with $e$, and $\Delta J = \pm1$ connects $e$ with $f$. For a $\Sigma$ state the strengths from one
level add up to

$$\sum S = (2J+1)\,g_S^2\mu_B^2\,S(S+1) .$$

In ¹⁶O₂ only the levels with odd $N$ exist. They have parity +, so set the spin weights to 1 for *Parity +* and 0 for
*Parity −*.

### Example

```python
import numpy as np
from specnu import Session

s = Session("linear-multiplet-m1")
s.update({"units": "MHz", "mode": "rotational",
          "params": {"mu_a": 1.0, "mu_b": 0.0, "jmax": 40, "temperature": 296.0, "spin_1": 1.0, "spin_2": 0.0},
          "constants": {"ground": {"mult": 3, "Lambda": 0, "minus": 1, "B": 43100.44, "D": 0.1451,
                                   "gamma": -252.586, "lambda": 59501.34, "lambdaD": 0.0585}}})
result = s.simulate()
f = result.lines.freq
print(((f > 5e4) & (f < 7e4)).sum(), "lines in the 60 GHz band; the 1- line at", round(f[np.abs(f - 118750) < 50][0], 2), "MHz")
```

### Validation

- With the rounded constants above, lines of ¹⁶O₂ at 118750.34, 56264.77, 62486.25, 58446.59, 368498.2, 424763.0 and
  487249.3 MHz agree within 0.2 MHz.
- In Hund's case (b) the strengths of $J = N \to N+1$ and $J = N \to N-1$ are $g_S^2\mu_B^2N(2N+3)/(N+1)$ and
  $g_S^2\mu_B^2(N+1)(2N-1)/N$; the sum rule holds for $S = \frac{1}{2}$ to $\frac{3}{2}$, and a $^2\Pi$ state in case (a) has
  $(\Lambda + g_S\Sigma)^2$.
- The line list equals that of `linear-hyperfine-open` without a nucleus.

### Limitations

- Transitions between different electronic states, such as the red atmospheric bands $b\,^1\Sigma_g^+ \leftarrow X\,^3\Sigma_g^-$,
  which also change $S$, are not included, nor are the electric quadrupole lines.
- The rotational magnetic moment and the small anisotropic corrections to $g_S$ are neglected.

## Atoms

### What it is

`atom` calculates the fine and hyperfine structure of atoms and atomic ions in $LS$ coupling, and
`atom-field` the same in a magnetic field. Atomic lines are common in spectra of plasmas and discharges, as
calibration lines, and in the far infrared, where the fine-structure lines of O, C and C⁺ are found.

One side of a spectrum holds up to three terms ${}^{2S+1}L$, each with its own parity. The result does not depend on
$J_\text{max}$: all levels of the terms are always included.

### Energies

The $k$-th level of a term, $J = |L-S| + k - 1$, has the energy

$$E_{JF} = E + \frac{A}{2}\left[J(J+1) - L(L+1) - S(S+1)\right] + d_k + \frac{a_k}{2}K + b_k\,\frac{\frac{3}{4}K(K+1) - I(I+1)J(J+1)}{2I(2I-1)J(2J-1)}$$

with $K = F(F+1) - I(I+1) - J(J+1)$. $E$ and $A$ describe a term that follows Landé's interval rule. The shifts
$d_3$, $d_4$ and $d_5$ free the levels from the rule, so that observed term values can be reproduced exactly:
$E$ and $A$ then give the first two levels.

### Constants

| Constant | Meaning |
|---|---|
| `terms` | Number of terms, 1 to 3 |
| `2I` | Twice the nuclear spin; 0 for no hyperfine structure |
| `L1`, `mult1`, `odd1`, … | $L$, multiplicity $2S+1$, and 1 for odd parity, of each term |
| `E1`, `A1`, … | Energy and spin–orbit constant of each term |
| `d1_3`, `d1_4`, `d1_5`, … | Shifts of the third, fourth and fifth level of term 1 from the interval rule |
| `a1_1`, `b1_1`, `a1_2`, `b1_2`, … | Hyperfine constants $A$ and $B$ of the first, second, … level of term 1 |
| `gB_L`, `gB_S`, `gB_I` | `atom-field` only: $\mu_BB$, $g_S\mu_BB$ and $g_I\mu_NB$ in the units of the energies |
| `polarisation` | `atom-field` only: 0 parallel to the field, 1 perpendicular, 2 both |
| `m2`, `m3` | Reduced matrix element to upper term 2 and 3, in debye |

### Transitions

**Electric dipole** lines connect terms of opposite parity and equal $S$ with $\Delta L = 0, \pm1$ and $\Delta J = 0, \pm1$ (neither
$0 \leftrightarrow 0$). $\mu_b$ is the reduced matrix element $\langle L'\|\mu\|L\rangle$ to the first term of the upper
state, in debye (1 $ea_0$ = 2.5417 D), and `m2`, `m3` those to the others. The line strengths of a multiplet,

$$S(J,J') = (2J+1)(2J'+1)\begin{Bmatrix} L' & J' & S \\ J & L & 1 \end{Bmatrix}^2\langle L'\|\mu\|L\rangle^2 ,$$

add up to $(2S+1)\langle L'\|\mu\|L\rangle^2$.

**Magnetic dipole** lines connect levels of one term, $\Delta J = 0, \pm1$. Their operator is $\mu_a\mu_B(\mathbf{L} + g_S\mathbf{S})$: set
$\mu_a = 1$ for the full strength, or 0 to leave them out. $\mu_c$ is not used.

### In a magnetic field

`atom-field` adds

$$H_Z = \mu_BB\,(L_Z + g_SS_Z) - g_I\mu_NB\,I_Z$$

with all elements between the levels of a term. Small fields give the Zeeman effect with Landé's $g_J$ (and $g_F$), strong ones
the Paschen–Back effect. The function `zeeman_energy` of [`models/fields.py`](../models/fields.py) gives the constants for a field in
tesla. Every level is one $M$ state; labels are those of the field-free level with the largest share.

### Examples

The fine-structure lines of atomic oxygen, and the sodium D lines at 0.5 T:

```python
import numpy as np
from specnu import Session
from specnu.models.fields import zeeman_energy

s = Session("atom")
s.update({"units": "cm-1", "mode": "rotational",
          "params": {"mu_a": 1.0, "mu_b": 0.0, "temperature": 300.0},
          "constants": {"ground": {"L1": 1, "mult1": 3, "E1": 89.553, "A1": -68.712, "d1_3": -20.841}}})
print(np.round(1e4 / s.simulate().lines.freq, 2), "micrometres")

b_l, b_s = (zeeman_energy(g, 0.5, "cm-1", "bohr") for g in (1.0, 2.0023193))
s = Session("atom-field")
s.update({"units": "cm-1", "mode": "electronic", "te": 16967.64,
          "params": {"mu_b": 5.0, "temperature": 500.0},
          "constants": {"ground": {"L1": 0, "mult1": 2, "gB_L": b_l, "gB_S": b_s, "polarisation": 2},
                        "excited": {"L1": 1, "mult1": 2, "odd1": 1, "A1": 11.464, "gB_L": b_l, "gB_S": b_s}}})
print(len(s.simulate().lines), "Zeeman components of the D lines")
```

### Validation

- $A\,\mathbf{L}\cdot\mathbf{S}$ diagonalised in the product basis; the hyperfine intervals of sodium (1771.626 MHz in
  3s ²S; 15.81, 34.34 and 58.33 MHz in 3p ²P₃/₂).
- In a field: the Breit–Rabi formula, and the whole matrix in the basis $|M_L\rangle|M_S\rangle|M_I\rangle$ for a ²P and a ³D
  term, to $10^{-11}$; the weak-field splitting of the D₁ line with Landé's $g_J$.
- The strengths of multiplets add up as above, from each level in proportion to $2J+1$; the D lines are 1 : 2;
  the magnetic dipole strengths of a ³P term are 2 and $\frac{5}{2}$ times $(g_S-1)^2\mu_B^2$. The $M$ components of a line add up
  to its field-free strength for every polarisation.

### Limitations

- $LS$ coupling: no mixing between terms, so intercombination lines and $jj$ coupling are not described. Free
  levels keep the $LS$ strengths.
- Hyperfine elements between different $J$ are left out.

## References

- R. N. Zare, *Angular Momentum* (Wiley, 1988), ch. 2 and 5.
- J. M. Brown and A. Carrington, *Rotational Spectroscopy of Diatomic Molecules* (Cambridge, 2003).
- H. Lefebvre-Brion and R. W. Field, *The Spectra and Dynamics of Diatomic Molecules* (Elsevier, 2004).
- R. A. Frosch and H. M. Foley, *Phys. Rev.* **88**, 1337 (1952).
- I. M. Mills, in *Molecular Spectroscopy: Modern Research*, vol. 1 (Academic Press, 1972).
- W. Gordy and R. L. Cook, *Microwave Molecular Spectra*, 3rd ed. (Wiley, 1984), ch. 9 and 10.
- P. R. Bunker and P. Jensen, *Molecular Symmetry and Spectroscopy*, 2nd ed. (NRC, 1998).
- D. A. Long, *The Raman Effect* (Wiley, 2002).
- G. Placzek and E. Teller, *Z. Phys.* **81**, 209 (1933).
- R. Herman and R. F. Wallis, *J. Chem. Phys.* **23**, 637 (1955).
- S. M. Bray and R. M. Hochstrasser, *Mol. Phys.* **31**, 1199 (1976).
