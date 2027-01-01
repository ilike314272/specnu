# Molecule types: hyperfine structure, fields, Raman and polyads

This page describes four families of models that extend the classic models of the
[Models overview](models.md): hyperfine structure of several nuclei, molecules in static fields,
Raman spectra, and interacting vibrational states (polyads).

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

All of them follow the same rules as the other models: energies are in the units of the
constants, the Hamiltonian is linear in the energy constants (so the least-squares fit and the
whole-spectrum fit work unchanged), and each one has been checked against an independent
calculation, listed under *Validation* in each section. The source files are
[`models/hyperfine.py`](../models/hyperfine.py), [`models/fields.py`](../models/fields.py),
[`models/raman.py`](../models/raman.py) and [`models/rovib_bands.py`](../models/rovib_bands.py);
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
  terms and no nuclear-spin classes; asymmetric-top polyads are not included (use
  `coupled-states` for two coupled doublet states).
- These two models compute line strengths without the compiled line-list kernel, because the
  weights $w_i$ multiply each other; large $J_\text{max}$ is therefore slower than for the other
  models.

## References

- R. N. Zare, *Angular Momentum* (Wiley, 1988), ch. 2 and 5.
- J. M. Brown and A. Carrington, *Rotational Spectroscopy of Diatomic Molecules* (Cambridge, 2003).
- W. Gordy and R. L. Cook, *Microwave Molecular Spectra*, 3rd ed. (Wiley, 1984), ch. 9 and 10.
- P. R. Bunker and P. Jensen, *Molecular Symmetry and Spectroscopy*, 2nd ed. (NRC, 1998).
- D. A. Long, *The Raman Effect* (Wiley, 2002).
- G. Placzek and E. Teller, *Z. Phys.* **81**, 209 (1933).
- R. Herman and R. F. Wallis, *J. Chem. Phys.* **23**, 637 (1955).
- S. M. Bray and R. M. Hochstrasser, *Mol. Phys.* **31**, 1199 (1976).
