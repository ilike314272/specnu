# Ab initio calculations

`specnu.abinitio` predicts the constants that a rotational or rovibrational simulation needs,
starting from nothing but the atoms and an approximate geometry. *Ab initio* means "from first
principles": the constants come from a quantum-chemistry calculation, not from a measurement. It solves the electronic
Schrödinger equation with Hartree–Fock, MP2 or density functional theory in a Gaussian basis,
optimises the geometry, computes harmonic frequencies, and turns the result into:

- equilibrium rotational constants $A_e$, $B_e$, $C_e$ in cm⁻¹ and MHz, in the $I^r$ axis
  convention of the asymmetric-top model ($z = a$, $x = b$, $y = c$);
- dipole-moment components $\mu_a$, $\mu_b$, $\mu_c$ in debye;
- quartic centrifugal distortion constants in Watson's A reduction
  ($\Delta_J$, $\Delta_{JK}$, $\Delta_K$, $\delta_J$, $\delta_K$, named `DJ`, `DJK`, `DK`, `dJ`,
  `dK` in specnu) and S reduction ($D_J$, $D_{JK}$, $D_K$, $d_1$, $d_2$);
- harmonic vibrational wavenumbers, normal modes and infrared intensities;
- with one more option, [anharmonic constants](#anharmonic-constants): the cubic and quartic force
  field, fundamentals, overtones, $x_{rs}$, the vibration–rotation constants $\alpha_r$, ground-state
  constants $A_0$, $B_0$, $C_0$ and sextic distortion constants;
- the same constants for any isotopologue, without a new electronic-structure calculation.

These numbers are a starting point for assigning and fitting a measured spectrum: load them
into a project, simulate, compare with the data, and let the fit refine them.

Everything is written in Python with numpy and scipy; no external quantum-chemistry program is
needed. Optional compiled kernels make it much faster (see
[Speed](#speed)).

## In the app

![The Ab initio dialog after a Hartree–Fock optimisation and frequency calculation of water](pictures/19-abinitio.png)

Click **Ab initio…** in the top bar to open the dialog.

**Input.**

| Field | Meaning |
|---|---|
| **Geometry, xyz format** | The atoms and their coordinates, one atom per line. **Load .xyz…** reads a file; **Use water** fills in an example |
| **Coordinates in** | **Ångström** or **Bohr** |
| **Charge** | Total charge of the molecule |
| **Multiplicity** | $2S+1$. Empty: 1 for an even and 2 for an odd number of electrons |
| **Method** | **HF**, **MP2**, **LDA**, **BLYP** or **B3LYP** (see [Methods](#methods)) |
| **Basis set** | One of the [basis sets](#basis-sets) |
| **Isotopes** | Atom = isotope, with atoms numbered from 1: for example `2=D, 3=D` or `1=18`. You can also write `D` or `O18` in the geometry |
| **Target state** | **Ground** or **Excited** state of the selected band, which receives the constants. Only **Ground** in rotational mode |
| **Optimize geometry** | Minimise the energy first. Recommended: constants at a non-optimised geometry mean little |
| **Harmonic frequencies** | Needed for the infrared intensities and the distortion constants. Several times slower |
| **Anharmonic constants (VPT2)** | Anharmonic fundamentals, vibration–rotation and ground-state constants. Includes the harmonic frequencies, and needs many more energies: use it for small molecules |

A line under the options shows the number of atoms and basis functions, or what is wrong with the
input.

**Run.** **Run** starts the calculation. A progress bar shows the optimisation step, the SCF
iteration, the energy and how many displaced geometries are done. **Cancel** stops the calculation
without changing anything. You can close the dialog and reopen it while a calculation runs; only
one calculation runs at a time.

**Results.** The dialog shows the energy, the point group, the rotor type and asymmetry parameter
$\kappa$, the inertial defect, $A$, $B$, $C$ in the units of the page and in MHz, the dipole
components $\mu_a$, $\mu_b$, $\mu_c$, the quartic distortion constants in the A and S reductions,
the optimised geometry, the harmonic frequencies with their infrared intensities, and any warnings.
With **Anharmonic constants (VPT2)** it also shows the anharmonic fundamentals, $A_0$, $B_0$, $C_0$
beside the equilibrium values, the constants $\alpha$ and $x$, the sextic distortion constants, the
positions of overtones and combinations, and the resonances found. **Set up this band** beside a
fundamental simulates that band: it sets **Te**, the constants of both vibrational states and the
transition dipole in one step. The list next to **Use these constants** chooses between the
ground-state ($B_0$) and the equilibrium ($B_e$) values, or those of a state with one quantum in a mode.
Changing **Isotopes** afterwards updates the results without a new calculation.

**Use these constants** writes $A$, $B$, $C$, the quartic constants and the dipole components into
the target state, as one step that **Undo** reverses. If the band does not use an asymmetric-top
model, specnu asks before switching to it; a model with $d_1$ and $d_2$ receives S-reduced
constants. Linear molecules cannot be applied this way: type $B$ and $D$ into a linear-molecule
model. **Copy summary** copies the report and **Save .json** saves all results.

The constants are equilibrium values from a harmonic force field. Use them as starting values for
a fit, not as final results (see [Accuracy](#accuracy)).


## Quick start

From Python, a Hartree–Fock calculation of water with the minimal STO-3G basis set (about two
seconds):

```python
from specnu.abinitio import Molecule, run

mol = Molecule.from_xyz("""
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
""")
res = run(mol, method="hf", basis="sto-3g", optimize=True, frequencies=True)
print(res.summary())
c = res.constants()                 # A, B, C, distortion constants (cm-1), mu_a, mu_b, mu_c (D)
print(round(c["A"], 3), round(c["B"], 3), round(c["C"], 3), round(c["mu_b"], 3))
# 23.296 14.553 8.957 -1.709
```

STO-3G is fast but crude. For useful starting constants use, for example,
`method="b3lyp", basis="6-31g*"` (about one second for water, one minute without the compiled code) or MP2 with a triple-zeta basis set;
see [Accuracy](#accuracy).

From the command line:

```
python -m specnu.abinitio water.xyz --method b3lyp --basis 6-31g* --opt --freq
python -m specnu.abinitio water.xyz --method hf --basis sto-3g --opt --freq --json water.json
python -m specnu.abinitio oh.xyz --method uhf --basis 6-31g* --mult 2
python -m specnu.abinitio water.xyz --opt --freq --isotope 2=2 --isotope 3=2
```

`python -m specnu.abinitio --help` lists all options. The last example also prints the
constants of D₂O (atoms are numbered from 1 on the command line).

## Input

### Molecules

`Molecule.from_xyz(text)` reads the usual xyz format. The first two lines (atom count and a
comment) are optional; each further line is an element symbol or atomic number and three
coordinates, in ångström unless `units="bohr"`. A file path ending in `.xyz` is read as a file.

| Keyword | Meaning |
|---|---|
| `charge` | Total charge (default 0) |
| `multiplicity` | $2S+1$; default 1 for an even and 2 for an odd number of electrons |
| `units` | `"angstrom"` (default) or `"bohr"` |

Isotopes are written after the symbol: `O18`, `C13`, `D` or `H2` for deuterium, `T` for
tritium. The masses are those of the most abundant isotope unless stated otherwise, from the
NIST table of atomic masses. `mol.isotopologue({1: 2, 2: 2})` returns a copy with other
masses (atom indices start at 0 in Python; give a mass number or a mass in u).

You can also build a molecule directly: `Molecule(["O", "H", "H"], coords, units="bohr")`.

### Methods

| `method` | What it is |
|---|---|
| `hf` | Hartree–Fock; restricted (RHF) for closed shells, unrestricted (UHF) otherwise |
| `rhf`, `uhf` | Force the restricted or unrestricted form |
| `mp2` | Second-order Møller–Plesset perturbation theory on RHF or UHF |
| `lda` (= `svwn5`) | Slater exchange + VWN5 correlation |
| `svwn` | Slater exchange + VWN-RPA correlation |
| `blyp` | Becke 88 exchange + LYP correlation |
| `b3lyp` | B3LYP as defined in the Gaussian program (with VWN-RPA) |
| `b3lyp5` | B3LYP with VWN5 instead (as in Turbomole and some other programs) |

A `u` in front of a functional (`ub3lyp`) forces the unrestricted Kohn–Sham form. Open-shell
molecules are always treated unrestricted.

**Which B3LYP?** The published definition of B3LYP (Stephens et al., 1994) does not say which
of Vosko, Wilk and Nusair's parametrisations is meant. The Gaussian program uses the one fitted
to the random-phase approximation (VWN-RPA, Gaussian's "VWN functional III"); most published
B3LYP results come from it, so `b3lyp` follows Gaussian. For water with 6-31G* this code gives
−76.408946 Eh, within 1×10⁻⁵ Eh of Gaussian's value; `b3lyp5` gives an energy 37 mEh higher.
Geometries and frequencies of the two variants differ very little.

### Basis sets

| Name | Functions | Elements |
|---|---|---|
| `sto-3g` | minimal | H–Kr |
| `3-21g` | split valence | H–Kr |
| `6-31g` | split valence | H–Zn |
| `6-31g*` (`6-31g(d)`) | + d on heavy atoms | H–Zn |
| `6-31g**` (`6-31g(d,p)`) | + p on hydrogen | H–Zn |
| `cc-pvdz` | correlation consistent, double zeta | H–Ar, Ca–Kr |
| `cc-pvtz` | correlation consistent, triple zeta | H–Ar, Ca–Kr |
| `aug-cc-pvdz` | cc-pVDZ + diffuse functions | H–Ar |

The Pople sets are used with six Cartesian d functions and the correlation-consistent sets with
five pure (spherical) d functions, as is customary; `cartesian=True` or `False` overrides this.
The numbers come from the Basis Set Exchange (Pritchard et al., *J. Chem. Inf. Model.* 59
(2019) 4814). Your own basis is a dict of shells per element:

```python
# not run in tests: the oxygen shells are left out
basis = {"H": [("S", [[3.42525091, 0.15432897], [0.62391373, 0.53532814],
                      [0.16885540, 0.44463454]])],
         "O": [...]}
run(mol, "hf", basis)
```

### Options of `run`

| Option | Default | Meaning |
|---|---|---|
| `optimize` | `False` | Minimise the energy first |
| `frequencies` | `False` | Hessian, harmonic frequencies, IR intensities, distortion constants |
| `anharmonic` | `False` | Everything under [Anharmonic constants](#anharmonic-constants); includes `frequencies` |
| `convergence` | `"normal"`, or `"tight"` with frequencies | Optimisation thresholds, see below |
| `grid` | `3` | DFT integration grid, level 1–5 or `(radial, angular)` points |
| `gradient` | `"analytic"` | `"numeric"` for central differences (always used for MP2) |
| `frozen_core` | `False` | MP2 without the inner-shell electrons |
| `unrestricted` | automatic | Force RHF/RKS (`False`) or UHF/UKS (`True`) |
| `cartesian` | by basis set | Cartesian or pure d and f functions |
| `max_steps` | 100 | Largest number of optimisation steps |
| `verbose` | `False` | Print the SCF and optimisation progress |

## Results

`run` returns a `Result`:

| Member | Content |
|---|---|
| `energy` | Total energy in Eh (with the MP2 correction for MP2) |
| `molecule` | The final, optimised geometry; `res.molecule.to_xyz()` writes it |
| `scf` | The SCF result: orbital energies, orbitals, densities, `mulliken()`, `dipole()`, `homo_lumo()`, `spin_contamination()` |
| `mp2` | Correlation energy and its same-spin and opposite-spin parts |
| `dipole_au` | Dipole moment about the centre of mass in atomic units |
| `point_group` | Schoenflies symbol, for example `C2v` |
| `vibrations` | `frequencies` (cm⁻¹; imaginary ones negative), `intensities` (km/mol), `modes_mw`, `displacements()`, `zpe()` |
| `anharmonic` | The anharmonic force field and its constants, see [Anharmonic constants](#anharmonic-constants) |
| `summary()` | A readable report |
| `spectroscopy(isotopes)` | All spectroscopic numbers of the parent or an isotopologue |
| `constants(units, isotopes, reduction)` | A dict for the asymmetric-top model |
| `to_dict()` | Everything as plain data, ready for JSON |

## Using the results in a simulation

`Result.apply_to_session` writes the constants into a project as one change that can be undone:
the rotational and distortion constants go into the ground state, converted to the project's
units, and the dipole components into the parameters `mu_a`, `mu_b`, `mu_c`.

```python
from specnu.session import Session

session = Session()                 # or the session of the running app
res.apply_to_session(session)       # switches to the asymmetric-top model if needed
session.update({"mode": "rotational", "params": {"temperature": 300, "jmax": 20}})
spectrum = session.spectrum()       # the predicted rotational spectrum of water
print(len(spectrum.freq), "lines")
```

For an isotopologue, pass `isotopes={0: 34}` (atom index: mass number). Constants for the
excited state of a band can be written with `state="excited"`; an ab initio calculation of the
ground electronic state only gives ground-state constants, so use this for a vibrational band
only with your own estimates of the changes.

Linear molecules are refused by `apply_to_session`: their $B$ and $D$ (printed by `summary()`)
belong in a linear-molecule model.

## Anharmonic constants

Harmonic wavenumbers are typically 3–5 % above the observed band origins, and equilibrium constants
$B_e$ differ from the measured $B_0$ by about 1 %. `anharmonic=True` removes both of these systematic
differences. It displaces the molecule along pairs of normal coordinates, takes the cubic and quartic force
constants from the gradients, and applies second-order vibrational perturbation theory (VPT2).

```python
res = run(mol, method="hf", basis="sto-3g", optimize=True, anharmonic=True)
a = res.anharmonic
print(a.fundamentals)                      # cm-1, compare with res.vibrations.frequencies
print(a.rotational())                      # A0, B0, C0 in cm-1
print(a.rotational([1, 0, 0]))             # the constants of the state v1 = 1
print(a.distortion())                      # quartic and sextic constants, Watson A reduction
print(a.perturbation.x)                    # the matrix x_rs
```

On the command line the option is `--anharmonic`. Modes are numbered by increasing harmonic wavenumber,
which is not always the numbering of the literature: $\nu_1$ here is the bend of water, its $\nu_2$.

| What | Where | Unit |
|---|---|---|
| Fundamentals, overtones, combinations | `a.fundamentals`, `a.perturbation.bands()` | cm⁻¹ |
| Anharmonicity constants $x_{rs}$ | `a.perturbation.x` | cm⁻¹ |
| $\alpha_r^A, \alpha_r^B, \alpha_r^C$ | `a.field.mean_alpha()` | cm⁻¹ |
| Constants of any vibrational state | `a.rotational(v)` | cm⁻¹ |
| $\Phi_J, \Phi_{JK}, \Phi_{KJ}, \Phi_K, \phi_J, \phi_{JK}, \phi_K$ | `a.distortion()` as `HJ` … `hK`; `a.distortion("S")` for the S reduction | cm⁻¹ |
| Coriolis constants $\zeta^\alpha_{rs}$ | `a.field.zeta` | – |
| Force constants $\phi_{rst}$, $\phi_{rstu}$ | `a.field.phi3`, `a.field.phi4` | cm⁻¹ |
| Resonances found | `a.to_dict()["resonances"]` | |

**Use them in a simulation.** `res.apply_to_session(session, ground=True)` writes the ground-state constants
instead of the equilibrium ones. `apply_band_to_session` sets up a whole fundamental band: the origin, the
constants of both states and the transition dipole.

```python
session = Session()
res.apply_band_to_session(session, 1)      # the bending fundamental of water
session.update({"params": {"temperature": 300, "jmax": 12}})
print(round(session.state["te"]), len(session.spectrum().freq) > 500)
```

**The formulas.** In dimensionless normal coordinates $y_r$ the potential is

$$V = \tfrac12\sum_r\omega_r y_r^2 + \tfrac16\sum_{rst}\phi_{rst}\,y_ry_sy_t
+ \tfrac1{24}\sum_{rstu}\phi_{rstu}\,y_ry_sy_ty_u,$$

the levels are

$$G(v) = \sum_r\omega_r\left(v_r+\tfrac12\right)
+ \sum_{r\le s}x_{rs}\left(v_r+\tfrac12\right)\left(v_s+\tfrac12\right),$$

and the rotational constants are $B_v = B_e - \sum_r\alpha_r^B\left(v_r+\tfrac12\right)$, with

$$-\alpha_r^b = 3B_b\sum_a (R_r^{ba})^2 + B_b\sum_s\frac{R_s^{bb}\phi_{rrs}}{\omega_s}
+ \frac{2B_b^2}{\omega_r}\sum_{s\ne r}(\zeta^b_{rs})^2\,\frac{3\omega_r^2+\omega_s^2}{\omega_r^2-\omega_s^2}.$$

$R_r = \tfrac12 I^{-1/2}(\partial I/\partial y_r)I^{-1/2}$ tells how the vibration changes the moments of
inertia. The three terms are the average over the vibration, the shift of the mean geometry by the cubic
force field, and the Coriolis coupling.

- **Resonances.** If $2\omega_r\approx\omega_s$ or $\omega_r+\omega_s\approx\omega_t$ (Fermi resonance),
  perturbation theory fails for those states. specnu finds such cases with the test of Martin and co-workers,
  leaves the resonant terms out of the sums and diagonalises them. The matrix $x_{rs}$ is then the one without
  them. Close modes coupled by rotation (Coriolis resonance, within 50 cm⁻¹) are left out of $\alpha_r$ and reported;
  fit such bands together with `asymmetric-top-polyad`.
- **Linear molecules, symmetric and spherical tops** need nothing special: the levels are found by
  diagonalisation, so degenerate modes stay degenerate and overtones split as they should. For degenerate
  modes $\alpha_r$ is the mean of the components.
- **Cost.** $2n(n+1)+1$ gradients for $n$ vibrations: 25 for water, 85 for formaldehyde. They run on all
  P-cores. MP2 needs energies at more points instead.
- **Numerical error.** `a.spread` is the largest difference between two ways to the same force constant;
  a few cm⁻¹ or less is normal. With DFT use `grid=4` or `5`: noise of the grid grows in higher derivatives.

Levels without perturbation theory, for any molecule, come from the same force field; see
[Polyatomic molecules](rovibrational.md#polyatomic-molecules-from-a-force-field).

## What is calculated, and how

### Hartree–Fock and Kohn–Sham

The orbitals are linear combinations of the basis functions, $\phi_i = \sum_\mu C_{\mu i}\chi_\mu$,
and satisfy $F C = S C \varepsilon$ with

$$ F^\sigma = h + J[D] - a_x K[D^\sigma] + V_{xc}^\sigma , $$

where $D = D^\alpha + D^\beta$ is the density matrix, $J$ and $K$ are the Coulomb and exchange
matrices built from the two-electron integrals $(\mu\nu|\lambda\sigma)$, $a_x = 1$ for
Hartree–Fock, $0$ for LDA and BLYP and $0.2$ for B3LYP, and $V_{xc}$ is the exchange–correlation
potential. The equations are solved by iteration from a superposition of atomic densities,
accelerated with Pulay's DIIS. The SCF is converged when the energy changes by less than
$10^{-9}$ Eh (10⁻¹¹ for frequency work) and the largest element of $FDS - SDF$ is below $10^{-7}$
($10^{-9}$).

The integrals over Gaussian functions use the McMurchie–Davidson scheme: products of Gaussians
are expanded in Hermite Gaussians, and the Coulomb integrals reduce to the Boys function
$F_n(T) = \int_0^1 s^{2n} e^{-T s^2}\, ds$.

### MP2

$$ E^{(2)} = \sum_{ijab} \frac{(ia|jb)\left[2(ia|jb) - (ib|ja)\right]}
{\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b} $$

for a closed shell ($i, j$ occupied, $a, b$ virtual orbitals), and the corresponding spin-orbital
sum for UHF. The MP2 dipole moment is computed by finite field (the derivative of the MP2 energy
with respect to an electric field of $10^{-4}$ au), so it includes orbital relaxation.

### Density functionals and the grid

The exchange–correlation energy is integrated numerically on atom-centred grids: a
Treutler–Ahlrichs radial grid times a Lebedev angular grid on each atom, joined by Becke's
partition of space. The angular rules were computed for specnu from the octahedral orbit
structure and the tests check that each integrates all spherical harmonics up to its degree.

| Level | Radial points (H–He / Li–Ne / Na–Ar / heavier) | Angular points | Energy error, H₂CO B3LYP/6-31G* |
|---|---|---|---|
| 1 | 30 / 40 / 50 / 60 | Lebedev 110 | 5×10⁻⁵ Eh |
| 2 | 40 / 50 / 60 / 70 | Lebedev 194 | 1×10⁻⁶ Eh |
| 3 (default) | 50 / 75 / 80 / 90 | Lebedev 302, or the largest rule available | 1×10⁻⁶ Eh |
| 4 | 60 / 90 / 100 / 110 | Lebedev 434, or the largest rule available | 1×10⁻⁶ Eh |
| 5 | 80 / 120 / 130 / 140 | Gauss–Legendre product, 24 × 48 (degree 47) | 6×10⁻⁸ Eh |

The Lebedev rules shipped now go up to 194 points (degree 23); levels 3 and 4 use them until
larger rules are added to `data/lebedev.json`. Level 5 uses a product rule of Gauss–Legendre
points in $\cos\theta$ and equally spaced points in $\phi$, which needs more points for the same
accuracy but is exact by construction. A grid can also be given as `(radial, angular)`, where
angular is a number of Lebedev points or `"glN"` for the product rule with $N$ polar points.

The derivatives of the functionals that the potential needs are computed by the complex-step
method, $\partial f/\partial x = \operatorname{Im} f(x + ih)/h$, which is exact to rounding.

### Gradients and optimisation

Hartree–Fock and Kohn–Sham gradients are analytic:

$$ \frac{dE}{dR} = \frac{dE_{nn}}{dR} + \sum_{\mu\nu} D_{\mu\nu}\frac{\partial h_{\mu\nu}}{\partial R}
 - \sum_{\mu\nu} W_{\mu\nu}\frac{\partial S_{\mu\nu}}{\partial R}
 + \sum \Gamma_{\mu\nu\lambda\sigma}\frac{\partial (\mu\nu|\lambda\sigma)}{\partial R}
 + \frac{\partial E_{xc}}{\partial R} $$

with the energy-weighted density matrix $W$ and the two-particle density $\Gamma$. The
exchange–correlation part includes the motion of the grid and of the Becke weights, so DFT
gradients are exact derivatives of the DFT energy on its grid. MP2 gradients are central
differences of energies ($6N$ MP2 energies per gradient for $N$ atoms).

The optimiser takes quasi-Newton (rational-function) steps in Cartesian coordinates, with
translations and rotations projected out, a model Hessian at the start and BFGS updates.

| Criterion | `normal` | `tight` | `verytight` |
|---|---|---|---|
| Largest force (Eh/bohr) | 4.5×10⁻⁴ | 1.5×10⁻⁵ | 2×10⁻⁶ |
| RMS force | 3.0×10⁻⁴ | 1.0×10⁻⁵ | 1×10⁻⁶ |
| Largest step (bohr) | 1.8×10⁻³ | 6.0×10⁻⁵ | 6×10⁻⁶ |
| RMS step | 1.2×10⁻³ | 4.0×10⁻⁵ | 4×10⁻⁶ |

### Harmonic frequencies and infrared intensities

The Cartesian Hessian $H_{ij} = \partial^2 E/\partial x_i \partial x_j$ comes from central
differences of analytic gradients with a step of 0.005 bohr (for MP2, from second differences
of energies). After mass weighting, $\tilde H = M^{-1/2} H M^{-1/2}$, translations and rotations
are projected out and $\tilde H$ is diagonalised. Its eigenvalues $\lambda_k$ give the harmonic
wavenumbers $\omega_k = \sqrt{\lambda_k}/(2\pi c)$ and its eigenvectors the normal coordinates
$Q_k$. Infrared intensities in the double-harmonic approximation are

$$ A_k = \frac{N_A \pi}{3 c^2 (4\pi\varepsilon_0)}\left|\frac{\partial \boldsymbol{\mu}}{\partial Q_k}\right|^2 , $$

with the dipole derivatives taken from the same displaced calculations.

### Rotational and centrifugal distortion constants

The inertia tensor about the centre of mass gives the principal moments $I_a \le I_b \le I_c$
and $A = h/(8\pi^2 I_a)$, $B = h/(8\pi^2 I_b)$, $C = h/(8\pi^2 I_c)$. The inertial defect
$\Delta = I_c - I_a - I_b$ is zero for a planar molecule at equilibrium.

The quartic distortion constants follow from the harmonic force field
(Kivelson–Wilson; Watson). With the inertia derivatives
$a_k^{\alpha\beta} = \partial I_{\alpha\beta}/\partial Q_k$,

$$ \tau_{\alpha\beta\gamma\delta} = -\frac{\hbar^4}{2}\sum_k
\frac{a_k^{\alpha\beta}\, a_k^{\gamma\delta}}{I_\alpha I_\beta I_\gamma I_\delta\, \omega_k^2} , $$

and the distortion Hamiltonian is $\frac14\sum \tau_{\alpha\beta\gamma\delta} J_\alpha J_\beta
J_\gamma J_\delta$. Watson's reduction removes the combinations that cannot be determined from
a spectrum. With $T_{\alpha\alpha} = \tau_{\alpha\alpha\alpha\alpha}/4$ and
$T_{\alpha\beta} = (\tau_{\alpha\alpha\beta\beta} + 2\tau_{\alpha\beta\alpha\beta})/4$ in the
$I^r$ axes, a contact transformation changes $T_{xy}$, $T_{xz}$, $T_{yz}$ by
$\epsilon(B_x - B_y)$, $\epsilon(B_z - B_x)$, $\epsilon(B_y - B_z)$. The A reduction chooses
$\epsilon$ so that the $J_+^4 + J_-^4$ term vanishes and gives

$$ \begin{aligned}
\Delta_J &= -\tfrac38 (T_{xx} + T_{yy}) - \tfrac14 \tilde T_{xy}, &
\Delta_{JK} &= -2\Delta_J - \tilde T_{xz} - \tilde T_{yz}, \\
\Delta_K &= \Delta_J + \tilde T_{xz} + \tilde T_{yz} - T_{zz}, &
\delta_J &= -\tfrac14 (T_{xx} - T_{yy}), \\
\delta_K &= -\tfrac12 (\tilde T_{xz} - \tilde T_{yz}) + \tfrac14 (T_{xx} - T_{yy}), & &
\end{aligned} $$

with $\tilde T_{xy} = (T_{xx} + T_{yy})/2$ and the transformed $\tilde T_{xz}$, $\tilde T_{yz}$.
The S reduction chooses $\epsilon$ so that the $J_z^2 (J_+^2 + J_-^2)$ term vanishes. For a
diatomic molecule the result is the familiar $D = 4B^3/\omega^2$.

For a prolate symmetric top the A reduction is undefined; specnu then reports the
symmetric-top constants $D_J$, $D_{JK}$, $D_K$ and sets $\delta_J = \delta_K = 0$.

## Accuracy

Ab initio constants are equilibrium values from an approximate method. Experimental constants
of the vibrational ground state differ from them by the vibration–rotation corrections (typically
0.5–1 % of $B$) and by the error of the method.

| Method | Bond lengths | Rotational constants | Harmonic frequencies | Dipole moment |
|---|---|---|---|---|
| HF/STO-3G | ±0.03 Å | a few % | 10–15 % too high | ±30 % |
| HF/6-31G* | bonds 0.01–0.02 Å too short | 1–3 % too large | about 10 % too high | 10–20 % too large |
| MP2/cc-pVTZ | ±0.005 Å | about 0.5 % | about 3 % too high | ±5 % |
| B3LYP/6-31G* | ±0.01 Å | about 1 % | about 3–5 % too high | ±10 % |
| B3LYP/cc-pVTZ | ±0.005 Å | 0.5–1 % | about 3 % too high | ±5 % |

Harmonic distortion constants are usually within 10–20 % of experiment for semirigid molecules
and can be much worse for floppy ones (large-amplitude motions, internal rotation). Use them to
start a fit, not as final values.

A good workflow: optimise with B3LYP or MP2 and a triple-zeta basis, scale the rotational
constants of the parent molecule to the experimental ones once they are known, and apply the
same scale factors to isotopologues.

## Limitations

- **Anharmonic constants are second-order.** They describe small vibrations about one minimum.
  Inversion, internal rotation and other large motions need the models of
  [Large-amplitude motions](large-amplitude.md). Anharmonic constants belong to the isotopologue that
  was calculated: run `mol.isotopologue({1: 2})` for another one.
- **Memory.** All two-electron integrals are kept in memory: $8n^4$ bytes for $n$ basis
  functions (0.8 GB for 100 functions). The default limit is 4 GB; set
  `SPECNU_ABINITIO_MEMORY_GB` to change it. This limits calculations to roughly 10–15 atoms with
  double-zeta basis sets.
- **No symmetry is used** in the calculations; the point group is only reported.
- **No effective core potentials**, so the heaviest elements are those of the basis sets above
  (up to krypton).
- **MP2 is slow for optimisation and frequencies** because its gradients and Hessians are
  numerical: a frequency calculation needs about $2(3N)^2$ MP2 energies.
- **Kohn–Sham only with LDA, BLYP and B3LYP.** Meta-GGAs, range-separated hybrids and
  dispersion corrections are not included.
- **Excited electronic states** are not available.

## Speed

The integrals, the Coulomb and exchange matrices, the work on the DFT grid and the gradients are
calculated in numpy, or by compiled C++ kernels (Windows x64, AVX2, all cores), which make a whole calculation
20 to 800 times faster (see [Benchmarks](benchmarks.md)):

```
python -m specnu.abinitio.native.build
```

This writes `specnu_abinitio.dll` next to the sources. It is used automatically when present;
both versions give the same integrals to about 10⁻¹², and the tests compare them. The results do not depend
on the number of threads.

| Environment variable | Effect |
|---|---|
| `SPECNU_ABINITIO_NATIVE=0` | Do not use the compiled kernels (`SPECNU_NATIVE=0` also switches them off) |
| `SPECNU_ABINITIO_THREADS` | Number of threads of the compiled kernels (default: all logical processors) |
| `SPECNU_ABINITIO_MEMORY_GB` | Largest size of the two-electron integrals in memory (default 4) |

Typical times with the compiled kernels on a 20-thread desktop computer:

| Calculation | Basis functions | Time |
|---|---|---|
| H₂O HF/STO-3G, optimisation + frequencies | 7 | 0.1 s |
| H₂O B3LYP/6-31G*, optimisation + frequencies | 19 | 0.8 s |
| H₂CO HF/6-31G*, optimisation + frequencies | 34 | 0.5 s |
| H₂CO B3LYP/cc-pVDZ, optimisation + frequencies | 38 | 3 s |
| C₆H₆ HF/6-31G*, single point | 102 | 0.3 s |
| C₆H₆ B3LYP/6-31G*, single point | 102 | 0.8 s |

Frequencies need $6N$ gradients for $N$ atoms, so they cost more than the optimisation.

## For developers

The package lives in `src/specnu/abinitio/`:

| File | Content |
|---|---|
| `molecule.py`, `elements.py`, `constants.py` | Input, isotopic masses, CODATA 2018 constants |
| `basis.py` | Shells, normalisation, Cartesian-to-pure transformation, basis-set files |
| `integrals.py` | McMurchie–Davidson integrals and their derivatives (numpy) |
| `engine.py` | Integrals of one geometry; chooses the compiled kernels or numpy |
| `scf.py` | RHF, UHF, RKS, UKS; DIIS; atomic-density start |
| `mp2.py` | MP2 energies |
| `functionals.py`, `dft.py` | Functionals, grids, exchange–correlation matrices and gradients |
| `gradients.py`, `optimize.py` | Analytic and numerical gradients; geometry optimiser |
| `vibrations.py`, `spectroscopy.py` | Hessian, frequencies, IR; rotational and distortion constants |
| `symmetry.py` | Point-group detection |
| `api.py`, `__main__.py` | `run`, `Result`, the command line |
| `native/` | The C++ kernels, `build.py`, the ctypes binding |
| `data/` | Basis sets (JSON), Lebedev rules, and the scripts that made them |

`data/make_basis.py` converts the Basis Set Exchange files to the small JSON format read by
`basis.py`; `data/make_lebedev.py` computes the Lebedev rules by solving their moment
equations. Neither is needed at run time.

The tests are in `tests/test_abinitio.py` (about 5 s with the compiled kernels, 40 s without) and, for the kernels,
in `tests/test_abinitio_native.py`;
`SPECNU_SLOW=1` adds the slower checks (neon at the basis-set limit, MP2 frequencies, a
B3LYP/6-31G* optimisation of water against Gaussian's numbers). Run them with and without the
kernels:

```
python -m unittest tests.test_abinitio
$env:SPECNU_ABINITIO_NATIVE = "0"; python -m unittest tests.test_abinitio
```

The checks include: H₂ and H₂O Hartree–Fock and MP2 energies from Szabo and Ostlund and from
Crawford's programming projects; He and Ne Hartree–Fock and LDA energies at the basis-set limit
(NIST reference data); the optimised geometry and frequencies of H₂O at HF/STO-3G (NIST
CCCBDB); analytic gradients against finite differences for RHF, UHF, RKS and UKS; invariance of
the energy under rotation and translation; the Watson reduction against a fit to the energy
levels of the full quartic Hamiltonian; and $D = 4B^3/\omega^2$ for a diatomic.

## References

- A. Szabo and N. S. Ostlund, *Modern Quantum Chemistry* (Dover, 1996).
- T. Helgaker, P. Jørgensen and J. Olsen, *Molecular Electronic-Structure Theory* (Wiley, 2000).
- L. E. McMurchie and E. R. Davidson, *J. Comp. Phys.* 26 (1978) 218.
- P. Pulay, *Chem. Phys. Lett.* 73 (1980) 393; *J. Comput. Chem.* 3 (1982) 556.
- A. D. Becke, *J. Chem. Phys.* 88 (1988) 2547 (grid partition); *Phys. Rev. A* 38 (1988) 3098 (B88).
- O. Treutler and R. Ahlrichs, *J. Chem. Phys.* 102 (1995) 346.
- V. I. Lebedev and D. N. Laikov, *Dokl. Math.* 59 (1999) 477.
- S. H. Vosko, L. Wilk and M. Nusair, *Can. J. Phys.* 58 (1980) 1200.
- C. Lee, W. Yang and R. G. Parr, *Phys. Rev. B* 37 (1988) 785; B. Miehlich, A. Savin, H. Stoll
  and H. Preuss, *Chem. Phys. Lett.* 157 (1989) 200.
- P. J. Stephens, F. J. Devlin, C. F. Chabalowski and M. J. Frisch, *J. Phys. Chem.* 98 (1994) 11623.
- A. Banerjee, N. Adams, J. Simons and R. Shepard, *J. Phys. Chem.* 89 (1985) 52.
- J. K. G. Watson, in *Vibrational Spectra and Structure*, vol. 6, ed. J. R. Durig (Elsevier, 1977).
- D. Papoušek and M. R. Aliev, *Molecular Vibrational–Rotational Spectra* (Elsevier, 1982).
- B. P. Pritchard, D. Altarawy, B. Didier, T. D. Gibson and T. L. Windus, *J. Chem. Inf. Model.*
  59 (2019) 4814 (Basis Set Exchange).
