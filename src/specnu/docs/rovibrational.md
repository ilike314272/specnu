# Rovibrational calculations from a potential

Most specnu models are *effective Hamiltonians*: you give rotational constants, distortion terms and
band origins, and the model reproduces the levels of one vibrational state at a time. The models on
this page work the other way round. You give a **potential-energy curve or surface** (and a dipole
function), and specnu solves the Schrödinger equation for the vibrations and rotations together.
The result contains every vibrational level, its rotational structure and the transition dipoles
between all of them. One calculation therefore gives the pure rotational spectrum, the fundamental,
the overtones and the hot bands at once, with Herman–Wallis intensity effects and the vibrational
dependence of the rotational constants built in.

| | Effective-Hamiltonian models | Variational models (this page) |
|---|---|---|
| Input | Constants of each vibrational state | A potential and a dipole function |
| Output | One band per calculation | All bands of an electronic state |
| Accuracy of line positions | Fits measured lines to their uncertainty | As good as the potential |
| Extrapolation to other bands or high $J$ | Poor | Good, if the potential is |
| Isotopologues | New constants for each | Same potential, new masses |
| Speed | Very fast | Fast for diatomics, seconds for triatomics |

Use an effective Hamiltonian to fit a well-resolved band to its measurement accuracy. Use a
variational model to predict a spectrum from a potential (for example one computed ab initio), to
connect bands and isotopologues through one set of parameters, or to check whether a proposed
potential reproduces a measured spectrum.

## What is available

| Model id | Molecule | Potential | Fittable constants |
|---|---|---|---|
| `diatomic-morse` | Diatomic, one or two states | Morse | $B_e$, $\omega_e$, $\omega_e x_e$ |
| `diatomic-dunham` | Diatomic | Dunham polynomial in $\xi = (r-r_e)/r_e$ | $B_e$, $c_2 \ldots c_6$ |
| `diatomic-spf` | Diatomic | Simons–Parr–Finlan polynomial in $\eta = (r-r_e)/r$ | $B_e$, $c_2 \ldots c_6$ |
| `diatomic-emo` | Diatomic | Extended Morse | $B_e$, $D_e$ |
| `diatomic-lj` | Diatomic (van der Waals) | Lennard-Jones | $B_e$, $\varepsilon$ |
| `triatomic-pes` | Triatomic A–B–C, B central | Morse bonds, harmonic bend, stretch–stretch coupling | $D_e$, $k_\text{bend}$, $f_{rr}$ |

These models are registered by `specnu.rovib.register()`. From Python you can also use any potential
curve given as points, any potential surface given as a Python function, and second-order
perturbation theory (VPT2). These are described under [From Python](#from-python).

## Diatomic molecules

### The equation

For each total angular momentum $J$ the radial equation

$$-\frac{\hbar^2}{2\mu}\,\chi''(r) + \left[V(r) + \frac{\hbar^2}{2\mu}\,\frac{J(J+1)}{r^2}\right]\chi(r) = E_{vJ}\,\chi(r)$$

is solved for the lowest levels $v = 0, 1, \ldots, v_\text{max}$. In the app models the distance is
written as $x = r/r_e$, so that the kinetic prefactor is the rotational constant:

$$H = B_e\left[-\frac{\mathrm{d}^2}{\mathrm{d}x^2} + \frac{J(J+1)}{x^2}\right] + V(x), \qquad B_e = \frac{\hbar^2}{2\mu r_e^2}.$$

Every constant with the dimension of an energy is then an energy. The models follow the units of the
session (cm⁻¹, MHz or GHz), and all their constants can be fitted.

Energies are counted from the minimum of the potential, so the lowest level lies at the zero-point
energy. In the electronic mode, $T_e$ is the distance between the two minima.

### The potentials

| Model | $V(x)$ |
|---|---|
| Morse | $D_e\left(1 - e^{-b(x-1)}\right)^2$ with $D_e = \omega_e^2/(4\omega_e x_e)$ and $b = a r_e = \sqrt{\omega_e x_e/B_e}$ |
| Dunham | $c_2\xi^2 + c_3\xi^3 + \cdots + c_6\xi^6$, $\xi = x - 1$ |
| Simons–Parr–Finlan | $c_2\eta^2 + \cdots + c_6\eta^6$, $\eta = 1 - 1/x$ |
| Extended Morse | $D_e\left(1 - e^{-\beta(z)(x-1)}\right)^2$, $\beta(z) = b_0 + b_1 z + b_2 z^2$, $z = \dfrac{x^q - 1}{x^q + 1}$ |
| Lennard-Jones | $\varepsilon\left(x^{-12} - 2x^{-6} + 1\right)$ |

The Morse model is parametrised by $\omega_e$ and $\omega_e x_e$. For $J = 0$ its levels are exactly
$E_v = \omega_e(v+\tfrac12) - \omega_e x_e(v+\tfrac12)^2$, so the constants keep their usual meaning.
The Dunham coefficients relate to the familiar $a_0 \xi^2 (1 + a_1\xi + a_2\xi^2 + \cdots)$ by
$c_2 = a_0 = \omega_e^2/(4B_e)$ and $c_{k+2} = a_0 a_k$. The defaults of the Morse, Dunham,
Simons–Parr–Finlan and extended Morse models all describe the same Morse curve of ¹²C¹⁶O. The
Lennard-Jones default is roughly Ar₂.

The extended-Morse shape parameters $b_0, b_1, b_2$ are dimensionless ($\beta_i r_e$). They are not
scaled when the units change, and the app does not fit them.

### How the levels are found

The default solver is a sinc discrete-variable representation (DVR) on a uniform grid (Colbert and
Miller 1992). On grid points $x_i = x_0 + i\,\Delta$ the kinetic matrix is

$$T_{ii} = \frac{\pi^2}{3\Delta^2}, \qquad T_{ij} = \frac{2\,(-1)^{i-j}}{(i-j)^2\,\Delta^2}\quad(i \neq j),$$

and the potential is diagonal. $T$ does not depend on $J$, so it is built once. The grid is chosen
automatically from the potential:

- It covers the classically allowed region of the highest level wanted.
- Beyond the turning points it extends until the WKB amplitude has fallen by $e^{-20}$.
- The spacing is $0.35\,\pi/k_\text{max}$, where $k_\text{max}$ is the largest local wave number.

With these settings the levels are converged to about $10^{-9}$ of their vibrational energy. A level
whose wavefunction still has weight at the outer edge of the grid is not bound (it lies above the
dissociation limit or the top of a polynomial potential), and it is left out.

A second, independent solver integrates the same equation by the Numerov–Cooley method. It is used
in the tests and is available from Python for checks.

### Line strengths and intensities

The dipole function is a polynomial in $\xi = (r - r_e)/r_e$ of the lower state:

$$\mu(\xi) = \mu_a + \mu_1\,\xi + \mu_2\,\xi^2 + \mu_3\,\xi^3 .$$

Here $\mu_a$ is the dipole component set in the session (the permanent dipole at $r_e$, or the
transition dipole of an electronic band), and $\mu_1, \mu_2, \mu_3$ are dipole constants of the model
in debye. For a ¹Σ–¹Σ transition the line strength, summed over $M$, is

$$S = \left|\langle v'J'|\mu|v''J''\rangle\right|^2 \times \begin{cases} J''+1 & \text{R lines } (J' = J''+1)\\ J'' & \text{P lines } (J' = J''-1)\end{cases}$$

The vibrational wavefunctions depend on $J$, so the transition dipole changes along a band
(the Herman–Wallis effect) without any extra parameter. Intensities follow the usual specnu formula
described in [How specnu works](how-it-works.md).

- **Rotational mode** (one state): a single potential gives every band of the state. With $\mu_a$
  alone you get the pure rotational spectrum. $\mu_1$ drives the fundamental, and the overtones come
  from $\mu_2$, $\mu_3$ and the anharmonicity of the potential.
- **Electronic mode** (two states): the ground and excited states are two potentials. With only
  $\mu_a$ set the intensities are Franck–Condon factors times Hönl–London factors. Only Σ–Σ
  transitions are modelled.

### Fitting

The line fit of the app works with these models. Derivatives are Hellmann–Feynman expectation values,

$$\frac{\partial E}{\partial c} = \left\langle \frac{\partial V}{\partial c} \right\rangle + \delta_{c,B_e}\,\frac{E - \langle V\rangle}{B_e},$$

with $\partial V/\partial c$ taken on the grid by central differences. They are exact for the
discretised problem, and the tests compare them with finite differences of the energies.

Measured lines from several bands of one state (for example the fundamental and the first overtone)
determine $B_e$, $\omega_e$ and $\omega_e x_e$ together, with correlations that reflect the physics.

### Isotopologues

The potential does not depend on the masses, but $B_e$, $\omega_e$ and $\omega_e x_e$ do:
$B_e \propto 1/\mu$, $\omega_e \propto 1/\sqrt\mu$ and $\omega_e x_e \propto 1/\mu$. To move a Morse
fit to another isotopologue, use `specnu.rovib.models.morse_constants(De, a, re, atom1, atom2)`, or
scale the three constants by these ratios.

## Triatomic molecules

### The method

`triatomic-pes` and the Python class `specnu.rovib.triatomic.Triatomic` solve the rovibrational problem
of a molecule A–B–C with the central atom B. They use valence coordinates: the bond lengths $r_1$ and
$r_2$ and the angle $\alpha$. The steps are:

1. **Kinetic operator from the geometry.** At every grid point the body-fixed positions of the atoms
   are computed, and from them the metric tensor $g$ (three rotations and three vibrations) and its
   inverse $G = g^{-1}$. Nothing is derived by hand. The vibrational block of $G$ reproduces the
   $G$ matrix of Wilson, Decius and Cross, and the tests check this.
2. **Vibrations ($J = 0$).** With wavefunctions normalised in $\mathrm{d}r_1\,\mathrm{d}r_2\,\mathrm{d}\alpha$, the operator is
   $$\hat T = -\frac{\hbar^2}{2}\sum_{n,n'}\partial_n G_{nn'}\partial_{n'} + U, \qquad U = \frac{\hbar^2}{2}\,\frac{1}{s}\sum_{n,n'}\partial_n\left(G_{nn'}\partial_{n'} s\right),\quad s = (\det g)^{1/4}.$$
   It is represented in a product of sinc DVRs, with first-derivative matrices and integration by
   parts. For a symmetric molecule XY₂ the basis is split into functions that are symmetric (A₁) or
   antisymmetric (B₂) under the exchange of the two Y atoms.
3. **Rotation ($J > 0$).** The lowest $J = 0$ states form the vibrational basis (the "$J = 0$
   contraction"). In the basis $|i\rangle|J,k\rangle$ the Hamiltonian is
   $$\langle i,k|H|i',k'\rangle = E_i\,\delta_{ii'}\delta_{kk'} + \frac{\hbar^2}{2}\sum_{a,b}\langle i|G_{ab}|i'\rangle\,\langle k|\hat J_a\hat J_b|k'\rangle + \sum_a \langle i|\hat C_a|i'\rangle\,\langle k|\hat J_a|k'\rangle,$$
   with the Coriolis operator $\hat C_a = -\tfrac{i\hbar}{2}\sum_n\left(G_{an}\partial_n + \partial_n G_{an}\right)$ and
   molecule-fixed angular momentum components. The vibrational matrices are computed once and reused
   for every $J$.
4. **Line strengths.** The dipole surface is given as projections on the two bonds,
   $\mathbf{\mu} = d_1\,\mathbf{e}_1 + d_2\,\mathbf{e}_2$, which does not depend on the axis frame. The line strength is
   $$S(f\leftarrow i) = (2J_i+1)(2J_f+1)\left|\sum C^{f*}_{v'k'}\,C^{i}_{vk}\,(-1)^{k'}\begin{pmatrix}J_i & 1 & J_f\\ k & \sigma & -k'\end{pmatrix}\langle v'|\mu_\sigma|v\rangle\right|^2 .$$

An independent $J = 0$ solver in Radau coordinates, with a Gauss–Legendre DVR in the angle and
optional sequential diagonalisation, is used to check the valence-coordinate results.

### The `triatomic-pes` model

The built-in surface is a test model, not a published surface of any molecule:

$$V = D_e\left[\left(1 - e^{-a\Delta r_1}\right)^2 + \left(1 - e^{-a\Delta r_2}\right)^2\right] + \frac{k_\text{bend}}{2}(\alpha - \alpha_e)^2 + f_{rr}\,\Delta r_1\Delta r_2 .$$

Its defaults are water-like. The fundamentals come out near 1637, 3695 and 3739 cm⁻¹, and the
ground-state $J = 1$ levels near 23.9, 37.2 and 42.4 cm⁻¹.

| Constant | Meaning |
|---|---|
| `cm-1` | The value of 1 cm⁻¹ in the session's units. The session changes it when you change the units. Do not fit it. |
| `De`, `k_bend`, `f_rr` | Energy constants of the surface; they can be fitted |
| `a`, `re`, `alpha_e` | Morse parameter (1/Å), bond length (Å), angle (degrees) |
| `m_A`, `m_B`, `m_C` | Atomic masses in u. Different end masses give an ABC molecule such as HDO. |
| `n_r`, `n_alpha` | Grid points per bond and in the angle |
| `states` | $J = 0$ states in the contracted basis |
| `bands` | Vibrational states whose rotational levels are kept |
| `d0`, `d1` | Bond dipole at $r_e$ (D) and its slope (D/Å). The session's dipole components are not used. |

Levels are labelled $J(K_a,K_c)$ with $v_1v_2v_3$:

- $v_1v_2v_3$ comes from the largest overlap with products of harmonic-oscillator functions of the
  normal coordinates.
- $K_a, K_c$ come from the energy order of the levels of each vibrational state.
- Where states mix strongly, a label can repeat. Repeats are then marked with a large negative $K_c$.

For a symmetric molecule the nuclear-spin class is the sign under the exchange of the end atoms. For
H₂O, set the spin weights to 1 for "exchange +1" (para) and 3 for "exchange −1" (ortho).

The fit derivatives are Hellmann–Feynman expectation values in the contracted basis. They are exact
for $J = 0$, and good to the contraction error for $J > 0$.

## From Python

```python
from specnu.rovib import Diatomic, Morse, dunham_fit, units

# 12C16O on a Morse curve, dipole 0.112 + 3.1 (r - re) D
mu = units.reduced_mass("12C", "16O")
co = Diatomic(Morse.from_constants(2169.81, 13.29, 1.1283, mu), "12C", "16O",
              dipole=[0.112, 3.1])
lv = co.levels(jmax=40, vmax=4)          # E(v, J) from the minimum, cm-1
print(round(lv.E(1, 0) - lv.E(0, 0), 2)) # band origin of the fundamental: 2143.23

lines = co.lines(lv, temperature=296)   # wavenumber, S, Einstein A, intensity, labels
fit = dunham_fit(lv, 3, 2)              # Y_kl with standard errors and covariance
print(fit[0, 1], fit[1, 1])             # Y01 and Y11: about Be = 1.931 and -alpha_e = -0.0167
```

A potential from points (for example from the ab initio module) works the same way:

```python
import numpy as np
from specnu.rovib import Diatomic, Grid
from specnu.rovib.models import grid_model

r = np.linspace(0.8, 3.0, 60)                  # angstrom
V = 37244 * (1 - np.exp(-1.87 * (r - 1.2746))) ** 2   # cm-1 at these distances (a Morse curve here)
mol = Diatomic(Grid(r, V), "H", "35Cl")        # for use from Python
model = grid_model("hcl-abinitio", r, V, "H", "35Cl")
# specnu.models.register_model(model) would add it to the Model menu of the app
```

A triatomic molecule with your own surface:

```python
import math
import numpy as np
from specnu.rovib import triatomic as T, vpt2

def pes(r1, r2, alpha):                         # arrays in angstrom and radians, V in cm-1
    morse = lambda r: 40000 * (1 - np.exp(-2.2 * (r - 0.96))) ** 2
    return morse(r1) + morse(r2) + 18000 * (alpha - math.radians(104.5)) ** 2

tri = T.Triatomic(T.Molecule.of("H", "O", "H"), pes, equilibrium=(0.96, 0.96, math.radians(104.5)))
grid = T.ValenceGrid.uniform((0.68, 1.41), 12, (math.radians(50), math.radians(160)), 16)
vib = tri.vibrations(grid, count=20)            # J = 0: energies, A1/B2 symmetry, (v1, v2, v3)
e, c, basis = tri.rotational_levels(vib, J=3)   # J = 3 in the contracted basis
res, details = vpt2.triatomic(tri)              # harmonic wavenumbers and VPT2 fundamentals
```

## Polyatomic molecules from a force field

`specnu.rovib.polyatomic` treats semirigid molecules of any size and shape with a quartic force field, either
your own or one from an [ab initio calculation](abinitio.md#anharmonic-constants). A `ForceField` offers two
ways to its levels:

| Method | What it does | Use it |
|---|---|---|
| `perturbation()` | Second-order perturbation theory, with resonances diagonalised | Fundamentals, $x_{rs}$, constants for a fit |
| `variational(quanta)` | Diagonalises Watson's full rotation–vibration Hamiltonian in products of harmonic oscillators | Overtones, strong mixing, line lists |

```python
from specnu.abinitio import Molecule, run

water = Molecule.from_xyz("""3

O 0 0 0.12
H 0 0.76 -0.47
H 0 -0.76 -0.47
""")
res = run(water, "hf", "sto-3g", optimize=True, anharmonic=True)
field = res.anharmonic.field
var = field.variational(8)                       # up to 8 quanta shared by all modes
print(var.position((1, 0, 0)), var.position((2, 0, 0)))    # cm-1 above the ground state
print(var.band_intensities(5))                   # km/mol from the ground state
j1 = var.levels(1)                               # rovibrational levels of J = 1
lines = var.line_list(jmax=4, temperature=296, count=15)
print(len(lines["nu"]), lines["intensity"].max())          # cm-1, cm/molecule
```

The Hamiltonian is

$$H = \sum_{\alpha\beta}(J_\alpha-\pi_\alpha)M_{\alpha\beta}(J_\beta-\pi_\beta)
+ \tfrac12\sum_r\omega_r p_r^2 + V - \tfrac14\sum_\alpha M_{\alpha\alpha},$$

where $M$ is the inverse inertia tensor as a function of the vibrations (in cm⁻¹) and $\pi$ the vibrational
angular momentum. Rotation is added by combining the lowest `count` vibrational states with the rotor
functions. Raise `quanta` and `count` until the levels stop moving. `count` must reach well above the states of
interest, because rotation mixes in higher ones.

A quartic polynomial can drop below its minimum far from equilibrium. If the basis reaches such a region the
levels are meaningless, and specnu stops with a message; use fewer quanta or `perturbation()`.

**Adjust to measured bands.** `refine` changes the harmonic wavenumbers so that the calculated origins
agree with observed ones and keeps the calculated anharmonic part:

```python
from specnu.rovib.polyatomic import refine

better, left = refine(field, {(1, 0, 0): 1594.75, (0, 1, 0): 3657.05, (0, 0, 1): 3755.93}, prior=0.3)
print(better.omega, left)                        # new wavenumbers, observed - calculated
```

(The start is far off here, because STO-3G is crude; the default `prior=0.03` suits good calculations.)

**Distortion constants.** `specnu.rovib.distortion.constants(field, "A")` gives the quartic and sextic constants
of Watson's reductions, by canonical transformations of the classical Hamiltonian that are correct to leading order.

## Vibronic bands: Franck–Condon factors

The strengths of the vibrational bands of an electronic transition follow from the overlap of the vibrational
states. `specnu.rovib.franck_condon` calculates them for two harmonic states whose geometry, wavenumbers and
normal modes all differ:

```python
from specnu.rovib.franck_condon import FranckCondon

fc = FranckCondon([300.0, 700.0], [350.0, 650.0], K=[0.2, 0.1])   # lower and upper state
bands = fc.bands(origin=20000.0, quanta=10)
for position, strength, label in zip(bands.position[:3], bands.intensity, bands.labels()):
    print(round(position, 1), round(strength, 4), label)
print(round(bands.covered, 4))                   # 1 if enough quanta were included
```

`K` is the displacement of the minimum along the modes of the upper state in $u^{1/2}$ Å, `J` the Duschinsky matrix
that mixes the modes. `from_results(lower, upper)` takes both from two ab initio calculations, for example of a
molecule and its cation, and returns the position of the 0–0 band too. `bands(temperature=...)` adds hot bands, and
`spectrum(x, width)` draws the progression.

## Other functions

| Function | Purpose |
|---|---|
| `Diatomic.numerov(v, J, guess)` | One level by Numerov–Cooley, as a check on the DVR |
| `band_constants(levels, v)` | $G_v$, $B_v$, $D_v$, $H_v$ of one vibrational level |
| `herman_wallis(lines, v', v'')` | Herman–Wallis coefficients of a band from the computed lines |
| `partition_function(levels, T)` | $Q(T)$ summed over all computed levels |
| `Triatomic.radau_levels(...)` | $J = 0$ levels in Radau coordinates, the independent check |
| `Triatomic.direct_levels(grid, J)` | $J > 0$ without contraction, for small grids |
| `vpt2.anharmonic(omega, phi3, phi4, B, zeta)` | VPT2 constants $x_{rs}$ from a quartic force field, with Fermi-resonance flags |
| `polyatomic.force_field(...)` | A `ForceField` from force constants, geometry and normal modes |
| `vpt2.diatomic(potential, mu)` | $\omega_e$, $\omega_e x_e$, $\alpha_e$ from the derivatives of a curve |

## Accuracy and convergence

- **Diatomics** need no settings. Check a result by solving again with `density=0.25` (finer) or
  with `Diatomic.numerov`. The two solvers agree to better than $10^{-6}$ cm⁻¹.
- **v max** should include every level you want to see, plus a margin for hot bands. Levels above the
  dissociation limit are left out, so a J block may hold fewer levels than $v_\text{max} + 1$.
- **Triatomics** depend on the grid. Raise `n_r` and `n_alpha` until the levels you care about stop
  moving. The defaults converge the lowest six $J = 0$ levels of the default surface to about
  0.005 cm⁻¹. For molecules with heavy atoms the wavefunctions are narrower, so use more angle points
  or a narrower range (from Python).
- **The contraction.** $J > 0$ levels converge from above as `states` grows. With all $J = 0$ states
  kept, the contracted result equals the direct one to $10^{-8}$ cm⁻¹. Ten to twenty states more
  than `bands` is usually enough.
- **Cost.** A diatomic with $J_\text{max} = 40$ takes about 10 ms. The default triatomic takes about
  1 s for $J = 0$ and a few ms per $J$ after that.

## How it was checked

| Check | Result |
|---|---|
| Morse analytic levels, $\omega_e = 1000$, $\omega_e x_e = 10$ cm⁻¹ | All 50 bound levels to $10^{-6}$ cm⁻¹; $E_0 = 497.5$, spacings 980 and 960 |
| Harmonic oscillator | Equal spacings to $10^{-9}$ |
| Stiff oscillator, rigid-rotor limit | $E_J = B_0 J(J+1)$ with $B_0 = B_e(1 + 3B_e/\omega)$, to $10^{-7}$ |
| ¹²C¹⁶O Morse model | $B_e = 1.9313$, $G(1) - G(0) = 2143.23$ cm⁻¹ |
| DVR against Numerov–Cooley | Better than $10^{-6}$ cm⁻¹ |
| Dunham fit of computed levels | $\omega_e$, $\omega_e x_e$, $B_e$, $\alpha_e$ (Pekeris), $D_e$ recovered |
| Hönl–London closure, Einstein A, intensity formulas | Exact |
| Line fit in the app | Recovers $B_e$, $\omega_e$, $\omega_e x_e$ from computed lines |
| Changing units | Frequencies scale exactly, intensities unchanged |
| Triatomic $G$ matrix | Equals Wilson–Decius–Cross to $10^{-10}$ in both frames |
| Valence coordinates against Radau coordinates | Within $5\times10^{-3}$ cm⁻¹ on converged grids |
| XY₂ symmetry blocks | Together equal the unsymmetrised spectrum |
| Contracted against direct basis | $10^{-8}$ cm⁻¹ |
| Bisector against bond frame, $J = 1$ | Within $10^{-3}$ cm⁻¹; a wrong sign of the Coriolis term gives 0.25 cm⁻¹ |
| Rigid rotor: energies and line strengths | Equal to specnu's asymmetric-top model |
| Line strengths in a rotated frame | Unchanged to $10^{-9}$ |
| VPT2 | $x_{11} = -\omega_e x_e$ exactly for Morse; triatomic fundamentals within 2 cm⁻¹ of the variational ones |

| Second-order effective Hamiltonian against the closed formulas for $x_{rs}$ | $10^{-9}$ cm⁻¹ |
| VPT2 against variational levels, masses 16 and 256 times larger | Error falls as the square of the small parameter |
| Variational polyatomic levels against the exact kinetic operator in bond coordinates ($J = 0$ and 2, heavy water-like molecule) | Within $5\times10^{-3}$ cm⁻¹ |
| $\alpha_r$ against variational $J = 1$ and 2, bent and linear molecules | Within 3–5 % of each constant |
| Sextic constants against classical trajectories | Error of the precession falls as $J^6$, and as $J^4$ without them |
| Franck–Condon factors | Poisson distribution, numerical integrals ($10^{-9}$), sum rule |

The tests are in `tests/test_polyatomic.py`, `tests/test_franck_condon.py`, `tests/test_rovib.py` and `tests/test_rovib_triatomic.py`. Set `SPECNU_SLOW=1` to
run the larger triatomic grids.

## Limitations

- Diatomics: single ¹Σ states, and Σ–Σ transitions between two states. There are no Π or Δ states,
  no spin–orbit coupling, no Born–Oppenheimer breakdown corrections and no quadrupole (Raman or
  homonuclear) intensities.
- Fitting of dimensionless shape parameters (extended Morse $b_i$) and of triatomic geometry
  parameters is possible from Python but not yet in the app.
- Triatomics: one built-in analytic surface in the app, and any Python function from code. The
  symmetry classification covers XY₂ (C₂ᵥ) in the bisector frame. Linear molecules and large-amplitude
  motion through linearity are not handled. In the electronic mode both states must use the same
  grid.
- Polyatomics: one minimum and a quartic force field in normal coordinates. Large-amplitude motions
  are treated by the models of [Large-amplitude motions](large-amplitude.md) instead. The method is
  practical up to about 5 or 6 atoms; the limits are 6000 vibrational functions and matrices of dimension 6000.
- Polyatomic line lists carry no nuclear-spin weights.
- Franck–Condon factors: harmonic states, and a transition dipole that does not depend on the geometry.

## References

- D. T. Colbert, W. H. Miller, *J. Chem. Phys.* **96**, 1982 (1992): sinc DVR.
- J. W. Cooley, *Math. Comput.* **15**, 363 (1961); R. J. Le Roy, *JQSRT* **186**, 167 (2017): Numerov–Cooley and LEVEL.
- J. L. Dunham, *Phys. Rev.* **41**, 721 (1932): Dunham expansion.
- C. L. Pekeris, *Phys. Rev.* **45**, 98 (1934): rotating Morse oscillator.
- E. B. Wilson, J. C. Decius, P. C. Cross, *Molecular Vibrations* (1955): the $G$ matrix.
- P. R. Bunker, P. Jensen, *Molecular Symmetry and Spectroscopy*, 2nd ed. (1998): rotor conventions, symmetry, intensities.
- S. N. Yurchenko, W. Thiel, P. Jensen, *J. Mol. Spectrosc.* **245**, 126 (2007): the general variational method.
- B. R. Johnson, W. P. Reinhardt, *J. Chem. Phys.* **85**, 4538 (1986); J. Tennyson et al., *Comput. Phys. Commun.* **163**, 85 (2004): Radau coordinates, sequential diagonalisation.
- J. C. Light, T. Carrington Jr., *Adv. Chem. Phys.* **114**, 263 (2000): DVR review.
- I. M. Mills, in *Molecular Spectroscopy: Modern Research* (1972); V. Barone, *J. Chem. Phys.* **122**, 014108 (2005): VPT2.
- J. K. G. Watson, *Mol. Phys.* **15**, 479 (1968) and **19**, 465 (1970): the rotation–vibration Hamiltonian.
- M. R. Aliev, J. K. G. Watson, in *Molecular Spectroscopy: Modern Research*, vol. III (1985): sextic constants.
- J. M. L. Martin et al., *J. Chem. Phys.* **103**, 2589 (1995): the test for Fermi resonances.
- T. E. Sharp, H. M. Rosenstock, *J. Chem. Phys.* **41**, 3453 (1964): Franck–Condon factors.
