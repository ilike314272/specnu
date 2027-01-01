# Inversion and internal rotation

Some vibrations are not small. The nitrogen atom of NH₃ tunnels through the plane of the hydrogen
atoms, and a methyl group turns past a low barrier into the next of three equal positions. Such a
motion splits every rotational level, and the splittings are large enough to show in the spectrum.

| Tool | Name in Python | Use it for |
|---|---|---|
| Symmetric top with inversion (NH3) | model `symmetric-top-inversion` | The microwave, rotation–inversion and vibration–inversion spectra of NH₃, ND₃ and similar molecules |
| Asymmetric top with a methyl internal rotor | model `internal-rotor` | The A and E lines of acetaldehyde-type molecules, in the torsional ground state and in excited torsional states |
| One-dimensional solver | `specnu.rovib.large_amplitude` | Levels and tunnelling splittings from a potential, and the constants of the two models |

Both models are effective Hamiltonians with constants that can be fitted. The solver starts from a
potential and a geometry instead.

## Symmetric top with inversion

For XY₃ molecules such as NH₃. Name in Python: `symmetric-top-inversion`. Every level $(J, K)$ is a pair:
the lower component s ($0^+$), even under inversion, and the upper component a ($0^-$), odd under inversion.

### Energies

With $X = J(J+1)$, $K = |k|$ and $t = -1$ for s, $+1$ for a,

$$
\begin{aligned}
E ={}& B X + (C - B) K^2 - D_J X^2 - D_{JK} X K^2 - D_K K^4 \\
&+ H_J X^3 + H_{JK} X^2 K^2 + H_{KJ} X K^4 + H_K K^6
 + \left(-2C\zeta + \eta_J X + \eta_K K^2\right) k l + \tfrac{t}{2}\,\Delta(J, K) ,
\end{aligned}
$$

where the inversion splitting of the level is the expansion

$$
\Delta(J, K) = \Delta_0 + \Delta_J X + \Delta_K K^2 + \Delta_{JJ} X^2 + \Delta_{JK} X K^2 + \Delta_{KK} K^4 + \dots
$$

| Constant | Meaning |
|---|---|
| B, C | Rotational constants across and along the axis, means of s and a |
| DJ, DJK, DK, HJ, HJK, HKJ, HK | Centrifugal distortion, means of s and a |
| inv0 | $\Delta_0$, the splitting at $J = K = 0$ |
| invJ, invK | $\Delta_J = B_a - B_s$ and $\Delta_K = (C - B)_a - (C - B)_s$ |
| invJJ, invJK, invKK | Fourth-order terms: minus the differences of $D_J$, $D_{JK}$ and $D_K$ |
| invJJJ, invJJK, invJKK, invKKK | Sixth-order terms: the differences of $H_J$, $H_{JK}$, $H_{KJ}$ and $H_K$ |
| h3 | $h_3 (J_+^6 + J_-^6)$: splits the $K = 3$ levels into $A_1$ and $A_2$, to first order by $2h_3 (J+3)!/(J-3)!$ |
| Czeta, etaJ, etaK | Coriolis coupling in a degenerate (E) vibrational state |
| q | ℓ-type interaction in an E state (see below) |
| E state | 1 for a degenerate vibrational state ($\nu_3$, $\nu_4$), 0 otherwise. Not fitted |
| 2I | Twice the spin of the Y nuclei, used by `spin_weights_for`. Not fitted |

The ℓ-type interaction connects $k$ with $k + 2$ and $l = -1$ with $l = +1$ by the matrix element
$\frac{q}{2}\sqrt{[X - k(k+1)][X - (k+1)(k+2)]}$.

The zero of energy is the mean of the two $J = 0$ levels. If you have separate constants for the s and
the a levels, `split_constants` converts them:

```python
from specnu.models.inversion import split_constants

c = split_constants(s={"G": 0.0, "B": 9.9468, "C": 6.2271}, a={"G": 0.7934, "B": 9.9418, "C": 6.2291})
print(c["B"], c["inv0"], c["invJ"], c["invK"])
```

### Labels, missing levels and spin weights

A level is written `J(K) s` or `J(K) a`, with a sign ± for the two components of $K > 0$ and $l$ in an E
state, for example `3(3)+ a`. The sign is that of $(|k,l\rangle \pm |{-k},{-l}\rangle)/\sqrt{2}$.

Exchanging two of the Y nuclei sorts the levels into the species $A_1$, $A_2$ and $E$. Levels with
$k - l$ not divisible by 3 are E. For three nuclei of spin ½ the $A_1$ levels do not exist. With $K = 0$
in the ground state these are the s levels with even $J$ and the a levels with odd $J$: the lowest
level of ortho-NH₃ is `0(0) a`. The $K = 3, 6, \dots$ levels have one allowed component out of two.

| Y nuclei | A1 | A2 | E, per component |
|---|---|---|---|
| spin ½ (NH₃) | 0 | 4 | 1 |
| spin 1 (ND₃) | 10 | 1 | 4 |

The NH₃ weights are set when you choose the model. The two components of an E level are separate levels
here, so E counts once for each: a $K = 1$ level has $2 \times 1$ nuclear-spin states and a $K = 3$ level has 4.

### Transitions

- $\mu_a$ lies along the axis and changes sign in the inversion, so it connects s and a with
  $\Delta K = 0$. In *rotational* mode it is the permanent dipole moment. It gives the inversion lines
  ($\Delta J = 0$, near 24 GHz in NH₃) and the rotation–inversion lines ($\Delta J = 1$). In a band it
  gives a parallel band, such as $\nu_2$, whose two halves a ← s and s ← a are
  $\Delta_0' + \Delta_0''$ apart. Set **E state** of the excited state to 0 for such a band.
- $\mu_b$ is the transition moment of a perpendicular band from an A to an E state, such as $\nu_4$. It
  connects s with s and a with a, $\Delta k = \Delta l = \pm 1$. This is the kind of band that the model
  starts with; its Coriolis constant is only an example.

The inversion lines $J = K$ of NH₃ with the default constants. They are weak next to the rotation–inversion
lines at higher frequency, so the intensity cutoff is lowered:

```python
from specnu import Session

s = Session("symmetric-top-inversion")
s.update({"mode": "rotational", "params": {"mu_a": 1.47, "mu_b": 0.0, "jmax": 10, "temperature": 200.0,
                                           "cutoff": 1e-7}})
r = s.simulate()
for i, f in enumerate(r.lines.freq):
    lo, up = r.lower.qn[r.lines.lower[i]], r.lower.qn[r.lines.upper[i]]
    if lo[0] == up[0] == lo[1] and up[0] <= 4 and lo[3] > 0:
        print(s.model.format_qn(lo), round(f * 29979.2458, 1), "MHz")
```

The defaults of `inv0` to `invKK` are a fit to 17 inversion lines of ¹⁴NH₃ up to $J = 7$, which they
reproduce to 5 MHz or better. The other defaults are close to NH₃. Quadrupole hyperfine structure is not included.

## Asymmetric top with a methyl internal rotor

For molecules with one threefold rotor and a plane of symmetry, such as acetaldehyde, methyl formate or
acetic acid. Name in Python: `internal-rotor`. The model works in the *rho-axis system* (RAM). Its
$a$ axis lies along the vector $\vec{\rho}$ that couples the torsion to the rotation, and the $ab$
plane is the plane of symmetry:

$$
\begin{aligned}
H ={}& A J_a^2 + B J_b^2 + C J_c^2 + D_{ab}(J_a J_b + J_b J_a)
 + \left(F + F_J J^2 + F_K J_a^2\right)(p_\alpha - \rho J_a)^2 \\
&+ \tfrac{1}{2}V_3 (1 - \cos 3\alpha) + \tfrac{1}{2}V_6 (1 - \cos 6\alpha)
 + \tfrac{1}{2}(1 - \cos 3\alpha)\left[V_{3J} J^2 + V_{3K} J_a^2 + V_{3bc}(J_b^2 - J_c^2)\right] + H_\text{dist} .
\end{aligned}
$$

| Constant | Meaning |
|---|---|
| A, B, C | Rotational constants in the rho-axis system. $A$ does not contain the term $F\rho^2$ |
| Dab | Off-diagonal rotational constant that remains in these axes |
| F | Internal rotation constant |
| rho | Length of $\vec{\rho}$, a number without a unit |
| V3, V6 | Barrier terms |
| DJ, DJK, DK, dJ, dK | Quartic distortion as in the [asymmetric top](models.md#asymmetric-top), in these axes |
| FJ, FK, V3J, V3K, V3bc | Torsion–rotation distortion |
| vt max | Highest torsional state, 0 to 4. Not fitted |
| n_t | Number of torsional functions kept for each $K$ in the second step. Not fitted |

Torsion and rotation are solved in two steps. First the torsional part is solved for each $K$ in 21 functions
$e^{im\alpha}$. Its lowest `n_t` functions are then combined with the rotation. The default of 7
reproduces the full product basis to $10^{-7}$ cm⁻¹ for $v_t \le 2$ at $J = 10$ with the default
constants; raise it for higher torsional states. The 21 functions are enough for $V_3/F$ up to about 800.

**A and E levels.** The torsional functions with $m = 3n$ belong to the A levels, those with $m = 3n \pm 1$
to the E levels. Tunnelling between the three wells separates them, so lines come in A–E pairs. Each E
level stands for both signs of $m$. For a CH₃ group an A and an E level have the same total nuclear-spin
weight (4 : 4), so the default weights of 1 are right. For CD₃, set 11 : 16. Lines connect A with A and E
with E only.

**Labels.** A level is written `J(Ka,Kc) A` or `J(Ka,Kc) E`, followed by `vt=…` in an excited torsional
state. $v_t$, $K_a$ and $K_c$ are those of the product of a torsional function and a rigid-rotor
function with the largest overlap. In the E levels the two partners of a $K_a$ pair are mostly states of
$+K$ and $-K$; $K_c$ then only says which of the two lies lower ($K_a + K_c = J + 1$).

**Energies.** They count from the bottom of the torsional potential, so the lowest level includes the
torsional zero-point energy.

**Dipole.** $\mu_a$, $\mu_b$ and $\mu_c$ are components in the rho axes and do not depend on $\alpha$.
Torsional bands ($\Delta v_t \ne 0$) get only the intensity that they borrow from the rotational lines.

### From the structure to the constants

With the rotational constants in the principal axes, the angle between the methyl axis and the $a$ axis, and
the moment of inertia $I_\alpha$ of the methyl group about its own axis,

$$
\rho_g = \cos(g, \text{top})\,\frac{G}{F_0}, \qquad F_0 = \frac{\hbar^2}{2 I_\alpha}, \qquad
F = \frac{F_0}{1 - \sum_g \cos^2(g, \text{top})\,G/F_0}, \qquad G = A, B .
$$

Turning the axes about $c$ until $a$ lies along $\vec{\rho}$ gives $A$, $B$ and $D_{ab}$:

```python
from specnu.rovib.large_amplitude import torsion_constants

print(torsion_constants(A=1.9, B=0.34, C=0.30, angle=24.0, inertia=3.2))
```

The start values of the model resemble acetaldehyde. They are not a published set of constants.

```python
s = Session("internal-rotor")
s.update({"mode": "rotational", "params": {"mu_a": 2.4, "mu_b": 1.2, "jmax": 8, "temperature": 20.0}})
r = s.simulate()
for q, e in zip(r.lower.qn[:12], r.lower.energy[:12]):
    print(s.model.format_qn(q), round(e, 5))
```

## Levels from a potential

`specnu.rovib.large_amplitude` solves

$$
H = -\frac{d}{dx} F(x) \frac{d}{dx} + V(x), \qquad F(x) = \frac{\hbar^2}{2\mu(x)},
$$

for one coordinate whose reduced mass depends on the position. Energies are in cm⁻¹. For $x$ in Å and a
mass in u, $F = 16.8576/\mu$; for an angle in radians use the moment of inertia in u Å² in the place of $\mu$.

| Function | Use |
|---|---|
| `inversion_levels(V, F, x0, x1)` | A coordinate between two walls, for example a double minimum |
| `torsion_levels(V, F, sigma=, shift=, fold=)` | An angle with a periodic potential. `V` is a function, or the barriers $(V_3, V_6, \dots)$ |
| `Umbrella(r, x, y)` | The inversion of XY₃ with rigid bonds: $F$, $B$ and $C$ as functions of the angle |
| `double_minimum(barrier, beta_e)` | The potential $V_b\,[(\beta/\beta_e)^2 - 1]^2$ |
| `inversion_constants(umbrella, V, pair)` | Constants for `symmetric-top-inversion` |
| `torsion_constants(A, B, C, angle, ...)` | Constants for `internal-rotor` |

The result has the energies, the functions on a grid, `splittings()`, and `expectation(f)` and `matrix(f)`
for any function $f(x)$.

For XY₃ the coordinate is the angle $\beta$ of the bonds with the plane of the planar molecule. With
$\mu_z = 3m_Y m_X/(3m_Y + m_X)$ and the bond length $r$,

$$
I(\beta) = r^2\left(\mu_z \cos^2\beta + 3m_Y \sin^2\beta\right), \qquad F(\beta) = \frac{\hbar^2}{2I(\beta)} .
$$

Two parameters place the inversion levels of NH₃ up to 1900 cm⁻¹ (observed at 932.4, 968.1, 1597 and
1882 cm⁻¹) within 2 % and give the splitting of the lowest pair, 0.793 cm⁻¹, within 8 %. The same potential
gives those of ND₃:

```python
import numpy as np
from specnu.rovib.large_amplitude import Umbrella, double_minimum, inversion_constants

V = double_minimum(barrier=1950.7, beta_e=np.radians(23.13))
for name, molecule in (("NH3", Umbrella(1.0156, "N", "H")), ("ND3", Umbrella(1.0156, "N", "D"))):
    lv = molecule.levels(V)
    print(name, np.round(lv.energy[:5] - lv.energy[0], 2), "splitting", round(lv.splittings()[0], 4))
print(inversion_constants(Umbrella(1.0156), V))
```

The tunnelling splitting of a methyl group with $V_3 = 400$ cm⁻¹ in each of the lowest three states:

```python
from specnu.rovib.large_amplitude import torsion_levels

A, E = (torsion_levels((400.0,), 5.6, sigma=sigma, levels=3).energy for sigma in (0, 1))
print(np.round(E - A, 4))
```

## Limitations

- Inversion model: no interaction between s and a through terms with $\Delta k = \pm 3$, no interaction
  between vibrational states, and no perpendicular bands between two E states.
- Internal rotor: one rotor, threefold, with its axis in a plane of symmetry. No interaction of the
  torsion with other vibrations.
- The one-dimensional solver keeps all other coordinates fixed. It leaves out the small
  pseudopotential that a full treatment of the kinetic energy adds, and its constants are zero-order
  estimates: for NH₃, $B$ and $C$ come out within 2 % but $\Delta_J$ and $\Delta_K$ at about half and two thirds
  of the observed values. Use them as start values of a fit.
- No full-dimensional variational calculation for these molecules.

## How it is checked

- `tests/test_inversion.py`: seven inversion lines of NH₃ from the JPL catalogue to 1 MHz and the rotation–inversion line
  at 572.5 GHz; the missing levels; the spin weights against a count of the spin functions; the
  [symmetric top](models.md#symmetric-top-a-or-e-state) as the limit without splitting; the full matrix with
  $h_3$ and $q$; conservation of the nuclear-spin species by every line; and the strength sums.
- `tests/test_internal_rotor.py`: the full product basis in the principal axes, with a two-component
  $\vec{\rho}$ and no contraction, to $10^{-8}$ cm⁻¹; the free rotor in closed form; the rigid rotor with its
  labels for a high barrier; line strengths in turned axes against the asymmetric top; the sum rule; and a
  fit that recovers $\rho$, $V_3$ and $D_{ab}$.
- `tests/test_large_amplitude.py`: the harmonic oscillator, Mathieu functions, a problem with a
  position-dependent mass that has a closed solution, the sinc DVR, and the kinetic energy of the
  umbrella motion from the velocities of its atoms.

## References

- C. H. Townes, A. L. Schawlow, *Microwave Spectroscopy*, McGraw-Hill (1955), chapter 12.
- D. Papoušek, M. R. Aliev, *Molecular Vibrational-Rotational Spectra*, Elsevier (1982).
- P. R. Bunker, P. Jensen, *Molecular Symmetry and Spectroscopy*, 2nd ed., NRC Research Press (1998).
- C. C. Lin, J. D. Swalen, *Rev. Mod. Phys.* 31 (1959) 841.
- E. Herbst, J. K. Messer, F. C. De Lucia, P. Helminger, *J. Mol. Spectrosc.* 108 (1984) 42.
- J. T. Hougen, I. Kleiner, M. Godefroid, *J. Mol. Spectrosc.* 163 (1994) 559.
