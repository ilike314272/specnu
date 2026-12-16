# Core logic

Everything is 0-based unless noted. `APP`, `Doc:` and evidence tags are defined in the
[README](README.md).

## 1. What is compiled

`SpecViewDoc.cpp` holds nearly all logic. These files are **not** in `SpecView.vcxproj`,
so do not port from them as if they were live: `SpecViewDoc1.cpp` (older copy), `NLSQ.CPP`
(stub), `MATHUTIL.C` (twin), `Mod.h`, and four embedded models: `MODEL.CPP`, `AsyRot.cpp`,
`Linear.cpp`, `LinHF.cpp`.

## 2. Pipeline: constants to stick spectrum (Doc:363-653)

1. **Enumerate blocks.** `StartQN; do {...; NextQN} while (ContQN)`. The first block is
   always included.
2. **Diagonalise each block**, ground then excited. In microwave mode the excited list is
   a copy of the ground list.
3. **Label states.** Good quantum numbers come from the block. The others come from the
   basis function with the largest |coefficient|. The model's `Assign` may overwrite them.
4. **Loop over pairs**, both lists in energy order, and ask the model for an intensity.
   Keep the line if it is > 0.
5. **Frequency** = E_excited - E_ground. The old code stores this *without* Te; `specnu`
   adds Te once, here.
6. **Re-track assignments** to the new states.

### Parameters

| Index | Meaning | Note |
|---|---|---|
| 0 | Temperature, K | |
| 1 | Doppler width | HWHM |
| 2 | Natural (Lorentz) width | HWHM |
| 3 | Minimum intensity | |
| 4 | Space to skip | Unused; drop |
| 5 | Plot resolution | Export step only |
| 6 | Units | 0 cm-1, 1 MHz, 2 GHz |
| 7+ | Model-specific | |

### Intensity (inside the model; `AsyRotSkip/Model.cpp:274-361`, Read)

- `k/h = 1.380662e-23 / 6.626176e-34` Hz/K, converted to the working unit. Use CODATA
  values in the port; the difference is far below experimental precision.
- Weights: `norm = |wa|+|wb|+|wc|`; `a = sqrt(|wa|/norm)`, `b = sqrt(|wb|/norm)`,
  `c2 = |wc|/norm`.
- With Clebsch-Gordan coefficients CG(JL,K; 1,q; JU,K+q):
  `S1 = sum(q=0)`, `S2 = sum(q=-1) - sum(q=+1)`, `S3 = sum(q=-1) + sum(q=+1)`.
- `LS = (2JL+1) * [(a*S1 + 0.707*b*S2)^2 + 0.5*c2*S3^2]`. Use `1/sqrt(2)`, not 0.707.
- `BF = exp(-(EL-Emin)/kT) - exp(-(EU-Emin)/kT)`. Some models use only the first term
  (Audit), so make this a model attribute.
- Kept if `BF*LS >= minimum intensity`, `|dJ| <= 1`, and `|dKa| < MaxDltK` (strictly less).
- There is no partition function, so intensities are relative at each temperature.
- a- and b-type amplitudes are added before squaring and c-type after. This is correct for
  real I^r eigenvectors, where the c amplitude is imaginary (Q3, resolved).

### Old "fast" modes: drop

`CalculateFast` and `CalculateAcurate` shift energies by first-order perturbation and leave
intensities and labels stale. Full recalculation is fast enough for simple models. Measure
the large ones before adding any shortcut.

## 3. Numerical routines

| Old routine | Replace with | Behaviour that changes |
|---|---|---|
| `tred2` + `tqli` (reads lower triangle) | `numpy.linalg.eigh(H, UPLO="L")` | Output sorted; signs and degenerate bases differ. Never compare raw vectors |
| `indexx` | `numpy.argsort(kind="stable")` | Tie order |
| `gaussj`, `mrqmin`, `mrqcof`, `covsrt` | `scipy.optimize.least_squares` | Real convergence test; a singular fit is reported, not ignored |
| `func`, analytic | `dE/dC = v^T (dH/dC) v`; subtract for ground, 1 for Te | Pass the actual constants (defect N5) |
| `func`, numeric | Central difference, step scaled per constant | Old step is an absolute 0.001 for every constant |
| `CreateLineProfile` | `scipy.special.voigt_profile(x, dop/sqrt(2 ln 2), lor)` | Corrects the 20% area error |
| Grid contour fit | `differential_evolution`, then `least_squares` | Seeded and cancellable |
| Genetic algorithm | `differential_evolution(seed=...)` | Same |
| `CG1`, `SJS` | Closed forms or a cached exact Racah sum | No errors found by the audit |
| `TJS`, `c_`, `cg_` | Exact Racah sum | Old values are wrong (defect N2) |

### Line shape

Widths are HWHM: `G(x) = sqrt(ln2/pi)/dop * exp(-ln2 (x/dop)^2)`,
`L(x) = lor/pi / (x^2+lor^2)`.

The legacy Voigt is reproduced by `y = ln2*lor/dop` and `u = ln2*x/dop`, where the correct
form has `sqrt(ln2)` in both. It applies only when both widths are non-zero and within a
factor of 10. Keep it behind `profile="legacy"`.

### Fit (Doc:2512-2723)

- Parameters: ground constants, excited constants, Te offset. Only flagged ones vary.
- The Fit button needs *more* assignments than varied constants.
- The old driver runs 10 steps, resets lambda, runs 10 more. No convergence test.
- Report `sigma^2 = chisq/(n-p)`. Print the old `chisq/n` value only in a legacy summary.
- Blended lines: one measured position may be assigned to several transitions, and each
  currently counts as an independent observation. Add per-assignment weights and document
  the choice.

### State tracking

The old default is named "wavefunction quadratic", but compares sums of absolute
differences, and can map two old states to one new one. Replace it with squared overlaps
`|U^T V|^2` and `scipy.optimize.linear_sum_assignment` within each block. Update the
reference vectors only on accepted steps. Flag overlaps below 0.5.

## 4. Data types

```python
@dataclass(frozen=True)
class Block:                      # one diagonalised Hamiltonian block
    state_type: int
    good: tuple[int, ...]
    energies: NDArray             # (n,)
    vectors: NDArray              # (n, n), columns; may be complex
    labels: NDArray               # (n, n_qn) integers, value * base

@dataclass(frozen=True)
class StateRef:                   # survives recalculation; a list position does not
    good: tuple[int, ...]
    order: int                    # energy rank within the block

@dataclass(frozen=True)
class LineList:                   # columns, not objects
    freq: NDArray                 # absolute, includes Te
    intensity: NDArray
    lower: NDArray                # indices into the flat level tables
    upper: NDArray

@dataclass
class Assignment:
    id: str                       # UI rows use this, never the row number
    lower: StateRef
    upper: StateRef
    observed: float               # absolute
    weight: float = 1.0
    active: bool = True
```

## 5. Model contract

### Old DLL interface

21 C functions: `Name StaNum StName ConNum ConName InitCo ParNum ParName InitPa QNnumG
QNnumB QNName QNBase StartQN ContQN NextQN HamSize Hamilt DHamilt Assign Inten`.

Rules needed when reading old model source:

- The host allocates every array, uninitialised. `Hamilt` must clear its matrix.
- Quantum numbers are integers holding value x base (base 1 or 2); 7/2 is stored as 7.
- `Assign(type, vector, qn, order)`: `order` is the 0-based energy rank in the block.
- `Inten`'s `*cont` is FALSE only on the first call, a signal to capture the lowest
  energy, kT and weights in static variables. Setting it FALSE skips the remaining upper
  states.

### New protocol

```python
class Model(Protocol):
    name: str
    legacy_names: tuple[str, ...]         # names found in .svw files
    state_types: Sequence[StateType]      # constants + defaults, quantum numbers + bases
    parameters: Sequence[Parameter]       # model-specific only
    population: Literal["difference", "lower"]

    def blocks(self, st: int, params) -> Iterable[tuple[int, ...]]: ...
    def hamiltonian(self, st: int, constants, good) -> NDArray: ...
    def basis(self, st: int, good) -> NDArray: ...
    def dhamiltonian(self, st: int, constants, good, k: int) -> NDArray: ...
    def label(self, st: int, good, energies, vectors, basis) -> NDArray: ...
    def line_strengths(self, lower: Block, upper: Block, params) -> NDArray: ...
```

- The host owns Emin, kT, Boltzmann factors and the intensity cut-off.
- A base class supplies `label` (largest coefficient) and `dhamiltonian` (finite
  difference).
- `LinearModel` is for Hamiltonians linear in their constants: it caches `dH_k` and builds
  `H = sum(c_k dH_k)`, which makes derivatives exact.
- Do **not** assume linearity. Some two-state models contain `D*cos(theta)` with theta a
  constant, and their old derivatives are wrong for that reason (Audit).
- Complex Hamiltonians stay complex. The old code doubles them into real matrices, which
  makes every level appear twice (Audit).

## 6. Porting order

Counts are `.svw` files in `Specview/` naming each model. Many are working copies, so treat
them as a hint.

| Order | Model | Files | Source | Notes |
|---|---|---|---|---|
| Pilot | `Asym.Rotor.Skip` | 0 | `SpecView_Models_Liu/AsyRotSkip/Model.cpp` | 361 lines, linear, integer J |
| 1 | `Asym.Rotor(&spin-rot.) case B Watson` | 70 | `Specview Models_Others/Shenghai2/AsyRotB/AsyRotB_Vadim.cpp` | 15 constants, 16 parameters; QNs J, N, K, P. A second 1,409-line version exists |
| 2 | `Methoxy_Liu` | 19 | `Methoxy_Models/Methoxy_liu/Methoxy_Liu.cpp` | 24 ground / 28 excited constants, 51 parameters; about 19 copies, confirm which |
| 3 | `Asym.Rotor(&spin-rot. C1 symmetry) case B Watson` | 18 | not found by name; DLL is `asyrot_par.dll` | Likely a variant of order 1; ask the user |
| 4 | `Linear Doublet` | 16 | `specview_BAK/Model_Source/diat2.cpp` | |
| 5 | `Asym.Rotor(&spin-rot.)` | 12 | `APP/AsyRot.cpp` | Small step from order 1 |
| 6 | `AsySRcomplex`, `AsySRcomplex2stsMulti` | 13 | `SpecView_Models_Liu/` | Complex; in active use for alkoxy radicals according to the models' Readme |
| ? | `SOCJT` | 36 | none found in C/C++ source | Dropped by the user |

`Specview/GPT/` holds 2022-2024 rewrites of `Methoxy_Liu` and `AsySRcomplex2stsMulti`. The
"fully optimized" one has 251 lines against 2,924 in the original, so assume it is
incomplete until compared.

### Known physics doubts in the old models

From `Specview/remaining problems with specview models.txt`, the author's own notes:

- Spin-rotation doublet intensities are usually reversed against experiment.
- The three off-diagonal spin-rotation constants are suspect in
  `AsymSR2stcomplexMulti`.
- The imaginary part is not fully swappable in the complex asymmetric-top model.
- The order of summing and squaring dipole components is unresolved.

Record these in the docstring of any affected port. Do not "fix" them without a reference
calculation.

### Tests every model must pass

1. H is Hermitian for random constants.
2. `dhamiltonian` agrees with finite differences at random, non-default constants.
3. Labels do not depend on the constants passed to `basis`.
4. Closed-form limits where they exist (for example J=1: A+B, A+C, B+C).
5. Axis relabelling leaves energies unchanged, where the physics says it should.
6. Reproduces old exports where available, with known defects accounted for.
