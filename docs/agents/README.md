# SpecView to `specnu`: migration docs

SpecView is a Windows-only C++/MFC desktop app that simulates, assigns and fits
rotationally resolved molecular spectra. These documents plan its replacement: a
cross-platform Python library, `specnu`, that you import and run to open a local
web UI, in the style of Jupyter or Gradio.

**Status (2026-12-31):** `python -m specnu` simulates, loads data, assigns, fits and saves, with 30
models: the original effective-Hamiltonian models (asymmetric tops in the A and S reductions, with
quadrupole hyperfine structure; symmetric tops in A or E states; doublet, coupled-state and any-spin
models; linear molecules; ²E symmetric tops), spherical tops, hyperfine structure of up to three
nuclei, Stark and Zeeman models, Raman models, polyads, and variational diatomic and triatomic
models from a potential (`rovib/`). It assigns automatically (`autoassign.py`), fits whole spectra
(`profilefit.py`), reports full fit statistics (`fit.py`, `stats.py`), reads and writes exchange
line-list formats (`linelists.py`), and computes starting constants ab initio (`abinitio/`). It
opens `.svw` and `.asn` files of the old models (`legacy.py`). Slow results are cached in SQLite
(`cache.py`). The simulation, the ab initio integrals and the rovibrational solvers have optional
compiled versions, optimized for Intel Alder Lake CPUs
([benchmarks](../../src/specnu/docs/benchmarks.md)). SOCJT is left out on purpose.

User documentation is in [src/specnu/docs](../../src/specnu/docs/index.md); run
`python -m specnu docs` to read it in the browser. The developer guide is
[developer.md](../../src/specnu/docs/developer.md). The clean-room specifications used for the newer
features are in [docs/cleanroom](../cleanroom/pgopher-spec.md). Where a plan in 01–06 differs from
the code, the code and [07-contracts.md](07-contracts.md) win.

```python
import specnu as sn

s = sn.Session(model="asymmetric-top")
s.update({"constants": {"ground": {"A": 5.656, "B": 1.452, "C": 1.157}}})
s.load_data("scan.dat")
sn.launch(s)          # opens http://127.0.0.1:<port> in the browser
```

## Read in this order

| Doc | For | Answers |
|---|---|---|
| [01-blueprint.md](01-blueprint.md) | user, agents | Why the app fails, the target design, phases, decisions needed |
| [02-core-logic.md](02-core-logic.md) | agents | How a spectrum is calculated and fitted; the model contract; which models to port |
| [03-desktop-io.md](03-desktop-io.md) | agents | Windows dependencies and replacements; file formats; server security |
| [04-ui-api.md](04-ui-api.md) | agents, user | Python API, HTTP API, and a parity checklist for every old command |
| [05-code-errors.md](05-code-errors.md) | agents, user | Defects in the old code and what the port must do instead |
| [06-tasks.md](06-tasks.md) | agents | Ordered work items with acceptance tests |
| [07-contracts.md](07-contracts.md) | agents | The interfaces as built: native, data, fit, HTTP, JSON |
| [08-reference-models.md](08-reference-models.md) | agents, user | Which reference models and old files are right, and how they are converted |

If you only read one, read the blueprint.

## Conventions

- The old source is in `Specview/`, which git ignores. It is **read-only reference**:
  never edit, build into, or commit it.
- `APP` = `Specview/Specview - Win10/SpecView-win10`. `Doc:275` = `APP/SpecViewDoc.cpp`
  line 275. `View:` = `SpecViewView.cpp`.
- Evidence tags:
  - **Tested**: reproduced numerically or against real files.
  - **Read**: confirmed in the source by the coordinating agent.
  - **Audit**: reported by an audit agent with a line reference, not rechecked.
    Reread the cited lines before relying on it.
- Nothing was built or run from the old app itself. Some model sources were compiled on their own (08). Crash and hang claims come from reading
  the code, not from observing it.
