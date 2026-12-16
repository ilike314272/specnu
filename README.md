# specnu

Simulate, assign and fit rotationally resolved molecular spectra, in a local web page.

Needs Python 3.11 or newer, numpy and scipy. From this folder, in PowerShell:

```powershell
pip install -e .
python -m specnu
```

`python -m specnu scan.dat` opens a measured spectrum, and `project.json` a saved project. The
page is served to this computer only.

Optional, for speed on Windows with Visual Studio C++ installed:

```powershell
python -m specnu.native.build
```

From Python:

```python
import specnu

s = specnu.Session()
s.update({"constants": {"ground": {"A": 5.656, "B": 1.452, "C": 1.157}}})
s.load_data("scan.dat")
specnu.launch(s)
```

Tests: `python -m unittest`. Design and status: [docs/agents](docs/agents/README.md).
