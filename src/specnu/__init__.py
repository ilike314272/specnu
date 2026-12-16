"""specnu: simulate, assign and fit rotationally resolved molecular spectra.

    python -m specnu              # open the web app
    import specnu; s = specnu.Session(); s.simulate()
"""
import os as _os

# Hamiltonian blocks are small (2J+1). Threaded BLAS is 2-3x slower on them because the
# threads fight over cache, so BLAS runs single-threaded and specnu threads over blocks.
# This only works if numpy has not been imported yet; a value set by the user wins.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "0.1.0"

from .models import get_model, list_models, register_model  # noqa: E402
from .session import Session  # noqa: E402


def launch(session=None, **kw):
    """Start the web app. See :func:`specnu.server.launch`."""
    from .server import launch as _launch
    return _launch(session, **kw)


__all__ = ["Session", "launch", "get_model", "list_models", "register_model", "__version__"]
