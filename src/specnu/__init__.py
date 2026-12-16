"""specnu: simulate, assign and fit rotationally resolved molecular spectra.

    python -m specnu              # open the web app
    import specnu; s = specnu.Session(); s.simulate()
"""
__version__ = "0.1.0"

from .models import get_model, list_models, register_model
from .session import Session


def launch(session=None, **kw):
    """Start the web app. See :func:`specnu.server.launch`."""
    from .server import launch as _launch
    return _launch(session, **kw)


__all__ = ["Session", "launch", "get_model", "list_models", "register_model", "__version__"]
