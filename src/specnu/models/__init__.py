from .asymmetric_top import AsymmetricTop
from .base import Constant, Model
from .doublet import CoupledStates, SpinRotationC1
from .linear import LinearDoublet, LinearSinglet
from .multiplet import AsymmetricMultiplet, LinearMultiplet, SymmetricTopE
from .quadrupole import QuadrupoleTop
from .s_reduction import SReducedTop
from .spin_rotation import SpinRotation
from .symmetric_top import SymmetricTop

_registry: dict[str, Model] = {}


def register_model(model: Model) -> None:
    """Make a model available by name, replacing any model with the same name."""
    _registry[model.name] = model


def get_model(name: str) -> Model:
    try:
        return _registry[name]
    except KeyError:
        raise ValueError(f"Unknown model {name!r}. Available: {', '.join(_registry)}") from None


def list_models() -> list[str]:
    return list(_registry)


register_model(AsymmetricTop())
register_model(SpinRotation())
register_model(SpinRotationC1())
register_model(CoupledStates())
register_model(LinearSinglet())
register_model(LinearDoublet())
register_model(AsymmetricMultiplet())
register_model(LinearMultiplet())
register_model(SymmetricTopE())
register_model(SymmetricTop())
register_model(SReducedTop())
register_model(QuadrupoleTop())

__all__ = ["Constant", "Model", "get_model", "list_models", "register_model"]
