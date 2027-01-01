"""The molecular models and the registry that finds them by name (``get_model("asymmetric-top")``)."""
from .asymmetric_top import AsymmetricTop
from .asymmetric_polyad import AsymmetricPolyad
from .atoms import Atom, AtomField
from .base import Constant, Model
from .doublet import CoupledStates, SpinRotationC1
from .linear_coupled import LinearCoupled
from .linear_open import LinearOpenHyperfine
from .linear import LinearDoublet, LinearSinglet
from .magnetic_dipole import LinearMagneticDipole
from .multiplet import AsymmetricMultiplet, LinearMultiplet, SymmetricTopE
from .quadrupole import QuadrupoleTop
from .s_reduction import SReducedTop
from .fields import StarkZeemanDoublet, StarkZeemanLinear, StarkZeemanTop
from .hyperfine import HyperfineLinear, HyperfineTop
from .internal_rotor import InternalRotor
from .inversion import SymmetricTopInversion
from .radical_hyperfine import RadicalHyperfine
from .raman import RamanAsymmetricTop, RamanLinear, RamanSymmetricTop
from .rovib_bands import LinearPolyad, SymmetricTopPolyad
from .spherical_polyad import SphericalTopOhPolyad, SphericalTopPolyad
from .spherical_top import SphericalTopF2, SphericalTopGround
from .spherical_top_oh import SphericalTopF1u, SphericalTopOh
from .spin_rotation import SpinRotation
from .symmetric_top import SymmetricTop

_registry: dict[str, Model] = {}


def register_model(model: Model) -> None:
    """Make a model available by name, replacing any model with the same name."""
    _registry[model.name] = model


def get_model(name: str) -> Model:
    """The registered model called `name`; ValueError if there is none."""
    try:
        return _registry[name]
    except KeyError:
        raise ValueError(f"Unknown model {name!r}. Available: {', '.join(_registry)}") from None


def list_models() -> list[str]:
    """Names of the registered models, in the order they were registered."""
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
register_model(SymmetricTopInversion())
register_model(InternalRotor())
register_model(SReducedTop())
register_model(SphericalTopGround())
register_model(SphericalTopF2())
register_model(SphericalTopOh())
register_model(SphericalTopF1u())
register_model(SphericalTopPolyad())
register_model(SphericalTopOhPolyad())
register_model(HyperfineTop())
register_model(HyperfineLinear())
register_model(StarkZeemanTop())
register_model(StarkZeemanLinear())
register_model(StarkZeemanDoublet())
register_model(RamanLinear())
register_model(RamanSymmetricTop())
register_model(RamanAsymmetricTop())
register_model(LinearPolyad())
register_model(SymmetricTopPolyad())
register_model(AsymmetricPolyad())
register_model(LinearOpenHyperfine())
register_model(LinearCoupled())
register_model(RadicalHyperfine())
register_model(LinearMagneticDipole())
register_model(Atom())
register_model(AtomField())


def _rovibrational():
    from ..rovib import register     # imported late: it uses register_model from here
    register()


_rovibrational()
register_model(QuadrupoleTop())

__all__ = ["Constant", "Model", "get_model", "list_models", "register_model"]
