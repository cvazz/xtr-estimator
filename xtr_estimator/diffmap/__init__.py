"""Difference-map calculation: registry + built-in methods + the stage entry point."""

from . import methods  # noqa: F401  (imports register the built-in methods)
from .api import diffmap_calculator
from .registry import (
    MethodResult,
    available_methods,
    get_diffmap_method,
    get_diffmap_params_class,
    register_diffmap,
)

__all__ = [
    "diffmap_calculator",
    "register_diffmap",
    "get_diffmap_method",
    "get_diffmap_params_class",
    "available_methods",
    "MethodResult",
]
