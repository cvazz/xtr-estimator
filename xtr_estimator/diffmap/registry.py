"""Difference-map method registry.

A method is a callable ``(mapset, params) -> MethodResult`` where ``params`` is the
method's own typed parameter model (see :mod:`xtr_estimator.diffmap.methods`).
Register a new one with ``@register_diffmap("name", params=MyParams)`` — a
one-file change; the config's ``method`` string is validated against this registry
at call time, and ``params`` supplies its defaults + which knobs it accepts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Type

from meteor import rsmap


@dataclass
class MethodResult:
    """A computed diffmap and, if an optimization ran, the weights to cache."""

    diffmap: rsmap.Map
    optimized: Optional[dict] = None  # {"k_weight": .., "tv_weight": ..}


DiffmapMethod = Callable[..., MethodResult]

# name -> (function, params-class). params-class is None for methods that take no
# tunable parameters (or dummy test methods registered without one).
_REGISTRY: dict[str, tuple[DiffmapMethod, Optional[Type]]] = {}


def register_diffmap(
    name: str, *, params: Optional[Type] = None
) -> Callable[[DiffmapMethod], DiffmapMethod]:
    def decorator(fn: DiffmapMethod) -> DiffmapMethod:
        if name in _REGISTRY:
            raise ValueError(f"diffmap method {name!r} already registered")
        _REGISTRY[name] = (fn, params)
        return fn

    return decorator


def get_diffmap_method(name: str) -> DiffmapMethod:
    try:
        return _REGISTRY[name][0]
    except KeyError:
        raise ValueError(
            f"Unknown diffmap method {name!r}. Available: {available_methods()}"
        )


def get_diffmap_params_class(name: str) -> Optional[Type]:
    """Return the params model class registered with ``name`` (or ``None``)."""
    try:
        return _REGISTRY[name][1]
    except KeyError:
        raise ValueError(
            f"Unknown diffmap method {name!r}. Available: {available_methods()}"
        )


def available_methods() -> list[str]:
    return sorted(_REGISTRY)
