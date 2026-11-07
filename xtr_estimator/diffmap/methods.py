"""Built-in difference-map methods (ported from processing.calculate_diffmaps).

Core meteor calls are unchanged; the if/elif ladder is one function per method
behind :func:`register_diffmap`. Each method owns a typed params model (its knobs
+ defaults), registered alongside it — ``None`` for a weight means "optimize (and
cache the optimized value)"; a set weight is enforced as fixed.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from meteor import compute_meteor_difference_map, rsmap
from meteor.diffmaps import compute_difference_map
from meteor.iterative import IterativeTvDenoiser
from meteor.scripts.common import DiffMapSet, WeightMode, kweight_diffmap_according_to_mode

from ..config import BaseModelDictlike
from ..logger import setup_logger
from ..extrapolate import adding_maps
from .registry import MethodResult, register_diffmap

logger = setup_logger()


# --------------------------------------------------------------------------- #
# per-method parameter models (each method's own knobs + defaults)
# --------------------------------------------------------------------------- #
class VanillaParams(BaseModelDictlike):
    """Plain Fo-Fo: no tunable parameters."""


class KweightedParams(BaseModelDictlike):
    kweight: Optional[float] = None  # None -> optimize


class TvParams(BaseModelDictlike):
    kweight: Optional[float] = None  # None -> optimize (both must be set to enforce)
    tvweight: Optional[float] = None


class ItWithTvSeedParams(BaseModelDictlike):
    kweight: Optional[float] = None
    tvweight: Optional[float] = None
    after_seed_weight: float = 0.05
    max_iterations: int = 20


class ItTvParams(BaseModelDictlike):
    # explicit iterative-TV scan weights; None -> seed the range from a one-off
    # TV optimization (0.8..2 x optimal)
    ittv_weights: Optional[List[float]] = [0.001, 0.01, 0.1]
    max_iterations: int = 20
    kweight: Optional[float] = None
    tvweight: Optional[float] = None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _resolve_mode(k: Optional[float], tv: Optional[float], *, method: str) -> WeightMode:
    """Coupled k/tv mode: both unset -> optimize, both set -> fixed, mixed -> error."""
    if k is None and tv is None:
        return WeightMode.optimize
    if k is not None and tv is not None:
        return WeightMode.fixed
    raise ValueError(
        f"Enforcing weights for method {method!r} requires both kweight and tvweight."
    )


def _optimized(meta) -> dict | None:
    """Extract optimized {k_weight, tv_weight} from meteor metadata, if present.

    Handles both DiffmapMetadata (nested k/tv optimizations, from
    compute_meteor_difference_map) and a single scan metadata
    (KparameterScanMetadata, from kweight_diffmap_according_to_mode).
    """
    kopt = getattr(meta, "k_parameter_optimization", None)
    tvopt = getattr(meta, "tv_weight_optimization", None)
    if kopt is not None or tvopt is not None:
        out: dict[str, float] = {}
        if kopt is not None:
            out["k_weight"] = kopt.optimal_parameter_value
        if tvopt is not None:
            out["tv_weight"] = tvopt.optimal_parameter_value
        return out or None

    value = getattr(meta, "optimal_parameter_value", None)
    if value is None:
        return None
    name = str(getattr(meta, "parameter_name", "")).lower()
    return {"tv_weight": value} if "tv" in name else {"k_weight": value}


def _iterative_tv(
    mapset: DiffMapSet,
    tv_weights: list[float],
    *,
    diffmap_start: rsmap.Map | None = None,
    max_iterations: int = 20,
) -> rsmap.Map:
    """Port of processing.iterative_tv_denoising (unchanged behavior)."""
    if diffmap_start is not None:
        mapset.derivative = adding_maps(mapset.native, diffmap_start)
    denoiser = IterativeTvDenoiser(
        tv_weights_to_scan=tv_weights, max_iterations=max_iterations, verbose=True
    )
    mapset.derivative, _ = denoiser(
        derivative=mapset.derivative, native=mapset.native
    )
    diffmap, _ = kweight_diffmap_according_to_mode(
        mapset=mapset, kweight_mode=WeightMode.fixed, kweight_parameter=0.0
    )
    return diffmap


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #
@register_diffmap("vanilla", params=VanillaParams)
def _vanilla(mapset: DiffMapSet, params: VanillaParams) -> MethodResult:
    """Plain Fo-Fo difference map (no k-weighting, no TV)."""
    diffmap = compute_difference_map(
        derivative=mapset.derivative, native=mapset.native
    )
    return MethodResult(diffmap, None)


@register_diffmap("kweighted", params=KweightedParams)
def _kweighted(mapset: DiffMapSet, params: KweightedParams) -> MethodResult:
    mode = WeightMode.fixed if params.kweight is not None else WeightMode.optimize
    diffmap, meta = kweight_diffmap_according_to_mode(
        mapset=mapset, kweight_mode=mode, kweight_parameter=params.kweight
    )
    return MethodResult(diffmap, _optimized(meta))


@register_diffmap("tv", params=TvParams)
def _tv(mapset: DiffMapSet, params: TvParams) -> MethodResult:
    mode = _resolve_mode(params.kweight, params.tvweight, method="tv")
    diffmap, meta = compute_meteor_difference_map(
        mapset,
        kweight_mode=mode,
        kweight_parameter=params.kweight,
        tv_denoise_mode=mode,
        tv_weight=params.tvweight,
    )
    return MethodResult(diffmap, _optimized(meta))


@register_diffmap("it_with_tv_seed", params=ItWithTvSeedParams)
def _it_with_tv_seed(mapset: DiffMapSet, params: ItWithTvSeedParams) -> MethodResult:
    """TV diffmap as a seed, then a single-weight iterative-TV pass."""
    mode = _resolve_mode(params.kweight, params.tvweight, method="it_with_tv_seed")
    seed, meta = compute_meteor_difference_map(
        mapset,
        kweight_mode=mode,
        kweight_parameter=params.kweight,
        tv_denoise_mode=mode,
        tv_weight=params.tvweight,
    )
    opt_tv = meta.tv_weight_optimization.optimal_parameter_value
    ittv_weights = [params.after_seed_weight * opt_tv]
    diffmap = _iterative_tv(
        mapset,
        ittv_weights,
        diffmap_start=seed,
        max_iterations=params.max_iterations,
    )
    logger.debug("Applied iterative TV denoising with seed weights.")
    return MethodResult(diffmap, _optimized(meta))


@register_diffmap("it_tv", params=ItTvParams)
def _it_tv(mapset: DiffMapSet, params: ItTvParams) -> MethodResult:
    """Iterative-TV from scratch.

    Uses ``params.ittv_weights`` when given; otherwise seeds the scan range from a
    one-off TV optimization (0.8..2 x optimal).
    """
    if params.ittv_weights is not None:
        ittv_weights = list(params.ittv_weights)
    else:
        mode = _resolve_mode(params.kweight, params.tvweight, method="it_tv")
        _, meta = compute_meteor_difference_map(
            mapset,
            kweight_mode=mode,
            kweight_parameter=params.kweight,
            tv_denoise_mode=mode,
            tv_weight=params.tvweight,
        )
        opt_tv = meta.tv_weight_optimization.optimal_parameter_value
        ittv_weights = list(np.array([0.8, 1, 1.3, 1.55, 1.7, 2]) * opt_tv)
    diffmap = _iterative_tv(mapset, ittv_weights, max_iterations=params.max_iterations)
    return MethodResult(diffmap, None)
