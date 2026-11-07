"""``diffmap_calculator`` — the standalone difference-map stage.

Strictly dark + triggered -> diffmap. A precomputed difference map is not handled
here; feed it directly to the xtr-factor stage instead.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, Optional, Union, overload

import numpy as np
import reciprocalspaceship as rs
from meteor import rsmap
from meteor.scripts.common import DiffMapSet
from meteor.utils import filter_common_indices

from .. import io, prepare
from ..cache import read_cache, write_cache
from ..config import DiffmapConfig, F000Settings, DiffmapSettings, InputFiles, coerce_config
from ..io import MapOrPath
from ..logger import setup_logger
from .registry import get_diffmap_method, get_diffmap_params_class

logger = setup_logger()

# per-method params fields that hold cacheable optimized weights, mapped to their
# key in the weights cache JSON.
_CACHE_FIELDS = {"kweight": "k_weight", "tvweight": "tv_weight"}


def _dmin(ds) -> float:
    """Highest resolution (smallest dHKL) present in a DataSet/Map.

    ``compute_dHKL()`` returns a DataSet (with a new ``dHKL`` column) rather than a
    bare series, so select the column before reducing.
    """
    dhkl = ds.compute_dHKL()
    dhkl = dhkl["dHKL"] if hasattr(dhkl, "columns") else dhkl
    return float(dhkl.min())


def _resolution(dark_src: MapOrPath, trig_src: MapOrPath, inp: InputFiles) -> float:
    """Working resolution: the given ``high_resolution_limit``, or — when none is
    given — the coarser of the two inputs' dmins, rounded up to 0.01 A. The result
    is what every stage cuts to, so leaving the limit unset auto-enforces this."""
    if inp.high_resolution_limit is not None:
        return inp.high_resolution_limit
    dmins = [
        _dmin(src if isinstance(src, rsmap.Map) else rs.read_mtz(str(src)))
        for src in (dark_src, trig_src)
    ]
    return float(np.ceil(max(dmins) * 100) / 100)


def _build_method_params(method: str, method_params: dict):
    """Construct the method's typed params model from ``method_params``.

    Unknown keys are *warned about and dropped* (they take no effect) rather than
    silently ignored or raising. Returns ``None`` for methods with no params model.
    """
    params_cls = get_diffmap_params_class(method)  # raises on unknown method
    if params_cls is None:
        if method_params:
            logger.warning(
                "diffmap method %r takes no parameters; ignoring %s",
                method, sorted(method_params),
            )
        return None
    known = set(params_cls.model_fields)
    clean = {}
    for k, v in method_params.items():
        if k in known:
            clean[k] = v
        else:
            logger.warning(
                "diffmap method %r has no parameter %r; ignoring it (no effect). "
                "Known parameters: %s",
                method, k, sorted(known),
            )
    return params_cls(**clean)


def _params_hash(params) -> str:
    if params is None:
        return "none"
    dumped = json.dumps(params.model_dump(), sort_keys=True, default=str)
    return hashlib.md5(dumped.encode()).hexdigest()[:4]


def _fingerprint(
    dm_params: DiffmapSettings, method_params, f000: F000Settings, resolution: float
) -> str:
    order = "before" if dm_params.calculate_diffmap_before_f000 else "after"
    return (
        f"{dm_params.method}_{resolution:.4f}_{order}_{f000.correction}"
        f"_p{_params_hash(method_params)}"
    )


def _resolve_weights(params, naming, weights_key):
    """Fill cacheable k/tv weights from cache, else leave unset to optimize.

    Returns ``(params_for_call, should_save)``. ``should_save`` is True when a
    cacheable weight is left unset (the method optimizes it; we persist the result).
    The fingerprint (and thus ``weights_key``) already encodes the requested
    params, so a weights hit belongs to an identical request.
    """
    if params is None:
        return params, False
    cacheable = [f for f in _CACHE_FIELDS if f in type(params).model_fields]
    if not cacheable:
        return params, False
    # user already enforced a weight -> use as given, don't touch the cache
    if any(getattr(params, f) is not None for f in cacheable):
        return params, False
    cached = read_cache(
        naming, weights_key, warn_on_reuse=naming.warn_diffmap_reuse,
        label="diffmap weights",
    )
    if cached is not None and all(
        cached.get(_CACHE_FIELDS[f]) is not None for f in cacheable
    ):
        update = {f: cached[_CACHE_FIELDS[f]] for f in cacheable}
        return params.model_copy(update=update), False
    return params, True


def _prepared(map_obj, *, source_name, model, params, f000, naming, resolution, pdb):
    """Scale a map to the model, adding f000 only in after-f000 standard mode."""
    scaled = prepare.scale_to_model(map_obj, model)
    if f000.correction == "standard" and not params.calculate_diffmap_before_f000:
        return prepare.apply_f000(
            scaled, model, pdb=pdb, f000=f000, naming=naming,
            resolution=resolution, source_name=source_name,
        ).map
    return scaled


@overload
def diffmap_calculator(
    config: Union[DiffmapConfig, dict],
    *,
    dark: Optional[MapOrPath] = ...,
    triggered: Optional[MapOrPath] = ...,
    return_dark: Literal[False] = ...,
) -> rsmap.Map: ...
@overload
def diffmap_calculator(
    config: Union[DiffmapConfig, dict],
    *,
    dark: Optional[MapOrPath] = ...,
    triggered: Optional[MapOrPath] = ...,
    return_dark: Literal[True],
) -> tuple[rsmap.Map, rsmap.Map]: ...
def diffmap_calculator(
    config: Union[DiffmapConfig, dict],
    *,
    dark: Optional[MapOrPath] = None,
    triggered: Optional[MapOrPath] = None,
    return_dark: bool = False,
) -> Union[rsmap.Map, tuple[rsmap.Map, rsmap.Map]]:
    """Compute a single difference map from dark + triggered maps.

    f000 handling follows ``config.f000.correction`` and
    ``config.params.calculate_diffmap_before_f000``:
      * before_f000=True  -> scale only, diffmap on uncorrected maps (the factor
        stage corrects the dark);
      * before_f000=False, standard -> f000-correct BOTH maps, diffmap on those;
      * correction=no-correction -> scale only, correct neither.
    """
    config = coerce_config(DiffmapConfig, config)
    config.naming.apply_verbosity()
    inp, params, f000, naming = (
        config.input_files,
        config.params,
        config.f000,
        config.naming,
    )
    if inp.pdb_dark is None:
        raise ValueError("pdb_dark is required (model map for scaling / k-weighting).")

    dark_src = dark if dark is not None else inp.map_dark
    trig_src = triggered if triggered is not None else inp.map_triggered
    if trig_src is None:
        raise ValueError("map_triggered is required for diffmap calculation.")

    method_params = _build_method_params(params.method, params.method_params)
    resolution = _resolution(dark_src, trig_src, inp)
    if inp.high_resolution_limit is None:
        # enforce the auto-computed cutoff by writing it back into the config, so
        # every stage and the run summary record the resolution actually used.
        inp.high_resolution_limit = resolution
        logger.info(
            "resolution: no high_resolution_limit given; computed and enforcing "
            "dmin = %.4f A", resolution,
        )
    fp = _fingerprint(params, method_params, f000, resolution)
    diffmap_path = Path(naming.cache_folder) / f"diffmap_{fp}.mtz"

    # --- diffmap disk cache ---
    cached_diffmap = None
    if naming.cache == "reuse" and diffmap_path.exists():
        msg = "diffmap cache: using existing %s"
        (logger.warning if naming.warn_diffmap_reuse else logger.info)(msg, diffmap_path)
        cached_diffmap = rsmap.Map.read_mtz_file(diffmap_path)
        if not return_dark:
            return cached_diffmap

    # --- load + align (needed to compute the diffmap and/or the dark to return) ---
    model = io.model_calc_map(inp.pdb_dark, resolution)
    dark_map = io.resolve_map(
        dark_src, inp.columns_dark, model=model, high_resolution_limit=resolution
    )
    trig_map = io.resolve_map(
        trig_src, inp.columns_triggered, model=model, high_resolution_limit=resolution
    )
    dark_map, trig_map = filter_common_indices(dark_map, trig_map)
    if inp.impose_dark_phases:
        trig_map[trig_map.phase_column_name] = dark_map.phases.to_numpy()

    prep_kw = dict(model=model, params=params, f000=f000, naming=naming,
                   resolution=resolution, pdb=inp.pdb_dark)
    native = _prepared(dark_map, source_name=inp.map_dark, **prep_kw)

    # cache hit + return_dark: skip the (expensive) diffmap compute, just hand back the
    # dark, with indices matched to the cached diffmap.
    if cached_diffmap is not None:
        return filter_common_indices(cached_diffmap, native)

    derivative = _prepared(trig_map, source_name=inp.map_triggered, **prep_kw)
    mapset = DiffMapSet(native=native, derivative=derivative, calculated=model)

    # --- weights + method ---
    weights_key = f"weights_{fp}"
    call_params, should_save = _resolve_weights(method_params, naming, weights_key)
    result = get_diffmap_method(params.method)(mapset, call_params)
    if should_save and result.optimized:
        write_cache(naming, weights_key, result.optimized, label="diffmap weights")

    diffmap = result.diffmap

    # --- write diffmap (unless caching off) ---
    if naming.cache != "off":
        diffmap.write_mtz(str(diffmap_path))
        logger.info("diffmap: wrote %s", diffmap_path)

    if return_dark:
        # match indices so the returned (diffmap, dark) pair is consistent with
        # what the cache-hit path returns
        return filter_common_indices(diffmap, native)
    return diffmap
