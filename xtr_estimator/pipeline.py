"""``run_pipeline`` — chain diffmap -> xtr-factor -> extrapolation in one call.

The shared dark is prepared once (its f000 is cached, so the stages that also
need it hit the cache) and threaded in-memory to the factor and extrapolation
stages. Replaces the old ``main.process_config`` / ``xtr_logic`` /
``execute_as_main`` trio.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from meteor import rsmap

from typing import Union

from .config import PipelineConfig, coerce_config
from .diffmap import diffmap_calculator
from .extrapolate import xtr_addition
from .factor import Prediction, xtr_factor_estimation
from .logger import setup_logger

logger = setup_logger()


@dataclass
class PipelineResult:
    diffmap: rsmap.Map
    prediction: Prediction
    extrapolation_factor: float  # the extrapolation factor χ (= prediction.estimate); map uses 1/χ
    xtr_files: list[Path] = field(default_factory=list)
    fig: Optional[Figure] = None


def _jsonable(o):
    """json.dump default: coerce numpy scalars/arrays and Paths for the run summary."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _write_run_summary(config: PipelineConfig, prediction, extrapolation_factor: float,
                       xtr_files: list[Path]) -> Path:
    """Write a self-documenting ``prediction.json`` = executed config + prediction
    + output file list into the run folder. Returns its path."""
    summary = {
        "name": config.naming.name,
        "extrapolation_factor": extrapolation_factor,
        "prediction": asdict(prediction),
        "config": config.model_dump(mode="json"),  # full executed config incl. inputs
        "outputs": {
            "run_folder": config.naming.run_folder,
            "extrapolated_maps": [str(p) for p in xtr_files],
        },
    }
    out = Path(config.naming.run_folder) / "prediction.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, default=_jsonable)
    logger.info("wrote run summary %s", out)
    return out


def run_pipeline(
    config: Union[PipelineConfig, dict], *, run_extrapolation: bool = True
) -> PipelineResult:
    """Run all three stages. Extrapolation is skipped if no valid χ is found."""
    config = coerce_config(PipelineConfig, config)
    config.naming.apply_verbosity()
    # inp = config.input_files

    # 1. shared corrected dark, computed once (f000 cached for the other stages)
    # dark_prep = prepare.prepare_dark(inp, config.f000, config.naming)

    # 2. difference map
    diffmap, dark = diffmap_calculator(config.diffmap_config(), return_dark=True)

    # 3. extrapolation-factor estimate (reuse the prepared dark in-memory).
    # the dark from stage 2 is already prepared, so silence the "looks un-corrected"
    # warning (its correction here, if any, is expected, not adverse).
    xcfg = config.xtrfactor_config()
    xcfg.f000 = xcfg.f000.model_copy(update={"warn_uncorrected_dark": False})
    factor_result = xtr_factor_estimation(xcfg, diffmap=diffmap, dark=dark)
    prediction = factor_result.prediction
    estimate = prediction.estimate

    # 4. extrapolation: the map uses 1/χ; χ (the extrapolation factor) is the estimate
    extrapolation_factor = float("nan")
    xtr_files: list[Path] = []
    if estimate is not None and np.isfinite(estimate) and estimate != 0:
        extrapolation_factor = estimate
        if run_extrapolation:
            xtr_files = xtr_addition(
                dark,
                diffmap,
                chi=extrapolation_factor,
                config=config.extrapolate_config(),
            )
    else:
        logger.warning(
            "No valid extrapolation-factor estimate (estimate=%s); "
            "skipping extrapolation.",
            estimate,
        )

    if config.naming.write_run_summary:
        _write_run_summary(config, prediction, extrapolation_factor, xtr_files)

    return PipelineResult(
        diffmap=diffmap,
        prediction=prediction,
        extrapolation_factor=extrapolation_factor,
        xtr_files=xtr_files,
        fig=factor_result.fig,
    )
