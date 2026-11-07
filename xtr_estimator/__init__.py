"""xtr_estimator — extrapolation-factor estimation for time-resolved crystallography.

Three standalone stages that also chain together:

    from xtr_estimator import diffmap_calculator, xtr_factor_estimation, xtr_addition
    from xtr_estimator import run_pipeline, PipelineConfig

    result = run_pipeline(PipelineConfig(input_files={...}))

Register a new difference-map method with :func:`register_diffmap`; control log
verbosity with :func:`set_verbosity`. See the config classes below for the knobs.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _version

# --- stages + orchestrator ------------------------------------------------- #
from .diffmap import (
    available_methods,
    diffmap_calculator,
    get_diffmap_method,
    get_diffmap_params_class,
    register_diffmap,
)
from .extrapolate import xtr_addition
from .factor import FactorResult, Prediction, xtr_factor_estimation
from .pipeline import PipelineResult, run_pipeline

# --- logging --------------------------------------------------------------- #
from .logger import set_verbosity

# --- configuration --------------------------------------------------------- #
from .config import (
    ColumnConfig,
    DiffmapConfig,
    DiffmapSettings,
    ExtrapolateConfig,
    ExtrapolateSettings,
    F000Settings,
    InputFiles,
    MaskingSettings,
    RunSettings,
    PipelineConfig,
    PlotSettings,
    XtrFactorConfig,
    coerce_config,
)

try:
    __version__ = _version("xtr_estimator")
except PackageNotFoundError:  # not installed (e.g. running from a source checkout)
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    # stages + orchestrator
    "diffmap_calculator",
    "xtr_factor_estimation",
    "xtr_addition",
    "run_pipeline",
    "PipelineResult",
    "FactorResult",
    "Prediction",
    # diffmap registry
    "register_diffmap",
    "available_methods",
    "get_diffmap_method",
    "get_diffmap_params_class",
    # logging
    "set_verbosity",
    # configuration
    "PipelineConfig",
    "DiffmapConfig",
    "XtrFactorConfig",
    "ExtrapolateConfig",
    "InputFiles",
    "F000Settings",
    "RunSettings",
    "DiffmapSettings",
    "ExtrapolateSettings",
    "MaskingSettings",
    "PlotSettings",
    "ColumnConfig",
    "coerce_config",
]
