"""Redesigned configuration for the three-stage API.

Shared granular blocks (``InputFiles``, ``F000Settings``, ``RunSettings``) are
composed into per-stage configs (``DiffmapConfig``, ``XtrFactorConfig``,
``ExtrapolateConfig``) and into ``PipelineConfig`` for the all-in-one run.
``PipelineConfig`` holds the shared blocks *once* and projects per-stage configs
on demand (``.diffmap_config()`` etc.), so there is no three-way copy to drift.

This module is additive: the legacy ``configuration.py`` is left untouched while
consumers are migrated stage by stage.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from .logger import set_verbosity, setup_logger

logger = setup_logger()


# --------------------------------------------------------------------------- #
# dict-like base (keeps the ``config["section"]`` access pattern alive)
# --------------------------------------------------------------------------- #
class BaseModelDictlike(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def __getitem__(self, item):
        try:
            return getattr(self, item)
        except AttributeError:
            raise KeyError(item)

    def __setitem__(self, key, value):
        if hasattr(self, key):
            setattr(self, key, value)
        else:
            raise KeyError(f"'{type(self).__name__}' has no field '{key}'")

    def keys(self):
        return self.model_dump().keys()

    def __iter__(self):
        return iter(self.keys())


# --------------------------------------------------------------------------- #
# column specs
# --------------------------------------------------------------------------- #
class ColumnConfig(BaseModelDictlike):
    """Column names, given explicitly or as an `F,PHI,SIGF` triplet (amplitude, phase, sigma).

    A string or list is coerced by :func:`parse_column_triplet`, so
    `columns_dark="F,PHIF,SIGF"` is the same as setting the three fields below. Use
    `?` or drop a trailing field to skip a slot (`"F,?,SIGF"` infers the phase). A
    `None` phase or uncertainty means infer or none.
    """

    amplitude_column: str = Field("F", description="structure-factor amplitude (F) column name.")
    phase_column: Optional[str] = Field(
        None, description="phase column name; None -> infer, or compute from the model."
    )
    uncertainty_column: Optional[str] = Field(
        "SIGF", description="amplitude sigma (SIGF) column name; None -> no uncertainties."
    )


def parse_column_triplet(value):
    """Coerce a column spec into a ``ColumnConfig``.

    Accepts a ``ColumnConfig``/dict/``None`` (returned as-is) or a positional
    ``amp,phase,sig`` **triplet** — a comma string ``"F,PHIF,SIGF"`` or a list.
    Missing/omitted slots use ``?`` or an empty field (or are dropped from the
    end): ``"F,?,SIGF"`` keeps sigma but infers the phase; ``"F"`` is amplitude
    only. So ``input_files.columns_dark=F,PHIF,SIGF`` is equivalent to setting the
    three ``columns_dark.*_column`` fields.
    """
    if value is None or isinstance(value, (ColumnConfig, dict)):
        return value
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",")]
    elif isinstance(value, (list, tuple)):
        parts = [str(p).strip() for p in value]
        # tolerate a single comma-joined element, e.g. ["F,PHIF,SIGF"]
        if len(parts) == 1 and "," in parts[0]:
            parts = [p.strip() for p in parts[0].split(",")]
    else:
        return value  # let pydantic raise on anything unexpected

    def slot(i):
        return parts[i] if i < len(parts) and parts[i] not in ("", "?") else None

    if slot(0) is None:
        raise ValueError(f"column triplet {value!r} must name an amplitude column")
    return ColumnConfig(
        amplitude_column=slot(0), phase_column=slot(1), uncertainty_column=slot(2)
    )


class IntColumnConfig(BaseModelDictlike):
    """Explicit override for the intensity path (no F, one J)."""

    ints_column: str = Field("I", description="merged-intensity (J) column name.")
    int_uncertainty_column: str = Field("SIGI", description="intensity sigma (SIGI) column name.")


# --------------------------------------------------------------------------- #
# masking (unchanged from legacy, incl. presets)
# --------------------------------------------------------------------------- #
class MaskingSettings(BaseModelDictlike):
    sigma: Optional[float] = Field(
        None, description="difference-density threshold (in r.m.s.d.) for a voxel to count as a blob."
    )
    min_blob_size: Optional[float] = Field(
        None, description="minimum connected blob volume (A^3) to keep."
    )
    blocking_radius: Optional[float] = Field(
        None, description="radius (A) around an excluded feature whose voxels are also excluded."
    )
    blocking_percentile: Optional[float] = Field(
        None, description="percentile cutoff used when blocking out the strongest features."
    )
    exclude_solvent: Optional[bool] = Field(
        None, description="drop bulk-solvent voxels from the estimate."
    )
    dark_size_threshold: Optional[float] = Field(
        None, description="minimum dark-map density for a voxel to be a valid χ divisor."
    )
    exclude_positive_diffmap: Optional[bool] = Field(
        None, description="drop voxels with positive difference density (gains, not losses)."
    )
    exclude_large_occupancy_outliers: Optional[float] = Field(
        False, description="drop pseudo-occupancy outliers beyond this factor (False = keep all)."
    )
    return_stats: Optional[bool] = Field(
        False, description="also return the per-voxel masking statistics (debugging)."
    )

    @classmethod
    def no_mask(cls):
        return cls(
            sigma=0.1,
            min_blob_size=0.1,
            blocking_radius=0.1,
            blocking_percentile=1e-5,
            exclude_solvent=False,
            dark_size_threshold=0.0,
            exclude_positive_diffmap=True,
            exclude_large_occupancy_outliers=False,
        )

    @classmethod
    def simple(cls):
        return cls(
            sigma=3.0,
            min_blob_size=0.1,
            blocking_radius=0.1,
            blocking_percentile=0.1,
            exclude_solvent=True,
            dark_size_threshold=0.001,
            exclude_positive_diffmap=True,
            exclude_large_occupancy_outliers=False,
        )

    @classmethod
    def advanced(cls):
        return cls(
            sigma=3.0,
            min_blob_size=3.0,
            blocking_radius=1.5,
            blocking_percentile=95.0,
            exclude_solvent=True,
            dark_size_threshold=0.1,
            exclude_positive_diffmap=True,
            exclude_large_occupancy_outliers=False,
        )


# --------------------------------------------------------------------------- #
# plotting (unchanged from legacy, + its own map_sampling)
# --------------------------------------------------------------------------- #
class FontMultipliers(BaseModelDictlike):
    """Per-element font-size multipliers (x ``Aesthetics.base_fontsize``). Cosmetic."""

    title: float = 1.05
    label: float = 1.05
    tick: float = 0.85
    legend: float = 0.95
    annotation: float = 1.0
    rhos: float = 1.0
    outside_title: float = 2.0


class Solvent(BaseModelDictlike):
    """Axes-fraction (x, y) positions for the two solvent-annotation labels. Cosmetic."""

    large: Tuple[float, float] = (0.25, 0.10)
    small: Tuple[float, float] = (0.95, 0.65)


class Aesthetics(BaseModelDictlike):
    """Plot styling scalars — fonts, marker sizes, alphas, figure geometry. Purely
    cosmetic (no effect on the χ estimate); field names are self-descriptive and
    resolved via :meth:`resolved` / :meth:`figure_size`."""

    scale: float = 1.0
    base_fontsize: float = 8.0
    font: FontMultipliers = FontMultipliers()

    markersize: float = 3.5
    ignored_markersize_frac: float = 0.5
    optimal_markerarea: float = 200.0
    linewidth: float = 1.1
    grid_linewidth: float = 0.5

    point_alpha: float = 0.5
    fill_alpha: float = 0.18
    anno_alpha: float = 0.8
    grid_alpha: float = 0.55

    textwidth_pt: float = 469.75502
    width_fraction: float = 1.0
    ratio: float = 1.0
    panels_per_row: int = 1
    legend_ncol: int = 3

    solvent: Solvent = Solvent()

    def resolved(self) -> dict:
        s = self.scale
        base = self.base_fontsize * s
        return {
            "title": base * self.font.title,
            "label": base * self.font.label,
            "tick": base * self.font.tick,
            "legend": base * self.font.legend,
            "outside_title": base * self.font.outside_title,
            "annotation": base * self.font.annotation,
            "rhos": base * self.font.rhos,
            "markersize": self.markersize * s,
            "optimal_markerarea": self.optimal_markerarea * s,
            "ignored_markersize": self.markersize * self.ignored_markersize_frac * s,
            "linewidth": self.linewidth * s,
            "grid_linewidth": self.grid_linewidth * s,
        }

    def figure_size(self, panels_per_row=None, n_rows=1):
        width = self.textwidth_pt * self.width_fraction / 72.27
        return (width, (width / panels_per_row) * self.ratio * n_rows)


class PlotSettings(BaseModelDictlike):
    """Factor-stage estimation + plot settings (a few genuinely affect the estimate:
    ``std_cutoff``, ``solvent_density``, ``minimum_datapoints``, ``map_sampling``)."""

    show_ignored_voxels: bool = Field(
        True, description="draw the masked-out (discarded) voxels on the plot."
    )
    set_ylim: Optional[Tuple[Optional[float], Optional[float]]] = Field(
        None, description="explicit y-axis limits (χ); None -> auto."
    )
    std_cutoff: float = Field(
        3.0, description="number of sigmas defining the estimation-range cutoff (bottom index)."
    )
    solvent_density: float = Field(
        0.4, description="assumed fractional solvent density used in the threshold line."
    )
    minimum_datapoints: int = Field(
        10, description="minimum voxels required in the estimation range to trust the estimate."
    )
    show_plot: bool = Field(True, description="call plt.show() when the figure is built interactively.")
    save_to_file: bool = Field(True, description="save the estimate figure into the run's plots/ folder.")
    legend: bool = Field(True, description="draw the plot legend.")
    aesthetics: Aesthetics = Field(default_factory=Aesthetics, description="Cosmetic styling: change fonts, marker sizes, figure geometry and more (see Aesthetics docstring).")
    show_rho: bool = Field(False, description="annotate the solvent-density regions on the plot.")
    map_sampling: int = Field(
        5, description="grid oversampling for rasterizing maps in the factor stage."
    )
    compact: bool = Field(
        False, description="compute the prediction only and skip building the figure."
    )


# --------------------------------------------------------------------------- #
# shared granular blocks
# --------------------------------------------------------------------------- #
class InputFiles(BaseModelDictlike):
    data_folder: Optional[str] = Field(
        None, description="optional base folder prepended to relative map/pdb paths."
    )
    map_dark: str = Field(..., description="MANDATORY: dark/reference-state MTZ path.")
    map_triggered: Optional[str] = Field(
        None, description="triggered/light-state MTZ (required unless a precomputed map_diff is given)."
    )
    map_diff: Optional[str] = Field(
        None, description="precomputed difference-map MTZ (alternative to map_triggered)."
    )
    pdb_dark: Optional[str] = Field(
        None, description="dark-state model (pdb); needed for model phases, scaling and f000."
    )
    pdb_triggered: Optional[str] = Field(None, description="optional triggered-state model (pdb).")
    cif_file: Optional[str] = Field(None, description="optional restraints/ligand CIF (for refinement).")

    columns_dark: Optional[ColumnConfig] = Field(
        None, description="dark columns as an 'amp,phase,sig' triplet; None -> infer (io.infer_columns)."
    )
    columns_triggered: Optional[ColumnConfig] = Field(
        None, description="triggered columns ('amp,phase,sig' triplet); None -> infer."
    )
    columns_diff: Optional[ColumnConfig] = Field(
        None, description="difference-map columns ('amp,phase,sig' triplet); None -> infer."
    )

    columns_are_ints: bool = Field(
        False, description="inputs carry merged intensities (J) to convert to amplitudes."
    )
    columns_dark_ints: IntColumnConfig = Field(
        default_factory=IntColumnConfig, description="dark intensity columns (when columns_are_ints)."
    )
    columns_triggered_ints: IntColumnConfig = Field(
        default_factory=IntColumnConfig, description="triggered intensity columns (when columns_are_ints)."
    )

    impose_dark_phases: bool = Field(
        True, description="use the dark map's phases for the triggered map before differencing."
    )
    high_resolution_limit: Optional[float] = Field(
        None,
        description=(
            "resolution cutoff (dmin, A). None -> computed from the data and enforced "
            "(written back here so every stage cuts to the same value)."
        ),
    )

    # accept a positional "amp,phase,sig" triplet (string/list) for any columns field
    @field_validator("columns_dark", "columns_triggered", "columns_diff", mode="before")
    @classmethod
    def _columns_from_triplet(cls, v):
        return parse_column_triplet(v)

    def comparison(self) -> Literal["triggered", "diff"]:
        """Which mode the provided inputs imply."""
        if self.map_diff and not self.map_triggered:
            return "diff"
        if self.map_triggered:
            return "triggered"
        raise ValueError("Provide at least one of map_triggered or map_diff.")


class F000Settings(BaseModelDictlike):
    """Absolute-density (f000) correction of the dark/triggered maps."""

    correction: Literal["standard", "no-correction"] = Field(
        "standard",
        description=(
            "f000 correction mode: 'standard' estimates the absolute-density offset "
            "(estimate_absolute_densities autoshift) and adds the (0,0,0) term; "
            "'no-correction' leaves the maps as-is (scale only)."
        ),
    )
    processing_map_sampling: int = Field(
        5, description="grid oversampling for the f000/density numpy rasterization."
    )
    solvent_bounds: Tuple[float, float] = Field(
        (0.2, 0.5),
        description=(
            "low-resolution d-spacing window (A) used to fit the bulk-solvent "
            "density during f000 estimation; part of the f000 cache key."
        ),
    )
    warn_uncorrected_dark: bool = Field(
        True,
        description=(
            "warn when a dark handed to the factor stage looks un-corrected (no "
            "f000 term) and is scaled + f000-corrected on the fly."
        ),
    )


class RunSettings(BaseModelDictlike):
    """Run identity + output/cache location.

    NOTE: the detailed file-naming scheme is a later, dedicated pass; this keeps
    the minimum needed for the io+config foundation.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str = Field(
        "unnamed_run", alias="name_machine",
        description="machine run name; outputs go to <output_folder>/<name>/.",
    )
    input_name_human: Optional[str] = Field(
        default=None, alias="name_human",
        description="optional human-readable label for the run (defaults to name).",
    )
    output_folder: Optional[str] = Field(
        None, description="root output folder (default: 'xtr_results')."
    )
    cache: Literal["reuse", "recompute", "off"] = Field(
        "reuse",
        description=(
            "cache policy for f000/diffmap/weights: 'reuse' (use existing), "
            "'recompute' (overwrite), or 'off' (compute in-memory, write nothing)."
        ),
    )
    warn_f000_reuse: bool = Field(True, description="warn (vs info) when an f000 cache entry is reused.")
    warn_diffmap_reuse: bool = Field(True, description="warn (vs info) when a diffmap/weights cache entry is reused.")
    chi_precision: int = Field(
        4, description="decimal places for χ in extrapolated-map filenames (…_xtr<chi>.mtz)."
    )
    write_run_summary: bool = Field(
        True,
        description="write prediction.json (executed config + prediction + outputs) into the run folder.",
    )
    verbosity: Literal["quiet", "normal", "verbose"] = Field(
        "normal",
        description=(
            "logging verbosity for the run: 'quiet' (warnings + errors), 'normal' "
            "(curated INFO), or 'verbose' (DEBUG). Applied when set explicitly; if left "
            "at the default, a --verbose/--quiet flag or the XTR_LOG_LEVEL env var stands."
        ),
    )

    def apply_verbosity(self) -> None:
        """Set the package log level from ``verbosity`` — but only when it was set
        explicitly, so a ``--verbose``/``--quiet`` flag or ``XTR_LOG_LEVEL`` env var
        is not silently overridden by the default."""
        if "verbosity" in self.model_fields_set:
            set_verbosity(self.verbosity)

    @computed_field
    @property
    def name_human(self) -> str:
        return self.input_name_human or self.name

    @computed_field
    @property
    def run_folder(self) -> str:
        root = (self.output_folder or "xtr_results").rstrip("/")
        folder = f"{root}/{self.name}/"
        os.makedirs(folder, exist_ok=True)
        return folder

    @computed_field
    @property
    def cache_folder(self) -> str:
        folder = self.run_folder + "cache/"
        os.makedirs(folder, exist_ok=True)
        return folder

    @computed_field
    @property
    def plot_folder(self) -> str:
        folder = self.run_folder + "plots/"
        os.makedirs(folder, exist_ok=True)
        return folder


# --------------------------------------------------------------------------- #
# stage-specific parameter blocks
# --------------------------------------------------------------------------- #
class DiffmapSettings(BaseModelDictlike):
    method: str = Field(
        "tv",
        description=(
            "difference-map method, validated against the registry at call time "
            "(tv, it_tv, vanilla, kweighted, it_with_tv_seed)."
        ),
    )
    calculate_diffmap_before_f000: bool = Field(
        False,
        description=(
            "compute the diffmap on scale-only (un-f000-corrected) maps; the factor "
            "stage then corrects the dark. False -> f000-correct both maps first."
        ),
    )
    method_params: dict = Field(
        default_factory=dict,
        description=(
            "per-method knobs, validated against the method's own params model at "
            "call time (unknown keys warned about and ignored), e.g. {'tvweight': "
            "0.01} for 'tv'. A set weight is enforced; None/absent -> optimize."
        ),
    )


class ExtrapolateSettings(BaseModelDictlike):
    xtr_prefix: str = Field(
        "extrapolated", description="filename prefix for extrapolated maps (…_xtr<chi>.mtz)."
    )
    diffmap_prefix: str = Field(
        "", description="if set, also write the difference map with this filename prefix."
    )
    copy_inputs: bool = Field(
        False,
        description="opt-in: copy the input pdb/mtz into <run>/inputs/ for a refinement-ready bundle.",
    )
    allow_chi_above_one: bool = Field(
        False,
        description=(
            "allow χ > 1 (which downscales the difference map relative to the dark); "
            "otherwise such a value raises."
        ),
    )


# --------------------------------------------------------------------------- #
# per-stage configs (self-contained for standalone use)
# --------------------------------------------------------------------------- #
class DiffmapConfig(BaseModelDictlike):
    input_files: InputFiles
    f000: F000Settings = F000Settings()
    naming: RunSettings = RunSettings()
    params: DiffmapSettings = DiffmapSettings()


class XtrFactorConfig(BaseModelDictlike):
    input_files: InputFiles
    f000: F000Settings = F000Settings()
    naming: RunSettings = RunSettings()
    masking: MaskingSettings = MaskingSettings.advanced()
    plot: PlotSettings = PlotSettings()


class ExtrapolateConfig(BaseModelDictlike):
    # optional: extrapolation can run from Map objects alone (no file paths needed)
    input_files: Optional[InputFiles] = None
    naming: RunSettings = RunSettings()
    params: ExtrapolateSettings = ExtrapolateSettings()


# --------------------------------------------------------------------------- #
# all-in-one config (shared blocks live ONCE; projected per stage)
# --------------------------------------------------------------------------- #
class PipelineConfig(BaseModelDictlike):
    input_files: InputFiles
    f000: F000Settings = F000Settings()
    naming: RunSettings = RunSettings()
    diffmap: DiffmapSettings = DiffmapSettings()
    masking: MaskingSettings = MaskingSettings.advanced()
    plot: PlotSettings = PlotSettings()
    extrapolate: ExtrapolateSettings = ExtrapolateSettings()

    def diffmap_config(self) -> DiffmapConfig:
        return DiffmapConfig(
            input_files=self.input_files,
            f000=self.f000,
            naming=self.naming,
            params=self.diffmap,
        )

    def xtrfactor_config(self) -> XtrFactorConfig:
        return XtrFactorConfig(
            input_files=self.input_files,
            f000=self.f000,
            naming=self.naming,
            masking=self.masking,
            plot=self.plot,
        )

    def extrapolate_config(self) -> ExtrapolateConfig:
        return ExtrapolateConfig(
            input_files=self.input_files,
            naming=self.naming,
            params=self.extrapolate,
        )


def coerce_config(cls, value):
    """Return ``value`` as an instance of ``cls``.

    Accepts an instance (returned as-is) or a (possibly partial) dict, which is
    expanded into ``cls`` with pydantic filling the remaining defaults — so
    ``coerce_config(ExtrapolateConfig, {"naming": {"name_machine": "run1"}})``
    works. ``None`` is passed straight through for the caller to default/handle.
    """
    if value is None or isinstance(value, cls):
        return value
    if isinstance(value, dict):
        return cls(**value)
    raise TypeError(f"Expected {cls.__name__}, dict, or None; got {type(value).__name__}")
