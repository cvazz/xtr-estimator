"""Map input/output and column resolution.

Every stage accepts maps as ``Map | str | Path`` (``MapOrPath``). Paths are read
with reciprocalspaceship and turned into ``meteor.rsmap.Map`` objects; the columns
are either given explicitly (``ColumnConfig``) or inferred by dtype
(:func:`infer_columns`).

Inference is deliberately simple (see REORG_PLAN.md):
  * amplitude (F): exactly one -> use it; >1 -> raise; 0 -> intensity path (one J)
    else raise. Existing F is preferred over I.
  * phase (P): present -> take it (1 -> use; >1 -> raise); absent -> compute from
    a model (PHIC) with a suppressible warning; raise if no model available.
  * uncertainty (Q): exactly one -> use it; otherwise proceed without.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import gemmi
import reciprocalspaceship as rs
from meteor import rsmap
from meteor.sfcalc import gemmi_structure_to_calculated_map
from meteor.utils import cut_resolution

from .config import ColumnConfig
from .logger import setup_logger

logger = setup_logger()

MapOrPath = Union[rsmap.Map, str, Path]
ModelLike = Union[rsmap.Map, gemmi.Structure, str, Path]

# MTZ dtype letters (see rs.dtypes): amplitude=F, phase=P, stddev=Q, intensity=J
_AMPLITUDE, _PHASE, _STDDEV, _INTENSITY = "F", "P", "Q", "J"


# --------------------------------------------------------------------------- #
# dtype classification
# --------------------------------------------------------------------------- #
def classify_columns(ds: rs.DataSet) -> dict[str, list[str]]:
    """Group column labels by MTZ dtype letter (F/P/Q/J), ignoring the HKL index."""
    roles: dict[str, list[str]] = {
        _AMPLITUDE: [],
        _PHASE: [],
        _STDDEV: [],
        _INTENSITY: [],
    }
    for col in ds.columns:
        mtztype = getattr(ds.dtypes[col], "mtztype", None)
        if mtztype in roles:
            roles[mtztype].append(col)
    return roles


# --------------------------------------------------------------------------- #
# column inference
# --------------------------------------------------------------------------- #
def infer_columns(
    ds: rs.DataSet, *, roles: Optional[dict[str, list[str]]] = None
) -> ColumnConfig:
    """Infer F/PHI/SIGF column names from ``ds`` by dtype.

    ``phase_column`` is ``None`` when the file has no phase column (the caller then
    supplies phases from a model). Raises ``ValueError`` on ambiguity so the caller
    passes an explicit ``ColumnConfig``. The intensity-only case (no F, one J) is
    handled by :func:`load_map`, not here.
    """
    roles = roles if roles is not None else classify_columns(ds)
    amps = roles[_AMPLITUDE]
    phases = roles[_PHASE]
    stddevs = roles[_STDDEV]

    # amplitude
    if len(amps) == 1:
        amplitude = amps[0]
    elif len(amps) == 0:
        raise ValueError(
            "No amplitude (F-type) column found. "
            f"Available columns: {list(ds.columns)}."
        )
    else:
        raise ValueError(
            f"Ambiguous amplitude columns {amps}; pass an explicit ColumnConfig."
        )

    # phase
    if len(phases) == 1:
        phase = phases[0]
    elif len(phases) == 0:
        phase = None  # -> caller computes from model
    else:
        raise ValueError(
            f"Ambiguous phase columns {phases}; pass an explicit ColumnConfig."
        )

    # uncertainty (optional): use only if unambiguous
    uncertainty = stddevs[0] if len(stddevs) == 1 else None

    return ColumnConfig(
        amplitude_column=amplitude, phase_column=phase, uncertainty_column=uncertainty
    )


# --------------------------------------------------------------------------- #
# model phases + intensity conversion
# --------------------------------------------------------------------------- #
# in-memory memo for calculated model maps, keyed by (pdb path, resolution).
# The single canonical model-calc used by both phase inference (here) and
# scaling/f000 (prepare.py). Computed directly at the requested resolution
# (no -0.01 / cut variant).
_MODEL_CACHE: dict[tuple[str, float], rsmap.Map] = {}


def model_calc_map(model: ModelLike, high_resolution_limit: float) -> rsmap.Map:
    """Calculated structure-factor map from a model, at ``high_resolution_limit``.

    ``model`` may be a prebuilt ``rsmap.Map`` (returned as-is), a
    ``gemmi.Structure``, or a pdb path. Path inputs are memoized by
    ``(path, resolution)`` so the shared model map is computed once per run.
    """
    if isinstance(model, rsmap.Map):
        return model
    if isinstance(model, gemmi.Structure):
        return gemmi_structure_to_calculated_map(
            model, high_resolution_limit=high_resolution_limit
        )
    key = (str(model), round(float(high_resolution_limit), 6))
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    struc = gemmi.read_pdb(str(model))
    calc = gemmi_structure_to_calculated_map(
        struc, high_resolution_limit=high_resolution_limit
    )
    _MODEL_CACHE[key] = calc
    return calc


def _apply_model_phase(
    ds: rs.DataSet,
    model: Optional[ModelLike],
    high_resolution_limit: Optional[float],
    *,
    warn: bool = True,
    phase_col: str = "PHIC",
    reason: str = "No phase column found",
) -> str:
    """Attach model-computed phases to ``ds`` in-place; return the phase column."""
    if model is None:
        raise ValueError(
            f"{reason} and no model provided to compute phases. "
            "Pass a model (pdb path / structure / calculated map)."
        )
    if warn:
        logger.warning(
            "%s; the provided model's phases will be used (%s).", reason, phase_col
        )
    if high_resolution_limit:
        dmin = high_resolution_limit
    else:
        dhkl = ds.compute_dHKL()  # DataSet -> select the dHKL column before reducing
        dhkl = dhkl["dHKL"] if hasattr(dhkl, "columns") else dhkl
        dmin = float(dhkl.min())
    calc = model_calc_map(model, dmin)
    ds[phase_col] = calc.phases
    return phase_col


def _convert_intensity(
    ds: rs.DataSet, ints_col: str, sig_col: Optional[str]
) -> tuple[rs.DataSet, str, Optional[str]]:
    """Convert a single intensity column to amplitudes (French-Wilson via rs).

    Mirrors the legacy ``convert_ints_to_sf2`` path. Returns (ds, F_col, SIGF_col).
    """
    if sig_col is None:
        raise ValueError(
            f"Intensity column {ints_col!r} has no accompanying sigma; "
            "cannot convert to amplitudes."
        )
    out = rs.algorithms.scale_merged_intensities(ds, ints_col, sig_col)
    out["F"] = out["FW-F"]
    out["SIGF"] = out["FW-SIGF"]
    return out, "F", "SIGF"


# --------------------------------------------------------------------------- #
# construction + loading
# --------------------------------------------------------------------------- #
def create_map(ds: rs.DataSet, columns: ColumnConfig) -> rsmap.Map:
    return rsmap.Map(
        ds,
        cell=ds.cell,
        spacegroup=ds.spacegroup,
        amplitude_column=columns.amplitude_column,
        phase_column=columns.phase_column,
        uncertainty_column=columns.uncertainty_column,
    )


def load_map(
    path: Union[str, Path],
    columns: Optional[ColumnConfig] = None,
    *,
    model: Optional[ModelLike] = None,
    high_resolution_limit: Optional[float] = None,
    warn_model_phase: bool = True,
) -> rsmap.Map:
    """Read an MTZ into a ``Map``, resolving columns explicitly or by inference."""
    ds = rs.read_mtz(str(path))
    roles = classify_columns(ds)

    if columns is None:
        # intensity-only special case: no F but exactly one J -> convert
        if not roles[_AMPLITUDE] and len(roles[_INTENSITY]) == 1:
            ints_col = roles[_INTENSITY][0]
            sig_col = roles[_STDDEV][0] if len(roles[_STDDEV]) == 1 else None
            ds, amp, unc = _convert_intensity(ds, ints_col, sig_col)
            roles = classify_columns(ds)
            columns = ColumnConfig(
                amplitude_column=amp, phase_column=None, uncertainty_column=unc
            )
        else:
            columns = infer_columns(ds, roles=roles)

    # Phases are optional: use the file's phase column when available, else fall
    # back to the model's phases (silenceable warning). Only a genuinely missing
    # model (with no phases anywhere) is an error.
    if columns.phase_column is None:
        phase_col = _apply_model_phase(
            ds, model, high_resolution_limit, warn=warn_model_phase
        )
        columns = columns.model_copy(update={"phase_column": phase_col})
    elif columns.phase_column not in ds.columns:
        phase_col = _apply_model_phase(
            ds,
            model,
            high_resolution_limit,
            warn=warn_model_phase,
            reason=f"Requested phase column {columns.phase_column!r} not in file",
        )
        columns = columns.model_copy(update={"phase_column": phase_col})

    # drop a requested-but-absent uncertainty rather than failing
    if columns.uncertainty_column is not None and columns.uncertainty_column not in ds.columns:
        logger.warning(
            "Uncertainty column %r not found; proceeding without uncertainties.",
            columns.uncertainty_column,
        )
        columns = columns.model_copy(update={"uncertainty_column": None})

    the_map = create_map(ds, columns)

    if high_resolution_limit is not None:
        the_map = cut_resolution(the_map, high_resolution_limit=high_resolution_limit)
    return the_map


def resolve_map(
    x: MapOrPath,
    columns: Optional[ColumnConfig] = None,
    *,
    model: Optional[ModelLike] = None,
    high_resolution_limit: Optional[float] = None,
    warn_model_phase: bool = True,
) -> rsmap.Map:
    """Coerce ``Map | str | Path`` into a ``Map``.

    An already-constructed ``Map`` is returned as-is (optionally resolution-cut);
    ``columns``/``model`` apply only to the path branch.
    """
    if isinstance(x, rsmap.Map):
        if high_resolution_limit is not None:
            return cut_resolution(x, high_resolution_limit=high_resolution_limit)
        return x
    if isinstance(x, (str, Path)):
        return load_map(
            x,
            columns=columns,
            model=model,
            high_resolution_limit=high_resolution_limit,
            warn_model_phase=warn_model_phase,
        )
    raise TypeError(f"Expected Map, str or Path; got {type(x).__name__}.")
