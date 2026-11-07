"""Extrapolation stage: build ``dark + chi * diffmap`` and write the map(s).

This module also hosts the map-arithmetic / MTZ-writing helpers that used to live
in ``xtr_maps.py`` (``adding_maps``, ``save_extrapolated_map``,
``find_rfree_column``) — merged here so extrapolation is one file. The legacy
``save_to_folder``/``XtrSettings`` are dropped (superseded by ``xtr_addition``).

``config`` is optional and may be a partial dict:

    xtr_addition(chi, dark, diffmap)                       # -> xtr_results/unnamed_run/ (warns)
    xtr_addition(chi, dark, diffmap, config={"naming": {"name_machine": "run1"}})
    xtr_addition(chi, dark, diffmap, config=ExtrapolateConfig(...))
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import reciprocalspaceship as rs
from reciprocalspaceship.dtypes import StandardDeviationDtype
from meteor import rsmap

from . import io
from .config import ExtrapolateConfig, InputFiles, coerce_config
from .io import MapOrPath
from .logger import setup_logger

logger = setup_logger()

_INPUT_KEYS = ("pdb_dark", "pdb_triggered", "map_dark", "map_triggered", "map_diff")


# --------------------------------------------------------------------------- #
# map arithmetic / MTZ writing (merged from xtr_maps.py, logic unchanged)
# --------------------------------------------------------------------------- #
def adding_maps(
    map1: rsmap.Map, map2: rsmap.Map, *, factor1=1, factor2=1, suppress_warnings=False
) -> rsmap.Map:
    """Weighted structure-factor sum ``factor1*map1 + factor2*map2`` on common HKLs."""
    finite_mask1 = np.isfinite(map1.amplitudes)
    finite_mask2 = np.isfinite(map2.amplitudes)
    map_1 = map1[finite_mask1]
    map_2 = map2[finite_mask2]
    if (~finite_mask1).any() or (~finite_mask2).any() and not suppress_warnings:
        logger.warning(
            "Some maps have non-overlapping finite amplitudes: map1 %d NaNs, map2 %d NaNs",
            int(np.sum(~finite_mask1)),
            int(np.sum(~finite_mask2)),
        )

    common_indices = map_1.index.intersection(map_2.index)
    structure_factors1 = map_1.loc[common_indices].to_structurefactor()
    structure_factors2 = map_2.loc[common_indices].to_structurefactor()
    added_structure_factors = factor1 * structure_factors1 + factor2 * structure_factors2

    sum_of_map = rsmap.Map.from_structurefactor(
        added_structure_factors,
        index=common_indices,
        cell=map1.cell,
        spacegroup=map1.spacegroup,
    )
    logger.debug(
        "High resolution limit after addition: %.2f.",
        float(np.min(sum_of_map.compute_dHKL())),
    )

    if map1.has_uncertainties and map2.has_uncertainties:
        sigmaF = np.sqrt(
            (factor1 * map_1.uncertainties[common_indices]) ** 2
            + (factor2 * map_2.uncertainties[common_indices]) ** 2
        )
        sum_of_map.set_uncertainties(pd.Series(sigmaF, index=common_indices))
    return sum_of_map


def find_rfree_column(ds: rs.DataSet) -> str:
    """Identify an R-free/Test column (MTZInt dtype, name contains 'r' and 'free')."""
    int_cols = [col for col in ds.columns if isinstance(ds.dtypes[col], rs.MTZIntDtype)]
    potential_cols = [
        col for col in int_cols if "r" in col.lower() and "free" in col.lower()
    ]
    if not potential_cols:
        raise ValueError(
            "Could not find a suitable R-free column. Ensure a column exists with "
            "'R' and 'Free' in the name and is type MTZInt. "
            f"Available integer columns: {int_cols}; all columns: {list(ds.columns)}"
        )
    if len(potential_cols) > 1:
        selected = potential_cols[0]
        logger.warning(
            "Multiple potential R-free columns found: %s; using %s.",
            potential_cols,
            selected,
        )
        return selected
    return potential_cols[0]


def save_extrapolated_map(
    chi: float,
    map_dark: rsmap.Map,
    diffmap: rsmap.Map,
    dark_map_file_loc: Union[Path, str],
    folder: Union[Path, str],
    name_prefix: str = "",
    file_loc_diff: str = "",
    rfree_flags=None,
    chi_precision: int = 4,
):
    """Write ``dark + (1/chi)*diffmap`` using the dark MTZ as R-free/column template.

    ``chi`` is the extrapolation factor (the paper's χ); the diffmap multiplier is 1/χ.
    """
    if not diffmap.has_uncertainties:
        diffmap.set_uncertainties(diffmap.amplitudes.abs() * 0.1, "Estimated_sigmaF")
    xtr_map = adding_maps(map_dark, diffmap, factor2=1.0 / chi)
    folder = Path(folder)
    file_loc = str(folder / (name_prefix + f"_xtr{chi:.{chi_precision}f}.mtz"))
    if file_loc_diff:
        file_loc_diff = str(folder / (name_prefix + f"_diffmap{file_loc_diff}.mtz"))
        diffmap.write_mtz(file_loc_diff)
    logger.info("Saving extrapolated map (chi %.4f) to %s", chi, file_loc)

    ds_temp = rs.read_mtz(dark_map_file_loc)
    if not diffmap.has_uncertainties:
        logger.warning("Diffmap has no uncertainties, adding fake uncertainties of 1.0")
        sigf = rs.DataSeries(np.ones(len(diffmap)), dtype=StandardDeviationDtype)
        diffmap.set_uncertainties(sigf, "Fake_uncertainty")

    col_order = np.concatenate(
        [xtr_map.columns, [col for col in ds_temp.columns if "free" in col]]
    )
    for col in xtr_map.columns:
        ds_temp[col] = xtr_map[col]
    ds_temp = ds_temp[col_order]

    mask = np.logical_or(
        (~ds_temp["F"].isna() & ds_temp[xtr_map.uncertainties_column_name].isna()),
        (ds_temp["F"].isna() & ~ds_temp[xtr_map.uncertainties_column_name].isna()),
    )
    non_matching_indices = int(np.sum(np.array(mask)))
    if non_matching_indices > 0:
        logger.warning(
            "Number of rows with not-shared NaNs in F and SIGF: %d", non_matching_indices
        )
        ds_temp.loc[mask, xtr_map.columns] = np.nan

    try:
        rfree_column = find_rfree_column(ds_temp)
    except ValueError:
        logger.info("Template has no R-free column; extrapolated map will carry none.")
        rfree_column = "Rfree_flag"

    if rfree_flags is not None:
        ds_temp[rfree_column] = rfree_flags

    ds_temp.write_mtz(file_loc)
    return file_loc


# --------------------------------------------------------------------------- #
# input bundling / template-free write
# --------------------------------------------------------------------------- #
def _copy_inputs(inp: InputFiles, dest: Path) -> None:
    """Copy the available input files into ``dest`` (created if needed)."""
    dest.mkdir(parents=True, exist_ok=True)
    for key in _INPUT_KEYS:
        src = getattr(inp, key)
        if not src:
            continue
        try:
            shutil.copy(src, dest)
        except (PermissionError, FileNotFoundError, OSError) as e:
            logger.warning("Could not copy %s to %s: %s", src, dest, e)


def _write_without_template(
    chi, dark_map, diff_map, folder, name_prefix, rfree_flags, chi_precision: int = 4
) -> str:
    """Write dark + (1/chi)*diffmap directly (no MTZ template for R-free/columns)."""
    if not diff_map.has_uncertainties:
        diff_map.set_uncertainties(diff_map.amplitudes.abs() * 0.1, "Estimated_sigmaF")
    xtr_map = adding_maps(dark_map, diff_map, factor2=1.0 / chi)
    if rfree_flags is not None:
        xtr_map["R-free-flags"] = rfree_flags
    else:
        logger.warning(
            "No R-free template available; writing %s without R-free flags "
            "(not refinement-ready).",
            name_prefix,
        )
    file_loc = str(Path(folder) / f"{name_prefix}_xtr{chi:.{chi_precision}f}.mtz")
    xtr_map.write_mtz(file_loc)
    return file_loc


# --------------------------------------------------------------------------- #
# stage entry point
# --------------------------------------------------------------------------- #
Chi = Union[float, dict[str, float]]


def xtr_addition(
    dark: MapOrPath,
    diffmap: MapOrPath,
    *,
    chi: Optional[Chi] = None,
    extrapolation_factor: Optional[Chi] = None,
    config: Union[ExtrapolateConfig, dict, None] = None,
    rfree_flags=None,
) -> list[Path]:
    """Write extrapolated map(s): ``dark + (1/χ)·diffmap``.

    χ is the **extrapolation factor** (a single value, or a ``{name: χ}`` dict).
    Pass it as ``chi`` (short form) or ``extrapolation_factor`` — not both. χ should
    be ≤ 1; a value > 1 downscales the diffmap relative to the dark and raises unless
    ``config.params.allow_chi_above_one`` is set.
    """
    if chi is not None and extrapolation_factor is not None:
        raise ValueError("chi is a short form of extrapolation_factor — set only one.")
    chi = chi if chi is not None else extrapolation_factor
    if chi is None:
        raise ValueError("provide chi (a.k.a. extrapolation_factor).")

    config = coerce_config(ExtrapolateConfig, config) or ExtrapolateConfig()
    config.naming.apply_verbosity()
    if "name" not in config.naming.model_fields_set:
        logger.warning(
            "No run name given; writing to the default run folder %s. "
            "Pass config={'naming': {'name_machine': ...}} to choose one.",
            config.naming.run_folder,
        )

    save_dict = chi if isinstance(chi, dict) else {"best_guess": chi}
    if not config.params.allow_chi_above_one:
        for name, value in save_dict.items():
            if value > 1:
                raise ValueError(
                    f"chi={value} (>1) for '{name}' decreases the difference map "
                    f"relative to the dark map (extrapolation factor should be <= 1); "
                    f"set params.allow_chi_above_one=True to proceed."
                )

    inp = config.input_files
    columns_dark = inp.columns_dark if inp else None
    columns_diff = inp.columns_diff if inp else None
    pdb = inp.pdb_dark if inp else None
    hrl = inp.high_resolution_limit if inp else None

    dark_map = io.resolve_map(dark, columns_dark, model=pdb, high_resolution_limit=hrl)
    diff_map = io.resolve_map(diffmap, columns_diff, model=pdb, high_resolution_limit=hrl)

    # R-free / column template: prefer configured map_dark, else a dark path
    template: Optional[str] = None
    if inp and inp.map_dark:
        template = inp.map_dark
    elif isinstance(dark, (str, Path)):
        template = str(dark)

    folder = config.naming.run_folder
    chi_precision = config.naming.chi_precision

    filelocs = []
    for name, chi_value in save_dict.items():
        prefix = f"{config.params.xtr_prefix}_{name}"
        if template is not None:
            file_loc = save_extrapolated_map(
                chi_value, dark_map, diff_map,
                dark_map_file_loc=template, folder=folder, name_prefix=prefix,
                file_loc_diff=config.params.diffmap_prefix, rfree_flags=rfree_flags,
                chi_precision=chi_precision,
            )
        else:
            file_loc = _write_without_template(
                chi_value, dark_map, diff_map, folder, prefix, rfree_flags, chi_precision
            )
        filelocs.append(file_loc)

    if config.params.copy_inputs and inp is not None:
        _copy_inputs(inp, Path(folder) / "inputs")

    return [Path(f) for f in filelocs]
