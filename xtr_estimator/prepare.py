"""Dark/triggered map preparation: scale to the model, then f000-correct.

The core density math is imported unchanged from ``processing`` (single source
of truth during the migration — the definitions physically relocate here when
``processing`` is dismantled). This module adds only the orchestration:

    prepare_dark / prepare_triggered  -> load + scale + f000 correction
    prepare_map                        -> the shared scale+correct core
    estimate_f000                      -> estimate_absolute_densities + warning

f000 estimates are cached by name via :mod:`xtr_estimator.cache`; the calculated
model map is memoized once via :func:`xtr_estimator.io.model_calc_map`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gemmi
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from meteor import rsmap
from meteor.scale import scale_maps

from . import io
from .cache import cache_key, cached_json
from .config import F000Settings, InputFiles, RunSettings
from .logger import setup_logger
from .utils import map_to_array

logger = setup_logger()


def fix_hkl_dtypes(ds):
    names = ds.index.names
    ds = ds.reset_index().infer_mtz_dtypes()
    return ds.set_index(list(names))


def enforce_f000(map_in, zero_freq):
    if map_in.has_uncertainties:
        map_in.loc[(0, 0, 0)] = {
            map_in.amplitude_column_name: zero_freq,
            map_in.phase_column_name: 0,
            map_in.uncertainties_column_name: zero_freq / 10,
        }
    else:
        map_in.loc[(0, 0, 0)] = {
            map_in.amplitude_column_name: zero_freq,
            map_in.phase_column_name: 0,
        }
    map_in = fix_hkl_dtypes(map_in)

    return map_in


def generate_masks(
    pdb_file: str, grid_shape: tuple, cell: gemmi.UnitCell, spacegroup: gemmi.SpaceGroup
):
    """
    Generates binary masks for the protein and the bulk solvent using gemmi.
    Returns:
        protein_mask (bool array): True inside the macromolecule.
        solvent_mask (float32 array): 1.0 in the solvent, 0.0 inside the protein.
    """
    st = gemmi.read_structure(pdb_file)
    st.setup_entities()
    model = st[0]
    # model.remove_waters()

    mask_grid = gemmi.Int8Grid()
    mask_grid.set_unit_cell(cell)
    mask_grid.spacegroup = spacegroup

    nx, ny, nz = map(int, grid_shape)
    mask_grid.set_size(nx, ny, nz)

    masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.VanDerWaals)
    masker.rprobe = 1.1
    masker.rshrink = 0.9
    masker.put_mask_on_int8_grid(mask_grid, model)

    # Gemmi returns 1 for protein, 0 for solvent.
    protein_mask = ~np.array(mask_grid, copy=False).astype(bool)

    # Invert for the solvent mask (1.0 in solvent)
    solvent_mask = (~protein_mask).astype(np.float32)

    return protein_mask, solvent_mask


def error_metric_for_scaling(
    map_temp: rsmap.Map, map_exp: rsmap.Map, dmin: float = 3.0
):
    """
    Calculates the mean absolute error between the scaled model and
    experimental amplitudes at low resolution (where bulk solvent is active).
    """
    d_spacings = map_temp.compute_dHKL()
    low_res_idx = d_spacings > dmin

    # Calculate optimal scaling using meteor's internal function
    map_scaled = scale_maps(reference_map=map_temp, map_to_scale=map_exp)
    indices = map_scaled.index.difference(map_temp.index.values)
    indices = np.asarray(indices)
    if len(indices) > 10:
        ignored_indices = map_scaled.index.difference(map_temp.index)
        logger.warning(
            f"Ignoring {len(ignored_indices)} indices in map_scaled but not in map_temp"
        )
    map_scaled = map_scaled.loc[
        map_temp.index
    ]  # Align indices to ensure proper comparison
    # Compute Mean Absolute Error
    absdiff = np.abs(
        (map_scaled.amplitudes - map_temp.amplitudes)[low_res_idx.to_numpy()]
    )
    # absdiff = np.abs(f_obs - f_model_scaled)
    return np.mean(absdiff)
def calculate_rho_atom(
    map_exp_np: np.ndarray, map_model_np: np.ndarray, protein_mask: np.ndarray
):
    """
    Calculates the mean density difference strictly within the protein region.
    This effectively calculates the 'rho_atom' absolute zero-frequency offset.
    """
    # Isolate voxels inside the protein mask
    shifts = map_model_np[protein_mask] - map_exp_np[protein_mask]

    mean_shift = np.mean(shifts)
    return mean_shift


def calculate_rho_bulk(
    map_exp: rsmap.Map,
    map_model_np: np.ndarray,
    solvent_mask: np.ndarray,
    cell: gemmi.UnitCell,
    spacegroup: gemmi.SpaceGroup,
    dmin: float,
    plot_loc: Path | str = None,
    bounds: tuple[float, float] = (0.2, 0.5),
):
    """
    Optimizes rho_bulk to minimize low-resolution differences between the model
    (plus the flat bulk solvent mask) and the experimental data.
    """

    def target_scaling_function(rho_bulk):
        # 1. Add the scaled solvent mask to the base protein model
        temp_data = map_model_np + (rho_bulk * solvent_mask)

        # 2. Convert to reciprocal map
        map_temp = rsmap.Map.from_3d_numpy_map(
            temp_data, cell=cell, spacegroup=spacegroup, high_resolution_limit=dmin
        )  # type: ignore

        # 3. Align indices to experimental map
        shared_indices = map_temp.index.intersection(map_exp.index)
        map_temp = map_temp.loc[shared_indices]

        # 4. Return the low-resolution scaling error
        # low-resolution -> dmin >= 4
        return error_metric_for_scaling(map_temp, map_exp, dmin=4)

    logger.debug("Running 1D bounded optimization for rho_bulk...")

    # Use minimize_scalar for robust 1D valley-finding
    result = minimize_scalar(
        target_scaling_function,
        bounds=bounds,
        method="bounded",
        options={"xatol": 1e-4},
    )

    best_rho_bulk = result.x

    # Optional plotting of the optimization landscape
    if plot_loc is not None:
        rho_bulks = np.linspace(bounds[0], bounds[1], 30)
        errors = [target_scaling_function(b) for b in rho_bulks]

        plt.figure(figsize=(8, 5))
        plt.plot(rho_bulks, errors, marker="o", linestyle="-")
        plt.xlabel("Bulk Density (e-/Å³)")
        plt.ylabel("Mean Absolute Difference")
        plt.title("Error Metric vs. Bulk Density")
        plt.grid(True, alpha=0.3)
        plt.axvline(
            best_rho_bulk,
            color="red",
            linestyle="--",
            label=f"Min: {best_rho_bulk:.3f}",
        )
        plt.legend()
        plt.savefig(plot_loc)
        plt.close()

    return best_rho_bulk


# ==========================================
# MASTER PIPELINE
# ==========================================


def estimate_absolute_densities(
    map_exp: rsmap.Map,
    map_model: rsmap.Map,
    pdb_file: str,
    dmin: float,
    map_sampling: int = 3,
    plot_loc: str | Path = None,
    solvent_bounds: tuple[float, float] = (0.2, 0.5),
):
    """
    Master function orchestrating the calculation of both rho_atom (protein offset)
    and rho_bulk (bulk solvent density).
    """
    logger.debug(f"--- Calibrating Absolute Densities for {pdb_file} ---")

    # 1. Extract metadata and numpy representations
    cell: gemmi.UnitCell = map_model.cell  # type: ignore
    spacegroup: gemmi.SpaceGroup = map_model.spacegroup  # type: ignore
    map_exp_np = map_exp.to_3d_numpy_map(map_sampling=map_sampling)
    grid_shape = map_exp_np.shape

    map_model_np = map_to_array(map_model, grid_shape)

    # 2. Generate Masks
    logger.debug("Generating protein and solvent masks...")
    protein_mask, solvent_mask = generate_masks(pdb_file, grid_shape, cell, spacegroup)
    # protein_mask = ~support_from_masker(pdb_file, map_dark_comp_np.shape)

    try:
        # 3. Calculate rho_atom (Mean shift in the protein region)
        rho_atom_shift = calculate_rho_atom(map_exp_np, map_model_np, protein_mask)
    except IndexError as e:
        raise e

    rho_atom = map_model_np.mean()

    logger.debug(
        f"Estimated rho_atom offset (mean shift inside protein): {rho_atom_shift:.5f}"
    )
    # 4. Calculate rho_bulk (Optimized solvent density)
    rho_bulk = calculate_rho_bulk(
        map_exp=map_exp,
        map_model_np=map_model_np,
        solvent_mask=solvent_mask,
        cell=cell,
        spacegroup=spacegroup,
        dmin=dmin,
        plot_loc=plot_loc,
        bounds=solvent_bounds,
    )
    share_solvent = np.mean(solvent_mask)
    rho_comb = rho_atom + share_solvent * rho_bulk
    f000 = rho_comb * cell.volume

    logger.debug("--- Calibration Complete ---")
    return {
        "rho_abs_shift": rho_atom_shift,
        "rho_atom": rho_atom,
        "rho_bulk": rho_bulk,
        "rho_comb": rho_comb,
        "share_solvent": share_solvent,
        "f000": f000,
    }


@dataclass
class MapPrep:
    """Result of preparing one map. A plain return value (reuse is via the cache)."""

    map: rsmap.Map
    f000: float
    rho_bulk: float
    estimates: Optional[dict]
    model_map: rsmap.Map


# --------------------------------------------------------------------------- #
# f000 estimation (wrapper around the unchanged core)
# --------------------------------------------------------------------------- #
def estimate_f000(
    the_map: rsmap.Map,
    model_map: rsmap.Map,
    pdb: str,
    resolution: float,
    sampling: int,
    solvent_bounds: tuple[float, float] = (0.2, 0.5),
    plot_loc: Optional[str] = None,
) -> dict:
    """Estimate absolute densities and warn if rho_abs_shift and rho_comb disagree.

    Mirrors the reporting in the legacy ``calculate_autoshift_rsmap``.
    """
    estimates = estimate_absolute_densities(
        the_map,
        model_map,
        pdb,
        resolution,
        map_sampling=sampling,
        plot_loc=plot_loc,
        solvent_bounds=solvent_bounds,
    )
    shift = estimates["rho_abs_shift"]
    comb = estimates["rho_comb"]
    detail = (
        f"rho_atom shift ({shift:.4f}) vs combined rho ({comb:.4f} = "
        f"{estimates['rho_atom']:.4f}+{estimates['share_solvent']:.4f}*"
        f"{estimates['rho_bulk']:.4f})"
    )
    if np.abs(shift - comb) > 0.01:
        logger.warning(
            "%s differ by >0.01 e-/A^3; check the estimation or the maps.", detail
        )
    else:
        logger.debug(detail)
    logger.info(
        "f000 = %.1f e- (rho_bulk=%.3f)", estimates["f000"], estimates["rho_bulk"]
    )
    return estimates


# --------------------------------------------------------------------------- #
# scale + correct (composable pieces + per-map core)
# --------------------------------------------------------------------------- #
def scale_to_model(the_map: rsmap.Map, model_map: rsmap.Map) -> rsmap.Map:
    """Scale ``the_map`` onto the calculated model map (no f000)."""
    return scale_maps(reference_map=model_map, map_to_scale=the_map)


def apply_f000(
    scaled: rsmap.Map,
    model_map: rsmap.Map,
    *,
    pdb: Optional[str],
    f000: F000Settings,
    naming: RunSettings,
    resolution: float,
    source_name: str,
    plot_loc: Optional[str] = None,
) -> MapPrep:
    """f000-correct an already-scaled map (cached by name)."""
    if pdb is None:
        raise ValueError("f000 correction 'standard' requires a pdb for the masks.")
    lo, hi = f000.solvent_bounds
    key = cache_key(
        source_name, scaled.amplitude_column_name, resolution,
        extra=f"solv{lo:.2f}-{hi:.2f}",
    )
    estimates = cached_json(
        naming,
        key,
        lambda: estimate_f000(
            scaled,
            model_map,
            pdb,
            resolution,
            f000.processing_map_sampling,
            solvent_bounds=f000.solvent_bounds,
            plot_loc=plot_loc,
        ),
        warn_on_reuse=naming.warn_f000_reuse,
        label="f000 cache",
    )
    corrected = enforce_f000(scaled, estimates["f000"])
    return MapPrep(
        corrected, estimates["f000"], estimates["rho_bulk"], estimates, model_map
    )


def prepare_map(
    the_map: rsmap.Map,
    model_map: rsmap.Map,
    *,
    pdb: Optional[str],
    f000: F000Settings,
    naming: RunSettings,
    resolution: float,
    source_name: str,
    plot_loc: Optional[str] = None,
) -> MapPrep:
    """Scale ``the_map`` to ``model_map`` and apply the f000 correction."""
    scaled = scale_to_model(the_map, model_map)
    if f000.correction == "no-correction":
        return MapPrep(scaled, float("nan"), float("nan"), None, model_map)
    return apply_f000(
        scaled,
        model_map,
        pdb=pdb,
        f000=f000,
        naming=naming,
        resolution=resolution,
        source_name=source_name,
        plot_loc=plot_loc,
    )


# --------------------------------------------------------------------------- #
# entry points the stages call
# --------------------------------------------------------------------------- #
def _resolve_hrl(resolution: Optional[float], input_files: InputFiles) -> float:
    """Explicit ``resolution`` wins over the config value; warn if they disagree."""
    cfg = input_files.high_resolution_limit
    if resolution is not None:
        if cfg is not None and not np.isclose(resolution, cfg):
            logger.warning(
                "resolution override %.4f differs from input_files.high_resolution_limit "
                "%.4f; using the override.",
                resolution,
                cfg,
            )
        return resolution
    if cfg is None:
        raise ValueError(
            "No high_resolution_limit given (neither argument nor input_files)."
        )
    return cfg


def prepare_dark(
    input_files: InputFiles,
    f000: F000Settings,
    naming: RunSettings,
    *,
    model_map: Optional[rsmap.Map] = None,
    resolution: Optional[float] = None,
    plot_loc: Optional[str] = None,
) -> MapPrep:
    hrl = _resolve_hrl(resolution, input_files)
    if input_files.pdb_dark is None:
        raise ValueError("pdb_dark is required for dark-map preparation.")
    model_map = model_map if model_map is not None else io.model_calc_map(input_files.pdb_dark, hrl)
    dark = io.load_map(
        input_files.map_dark,
        input_files.columns_dark,
        model=model_map,
        high_resolution_limit=hrl,
    )
    dark.canonicalize_amplitudes()
    return prepare_map(
        dark,
        model_map,
        pdb=input_files.pdb_dark,
        f000=f000,
        naming=naming,
        resolution=hrl,
        source_name=input_files.map_dark,
        plot_loc=plot_loc,
    )
