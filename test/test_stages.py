"""factor + extrapolate stage smoke tests (step-4 verification).

Uses vanilla diffmap + correction='no-correction' to stay fast; asserts plumbing (types,
prediction keys, files written), not physical χ values.
"""

import os
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")

import pytest

from xtr_estimator import prepare
from xtr_estimator.diffmap import diffmap_calculator
from xtr_estimator.extrapolate import xtr_addition
from xtr_estimator.factor import FactorResult, xtr_factor_estimation
from xtr_estimator.config import (
    ColumnConfig,
    DiffmapConfig,
    DiffmapSettings,
    ExtrapolateConfig,
    ExtrapolateSettings,
    F000Settings,
    InputFiles,
    MaskingSettings,
    RunSettings,
    PlotSettings,
    XtrFactorConfig,
)

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "data")
RSEGFP2 = os.path.join(DATA, "rsEGFP2")

PREDICTION_KEYS = {
    "estimate",
    "std",
    "relative_std",
    "sigma_at_estimate",
    "ratio_estimation_range",
    "variation_range",
}


def _inputs():
    mtz = os.path.join(RSEGFP2, "scaled-test-data.mtz")
    pdb = os.path.join(RSEGFP2, "8a6g.pdb")
    if not (os.path.exists(mtz) and os.path.exists(pdb)):
        pytest.skip("missing rsEGFP2 test data")
    return InputFiles(
        map_dark=mtz,
        map_triggered=mtz,
        pdb_dark=pdb,
        high_resolution_limit=1.6,
        columns_dark=ColumnConfig(amplitude_column="F_off", phase_column="PHIC_nochrom", uncertainty_column="SIGF_off"),
        columns_triggered=ColumnConfig(amplitude_column="F_on", phase_column="PHIC_nochrom", uncertainty_column="SIGF_on"),
    )


def test_factor_and_extrapolate(tmp_path):
    inp = _inputs()
    f000 = F000Settings(correction="no-correction")
    naming = RunSettings(name_machine="s", output_folder=str(tmp_path), cache="reuse")

    dm = diffmap_calculator(
        DiffmapConfig(input_files=inp, f000=f000, naming=naming, params=DiffmapSettings(method="vanilla"))
    )
    dark_map = prepare.prepare_dark(inp, f000, naming).map

    res = xtr_factor_estimation(
        XtrFactorConfig(
            input_files=inp, f000=f000, naming=naming,
            masking=MaskingSettings.simple(),
            plot=PlotSettings(map_sampling=3, show_plot=False, save_to_file=True),
        ),
        diffmap=dm, dark=dark_map,
    )
    assert isinstance(res, FactorResult)
    assert set(asdict(res.prediction)) == PREDICTION_KEYS
    assert os.path.exists(tmp_path / "s" / "plots" / "s_extrapolation_estimate.png")

    locs = xtr_addition(
        dark_map, dm, chi=0.2,
        config=ExtrapolateConfig(input_files=inp, naming=naming, params=ExtrapolateSettings(copy_inputs=False, xtr_prefix="xtr")),
    )
    assert len(locs) == 1 and locs[0].exists()


def test_extrapolate_multiple_factors(tmp_path):
    inp = _inputs()
    f000 = F000Settings(correction="no-correction")
    naming = RunSettings(name_machine="m", output_folder=str(tmp_path), cache="reuse")
    dm = diffmap_calculator(
        DiffmapConfig(input_files=inp, f000=f000, naming=naming, params=DiffmapSettings(method="vanilla"))
    )
    dark_map = prepare.prepare_dark(inp, f000, naming).map
    locs = xtr_addition(
        dark_map, dm, chi={"low": 0.1, "high": 0.3},
        config=ExtrapolateConfig(input_files=inp, naming=naming, params=ExtrapolateSettings(copy_inputs=False, xtr_prefix="xtr")),
    )
    assert len(locs) == 2 and all(p.exists() for p in locs)
