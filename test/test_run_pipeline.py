"""run_pipeline orchestration tests (step-5).

Real data (rsEGFP2 self-diff) yields no finite estimate, so the extrapolation
branch is exercised by monkeypatching the factor stage to return a finite χ.
"""

import os
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from xtr_estimator import pipeline
from xtr_estimator.factor import FactorResult, Prediction
from xtr_estimator.config import (
    ColumnConfig,
    ExtrapolateSettings,
    F000Settings,
    InputFiles,
    MaskingSettings,
    RunSettings,
    PipelineConfig,
    PlotSettings,
    DiffmapSettings,
)

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "data")
RSEGFP2 = os.path.join(DATA, "rsEGFP2")

_PREDICTION_KEYS = {
    "estimate", "std", "relative_std", "sigma_at_estimate",
    "ratio_estimation_range", "variation_range",
}


def _cfg(tmp_path):
    mtz = os.path.join(RSEGFP2, "scaled-test-data.mtz")
    pdb = os.path.join(RSEGFP2, "8a6g.pdb")
    if not (os.path.exists(mtz) and os.path.exists(pdb)):
        pytest.skip("missing rsEGFP2 test data")
    return PipelineConfig(
        input_files=InputFiles(
            map_dark=mtz, map_triggered=mtz, pdb_dark=pdb, high_resolution_limit=1.6,
            columns_dark=ColumnConfig(amplitude_column="F_off", phase_column="PHIC_nochrom", uncertainty_column="SIGF_off"),
            columns_triggered=ColumnConfig(amplitude_column="F_on", phase_column="PHIC_nochrom", uncertainty_column="SIGF_on"),
        ),
        f000=F000Settings(correction="no-correction"),
        naming=RunSettings(name_machine="p", output_folder=str(tmp_path), cache="reuse"),
        diffmap=DiffmapSettings(method="vanilla"),
        masking=MaskingSettings.simple(),
        plot=PlotSettings(map_sampling=3, show_plot=False),
        extrapolate=ExtrapolateSettings(copy_inputs=False, xtr_prefix="xtr"),
    )


def test_pipeline_skips_extrapolation_when_no_estimate(tmp_path):
    r = pipeline.run_pipeline(_cfg(tmp_path))
    assert len(r.diffmap) > 0
    assert set(asdict(r.prediction)) == _PREDICTION_KEYS
    # degenerate data -> no prediction -> nan chi, no extrapolated maps
    assert np.isnan(r.extrapolation_factor)
    assert r.xtr_files == []


def test_pipeline_extrapolates_with_finite_estimate(tmp_path, monkeypatch):
    nan = float("nan")
    fake = FactorResult(
        prediction=Prediction(
            estimate=0.2, std=nan, relative_std=nan,
            sigma_at_estimate=nan, ratio_estimation_range=nan, variation_range=nan,
        ),
        fig=None, ax=None,
    )
    monkeypatch.setattr(pipeline, "xtr_factor_estimation", lambda *a, **k: fake)

    r = pipeline.run_pipeline(_cfg(tmp_path))
    assert r.extrapolation_factor == pytest.approx(0.2)  # χ = estimate; map uses 1/χ = 5
    assert len(r.xtr_files) == 1 and r.xtr_files[0].exists()
