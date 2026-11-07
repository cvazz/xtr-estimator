"""Example: the three-stage xtr_estimator API on the rsEGFP2 dataset.

Run the whole pipeline in one call:
    python example_basic.py

Or drive the three stages individually — see `stages()`.
"""

import numpy as np

from xtr_estimator.utils import load_homepath
from xtr_estimator.config import (
    ColumnConfig,
    DiffmapSettings,
    ExtrapolateSettings,
    F000Settings,
    InputFiles,
    MaskingSettings,
    RunSettings,
    PipelineConfig,
    PlotSettings,
)
from xtr_estimator import prepare
from xtr_estimator.diffmap import diffmap_calculator
from xtr_estimator.extrapolate import xtr_addition
from xtr_estimator.factor import xtr_factor_estimation
from xtr_estimator.pipeline import run_pipeline


def rsEGFP2_config() -> PipelineConfig:
    """Build a PipelineConfig for the bundled rsEGFP2 example data.
    
    Minimal info that should be provided: 
    - Input files (dark and triggered maps, PDB file)
    - Column configurations for the dark and triggered maps
    - Naming convention for the output files
    More information can be provided, check SETTINGS.md / config.py for details.
    """
    folder = load_homepath()+"./examples/data/rsEGFP2/"
    return PipelineConfig(
        input_files=InputFiles(
            map_dark=folder + "scaled-test-data.mtz",
            map_triggered=folder + "scaled-test-data.mtz",
            pdb_dark=folder + "8a6g.pdb",
            high_resolution_limit=1.6,
            columns_dark=ColumnConfig(
                amplitude_column="F_off",
                phase_column="PHIC_nochrom",
                uncertainty_column="SIGF_off",
            ),
            #  with impose_dark_phases
            # (default True) the triggered phase is taken from the dark anyway.
            # equivalent to columns_dark above, using the "amp,phase,sig" triplet
            # shorthand (a string/list is coerced to a ColumnConfig).
            columns_triggered=["F_on,PHIC_nochrom,SIGF_on"],
        ),
        naming=RunSettings(name="rsEGFP2"),          # outputs under xtr_results/rsEGFP2/
        #More Options can be specified like this:
        # diffmap=DiffmapSettings(method="tv"),
        # masking=MaskingSettings.simple(),
        # extrapolate=ExtrapolateSettings(xtr_prefix="extrapolated"),
    )


def pipeline():
    """Run diffmap -> xtr-factor -> extrapolation in one call."""
    result = run_pipeline(rsEGFP2_config())
    print(f"extrapolation factor estimate = {result.extrapolation_factor}")
    print(f"wrote      : {[str(p) for p in result.xtr_files]}")

    if result.fig is not None:
        import matplotlib.pyplot as plt
        plt.show()
    return result


def stages():
    """The same result, driven through the three standalone stages."""
    config = rsEGFP2_config()

    # 1. difference map
    diffmap, dark = diffmap_calculator(config.diffmap_config(), return_dark=True)

    # 2. extrapolation factor (dark is prepared+cached inside the stage)
    factor = xtr_factor_estimation(config.xtrfactor_config(), diffmap=diffmap)
    estimate = factor.prediction.estimate
    print(f"estimate = {estimate}")

    # 3. extrapolation (needs the f000-corrected dark; reuse the cached prep)
    if np.isfinite(estimate):
        # Alternatively, one can prepare the dark map only here
        # dark = prepare.prepare_dark(config.input_files, config.f000, config.naming).map
        files = xtr_addition(
            dark,
            diffmap,
            chi=estimate,
            config=config.extrapolate_config(),
        )
        print(f"wrote: {[str(p) for p in files]}")
    else:
        print("no valid estimate; extrapolation skipped")


if __name__ == "__main__":
    # pipeline()
    stages()
