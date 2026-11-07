"""Diffmap registry + a fast end-to-end diffmap_calculator run (step-3 verification).

The optimizing methods (tv, kweighted, it_tv, it_with_tv_seed) are verified live
and documented in REORG_PLAN.md; here we keep the automated run to the fast
`vanilla` method so the suite stays quick.
"""

import os

import pytest

from xtr_estimator import diffmap
from xtr_estimator.diffmap import registry
from xtr_estimator.config import (
    ColumnConfig,
    DiffmapConfig,
    DiffmapSettings,
    F000Settings,
    InputFiles,
    RunSettings,
)

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "data")
RSEGFP2 = os.path.join(DATA, "rsEGFP2")


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
def test_builtin_methods_registered():
    assert set(diffmap.available_methods()) == {
        "vanilla",
        "kweighted",
        "tv",
        "it_tv",
        "it_with_tv_seed",
    }


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="Unknown diffmap method"):
        diffmap.get_diffmap_method("does_not_exist")


def test_register_and_duplicate():
    @diffmap.register_diffmap("_tmp_test_method")
    def _m(mapset, params):  # pragma: no cover - not executed
        return None

    try:
        assert diffmap.get_diffmap_method("_tmp_test_method") is _m
        with pytest.raises(ValueError, match="already registered"):

            @diffmap.register_diffmap("_tmp_test_method")
            def _again(mapset, params):  # pragma: no cover
                return None
    finally:
        registry._REGISTRY.pop("_tmp_test_method", None)


# --------------------------------------------------------------------------- #
# end-to-end (fast: vanilla, no f000)
# --------------------------------------------------------------------------- #
def _cfg(tmp_path, method="vanilla"):
    mtz = os.path.join(RSEGFP2, "scaled-test-data.mtz")
    pdb = os.path.join(RSEGFP2, "8a6g.pdb")
    if not (os.path.exists(mtz) and os.path.exists(pdb)):
        pytest.skip("missing rsEGFP2 test data")
    return DiffmapConfig(
        input_files=InputFiles(
            map_dark=mtz,
            map_triggered=mtz,
            pdb_dark=pdb,
            high_resolution_limit=1.6,
            columns_dark=ColumnConfig(
                amplitude_column="F_off", phase_column="PHIC_nochrom", uncertainty_column="SIGF_off"
            ),
            columns_triggered=ColumnConfig(
                amplitude_column="F_on", phase_column="PHIC_nochrom", uncertainty_column="SIGF_on"
            ),
        ),
        params=DiffmapSettings(method=method),
        f000=F000Settings(correction="no-correction"),
        naming=RunSettings(name_machine="t", output_folder=str(tmp_path), cache="reuse"),
    )


def test_vanilla_end_to_end_and_cache(tmp_path):
    from meteor import rsmap

    cfg = _cfg(tmp_path)
    dm = diffmap.diffmap_calculator(cfg)
    assert isinstance(dm, rsmap.Map)
    assert len(dm) > 0

    cache_dir = tmp_path / "t" / "cache"
    written = [f for f in os.listdir(cache_dir) if f.endswith(".mtz")]
    # fingerprint carries a params hash: diffmap_vanilla_1.6000_after_no-correction_p<hash>.mtz
    assert len(written) == 1
    assert written[0].startswith("diffmap_vanilla_1.6000_after_no-correction_p")
    assert written[0].endswith(".mtz")

    # second call is a reuse hit (loads, same size)
    dm2 = diffmap.diffmap_calculator(cfg)
    assert len(dm2) == len(dm)
