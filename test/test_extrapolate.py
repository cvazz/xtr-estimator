"""Extrapolation-stage guards + R-free detection + refinement import smoke.

The map-writing path needs real maps; here we cover the cheap, pure guards that
run before any map is touched, plus ``find_rfree_column`` (moved here from the old
xtr_maps) and that ``refinement`` still imports after that move.
"""

import pytest

from xtr_estimator.extrapolate import find_rfree_column, xtr_addition


# --------------------------------------------------------------------------- #
# find_rfree_column
# --------------------------------------------------------------------------- #
def test_find_rfree_column(typed_ds):
    ds = typed_ds({"F": "F", "FreeR_flag": "I"})
    assert find_rfree_column(ds) == "FreeR_flag"


def test_find_rfree_column_none_raises(typed_ds):
    ds = typed_ds({"F": "F", "SomeCount": "I"})  # MTZInt but not an R-free name
    with pytest.raises(ValueError, match="R-free"):
        find_rfree_column(ds)


def test_find_rfree_column_multiple_warns(typed_ds):
    ds = typed_ds({"FreeRflag": "I", "R_free": "I"})
    assert find_rfree_column(ds) in {"FreeRflag", "R_free"}


# --------------------------------------------------------------------------- #
# xtr_addition guards (raise before any map is read/written)
# --------------------------------------------------------------------------- #
def test_xtr_addition_alias_conflict():
    with pytest.raises(ValueError, match="short form"):
        xtr_addition("d.mtz", "diff.mtz", chi=0.2, extrapolation_factor=0.2)


def test_xtr_addition_requires_chi():
    with pytest.raises(ValueError, match="provide chi"):
        xtr_addition("d.mtz", "diff.mtz")


def test_xtr_addition_chi_above_one(tmp_path):
    # >1 downscales the diffmap vs the dark and is rejected unless allowed
    with pytest.raises(ValueError, match="decreases the difference map"):
        xtr_addition(
            "d.mtz", "diff.mtz", chi=2.0,
            config={"naming": {"output_folder": str(tmp_path)}},
        )


# --------------------------------------------------------------------------- #
# refinement still imports (find_rfree_column moved to extrapolate)
# --------------------------------------------------------------------------- #
def test_refinement_imports():
    import xtr_estimator.refinement  # noqa: F401
