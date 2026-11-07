"""Column-inference + map-loading tests for the new io module (step-1 verification)."""

import os

import pytest

from xtr_estimator import io
from xtr_estimator.config import ColumnConfig

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "data")


def _mtz(*parts):
    p = os.path.join(DATA, *parts)
    if not os.path.exists(p):
        pytest.skip(f"missing test data: {p}")
    return p


# --------------------------------------------------------------------------- #
# infer_columns
# --------------------------------------------------------------------------- #
def test_infer_auto_single_pair():
    """Exactly one F + one P, no SIGF -> auto-resolves."""
    import reciprocalspaceship as rs

    ds = rs.read_mtz(_mtz("photolyase", "2_3ps", "3ps-dark_kwt_ded.mtz"))
    cc = io.infer_columns(ds)
    assert cc.amplitude_column == "KFOFOWT"
    assert cc.phase_column == "PHIKFOFOWT"
    assert cc.uncertainty_column is None


def test_infer_diff_style():
    import reciprocalspaceship as rs

    ds = rs.read_mtz(_mtz("b12_sacla", "10ns_12mJ.cm-2_SACLA_qFoFo.mtz"))
    cc = io.infer_columns(ds)
    assert cc.amplitude_column == "QFOFOWT"
    assert cc.phase_column == "PHIQFOFOWT"


@pytest.mark.parametrize(
    "parts",
    [
        ("photolyase", "1_superdark", "superdark_deposit.mtz"),  # 5 F-columns
        ("rsEGFP2", "scaled-test-data.mtz"),  # many F-columns
    ],
)
def test_infer_ambiguous_raises(parts):
    import reciprocalspaceship as rs

    ds = rs.read_mtz(_mtz(*parts))
    with pytest.raises(ValueError, match="[Aa]mbiguous"):
        io.infer_columns(ds)


def test_infer_multiple_sigma_skips_uncertainty():
    """9S06 has one F (FP) but two Q columns -> SIGF skipped, phase absent."""
    import reciprocalspaceship as rs

    ds = rs.read_mtz(_mtz("b12_sacla", "9S06_dark.mtz"))
    cc = io.infer_columns(ds)
    assert cc.amplitude_column == "FP"
    assert cc.phase_column is None
    assert cc.uncertainty_column is None


# --------------------------------------------------------------------------- #
# load_map / resolve_map
# --------------------------------------------------------------------------- #
def test_load_auto():
    m = io.load_map(_mtz("photolyase", "2_3ps", "3ps-dark_kwt_ded.mtz"))
    assert m.amplitude_column_name == "KFOFOWT"
    assert not m.has_uncertainties


def test_load_explicit_columns():
    cc = ColumnConfig(
        amplitude_column="F_off", phase_column="PHIC_nochrom", uncertainty_column="SIGF_off"
    )
    m = io.load_map(_mtz("rsEGFP2", "scaled-test-data.mtz"), cc)
    assert m.amplitude_column_name == "F_off"
    assert m.has_uncertainties


def test_load_model_phase():
    m = io.load_map(
        _mtz("b12_sacla", "9S06_dark.mtz"),
        model=_mtz("b12_sacla", "9S06.pdb"),
        high_resolution_limit=2.0,
    )
    assert m.phase_column_name == "PHIC"


def test_model_phase_requires_model():
    with pytest.raises(ValueError, match="no model"):
        io.load_map(_mtz("b12_sacla", "9S06_dark.mtz"))


def test_explicit_absent_phase_falls_back_to_model():
    # phases are optional: a requested-but-absent phase column uses model phases
    cc = ColumnConfig(
        amplitude_column="F_off", phase_column="NOT_A_COLUMN", uncertainty_column="SIGF_off"
    )
    m = io.load_map(
        _mtz("rsEGFP2", "scaled-test-data.mtz"),
        cc,
        model=_mtz("rsEGFP2", "8a6g.pdb"),
        high_resolution_limit=1.6,
    )
    assert m.phase_column_name == "PHIC"


def test_resolve_map_passthrough():
    m = io.load_map(_mtz("photolyase", "2_3ps", "3ps-dark_kwt_ded.mtz"))
    assert io.resolve_map(m) is m


# --------------------------------------------------------------------------- #
# classification / inference on synthetic (file-free) datasets
# --------------------------------------------------------------------------- #
def test_classify_groups_by_dtype(typed_ds):
    ds = typed_ds({"F": "F", "PHI": "P", "SIGF": "Q", "I": "J", "FreeRflag": "I"})
    roles = io.classify_columns(ds)
    assert roles["F"] == ["F"]
    assert roles["P"] == ["PHI"]
    assert roles["Q"] == ["SIGF"]
    assert roles["J"] == ["I"]


def test_infer_prefers_F_and_ignores_intensity(typed_ds):
    ds = typed_ds({"F": "F", "PHI": "P", "SIGF": "Q", "I": "J"})
    cc = io.infer_columns(ds)
    assert (cc.amplitude_column, cc.phase_column, cc.uncertainty_column) == (
        "F", "PHI", "SIGF",
    )


def test_infer_intensity_only_no_amplitude_raises(typed_ds):
    # no F, only an intensity column -> infer_columns raises (the J->F conversion
    # is load_map's job, not infer_columns').
    ds = typed_ds({"I": "J", "SIGI": "Q"})
    with pytest.raises(ValueError, match="No amplitude"):
        io.infer_columns(ds)


def test_infer_two_sigma_skips_uncertainty(typed_ds):
    ds = typed_ds({"F": "F", "PHI": "P", "SIGF": "Q", "SIGF2": "Q"})
    cc = io.infer_columns(ds)
    assert cc.amplitude_column == "F" and cc.uncertainty_column is None


def test_convert_intensity_requires_sigma(typed_ds):
    ds = typed_ds({"I": "J"})
    with pytest.raises(ValueError, match="no accompanying sigma"):
        io._convert_intensity(ds, "I", None)
