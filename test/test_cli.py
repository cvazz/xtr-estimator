"""CLI assembly tests: the yaml < flags < raw-override merge and value coercion.

The heavy stage functions aren't run here; we verify the dict that ``_assemble``
builds and that it coerces into a real config (pydantic fills the rest).
"""

import pytest
import typer

from xtr_estimator import cli


def test_convert_types():
    assert cli._convert("true") is True
    assert cli._convert("False") is False
    assert cli._convert("none") is None and cli._convert("null") is None
    v = cli._convert("3")
    assert v == 3 and isinstance(v, int)
    assert cli._convert("1.5") == 1.5
    assert cli._convert("tv") == "tv"  # non-numeric stays a string


def test_nested_set_builds_nested_dict():
    d = {}
    cli._nested_set(d, "a.b.c", 1)
    assert d == {"a": {"b": {"c": 1}}}


def test_assemble_precedence(tmp_path):
    # precedence: yaml (base) < friendly flags < raw key.path=value overrides
    y = tmp_path / "c.yaml"
    y.write_text("diffmap:\n  method: vanilla\nf000:\n  correction: standard\n")
    cfg = cli._assemble(
        str(y),
        {
            "input_files.map_dark": "d.mtz",
            "input_files.map_triggered": None,  # None flags are skipped
            "diffmap.method": "kweighted",       # flag overrides yaml (vanilla)
        },
        ["diffmap.method=it_tv", "plot.solvent_density=0.3"],  # raw override beats flag
    )
    assert cfg["input_files"]["map_dark"] == "d.mtz"
    assert "map_triggered" not in cfg["input_files"]
    assert cfg["diffmap"]["method"] == "it_tv"
    assert cfg["f000"]["correction"] == "standard"  # untouched, from yaml
    assert cfg["plot"]["solvent_density"] == 0.3  # coerced to float


def test_assemble_bad_override_raises():
    with pytest.raises(typer.BadParameter):
        cli._assemble(None, {}, ["noequalsign"])


def test_assembled_dict_coerces_to_pipeline_config():
    from xtr_estimator.config import PipelineConfig, coerce_config

    cfg = cli._assemble(
        None,
        {
            "input_files.map_dark": "d.mtz",
            "input_files.map_triggered": "t.mtz",
            "input_files.pdb_dark": "m.pdb",
            "input_files.columns_dark": "F,PHIF,SIGF",  # triplet shorthand
            "diffmap.method": "tv",
            "plot.solvent_density": 0.25,
        },
        [],
    )
    pc = coerce_config(PipelineConfig, cfg)
    assert pc.input_files.columns_dark.amplitude_column == "F"
    assert pc.input_files.columns_dark.phase_column == "PHIF"
    assert pc.diffmap.method == "tv"
    assert pc.plot.solvent_density == 0.25
