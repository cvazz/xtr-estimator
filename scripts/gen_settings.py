"""Generate a Markdown settings reference from the pydantic config models.

Single source of truth = xtr_estimator.config; run this to (re)produce SETTINGS.md.
"""
from __future__ import annotations

import typing
from pydantic_core import PydanticUndefined

from xtr_estimator import config as C

# (heading, model) in a sensible reading order
SECTIONS = [
    ("Input files & columns", [C.InputFiles, C.ColumnConfig, C.IntColumnConfig]),
    ("f000 correction", [C.F000Settings]),
    ("Run, output & caching", [C.RunSettings]),
    ("Difference map", [C.DiffmapSettings]),
    ("Extrapolation-factor stage", [C.MaskingSettings, C.PlotSettings]),
    ("Extrapolation", [C.ExtrapolateSettings]),
]


def _pretty_type(ann) -> str:
    s = str(ann)
    for junk in ("typing.", "xtr_estimator.config.", "<class '", "'>"):
        s = s.replace(junk, "")
    if hasattr(ann, "__name__") and "[" not in s:
        return ann.__name__
    return s


def _default(f) -> str:
    if f.is_required():
        return "**required**"
    if f.default_factory is not None:
        return f"`{f.default_factory.__name__}()`"
    return f"`{f.default!r}`"


def _rows(model) -> list[str]:
    out = []
    for name, f in model.model_fields.items():
        alias = f" (alias `{f.alias}`)" if f.alias and f.alias != name else ""
        desc = f.description or ""
        out.append(
            f"| `{name}`{alias} | {_pretty_type(f.annotation)} | {_default(f)} | {desc} |"
        )
    return out


def render() -> str:
    lines = [
        "# Configuration reference",
        "",
        "Auto-generated from `xtr_estimator/config.py`.",
        "",
        "In the following, the descriptions of all available settings are listed. "
        "`PipelineConfig` composes these blocks (`input_files`, `f000`, `naming`, "
        "`diffmap`, `masking`, `plot`, `extrapolate`) into one transportable unit. "
        "Each of the program's three stages contains a subset of these settings, namely:",
        "",
        "- **DiffmapConfig** contains `input_files`, `f000`, `naming`, and `diffmap`.",
        "- **XtrFactorConfig** contains `input_files`, `f000`, `naming`, `masking`, and `plot`.",
        "- **ExtrapolateConfig** contains `input_files`, `naming`, and `extrapolate`.",
        "",
        "(Virtually) necessary are the inputs in the `InputFiles` settings: `map_dark`, "
        "`pdb_dark`, and either `map_triggered` and/or `map_diff`. Columns can currently "
        "only be inferred if there is exactly one F/PHI/SIGF. Also strongly recommended "
        "is naming your run via `RunSettings.name`.",
        "",
    ]
    for heading, models in SECTIONS:
        lines += [f"## {heading}", ""]
        for m in models:
            lines += [f"### `{m.__name__}`", ""]
            doc = (m.__doc__ or "").strip().split("\n")[0]
            if doc:
                lines += [doc, ""]
            lines += ["| setting | type | default | description |",
                      "|---|---|---|---|"]
            lines += _rows(m)
            computed = list(getattr(m, "model_computed_fields", {}))
            if computed:
                lines += ["", f"_Computed (read-only): {', '.join('`'+c+'`' for c in computed)}._"]
            lines += [""]
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    import sys
    sys.stdout.write(render())
