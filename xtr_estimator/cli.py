"""Command-line interface: ``xtr_estimator <command> …``.

Four subcommands mirror the API stages — ``diffmap``, ``factor``, ``extrapolate``,
``run`` (the whole pipeline). Each accepts, in increasing precedence:

  1. ``--from-yaml FILE``     a (partial) config document,
  2. friendly flags          e.g. ``--map-dark``, ``--columns-dark F,PHIF,SIGF``,
  3. raw overrides           ``key.path=value`` (Hydra-style), e.g. ``params.method=tv``.

Everything is assembled into a dict and handed to the stage function, which
coerces it into the proper config (pydantic fills the rest of the defaults).
"""

from __future__ import annotations

from typing import List, Optional

import typer

from .config import coerce_config  # noqa: F401  (kept for parity / discoverability)
from .diffmap import diffmap_calculator
from .extrapolate import xtr_addition
from .factor import xtr_factor_estimation
from .logger import set_verbosity
from .pipeline import run_pipeline

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

_CTX = {"allow_extra_args": True, "ignore_unknown_options": True}

app = typer.Typer(help="XTR Estimator — difference maps, extrapolation factor, extrapolation.")


@app.callback()
def _main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="show DEBUG logs"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="show WARNING+ only"),
):
    """Global options; place before the subcommand, e.g. ``xtr_estimator -v run …``."""
    if verbose and quiet:
        raise typer.BadParameter("--verbose and --quiet are mutually exclusive")
    if verbose:
        set_verbosity("verbose")
    elif quiet:
        set_verbosity("quiet")


# --------------------------------------------------------------------------- #
# override plumbing
# --------------------------------------------------------------------------- #
def _convert(value: str):
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _nested_set(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _assemble(from_yaml: Optional[str], flags: dict, extra_args: List[str]) -> dict:
    """Merge yaml (base) < friendly flags < raw key.path=value overrides."""
    cfg: dict = {}
    if from_yaml:
        if yaml is None:
            raise typer.BadParameter("PyYAML is required for --from-yaml")
        with open(from_yaml) as f:
            cfg = yaml.safe_load(f) or {}
    for dotted, val in flags.items():
        if val is not None:
            _nested_set(cfg, dotted, val)
    for item in extra_args:
        if "=" not in item:
            raise typer.BadParameter(f"override must be key.path=value, got {item!r}")
        key, val = item.split("=", 1)
        _nested_set(cfg, key.strip(), _convert(val.strip()))
    return cfg


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
@app.command(context_settings=_CTX)
def diffmap(
    ctx: typer.Context,
    from_yaml: Optional[str] = typer.Option(None, "--from-yaml"),
    map_dark: Optional[str] = typer.Option(None, "--map-dark"),
    map_triggered: Optional[str] = typer.Option(None, "--map-triggered"),
    pdb_dark: Optional[str] = typer.Option(None, "--pdb-dark"),
    columns_dark: Optional[str] = typer.Option(None, "--columns-dark", help="amp,phase,sig triplet"),
    columns_triggered: Optional[str] = typer.Option(None, "--columns-triggered"),
    dmin: Optional[float] = typer.Option(None, "--dmin"),
    method: Optional[str] = typer.Option(None, "--method"),
    correction: Optional[str] = typer.Option(None, "--correction"),
    name: Optional[str] = typer.Option(None, "--name"),
    output: Optional[str] = typer.Option(None, "--output"),
):
    """Compute a difference map from dark + triggered."""
    cfg = _assemble(from_yaml, {
        "input_files.map_dark": map_dark,
        "input_files.map_triggered": map_triggered,
        "input_files.pdb_dark": pdb_dark,
        "input_files.columns_dark": columns_dark,
        "input_files.columns_triggered": columns_triggered,
        "input_files.high_resolution_limit": dmin,
        "params.method": method,
        "f000.correction": correction,
        "naming.name_machine": name,
        "naming.output_folder": output,
    }, ctx.args)
    diffmap_calculator(cfg)


@app.command(context_settings=_CTX)
def factor(
    ctx: typer.Context,
    from_yaml: Optional[str] = typer.Option(None, "--from-yaml"),
    diffmap: str = typer.Option(..., "--diffmap", help="difference-map MTZ"),
    columns_diff: Optional[str] = typer.Option(None, "--columns-diff"),
    map_dark: Optional[str] = typer.Option(None, "--map-dark"),
    pdb_dark: Optional[str] = typer.Option(None, "--pdb-dark"),
    columns_dark: Optional[str] = typer.Option(None, "--columns-dark"),
    dmin: Optional[float] = typer.Option(None, "--dmin"),
    solvent_density: Optional[float] = typer.Option(None, "--solvent-density"),
    correction: Optional[str] = typer.Option(None, "--correction"),
    name: Optional[str] = typer.Option(None, "--name"),
    output: Optional[str] = typer.Option(None, "--output"),
):
    """Estimate the extrapolation factor χ from a diffmap + (prepared) dark."""
    cfg = _assemble(from_yaml, {
        "input_files.map_dark": map_dark,
        "input_files.pdb_dark": pdb_dark,
        "input_files.columns_dark": columns_dark,
        "input_files.columns_diff": columns_diff,
        "input_files.high_resolution_limit": dmin,
        "f000.correction": correction,
        "plot.solvent_density": solvent_density,
        "naming.name_machine": name,
        "naming.output_folder": output,
    }, ctx.args)
    result = xtr_factor_estimation(cfg, diffmap=diffmap)
    typer.echo(f"estimate (chi) = {result.prediction['estimate']}")


@app.command(context_settings=_CTX)
def extrapolate(
    ctx: typer.Context,
    from_yaml: Optional[str] = typer.Option(None, "--from-yaml"),
    chi: Optional[float] = typer.Option(None, "--chi", help="extrapolation factor χ (short form of --extrapolation-factor); map = dark + (1/χ)·diffmap"),
    extrapolation_factor: Optional[float] = typer.Option(None, "--extrapolation-factor", help="extrapolation factor χ"),
    diffmap: str = typer.Option(..., "--diffmap"),
    columns_diff: Optional[str] = typer.Option(None, "--columns-diff"),
    map_dark: str = typer.Option(..., "--map-dark", help="dark map (also the R-free/column template)"),
    pdb_dark: Optional[str] = typer.Option(None, "--pdb-dark"),
    columns_dark: Optional[str] = typer.Option(None, "--columns-dark"),
    dmin: Optional[float] = typer.Option(None, "--dmin"),
    xtr_prefix: Optional[str] = typer.Option(None, "--xtr-prefix"),
    name: Optional[str] = typer.Option(None, "--name"),
    output: Optional[str] = typer.Option(None, "--output"),
):
    """Write extrapolated map(s): dark + (1/χ)·diffmap."""
    if chi is not None and extrapolation_factor is not None:
        raise typer.BadParameter("chi is a short form of extrapolation_factor — set only one.")
    chi_value = chi if chi is not None else extrapolation_factor
    if chi_value is None:
        raise typer.BadParameter("provide --chi (a.k.a. --extrapolation-factor)")

    cfg = _assemble(from_yaml, {
        "input_files.map_dark": map_dark,
        "input_files.pdb_dark": pdb_dark,
        "input_files.columns_dark": columns_dark,
        "input_files.columns_diff": columns_diff,
        "input_files.high_resolution_limit": dmin,
        "params.xtr_prefix": xtr_prefix,
        "naming.name_machine": name,
        "naming.output_folder": output,
    }, ctx.args)
    files = xtr_addition(map_dark, diffmap, chi=chi_value, config=cfg)
    for f in files:
        typer.echo(f"wrote {f}")


@app.command(context_settings=_CTX)
def run(
    ctx: typer.Context,
    from_yaml: Optional[str] = typer.Option(None, "--from-yaml"),
    map_dark: Optional[str] = typer.Option(None, "--map-dark"),
    map_triggered: Optional[str] = typer.Option(None, "--map-triggered"),
    pdb_dark: Optional[str] = typer.Option(None, "--pdb-dark"),
    columns_dark: Optional[str] = typer.Option(None, "--columns-dark"),
    columns_triggered: Optional[str] = typer.Option(None, "--columns-triggered"),
    dmin: Optional[float] = typer.Option(None, "--dmin"),
    method: Optional[str] = typer.Option(None, "--method"),
    correction: Optional[str] = typer.Option(None, "--correction"),
    solvent_density: Optional[float] = typer.Option(None, "--solvent-density"),
    name: Optional[str] = typer.Option(None, "--name"),
    output: Optional[str] = typer.Option(None, "--output"),
):
    """Run the whole pipeline: diffmap -> factor -> extrapolation."""
    cfg = _assemble(from_yaml, {
        "input_files.map_dark": map_dark,
        "input_files.map_triggered": map_triggered,
        "input_files.pdb_dark": pdb_dark,
        "input_files.columns_dark": columns_dark,
        "input_files.columns_triggered": columns_triggered,
        "input_files.high_resolution_limit": dmin,
        "diffmap.method": method,
        "f000.correction": correction,
        "plot.solvent_density": solvent_density,
        "naming.name_machine": name,
        "naming.output_folder": output,
    }, ctx.args)
    result = run_pipeline(cfg)
    typer.echo(f"chi (extrapolation factor) = {result.extrapolation_factor}")
    for f in result.xtr_files:
        typer.echo(f"wrote {f}")


def main():
    app()


if __name__ == "__main__":
    main()
