# xtr-estimator

`xtr-estimator` estimates extrapolation factors for time-resolved crystallography
difference maps, and builds the corresponding extrapolated maps.

It is organised as **three standalone stages** that also chain together:

1. **difference-map calculation** — `diffmap_calculator`
2. **extrapolation-factor (χ) estimation** — `xtr_factor_estimation`
3. **extrapolation** — `xtr_addition`

plus **`run_pipeline`**, which runs all three in one call. Each stage works on its
own given the relevant inputs, and accepts either `Map` objects or file paths.

## Installation

Python 3.12+ is required.

```bash
conda create -n xtr_estimator python=3.12 pip
conda activate xtr_estimator
pip install -e .
# for tests:
pip install -e ".[tests]"
```

## Python API

The whole pipeline in one call:

```python
from xtr_estimator.config import PipelineConfig, InputFiles
from xtr_estimator.pipeline import run_pipeline

result = run_pipeline(PipelineConfig(
    input_files=InputFiles(
        map_dark="dark.mtz",
        map_triggered="triggered.mtz",
        pdb_dark="model.pdb",
        high_resolution_limit=1.6,
        columns_dark="F_off,PHIC,SIGF_off",       # amp,phase,sig triplet
        columns_triggered="F_on,PHIC,SIGF_on",
    ),
    # optional: diffmap=DiffmapSettings(method="tv"), f000=F000Settings(correction="standard"), ...
))
print(result.prediction.estimate, result.extrapolation_factor, result.xtr_files)
```

Configs may also be given as (partial) **dicts** — pydantic fills the rest:

```python
run_pipeline({
    "input_files": {"map_dark": "dark.mtz", "map_triggered": "triggered.mtz",
                    "pdb_dark": "model.pdb", "high_resolution_limit": 1.6,
                    "columns_dark": "F_off,PHIC,SIGF_off",
                    "columns_triggered": "F_on,PHIC,SIGF_on"},
    "diffmap": {"method": "tv"},
    "naming": {"name_machine": "demo"},
})
```

The three stages, driven individually (the pipeline projects a stage config from a
`PipelineConfig` via `.diffmap_config()`, `.xtrfactor_config()`, `.extrapolate_config()`):

```python
from xtr_estimator.diffmap import diffmap_calculator
from xtr_estimator.factor import xtr_factor_estimation
from xtr_estimator.extrapolate import xtr_addition

diffmap, dark = diffmap_calculator(cfg.diffmap_config(), return_dark=True)
res   = xtr_factor_estimation(cfg.xtrfactor_config(), diffmap=diffmap, dark=dark)
files = xtr_addition(dark, diffmap, chi=res.prediction.estimate,
                     config=cfg.extrapolate_config())
```

Already have a difference map? Skip stage 1 and hand it straight to the factor
stage: `xtr_factor_estimation(cfg, diffmap="my_diff.mtz")`.

### Difference-map methods

`DiffmapSettings.method` (validated against a registry): `tv`, `it_tv`, `vanilla`,
`kweighted`, `it_with_tv_seed`. Each method owns a **typed params model** with its
own knobs + defaults; pass overrides through `DiffmapSettings.method_params`, e.g.
`DiffmapSettings(method="tv", method_params={"tvweight": 0.01})`. A set weight is
enforced; `None`/absent means "optimize" (the optimized value is cached and folded
into the difference-map fingerprint, so changing a weight invalidates the stale
map). Keys the chosen method doesn't recognise are **warned about and ignored**.

Add your own method with `@register_diffmap("name", params=MyParams)` in
`xtr_estimator/diffmap/methods.py` — a one-file change.

## Command line

Installed as `xtr_estimator` (four subcommands mirror the stages):

```bash
xtr_estimator run \
  --map-dark dark.mtz --map-triggered triggered.mtz --pdb-dark model.pdb \
  --columns-dark F_off,PHIC,SIGF_off --columns-triggered F_on,PHIC,SIGF_on \
  --dmin 1.6 --method tv --name demo
```

Individual stages: `xtr_estimator diffmap …`, `xtr_estimator factor --diffmap diff.mtz …`,
`xtr_estimator extrapolate --chi 0.1 --diffmap diff.mtz --map-dark dark.mtz …`

(χ is the extrapolation factor; the map is `dark + (1/χ)·diffmap`. `--chi` is short
for `--extrapolation-factor`; χ > 1 is rejected unless allowed in the config.)

Each command accepts, in increasing precedence:

1. `--from-yaml FILE` — a (partial) config document,
2. friendly flags — `--map-dark`, `--dmin`, `--method`, `--columns-dark`, …,
3. raw `key.path=value` overrides (Hydra-style):

```bash
xtr_estimator run --from-yaml config.yaml diffmap.method=it_tv plot.solvent_density=0.3
```

### Verbosity

Logging is quiet-ish by default (curated INFO milestones). Control it:

```bash
xtr_estimator --quiet run …      # warnings + errors only
xtr_estimator --verbose run …    # everything, incl. DEBUG
XTR_LOG_LEVEL=verbose xtr_estimator run …   # via env var
```

From Python: `from xtr_estimator.logger import set_verbosity; set_verbosity("quiet")`
(`"quiet"`/`"normal"`/`"verbose"`, or a level name).

Or set it in the config, which each stage applies on entry:
`RunSettings(verbosity="verbose")` (a.k.a. `naming.verbosity` in a dict/YAML). It
takes effect only when set explicitly, so it won't override a `--verbose`/`--quiet`
flag or `XTR_LOG_LEVEL` left at the default.

### Column triplets

Columns are given as a positional **`amp,phase,sig`** triplet, anywhere a column
spec is accepted (flag, dict, `key.path=value`, or Python). Use `?` (or drop a
trailing field) to skip a slot — a skipped phase is taken from the model:

| triplet | amplitude | phase | sigma |
|---|---|---|---|
| `F,PHIF,SIGF` | F | PHIF | SIGF |
| `F,?,SIGF` | F | *from model* | SIGF |
| `KFOFOWT,PHIKFOFOWT` | KFOFOWT | PHIKFOFOWT | *none* |
| `FP` | FP | *from model* | *none* |

So `input_files.columns_dark=F,PHIF,SIGF` is equivalent to setting the three
`columns_dark.*_column` fields.

## Configuration model (`xtr_estimator.config`)

Shared blocks, composed into per-stage configs and `PipelineConfig`:

- `InputFiles` — map/pdb paths, per-map column specs, `high_resolution_limit`.
- `F000Settings` — absolute-density (f000) correction: `correction` (`standard`/`no-correction`),
  `solvent_bounds`, processing sampling.
- `RunSettings` — run `name`, `output_folder` (default `xtr_results`), cache policy.
- `DiffmapSettings` — `method`, `calculate_diffmap_before_f000`, and per-method
  `method_params` (see *Difference-map methods*).
- `masking` (`MaskingSettings`) + `plot` (`PlotSettings`, incl. `plot.map_sampling`,
  `plot.solvent_density`, `plot.compact`) — the factor-stage knobs, held directly
  on `PipelineConfig` (and on the standalone `XtrFactorConfig`).
- `ExtrapolateSettings` — output prefix, `copy_inputs`.

## Outputs

Everything for a run lands under `<output_folder>/<name>/` (default
`xtr_results/<name>/`):

- `cache/` — the difference map, the f000 estimate, and optimized diffmap weights
  (reused on re-runs; see `RunSettings.cache` = `reuse`/`recompute`/`off`);
- `plots/` — the χ-estimation figure;
- the extrapolated map(s), e.g. `extrapolated_best_guess_xtr<chi>.mtz` (χ is written
  to `RunSettings.chi_precision` decimal places, default 4);
- `prediction.json` — a self-documenting run summary (the full executed config incl.
  inputs, the prediction, χ, and the output file list); written by `run_pipeline`
  unless `RunSettings.write_run_summary=False`;
- `inputs/` — copies of the source pdb/mtz, only when `copy_inputs=True`.

The whole public API is importable straight from the package:

```python
import xtr_estimator as xe
xe.run_pipeline(...)                 # or xe.diffmap_calculator / xe.xtr_factor_estimation / xe.xtr_addition
xe.available_methods()               # register your own with xe.register_diffmap(...)
xe.set_verbosity("quiet")
```

## Authors

- Sebastian Bielfeldt (sebastian.bielfeldt@desy.de)
- Thomas Lane (thomas.joseph.lane@gmail.com)
