# Upstream: Renewable-Forecast-Benchmark (`rfb`)

`src/rfl/core/` and most of `tests/` are copied from an earlier private benchmark of the same models
(`rfb`). Only code was copied; none of its data.

| Item | Value |
|---|---|
| Source commit | `b2778f37741420b6e26714b89fbdfe85e5bc396a` |
| Copied on | 2026-12-15 |
| Copied | `rfb/` → `src/rfl/core/`; `tests/` → `tests/` |
| Left out | `rfb/lstm.py` and `tests/test_lstm.py` (optional in v1, docs/plan.md 4.2) |

## Local changes

Made while copying, so the code runs on its own here:

- **Package name.** Imports and module paths changed from `rfb.*` to `rfl.core.*`, including the
  lazy adapter paths in `zeroshot/models.py`.
- **Split years from config.** `dataset.SPLIT_BY_YEAR` is gone: `build_series` and the dataset
  metadata read the years from `config.toml` through `rfl.config`. The training descriptions in
  `lgbm.py`, `finetune/run.py` and `report.py`, and the report's split titles, are built from the
  same values. The tests pin the years of their synthetic data (2023/2024/2025) in `tests/config.toml`.
- **ClearML layer.** `remote.ROOT` and the task scripts point at the repository root of the `src/`
  layout; the agent adds `src/` to `sys.path`; the ClearML project is `Renewable-Forecast-Live`.
- **Report.** The LSTM entry was removed from `report.MODELS`.
- **Lint and types.** Imports sorted (ruff), `zip(..., strict=True)` in `lgbm.fit`, type annotations
  so mypy passes. No change in behaviour.
- **Capacity per row.** `dataset.build_series` uses an `installed_capacity_kw` column of the source
  rows when there is one (capacity that changes over time, docs/plan.md 3.2); without it, one constant
  per site from the metadata as before. `rfl.build` writes the source rows in `rfb`'s format and
  then calls `build_series` and `build_forecasts` unchanged otherwise.

Made for the backtest (phase 2):

- **Scored points.** `evaluate.score_points` returns every scored point with its CRPS; `evaluate`
  aggregates them as before. `rfl.backtest.stats` builds the significance tests and the
  calibration check on these points.
- **Fine-tuning seeds.** `finetune.run` takes `--seed` (LoRA initialisation and example order;
  before, the LoRA layers were initialised from an unseeded random state). The default seed keeps
  the file names; another seed adds `_seed<n>`. The arguments moved to `finetune/cli.py`, which
  needs no torch, so runs can be queued from a machine without it; `--device` defaults to CUDA
  when available, decided at run time.
- **ClearML jobs.** `remote.launch --job lgbm` (with `remote/lgbm_task.py`) trains LightGBM on an
  agent, installing only the base packages. `lgbm.main` is split into `build_parser` and `write`
  for it. `launch.main` and `upload_data.main` return the task and dataset id.
- **Transfer test.** `remote.launch --job transfer` (with `remote/transfer_task.py`) runs
  `rfl.backtest.transfer` on an agent: the earlier benchmark's refit LoRA weights, fetched from
  its ClearML tasks, predict this project's data. No fine-tuning runs in this project.
- **Report.** `report.py` also knows the transfer models (`<model>_transfer_cov`), shown as
  *LoRA fine-tuned elsewhere*.
- **Report.** `report.py` writes `docs/results.md`: grid areas by name (the site aliases are
  gone), the weather note for forecasts as issued, seeds combined, a 95 % bootstrap interval, a
  Diebold-Mariano test against the best model, calibration tables, the live-model choice, and the
  test year cut at 30 November until 31 December is published.

## Still to adapt (later phases)

- Docstrings cite `protocol.md` sections from `rfb`; that document is not copied yet. It comes back
  as `docs/protocol.md`, adapted to this project (docs/plan.md 7).
- `report.py`: live scores as a third section (docs/plan.md 4.2), once live scores exist.
- `dataset.load_source`, `check_source`, `build` and `main` still read `rfb`'s source files; this
  project builds with `rfl.build` instead and does not use them.

## Taking later upstream changes

Compare the source commit above with the newer `rfb` commit, apply the relevant changes by hand
with the renames above, and update the commit here.
