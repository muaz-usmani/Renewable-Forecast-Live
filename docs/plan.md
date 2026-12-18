# Renewable Forecast Live: plan and decisions

The project's plan, kept as it grew: what was planned, what was decided and when, and what is
done in each phase. For what the project is and does, see the [README](../README.md).

A live, day-ahead forecasting system for German solar and wind generation. It runs every day without
supervision, scores itself, and shows its forecasts and scores on a public dashboard. It builds on
the methods and code of Renewable-Forecast-Benchmark (`rfb`), but uses public data only.

This file is the plan, with what is done marked in each phase (section 5). It is a portfolio project:
changed 2026-12-18 to a slimmer plan: Chronos-2 zero-shot, then Chronos-2 fine-tuned on SMARD, run
next to LightGBM and persistence; the best goes live per technology; all shown on a dashboard.
Live since 2026-12-18: the fine-tuned Chronos-2 for solar, LightGBM for wind.

---

## 1. Goal

Each day at 09:00 (Europe/Berlin), forecast the next day's solar and wind generation for each of
Germany's four transmission-grid areas: 15-minute steps, 9 quantiles (0.1 to 0.9). Store each forecast
the moment it is made. Score it once the actual generation is published. Show everything on a public
dashboard.

The project has two parts:

1. **Backtest:** a fair, leak-free evaluation on 2024–2026. It uses the same protocol as `rfb`, but
   with weather forecasts as they were actually issued (see 3.3). That fixes the benchmark's main
   limitation, scores that were too optimistic.
2. **Live system:** a daily pipeline that runs Chronos-2 fine-tuned on SMARD (phase 5), LightGBM,
   Chronos-2 zero-shot and persistence, publishes each forecast before its day starts, scores it,
   and shows it all on a public dashboard. Live: the fine-tuned Chronos-2 for solar, LightGBM for
   wind (phase 5). All models except persistence use weather. Models plug in behind one interface (6.4), so switching is a
   one-line change to `config.toml`.

Serving, cost measurements, retraining and offshore wind are optional extras (phase 6).

### What it shows for ML engineering roles

| Part | Skill |
|---|---|
| Reusing the `rfb` pipeline on new data | Code built for reuse, not a one-off |
| Data ingestion with checks and fallbacks | Data contracts, handling failures gracefully |
| Daily scheduled pipeline | Orchestration, reliable unattended runs |
| Stored forecasts with timestamps, scored later | Honest evaluation that can be checked; no hindsight |
| One model interface, live model set in config | Swappable models; zero-shot and fine-tuned behind the same contract |
| Chronos-2 run next to two baselines, fine-tuned version later | Showing a big model earns its place; measured gain from fine-tuning |
| Public dashboard, self-recovering daily job | Monitoring models after deployment, reliable unattended runs |
| CI on every push | Engineering basics |

---

## 2. Relationship to Renewable-Forecast-Benchmark

- **Code is reused, data is not.** Nothing from `Renewable-Forecast-Benchmark/data/` is copied, read
  or referenced. That data is private. This project uses public data only (section 3).
- **No private details.** No site names, site aliases, capacities, internal server names or results
  from the private benchmark appear in this repository. The benchmark is described only as "an
  earlier private benchmark of the same models".
- **Reuse comes first.** Training, fine-tuning, saving and loading models, the zero-shot adapters,
  evaluation and reporting are taken from `rfb`. New code is written only where the data source or the
  live operation needs it (section 4).

---

## 3. Data

### 3.1 Target: realised generation from SMARD

SMARD is the Federal Network Agency's electricity market data platform. Its open JSON API needs no key.

| Item | Value |
|---|---|
| Endpoint, index | `https://www.smard.de/app/chart_data/{filter}/{region}/index_quarterhour.json` (start of each weekly file: Monday 00:00 Europe/Berlin) |
| Endpoint, data | `https://www.smard.de/app/chart_data/{filter}/{region}/{filter}_{region}_quarterhour_{timestamp}.json` |
| Filters | 4068 solar; 4067 onshore wind; 1225 offshore wind |
| Regions | `50Hertz`, `Amprion`, `TenneT`, `TransnetBW` (also `DE` for the whole country) |
| Resolution | 15 min; timestamps in ms since epoch (UTC) |
| Weekly file | 672 steps (668 or 676 in a week with a clock change); steps not yet published are `null` |
| Unit | MWh per quarter hour; × 4 gives average MW. Checked: Germany's solar peak in June 2025 is 10,508 MWh per quarter hour, i.e. 42 GW |
| Freshness | Checked 2026-12-15: that day's values were already published up to 10:30 UTC, and up to 13:00 UTC at 13:32 UTC |
| Caching | The server sends an ETag but ignores `If-None-Match`, so a re-download is always a full response |
| Client | `python -m rfl.ingest.smard sync --start 2023-12-01`; raw responses in `data/raw/smard/` |
| Offshore | Only `50Hertz` and `TenneT` (Amprion returns 404) |
| Terms | CC BY 4.0, credit "Bundesnetzagentur \| SMARD.de". Requests one at a time, raw responses cached ([docs/terms.md](terms.md)). |

**The series ("sites" in `rfb` terms):**

- Solar: 4 series, one per grid area
- Wind: 4 onshore series. The 2 offshore series are an optional extra (phase 6), as extra sites in the wind model.

Total: 8 series (10 with offshore). Like `rfb`, each technology gets one model trained on all its
series (protocol 1.2).

**Revisions:** SMARD values can be corrected after first publication. Each fetch stores its download
time. Live scoring is done at a fixed delay (D+2), and the scores are recomputed later on the revised
values. Both are kept, and their difference is reported.

### 3.2 Normalising by installed capacity

`rfb` divides power by a constant installed capacity (protocol 2.1). Here capacity grows quickly,
especially for solar, so a constant would distort the target over the years. The target is
generation divided by the installed capacity of its area and technology on that day.

| Item | Value |
|---|---|
| Source | The **Marktstammdatenregister** (MaStR), Germany's official register of generating units: the daily bulk export (about 3.3 GB of zipped UTF-16 XML, 6.8 million units on 2026-12-16). Licence DL-DE-BY-2.0 ([docs/terms.md](terms.md)). |
| Area of a unit | 1. its location's grid connection point (`RegelzoneNetzanschlusspunkt`); 2. the unit's own `VorlaeufigeRegelzonenDerEinheit`; 3. the area holding most capacity in its municipality. Checked 2026-12-16: 87 % of solar capacity is placed by 1, 10 % by 2, 2 % by 3; nothing left unplaced but 0.02 GW offshore. |
| Rule | A unit counts on day d (Berlin) if it was commissioned by d, not shut down for good by d, and **registered at least 2 days before d**. A forecast issued on day D for D+1 therefore uses registrations up to D−1, which the export dated D holds. The same rule in the backtest and live. |
| Effect of the rule | Registration lags commissioning: for solar, half of the capacity is registered within a week, 80 % within a month. Capacity as known at the time is 1.8 % lower for solar (0.6–3.2 %) and 0.3 % lower for onshore wind than with today's knowledge, and the gap moves slowly. |
| Range | From 2023-01-01. Earlier the register was still being filled (existing units had until 31 January 2021), and the rule undercounts by up to a factor of 3. |
| Cross-check | SMARD's yearly values per area (filters 188 solar, 186 onshore, 4076 offshore; for 1 January, published in late December). From 2022 most agree within 3 %; SMARD's own outliers reach 11 % (50Hertz solar 2024, TransnetBW solar 2025). As a normaliser they were rejected: a growth rule built on them jumped by up to 19 % at New Year. |
| Client | `python -m rfl.ingest.mastr download`, `... extract`, then `python -m rfl.ingest.capacity build` (daily series in `data/standard/mastr/<export date>/`); `python -m rfl.ingest.capacity compare` for the SMARD check. |

- **Peak output relative to capacity falls by about 5–10 % a year for solar** in every area
  (e.g. 50Hertz 0.67, 0.60, 0.56 in 2024–2026). The capacity series is smooth, so the cause is on
  the generation side, likely curtailment at negative prices and the 60 % feed-in limit for new
  small systems since 2025. The models have to cope with this drift; it is a reason to retrain.
- **Live:** the export is downloaded once a day before the run (about 12 minutes at the speeds
  seen so far, plus 1.5 minutes to extract). If that is too heavy for the daily job, a weekly
  download costs about 0.3 % more undercount (checked 2026-12-16), or the MaStR web service gives
  daily changes (needs a free account). Decide in phase 3.
- Metrics stay in % of capacity, as in `rfb`, so the results can be compared across areas.

### 3.3 Weather: forecasts as issued, from Open-Meteo

`rfb`'s weather inputs were short-range forecasts, so its scores were optimistic. Here the backtest
uses the forecasts that were actually available at 09:00.

| Item | Value |
|---|---|
| Model | DWD **ICON-EU** (`icon_eu`, about 7 km). ICON-D2 does not reach 48 hours ahead, which `_previous_day2` needs. DWD data is CC BY. |
| Backtest and live | Open-Meteo **Previous Runs API** (`previous-runs-api.open-meteo.com`), `_previous_day2` variables only: the latest run that started at least 48 hours before the valid time. The live job uses the same API, so training and serving read the same definition. |
| Coverage | Checked 2026-12-15: from 2024-01-20 12:00 UTC; wind at 80 m and 120 m from 2024-02-17 12:00 UTC. Full backfill of all 64 points (2,304 files, 6,430 weighted calls, about 2 h): one hole in the archive, the same at every point. From 2026-04-07 13:00 to 2026-04-11 11:00 UTC (95 h), `_previous_day2` is null for shortwave and diffuse radiation, cloud cover, wind speed and direction at 120 m, and gusts. `_previous_day3` has these values. It comes from an older run, so it is still leak-free. `python -m rfl.ingest.openmeteo fill` downloads it for such days (64 requests, 83 calls); an hour that lacks any variable is taken whole from the older run, so one hour never mixes two runs (checked: shortwave = direct + diffuse only holds within a run). 6,080 point-hours are filled this way. |
| Resolution | Hourly, UTC. Radiation is the mean over the preceding hour, other variables are instantaneous. Interpolated to 15 min in the dataset build (as in `rfb`, `zeroshot/batch.fill_gaps`). |
| Terms | Free for non-commercial use; data CC BY 4.0 with a "Weather data by Open-Meteo.com" link; under 10,000 calls a day ([docs/terms.md](terms.md)). |
| Client | `python -m rfl.ingest.openmeteo sync --start 2024-01-01`; one request per point and month, raw responses in `data/raw/openmeteo/`, every request logged with its weight; stays under 500 calls a minute, 4,000 an hour and 9,000 a day. |

**Leakage rule:** for each target time, use only forecasts published before 09:00 on day N.
`_previous_day2` is the latest run that started at least 48 hours before the valid time, so it is
safe for every step of the forecast: even the last step of the delivery day uses a run that started
about 9 hours before the cut-off ([docs/terms.md](terms.md)). `_previous_day1` would use runs
from after the cut-off for most of the delivery day, so it is not used.

Checked 2026-12-15: the archive already has `_previous_day2` values up to two days ahead. For those
hours the run 48 hours earlier does not exist yet, so the value comes from the newest run so far and
can still change. It never comes from a newer run than the rule allows. At 09:00 every run the
forecast needs (those started up to 22:45 UTC on day N−1) has been published, so the values it reads
are final. A test on the stored live downloads checks this (phase 3).

**Training/serving skew:** every live weather download is stored as received. After a few weeks, the
values the live job read are compared with the archive's values for the same hours. They should match.

**From points to areas:** a grid area covers a large region, but the weather API returns points.

- **v1:** 13–20 points spread over each area (towns, in [src/rfl/areas.py](../src/rfl/areas.py)); 64 in
  total. Their mean, plus the spread between them for radiation and hub-height wind speed. Wind
  directions are averaged as unit vectors.
- **v2:** each point weighted by the installed capacity near it (from the Marktstammdatenregister).
- **Sun position:** computed at each area's capacity-weighted centre with `rfb.solar`. In v1 the
  mean of the points is used.

**Variables (13):**
- Solar: shortwave, direct and diffuse radiation, total cloud cover, temperature.
- Wind: wind speed and direction at 10 m, 80 m and 120 m, gusts, temperature, surface pressure.

Low, mid and high cloud cover and snow depth are not archived as `_previous_day2`, so they are not
used. The list is in `rfl.ingest.openmeteo.VARIABLES` and goes into `metadata.json` in `rfb`'s format
(`weather_columns` with `available_for`).

**Effect on the training year:** weather inputs start on 2024-01-20 for solar and on 2024-02-17 for
wind, so the 2024 training data is about 11 months for solar and 10.5 for wind.

### 3.4 Time

SMARD timestamps are UTC. They are converted to Europe/Berlin and use `rfb`'s convention of 96 steps
on every day. On the March changeover day the missing hour is interpolated; on the October changeover
day the repeated hour is averaged. Both days are context only and never scored. `rfb.dataset` then
works unchanged.

### 3.5 Splits

The same scheme as `rfb` (protocol 1.3), shifted to the years that have weather forecasts as issued:

| Use | Period | Purpose |
|---|---|---|
| Train | 2024 | Fine-tuning and training in the validation run |
| Validate | 2025 | All choices: settings, steps or rounds, and the first live model |
| Refit | 2024–2025 | Retrain with the chosen settings; this model goes live |
| Test | 2026 | Final backtest scores only; never used for any choice |
| Live | From the go-live date (planned January 2027) | Scored daily as the forecasts are made |

The 2026 test set is frozen once 31 December 2026 has been published. Until then, development reports
use 2026-01-01 to 2026-11-30.

Live scores, test scores and validation scores are reported side by side. If the live scores roughly
match the test scores, the backtest was trustworthy.

### 3.6 Storage

```
data/raw/         untouched API responses, one file per request, with download time (append only)
data/standard/    cleaned 15-min tables per area and source
data/benchmark/   series.parquet, forecasts.parquet, metadata.json  (same format as rfb)
data/live/        issued forecasts (append only), live weather as received, scores
```

- `data/` is not committed. Training data versions go to ClearML datasets, as in `rfb.remote.upload_data`.
- Issued live forecasts are also published (see 6.3), so anyone can check that they were made in advance.

---

## 4. Code reuse

### 4.1 How the code is reused

**Decision (recommended):** copy the generic `rfb` modules into this repository as its own package.
Record the `rfb` commit they came from in `UPSTREAM.md`. Reasons:

- This repository is meant to be public; `rfb` is private.
- It can then be installed and run on its own, in CI and on free hosting.

The alternative is to install `rfb` as a dependency (git URL). It avoids two copies, but only works
if `rfb` becomes public, which needs a check of its history for private details.

**Before copying:** confirm that the `rfb` code itself (not only the data) may be published in a
personal repository.

### 4.2 Module by module

| `rfb` module | Use | Changes |
|---|---|---|
| `solar.py` | As is | None |
| `dataset.py` | Mostly as is | Keep: constants, `Window`, `add_calendar`, `dst_changeover_dates`, `to_utc`, `build_forecasts`, `get_window`, `delivery_rows`, `load_benchmark`, `summarize`. Replace: `load_source`, `check_source`, `build_series`, with a builder that reads SMARD and Open-Meteo and writes the same three files. Change: split years from config, not `SPLIT_BY_YEAR`; normalising by capacity over time. |
| `evaluate.py` | As is | None. Same prediction format, CRPS, nRMSE, scored points. |
| `persistence.py` | As is | None |
| `lgbm.py` | As is | Year labels from config |
| `lstm.py` | Adapt (optional) | Its input features follow the earlier private projects; rebuild them from this project's columns. It can be left out of v1. |
| `zeroshot/` (adapters, `batch.py`, `run.py`, `models.py`) | As is | None, as long as `metadata.json` keeps `rfb`'s format |
| `finetune/` (`models.py`, `examples.py`, `run.py`) | As is | Year labels and the training description from config. Fine-tunes Chronos-2 on SMARD (phase 5); `save` and `load_finetuned` load its LoRA adapter in the daily run. |
| `remote/` (ClearML) | As is | Project name; dataset name. See 8 on which server to use. |
| `report.py` | Adapt | Split titles and training labels from config; site aliases switched off (public areas). Live scores added as a third section. |
| `tests/` | As is, plus new | The synthetic-data tests run in CI without any downloads. |

**One refactor applies to all of them:** the years (2023/2024/2025) are written into `rfb`'s code and
labels. They move to one config file (`config.toml`: split years, issue time, technologies, areas,
weather variables).

### 4.3 New code

| Package | Contents |
|---|---|
| `ingest/smard.py` | Index and weekly downloads, retries, storing raw responses, MWh to MW, merging revisions |
| `ingest/openmeteo.py` | Previous Runs (backtest) and Forecast (live) clients, the run-time leakage rule, combining points into areas |
| `ingest/mastr.py` | Marktstammdatenregister export: download, parse, area of each unit (3.2) |
| `ingest/capacity.py` | Daily capacity series per area and technology, the as-known rule, the SMARD comparison (3.2) |
| `ingest/smard_capacity.py` | SMARD's yearly capacity values, the cross-check (3.2) |
| `checks.py` | Checks on every input (schema, grid, duplicates, missing values, physical ranges, output above capacity, flat lines, solar at night, freshness, capacity jumps), and the inventory per input, area and year. Plain pandas rather than pandera: most checks compare across time or sources, which schemas do not express. |
| `build.py` | Runs the checks, then writes `data/benchmark` in `rfb`'s format: sites are area × technology (e.g. `TenneT_solar`), target divided by that day's capacity, area weather interpolated to the middle of each 15-min interval (radiation and gusts at the middle of their hour), wind directions as sine and cosine |
| `rebuild.py` | One command for phase 1's "done when": downloads what is new from SMARD, Open-Meteo (plus the `previous_day3` fill) and the Marktstammdatenregister (a new export when the stored one is over 7 days old), rebuilds the daily capacity, then runs `build.py`. `--offline` rebuilds from stored data only |
| `live/forecast.py` | One daily run: inputs as known at the 09:00 cut-off, checks, every model with its fallback level, stored per issue day (156 steps × 9 quantiles, capacity, record of inputs, checks, models and code commit); a stored live forecast is never replaced |
| `live/models.py` | The models of the daily run. So far: LightGBM trained as the live model (rounds from 2024→2025, refit on 2024–2025), saved with a version; persistence |
| `live/score.py` | Score the forecasts whose day has been published (CRPS, MAE and bias of the median, share inside the 10–90 % band); a site-day without a forecast is a failure |
| `live/daily.py` | The daily job (phase 3): download the recent window, forecast today (and past days as backfill on request), save the weather used and the actuals, score the last 16 days, write `index.html`, into a checkout of the `live-data` branch |
| `live/replay.py`, `live/report.py` | Proxy live test: the daily run replayed for past days, scored, and an HTML report (`data/replay/report.html`) |
| `backtest/jobs.py` | Phase 2 in one place: uploads `data/benchmark` to ClearML, queues the zero-shot and LightGBM runs (and the one-off transfer test), fetches their results; persistence runs locally |
| `backtest/transfer.py` | One-off transfer test (run 2026-12-18, not part of the plan): the LoRA weights fine-tuned in the earlier private benchmark, loaded as they are and scored on this data |
| `backtest/stats.py` | Daily CRPS, Diebold-Mariano test (Newey-West variance), block-bootstrap intervals, calibration (share below each quantile, 80 % and 60 % band coverage) |
| `backtest/select.py` | Ranks models on the val year and writes `docs/live_model.json`. Not used for the decision any more: the live model is Chronos-2 by choice (phase 2) |
| `dashboard/` | Streamlit app on Hugging Face Spaces, reading the public data branch (phase 4) |
| `.github/workflows/` | CI, daily forecast and scoring (seven attempts a day, data first) |

---

## 5. Phases

Each phase ends with something that runs and is tested. Rough time assumes part-time work.

### Phase 0: Setup (2–3 days)

- Repository, `pyproject.toml`, `config.toml`, the copied `rfb` modules with `UPSTREAM.md`.
- The year refactor (4.2); all copied tests pass.
- CI (GitHub Actions): pytest on CPU with synthetic data, ruff, type checks with mypy or pyright.
- Check the terms of SMARD, Open-Meteo and each model's licence (Chronos-2, TiRex-2, t0-gamma).
  Done 2026-12-15: all allow this project, with attribution ([docs/terms.md](terms.md)).

**Done when:** CI is green on a clean clone.

### Phase 1: Data (about 1 week)

- SMARD client: full history from 2024 for 4 areas × 2 technologies; raw responses kept.
- Open-Meteo client: Previous Runs for 2024 onwards, at the grid points; confirm the leakage rule
  (3.3) and write a test for it.
- Capacity series (3.2). Done 2026-12-16: Marktstammdatenregister, daily, checked against SMARD.
- Checks (`checks.py`); a coverage report per area and year, like `rfb`'s site inventory (protocol 1.8).
  Done 2026-12-16: `python -m rfl.checks` gives 0 errors and 5 warnings on 2024-01-01 to 2026-12-15 (one
  solar value at night of 1.3 % of capacity, 8 missing wind steps, one 13-step flat wind run, the filled weather hours).
- `build.py` writes `data/benchmark`; `rfb`'s `load_benchmark` and `iter_batches` read it unchanged.
  Done 2026-12-16: `python -m rfl.build` (25 s) builds 8 sites from 2024-01-21 (solar) and 2024-02-18
  (wind; hub-height wind starts later) to the last complete day. Per site 336, 363 and 346 scored
  forecasts in 2024, 2025 and 2026 so far (solar). `rfb`'s persistence, evaluation, batches and
  LightGBM run on it unchanged; one change to the copied code, a capacity per row (`UPSTREAM.md`).
- Measure how late SMARD publishes: at 09:00, which is the latest 15-min value available? If the
  08:45 value is usually missing, the context ends earlier. Same decision as `rfb` protocol 2.5.

**Done when:** one command rebuilds `data/benchmark` from nothing, and every check passes.
Met 2026-12-16 with `python -m rfl.rebuild`: an update run took 2.5 minutes (32 SMARD requests, 107
Open-Meteo calls, the stored capacity export kept) and the build passed with 0 errors and 5 warnings.
From nothing it takes over 2 hours, nearly all of it the weather history. Still open in phase 1: how late
SMARD publishes at 09:00.

### Phase 2: Backtest (a few days)

Changed 2026-12-18: **Chronos-2 is the model this project is about**, chosen up front, not picked
from a field of models. The backtest measures it against LightGBM and persistence; there is no
selection step and no with-or-without-weather experiment: every model uses weather.
Decided 2026-12-18, after the replay (phase 3): **LightGBM stays live**, Chronos-2 zero-shot runs
alongside until the fine-tuned Chronos-2 (phase 5) beats LightGBM. It did for solar (phase 5).

- Persistence and LightGBM (CPU, minutes).
- Chronos-2 zero-shot, with weather (GPU, on ClearML).
- `report.py` writes `docs/results.md`: validation 2025, test 2026, per area, with a Diebold-Mariano
  test and bootstrap confidence intervals between models, and a calibration check (how often actuals
  fall in each band). These are added rigour, missing in `rfb`.
- The first run (2026-12-18) also scored TiRex-2 zero-shot and a one-off transfer test (the LoRA
  weights fine-tuned in the earlier private benchmark, loaded unchanged). Those stay in the results
  as extra rows; they do not run daily and are not repeated.

**Done when:** `results.md` can be regenerated from the stored predictions and shows Chronos-2
zero-shot against LightGBM and persistence on both years.

**How it runs.** The GPU model runs on ClearML; LightGBM is trained there too, since training goes to
ClearML (8). Only persistence, which learns nothing, runs locally. Commit and push first: the agent
clones the pushed commit.

```
python -m rfl.backtest.jobs upload                                    # data/benchmark -> ClearML dataset
python -m rfl.backtest.jobs local                                     # persistence
python -m rfl.backtest.jobs zeroshot --models chronos2 --queue v100-1 # Chronos-2 zero-shot
python -m rfl.backtest.jobs lgbm --queue default                      # LightGBM
python -m rfl.backtest.jobs fetch                                     # results -> data/predictions
python -m rfl.core.report                                             # docs/results.md
```

`python -m rfl.backtest.jobs status` shows every task.

### Phase 3: Live pipeline (about 1 week)

- **Schedule:** GitHub Actions cron (`.github/workflows/daily.yml`, running `python -m rfl.live.daily`).
  Cron runs in UTC and may start late, so the job runs after the cut-off, first at 08:15 UTC (09:15
  in winter, 10:15 in summer, Berlin), and works out the 09:00 Berlin cut-off itself. Either way the
  forecast is committed hours before its delivery day starts.
- **Reliability, data first (added 2026-12-18; no alerting, by choice).** Scheduled runs can start
  late or be skipped, and downloads fail for a while. Fetching the data matters most, so:
  - seven attempts a day, every two hours from 08:15 to 20:15 UTC (all before midnight in Berlin);
    each first asks the GitHub API whether today is published and stops in seconds if so;
  - installation, Hugging Face downloads (`rfl.live.models.prefetch`), data downloads and the push
    are retried;
  - if SMARD or Open-Meteo does not download, the attempt issues nothing and the next one fetches the
    data first; only the last attempt (20:15 UTC) issues with what it has, through the fallbacks.
    A manual run always issues;
  - every run catches up the last 30 days: missing actuals (`actuals/<day>`), missing weather
    (`weather/<day>`, final once issued, so the same values whenever fetched), and the forecasts of
    days since going live that every attempt missed, issued as labelled backfill;
  - a live forecast is never made before its cut-off: an attempt delayed past midnight issues nothing;
  - a missed day can still be issued by hand before midnight Berlin (Run workflow): issuing is
    idempotent, a stored day is never issued twice.
- **Steps:** download (SMARD, Open-Meteo) → check → build inputs → forecast with the live model,
  LightGBM and persistence, all through the model interface (6.4) → store → publish (commit to the
  public data branch, 6.3).
- **Plug Chronos-2 in:** done 2026-12-18. The replay ran it on ClearML (`rfl.backtest.jobs replay`):
  every site issued on all 14 days, about 10 s to load and 12 s per day for both technologies on
  2 CPU threads, so the free runner is enough. It scored worse than LightGBM on those days (CRPS
  1.20 against 0.82 % for solar, 6.28 against 3.85 % for wind; the backtest's own Chronos-2 run
  ranks the same), so LightGBM stays live and Chronos-2 runs alongside.
- **Fallbacks, in order** (`config.toml` [live]; every model needs weather except persistence):
  - Solar: fine-tuned Chronos-2 (live), LightGBM, Chronos-2 zero-shot, persistence.
  - Wind: LightGBM (live), fine-tuned Chronos-2, Chronos-2 zero-shot, persistence.

  Each stored forecast records which level produced it. A day without any forecast counts as a
  failure in the scores; it is never left out.
- **Model files:** Chronos-2's pretrained weights from Hugging Face, cached between runs (later also
  the fine-tuned LoRA adapter, phase 5). LightGBM is saved with a version. Inference runs on CPU:
  8 series, one forecast each per day.
- **Scoring:** the same job scores every forecast whose delivery day is published (D+2), on the same
  scored points as the backtest; the last 16 issue days are scored again on every run, since SMARD
  revises recent days.
- **Store:** the `live-data` branch (6.3), each kind of data in its own folder:
  - `forecasts/<D>`: every day issued live, never changed;
  - `backfill/forecasts/<D>`: past days issued later on request (`Run workflow` with "backfill
    days", or `--backfill N`), the same code and models with the inputs as known at each cut-off.
    Their records say `"mode": "backfill"`, the page labels them "backfill (made later)", and they
    are scored apart from live days: they are not live forecasts;
  - `weather/<D>.parquet`: the hourly area weather the forecast of D used (D-7 to D+1), as issued;
  - `actuals/<day>.parquet`: SMARD generation per area and technology (MW, share of capacity,
    download time), rewritten while SMARD revises it;
  - `scores.parquet` (with a live/backfill column), `index.html` (the last 14 days and the run log),
    `runs.jsonl`, the capacity series and the LightGBM models.

  Raw downloads are kept as a workflow artifact for 30 days. The capacity series is not refreshed by the
  job (the export is 3.3 GB): it is held at its last value, with a failed step once it is more than
  45 days old; refresh it with `rfl.rebuild` here and copy `capacity_daily.parquet` to the branch.
- **Set up 2026-12-18.** Tested from an empty folder like a runner: downloads in 78 s (40 SMARD
  requests, 83 Open-Meteo calls), the forecast used generation up to the 07:15 UTC interval (cut-off
  08:00 UTC), no check problems.

**Done when:** the replay issues every day with Chronos-2, and then the pipeline has run 14 days in a
row without anyone touching it, and every day has a forecast and, two days later, a score.

**Proxy live test first (added 2026-12-16):** `python -m rfl.live.replay` runs the same daily code
for the last 14 past issue days, with the inputs as known at each cut-off, scores them and writes
`data/replay/report.html`; `--update` downloads new data first. It checks the whole pipeline in
about 35 seconds without waiting for 09:00. Generation counts as published 30 minutes after each
interval (an assumption until the phase 1 measurement). The replayed days fall in the 2026 test
year, so replay scores check the pipeline and are never used to choose a model. First run: every
issue day 2026-12-01 to 12-14 issued by LightGBM, no check errors.

### Phase 4: Dashboard (2–3 days)

- **Dashboard:** Streamlit on Hugging Face Spaces (free), reading the public data branch.
  - Tomorrow's forecast: an uncertainty band per area and technology.
  - Yesterday's forecast against the actual generation, filled in as it is published.
  - Rolling 30-day CRPS per model: Chronos-2 (zero-shot, later also fine-tuned), LightGBM and
    persistence.
  - Calibration: actual coverage of the 80 % band.
  - How the live model was chosen, linking to `docs/results.md`.
- **No alert (decided 2026-12-18):** no emails or issues. Reliability comes from the data-first
  daily job instead: seven attempts, retries, and catch-up of missed data and days (phase 3).
- **Switching the live model** is a reviewed pull request that changes one line of `config.toml`; no
  automatic promotion.

**Done when:** the dashboard is public and linked from the README.

### Phase 5: Chronos-2 fine-tuned on SMARD (about 1 week)

- LoRA fine-tuning of Chronos-2 on this dataset, with weather, as a ClearML job (`rfl.core.finetune`,
  the same code as `rfb`). Decided 2026-12-18: **no search and no validation run.** The settings
  come from the earlier benchmark's Chronos-2 fine-tuning: learning rate 1e-4 for both
  technologies, and its best number of epochs (0.131 solar, 0.125 wind; this dataset has a similar
  number of examples). One training per technology on 2024–2025: about 2,200 steps for solar and
  2,000 for wind. `python -m rfl.backtest.jobs finetune --queue v100-1` (fixed mode; `--search`
  runs the full search instead); `jobs fetch` then puts the predictions in `data/predictions` and
  the adapters in `data/finetune`.
- Scored on the 2026 test year only, next to zero-shot and LightGBM in `results.md`, with the
  Diebold-Mariano test. There is no fair 2025 score: the model was trained on 2025.
- The adapter is published on the Hugging Face Hub with its training settings, code commit and data
  version. It is trained only on public data, so it can be public.
- It is a second configuration of the same `Chronos2` class (zero-shot plus an adapter path), so the
  daily run needs no new code.
- From the day it is ready it runs daily next to zero-shot. It becomes the live model, by a pull
  request changing `config.toml`, if it beats LightGBM (the live model) on the 2026 test year, with
  the Diebold-Mariano test. That uses the test year for one decision, which the plan otherwise
  avoids (3.5); accepted 2026-12-18 to skip a second training, and stated in the write-up.
- **Result (2026-12-18), test year, CRPS in % of capacity:** solar 1.92 fine-tuned against 2.06
  LightGBM (p < 0.001), 2.31 zero-shot; wind 3.94 fine-tuned against 3.47 LightGBM (worse, p <
  0.001), 5.19 zero-shot. Solar's 80 % band holds only 70 % of actual values (LightGBM's 81 %).
  Decided: **the fine-tuned Chronos-2 is live for solar, LightGBM for wind**; all of them run for
  both technologies. The adapters are published (2026-12-18) at
  [immuaz/rfl-chronos2-lora](https://huggingface.co/immuaz/rfl-chronos2-lora) and `config.toml`
  reads them from there; where torch is missing the fine-tuned model does not load and LightGBM
  issues solar, as the record shows.

**Done when:** the fine-tuned model's scores are in `results.md`, it runs daily, and the dashboard
shows it next to zero-shot.

### Phase 6: Optional extras (only if time)

Not needed for the portfolio; each is a self-contained addition.

- Serving: a FastAPI service (`POST /forecast`, `GET /health`) in Docker; latency, memory and cost per
  1,000 forecasts against CRPS for each model.
- A model registry with shadow models and a promotion rule (CRPS lower over 60 scored days,
  Diebold-Mariano, coverage no worse).
- Monthly retraining of the baselines and the adapter on all data so far.
- Offshore wind for 50Hertz and TenneT; weather combined with capacity weights (3.3, v2).

### Phase 7: Write-up (2–3 days, after at least a month of live data)

- A README written as a landing page: the problem, the headline chart, a link to the dashboard, the
  architecture diagram, key decisions.
- A technical post covering:
  - backtest against live results;
  - what the as-issued weather changed compared with short-range weather;
  - Chronos-2 fine-tuned on SMARD against zero-shot, in the backtest and live;
  - incidents from live operation and how they were handled.

---

## 6. Live system design

### 6.1 Daily flow

```
08:15–20:15 UTC  cron, every 2 h ──► forecast job (stops at once if today is published)
                          ├─ download SMARD (up to 09:00 Berlin) ─┐
                          ├─ download Open-Meteo (runs < 09:00) ──┼─► checks ─► inputs ─┐
                          └─ store raw responses ─────────────────┘                     │
                     live model and the others ─► store ─► commit to the live-data branch
same job                  SMARD actuals for the last 16 days ─► scores ─► index.html, dashboard
```

### 6.2 What a stored forecast contains

Area, technology, issue time, the 156 steps × 9 quantiles, model name and version, fallback level,
code commit, input data versions, and the time it was created. Stored forecasts are never changed or
deleted.

### 6.3 Proof of no hindsight

Each day's forecast file is committed to the public `live-data` branch before the delivery day
starts. The commit timestamp shows it was made in advance, and the record inside it shows the latest
generation value it used and that every weather value came from a run before the cut-off.

### 6.4 Model interface: data in, data out

Every model in the daily run, backtest scoring and dashboard goes through one contract, so switching
the model changes nothing else.

**In:** a window per technology, as `rfb` series rows: every site of that technology, days D-7 to
D+1 at 15-minute steps. Columns: `site`, `asset_type`, `time`, `time_utc`, `target` (generation as a
fraction of capacity, empty after the cut-off), the weather columns for that technology
(`metadata.json` lists them), and `installed_capacity_kw`. The pipeline builds it (`window_series`
in `live/forecast.py`); no model reads raw data itself.

**Out:** per site, a 156 × 9 array: 156 steps from the 09:00 cut-off to the end of D+1, quantiles 0.1
to 0.9, as fractions of capacity. The pipeline clips, stores and scores it; no model writes files.

```python
class Forecaster(Protocol):          # rfl.live.models
    name: str                        # the name in config.toml: "chronos2", "chronos2_ft", "lightgbm", ...
    needs: tuple[str, ...]           # inputs it cannot run without: "generation", "weather"
    version: str                     # changes when the weights change
    def summary(self) -> dict: ...   # a few facts for the stored record
    def predict(self, window: Window) -> dict[str, np.ndarray]: ...  # site -> (156, 9)
```

A site a model cannot forecast (weather missing, say) is left out of its answer, and the next model
in the order issues it. A model that fails to load or raises is recorded in the day's record, and
the same happens.

**Which model is live** is configuration, not code (`config.toml`, read by `rfl.config.Live`):

```toml
[live]
pv = "chronos2_ft"           # the model issued, per technology
wind = "lightgbm"
baselines = ["lightgbm", "chronos2_ft", "chronos2", "persistence"]   # run every day too; the fallbacks, in this order

[models.chronos2_ft]         # phase 5: the same class with a LoRA adapter per technology
kind = "chronos2"
adapters = { pv = "hf://immuaz/rfl-chronos2-lora/solar.pt@<commit>", wind = "hf://immuaz/rfl-chronos2-lora/wind_onshore.pt@<commit>" }
```

An adapter is a local file or a Hugging Face Hub file, `hf://<user>/<repo>/<file>@<commit>`, downloaded
and cached on first use. The project's adapters are public at
[immuaz/rfl-chronos2-lora](https://huggingface.co/immuaz/rfl-chronos2-lora) and pinned to one upload,
so a new version goes live only by changing `config.toml`.

`lightgbm`, `persistence` and `chronos2` (zero-shot) are built in. Zero-shot and fine-tuned are the
same class; the fine-tuned one only adds adapters. Chronos-2 gets exactly the backtest's inputs (7
days of context, the technology's weather columns, sun position, time of day), so its live scores
compare with its backtest scores.

Done 2026-12-18: the interface, LightGBM and persistence on it, the `Chronos2` model and the
`[live]` settings. When the fine-tuned model wins, `pv` and `wind` change to `chronos2_ft`. On a
machine without torch Chronos-2 cannot load; the run records that and issues with the others.

---

## 7. Repository layout (planned)

```
Renewable-Forecast-Live/
  README.md            this plan, later the landing page
  UPSTREAM.md          rfb commit the reused code comes from
  config.toml          years, issue time, areas, technologies, variables
  pyproject.toml
  src/rfl/
    core/              copied from rfb: dataset, evaluate, solar, persistence, lgbm, zeroshot/, finetune/, remote/, report
    ingest/            smard, openmeteo, mastr, capacity, smard_capacity
    checks.py
    build.py
    rebuild.py
    backtest/          jobs (ClearML runs), stats, select
    live/              daily, forecast, models, score, replay, report
  dashboard/           Streamlit app (Hugging Face Spaces)
  tests/
  docs/                protocol (adapted from rfb), results, decisions
  .github/workflows/   ci, daily (forecast and score)
```

---

## 8. Infrastructure and cost

| Need | Plan | Cost |
|---|---|---|
| Daily jobs | GitHub Actions | Free (public repository) |
| Inference | CPU on the Actions runner | Free |
| GPU inference (phase 2) and training | ClearML (decided 2026-12-18): training and GPU runs, including the fine-tuning in phase 5, go to the ClearML server as jobs, never to the local machine | Free |
| Experiment tracking | ClearML (free hosted tier) with `rfb.remote` | Free |
| Model files | Hugging Face Hub (Chronos-2's pretrained weights; the phase 5 LoRA adapter) | Free |
| Dashboard | Streamlit Community Cloud or Hugging Face Spaces | Free |
| Published forecasts | Public data branch or Hugging Face dataset | Free |

**Check:** the ClearML server and GPU used for the private benchmark may not be available for a
personal project. Confirm before using them; otherwise use one of the options above.
`rfb.remote` works with any ClearML server.

---

## 9. Risks and open decisions

| # | Item | Plan / decision needed |
|---|---|---|
| 1 | May the `rfb` code be published? | Confirm before phase 0 (4.1) |
| 2 | How `rfb` is reused | Recommended: copy, with `UPSTREAM.md` |
| 3 | Exactly how `_previous_dayX` runs are defined | `_previous_day2` is the latest run that started at least 48 h before the valid time; safe at 09:00 (3.3). A check on stored live downloads follows in phase 3. |
| 4 | Capacity source per area | Decided 2026-12-16: Marktstammdatenregister, daily, as known at the time; SMARD's yearly values only as a check (3.2) |
| 5 | Publication delay at 09:00 | Measure in phase 1; context end follows |
| 6 | Only one year (2024) for training in the validation run, and weather only from 2024-01-20 (wind at hub height from 2024-02-17) | Accepted; the refit uses 2024–2025 |
| 7 | GPU | Decided 2026-12-18: ClearML (see 8) for the backtest and the phase 5 fine-tuning |
| 8 | API terms and model licences | Checked 2026-12-15: all allow it, with attribution ([docs/terms.md](terms.md)). Recheck before the first public release. |
| 9 | Grid-area weather from points | v1 mean of points, v2 capacity weights |
| 10 | GitHub Actions cron delays | Cut-off enforced on data; seven attempts a day; missed data and days caught up (phase 3) |
| 11 | Chronos-2 on the free Actions runner's CPU: time and memory for 8 series | Measure in phase 3; LightGBM is the fallback if it does not finish |

---

## 10. Timeline (part-time)

| Week | Phase |
|---|---|
| 1 | 0 Setup, start of 1 Data |
| 2 | 1 Data |
| 3–4 | 2 Backtest |
| 5 | 3 Live pipeline, with Chronos-2 zero-shot |
| 6 | 4 Dashboard |
| 7 | 5 Chronos-2 fine-tuned on SMARD |
| 8 onwards | 7 Write-up once a month of live scores exists; 6 Optional extras if wanted |

After week 6 there is a working live system and a public dashboard to show, so you can start applying
from then.
