# Renewable Forecast Live

**Every morning this system forecasts tomorrow's solar and wind power in Germany, publishes the
forecast before the day starts, and scores itself against what actually happened.**

[![CI](https://github.com/muaz-usmani/Renewable-Forecast-Live/actions/workflows/ci.yml/badge.svg)](https://github.com/muaz-usmani/Renewable-Forecast-Live/actions/workflows/ci.yml)
[![Daily forecast](https://github.com/muaz-usmani/Renewable-Forecast-Live/actions/workflows/daily.yml/badge.svg)](https://github.com/muaz-usmani/Renewable-Forecast-Live/actions/workflows/daily.yml)
[![Live page](https://img.shields.io/badge/live%20page-forecasts%20vs%20actuals-1baa7c)](https://muaz-usmani.github.io/Renewable-Forecast-Live/)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-rfl--chronos2--lora-ffcc4d)](https://huggingface.co/immuaz/rfl-chronos2-lora)

**[See today's forecast →](https://muaz-usmani.github.io/Renewable-Forecast-Live/)**

[![The live page: headline scores per technology, and tomorrow's wind forecast for the TenneT area against what happened](docs/img/live-page.png)](https://muaz-usmani.github.io/Renewable-Forecast-Live/)

*The [live page](https://muaz-usmani.github.io/Renewable-Forecast-Live/): which model issues each
technology and how it scores, then the issued forecast (blue) with its 10–90 % uncertainty band
against the actual generation (black). Shaded days were forecast afterwards to fill the history and
are marked as not live.*

---

## What it does

- **Forecasts** solar and onshore-wind generation for each of Germany's four transmission-grid areas,
  every 15 minutes for the next day, as probabilities (9 quantiles), at 09:00 Berlin time.
- **Runs by itself** every day on GitHub Actions, and has since 18 December 2026. It costs nothing to
  run.
- **Proves it had no hindsight:** each forecast is committed to a public branch before its day
  starts, and only uses data published before 09:00.
- **Scores itself** two days later, when the grid operator publishes the actual generation.

## What this project demonstrates

| Skill | Where to see it |
|---|---|
| **Data engineering**: three public sources, checked and joined into one dataset | [`ingest/`](src/rfl/ingest), [`checks.py`](src/rfl/checks.py); `python -m rfl.rebuild` rebuilds the dataset from nothing |
| **Honest evaluation**: no leaked information, significance tests, calibration | Weather forecasts *as they were issued*, not later corrections; Diebold-Mariano tests and bootstrap intervals in [results](docs/results.md) |
| **Modelling**: gradient boosting against time-series foundation models | LightGBM vs Chronos-2 and TiRex-2, zero-shot and fine-tuned ([results](docs/results.md)) |
| **Training on GPUs**: LoRA fine-tuning as remote jobs | [`finetune/`](src/rfl/core/finetune), sent to a GPU server with [ClearML](src/rfl/core/remote); adapters on [Hugging Face](https://huggingface.co/immuaz/rfl-chronos2-lora) |
| **Judgement**: ship a model only where the evidence says so | Fine-tuned Chronos-2 is live for solar, where it beat LightGBM; LightGBM stays live for wind, where it did not |
| **Production ML**: scheduled inference, fallbacks, monitoring | [daily job](.github/workflows/daily.yml), [`live/`](src/rfl/live); models swap with one line of [`config.toml`](config.toml) |
| **Software engineering**: tests, types, CI | About 260 tests on synthetic data, typed code, CI on every push |

## How it works

```mermaid
flowchart LR
    subgraph sources [Public data]
        S[SMARD<br/>actual generation]
        W[Open-Meteo<br/>weather forecasts as issued]
        M[Market master data register<br/>installed capacity]
    end
    sources --> D[Checks and<br/>dataset build]
    D --> B[Backtest 2024–2026<br/>LightGBM, Chronos-2, TiRex-2]
    D --> F[LoRA fine-tuning<br/>on GPU via ClearML]
    F --> H[(Hugging Face<br/>adapters)]
    B --> C[config.toml<br/>live model per technology]
    H --> J
    C --> J[Daily job<br/>GitHub Actions, 08:15 UTC]
    J --> L[(live-data branch<br/>forecasts, weather,<br/>actuals, scores)]
    L --> P[Live page]
```

1. **Data:** generation from [SMARD](https://www.smard.de), weather from
   [Open-Meteo](https://open-meteo.com) (the DWD ICON-EU forecast as it stood before the 09:00
   cut-off), and installed capacity per day from the Bundesnetzagentur's register, so that a growing
   fleet does not look like better weather.
2. **Backtest:** models trained on 2024 and compared on 2025, then retrained on 2024–2025 and
   tested on 2026.
3. **Fine-tuning:** Chronos-2 adapted to this data with LoRA on one GPU, about 15 minutes for both
   technologies.
4. **Daily job:** downloads the last three weeks, issues tomorrow's forecast with every model (the
   live one first, the others as fallbacks), stores the weather it used and the actuals, scores the
   last 16 days and rebuilds the [live page](https://muaz-usmani.github.io/Renewable-Forecast-Live/).
   Everything is kept on the [`live-data`](https://github.com/muaz-usmani/Renewable-Forecast-Live/tree/live-data)
   branch.

## Results

Test year 2026 (January–November), never used for training. CRPS, the standard score for
probabilistic forecasts, in % of installed capacity; lower is better.

| Model | Solar | Wind |
|---|---:|---:|
| Chronos-2, fine-tuned on this data | **1.92** | 3.94 |
| LightGBM with weather features | 2.06 | **3.47** |
| Chronos-2, zero-shot | 2.31 | 5.19 |
| Persistence (yesterday repeated) | 5.57 | 14.17 |

**Decision:** the fine-tuned Chronos-2 issues the solar forecast and LightGBM the wind forecast.
Both differences are statistically significant (p < 0.001). This one decision uses the test year:
the fine-tuned model was trained on 2025 too, so it has no fair 2025 score (stated in the
[plan](docs/plan.md)). Fine-tuning gained 17 % (solar) and
24 % (wind) over the zero-shot model, but only for solar was that enough to beat a well-tuned
LightGBM. Full tables, confidence intervals, calibration and per-area results:
[docs/results.md](docs/results.md).

## Key decisions

- **Weather as it was issued.** Many forecasting benchmarks use weather data that was corrected
  after the fact, which flatters the scores. This project uses only weather forecasts made before
  the 09:00 cut-off, so backtest scores are what daily operation can expect.
- **Fine-tuning settings carried over, not searched again.** The learning rate and number of epochs
  came from an earlier fine-tuning of the same model on other sites, which saved a GPU search here.
- **One live model per technology.** The configuration chooses the model per technology, and every
  model runs every day, so the comparison continues live.
- **Fallbacks instead of failures.** If a model fails to load or its inputs fail their checks, the
  next model issues the day, and the record says so. A day without a forecast fails the job visibly.
- **Backfill is labelled.** Days forecast after the fact (to fill the page's history) are stored
  apart, marked "backfill (made later)" and scored separately from live days.

## Run it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                        # add ".[zeroshot]" for the foundation models

pytest                                         # tests on synthetic data, no downloads
python -m rfl.rebuild                          # download everything and build the dataset (about 2 h the first time)
python -m rfl.live.replay                      # the daily job for the last 14 days, with a report
```

The daily job itself: `python -m rfl.live.daily --store <checkout of live-data>`.

## Repository

| Path | Contents |
|---|---|
| [`src/rfl/ingest/`](src/rfl/ingest) | Download clients for SMARD, Open-Meteo and the capacity register |
| [`src/rfl/core/`](src/rfl/core) | Dataset, evaluation, LightGBM, foundation-model adapters, fine-tuning, ClearML jobs |
| [`src/rfl/backtest/`](src/rfl/backtest) | Backtest jobs, statistics (Diebold-Mariano, bootstrap, calibration) |
| [`src/rfl/live/`](src/rfl/live) | The daily job: forecast, model interface, scoring, the live page |
| [`docs/results.md`](docs/results.md) | Full backtest results |
| [`docs/plan.md`](docs/plan.md) | The project plan and every decision with its date |
| [`docs/terms.md`](docs/terms.md) | Data licences and model licences |

## Credits

Generation: Bundesnetzagentur | SMARD.de (CC BY 4.0). Weather: [Open-Meteo.com](https://open-meteo.com/)
(CC BY 4.0), DWD ICON-EU. Installed capacity: Marktstammdatenregister, © Bundesnetzagentur,
[dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0). Base model:
[amazon/chronos-2](https://huggingface.co/amazon/chronos-2) (Apache-2.0).
