# Renewable Forecast Live: published forecasts

This branch holds no code. The daily job (`.github/workflows/daily.yml` on `main`, running
`python -m rfl.live.daily`) commits to it every day:

| Path | Contents |
|---|---|
| `forecasts/<D>.parquet` | The forecasts issued live at 09:00 Europe/Berlin on day D for day D+1: per grid area, technology and model, 156 steps of 15 minutes, quantiles 0.1–0.9 as fractions of installed capacity, and the capacity. Never changed once committed. |
| `backfill/forecasts/<D>.*` | Past days issued later on request, the same way, with the inputs as known at each 09:00 cut-off. **Not live forecasts**: their records say `"mode": "backfill"`, and their commit times are after their delivery days. Scored apart from live days. |
| `weather/<D>.parquet` | The hourly weather per area that the forecast of day D used, for D-7 to D+1: ICON-EU runs from before the cut-off (`previous_day2`), and how many grid points were filled from the run before (`previous_day3`). |
| `actuals/<day>.parquet` | SMARD generation per area and technology for one day, 15 minutes: MW, installed capacity, share of capacity, and when it was downloaded. Rewritten while SMARD revises the day. |
| `forecasts/<D>.json` | What each forecast was made from: the cut-off, the latest generation value used, the input checks, which model issued each area (and its fallback level), model versions, the code commit. |
| `scores.parquet` | CRPS, MAE, bias and 80 % band coverage per issue day, area and model, once SMARD has published the delivery day; `mode` says live or backfill. |
| `index.html` | The last 14 days: forecasts against actual generation, scores, and the latest run log. |
| `runs.jsonl` | One line per run: what each step did. |
| `capacity/` | Installed capacity per area and technology and day, held at its last value. |
| `models/lightgbm/` | The trained LightGBM models. |

The commit time of each `forecasts/<D>` file shows that the forecast existed before its delivery
day started.

## Data and credits

- Generation: Bundesnetzagentur | SMARD.de, CC BY 4.0.
- Installed capacity: Marktstammdatenregister, © Bundesnetzagentur,
  [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0); summed per control area and day.
- Weather: [Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0; ICON-EU runs from
  before the cut-off, resampled to 15 minutes and averaged over each area's grid points.
- Fine-tuned model: [immuaz/rfl-chronos2-lora](https://huggingface.co/immuaz/rfl-chronos2-lora),
  on [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) (Apache-2.0).
