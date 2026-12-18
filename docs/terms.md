# Data terms and model licences

Checked on 2026-12-15 against the providers' own pages (links below). Terms can change: check them
again before the first public release and once a year. This is a reading of the published terms,
not legal advice.

## Summary

| Source | Licence | Use here | Obligations |
|---|---|---|---|
| SMARD (Bundesnetzagentur) | CC BY 4.0 for market data | Allowed: download, store, adapt, republish | Credit "Bundesnetzagentur \| SMARD.de"; retrieve gently |
| Marktstammdatenregister (Bundesnetzagentur) | Datenlizenz Deutschland – Namensnennung – 2.0 (DL-DE-BY-2.0) | Allowed: use, combine, publish derived data | Credit the Bundesnetzagentur with a licence link; publish only area totals |
| Open-Meteo API | CC BY 4.0 data; free API for non-commercial use only | Allowed: this is a non-commercial project without ads or subscriptions | Link "Weather data by Open-Meteo.com" wherever the data is shown; stay within the rate limits |
| Chronos-2 (`amazon/chronos-2`) | Apache-2.0 | Allowed: run, fine-tune, publish forecasts and adapters | Licence and notices with redistributed adapters |
| TiRex-2 (`NX-AI/TiRex-2`) | Apache-2.0 | Allowed | As above |
| t0-gamma (`theforecastingcompany/t0-gamma`) | Apache-2.0, with a NOTICE file | Allowed | As above, plus its NOTICE |
| TTM-R3 (`ibm-granite/granite-timeseries-ttm-r3`, optional) | Apache-2.0 | Allowed | As above |
| Python packages (chronos-forecasting, tirex-2, tfc-t0, peft, clearml, torch, pyarrow) | Apache-2.0 | Allowed | None for running them |
| LightGBM, pandas, numpy | MIT / BSD-3-Clause | Allowed | None for running them |

None of the models is gated. No licence restricts publishing forecasts.

## SMARD

- **Licence.** The data-use page licenses the data under "Market data visuals" and in the download
  section under Creative Commons Attribution 4.0 International. Adapting and redistributing are allowed.
- **Imprint.** The imprint puts the site's other content under CC BY-ND 4.0 "unless otherwise
  indicated" and refers to the data-use page for market data. The ND clause therefore does not
  apply to the data.
- **Attribution.** "Bundesnetzagentur | SMARD.de", on the dashboard and in the published dataset.
- **Grey area: the JSON endpoints.** The terms do not name the `chart_data` JSON endpoints this
  project reads. They serve the same market data as the charts, so CC BY 4.0 is taken to apply. The
  imprint also says that retrieval must not impair the website for other visitors, and that uses
  not covered by the guidelines need written consent from the Bundesnetzagentur. So the client:
  - sends requests one at a time, with a pause between them;
  - stores every raw response;
  - downloads the history once, then each day only the weeks that ended in the last 14 days
    (the open week and late revisions), about 30 requests a day;
  - looks for older revisions only on request (`--refresh-all`), not on a schedule.

  Written confirmation can be requested from smard@bnetza.de if needed.
- **Accuracy.** The Bundesnetzagentur accepts no liability for correctness or completeness. The
  pages say nothing about revisions; the project tracks them itself (docs/plan.md 3.1).
- **Source.** SMARD receives the data from ENTSO-E. No exclusion of third-party data from the
  licence is stated.

## Marktstammdatenregister

Checked 2026-12-16.

- **Licence.** The download page marks every bulk export (Gesamtdatenexport) "Datenlizenz
  Deutschland – Namensnennung – Version 2.0". The terms of use (imprint) put the site's data
  under the same licence "unless otherwise indicated"; the site's other content is CC BY-ND 3.0 DE.
  DL-DE-BY-2.0 allows copying, combining with other data and publishing, commercially or not.
- **Attribution.** Name the provider and link the licence, e.g. "Marktstammdatenregister,
  © Bundesnetzagentur, dl-de/by-2-0 (https://www.govdata.de/dl-de/by-2-0)", and state that the
  data was changed (summed per control area and day).
- **What is published.** Only daily capacity totals per control area and technology. The unit-level
  tables stay in `data/` (not committed): small units carry addresses and municipalities, and
  there is no reason to republish them.
- **Retrieval.** The imprint asks that retrieval not impair the site for others. The export is one
  file of about 3.3 GB; the client downloads it once, resumes a broken download with a range
  request instead of starting again, and never runs downloads in parallel.
- **Availability.** On 2026-12-16 the download host reset every HTTPS request for a while, then
  served normally. The live job needs a fallback: keep using the last series (docs/plan.md 3.2).

## Open-Meteo

- **Non-commercial use.** Open-Meteo follows the Creative Commons definition. Its examples of
  non-commercial use include "private or non-profit websites or apps that do not have subscriptions
  or advertising". Commercial use includes sites with subscriptions or advertising and "commercial
  products or promotional activities". This project has no ads, subscriptions or paid tier. Its use
  as a portfolio is not addressed; info@open-meteo.com can confirm it if needed. Any monetisation
  would need a paid plan.
- **Licence and attribution.** The API data is CC BY 4.0: give credit, link the licence and say
  what was changed. Wherever the data is shown, add a link next to it, for example
  `<a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a>`. The published dataset's
  card names Open-Meteo, links CC BY 4.0 and states that the data was resampled and averaged over
  grid points. Citation: Zippenfenig, P. (2023). Open-Meteo.com Weather API. Zenodo.
  https://doi.org/10.5281/ZENODO.7970649
- **Underlying weather models.** Open-Meteo lists each provider's licence. DWD and ECMWF are
  CC BY; the UK Met Office is CC BY-SA (share-alike). This project uses only DWD ICON-EU (`icon_eu`),
  so every weather input is CC BY. `best_match` would mix in other providers.
- **Rate limits (free API, per IP).**
  - Less than 600 calls per minute, 5,000 per hour, 10,000 per day and 300,000 per month.
  - A request counts as several calls if it asks for more than 10 variables or more than 2 weeks
    of data for one location. For example, 2 weeks with 15 variables count as 1.5 calls.

  Estimates for this project:
  - **Daily job:** about 85 calls (64 points, 13 variables, under 2 weeks each).
  - **2024–2026 backfill from the Previous Runs API:** about 100 calls per point (one request per
    month, 13 variables), so about 6,500 calls for 64 points. Each `_previous_dayN` column counts as
    a variable. The client keeps under 500 calls a minute, 4,000 an hour and 9,000 a day; at the
    daily limit it stops, and the next run carries on.

  GitHub Actions runner IPs are shared with other users, so an occasional rate-limit error is
  possible. The live pipeline's fallbacks (docs/plan.md phase 3) cover a missed weather download.
- **No uptime guarantee** on the free API, and no warranty for the data. Open-Meteo may block
  applications that misuse the service without notice.
- **Previous Runs API.** It is in the free tier. ICON-EU `_previous_day2` values start on 2024-01-20;
  wind at 80 m and 120 m on 2024-02-17 (docs/plan.md 3.3).

### What `_previous_dayN` means for the leakage rule

Open-Meteo's definition: "`_previous_day1` is the value that was predicted 24 hours before valid
time, `_previous_day2` 48 hours before, and so on up to day 7." `_previous_day0` is the current run.
The offset is counted back from each valid time, not from a calendar day.

The forecast is issued at 09:00 Europe/Berlin on day N, which is 07:00 UTC in summer and 08:00 UTC
in winter.

**`_previous_day2` is safe for every step of the forecast**, the rest of day N included.
- The latest step is 23:45 Berlin on day N+1. Its `_previous_day2` value comes from a forecast
  made at 21:45 UTC (summer) or 22:45 UTC (winter) on day N−1.
- That is about 9 hours before the cut-off, which also covers the delay before a run is published.

**`_previous_day1` is not safe** for most of the delivery day.
- For a step at 12:00 on day N+1, it uses a forecast made around 12:00 on day N, after the cut-off.
- It would only be safe for the first few hours of day N+1 (mostly night), so it is not used.

Still to confirm in phase 1: how Open-Meteo picks the run when no run started exactly N × 24 hours
before the valid time. The leakage test checks the rule on stored data.

## Models

All four models are Apache-2.0, and so are the packages that run them. Apache-2.0 places no limit
on commercial use and none on publishing outputs, so forecasts can be published freely.

- **Chronos-2.** The licence is stated in the model card's metadata. The repository has no LICENSE
  file; the `chronos-forecasting` package is Apache-2.0.
- **TiRex-2.** Standard Apache-2.0 text, nothing added. A separate intended-use notice excludes
  high-risk uses under the EU AI Act (Article 6). It does not change the licence, and grid-area
  generation forecasts for a portfolio are not such a use.
- **t0-gamma.** Standard Apache-2.0 text, with a NOTICE file. The card describes the intended use
  as "research, experimentation, and applied forecasting evaluation"; that is not a licence
  restriction.

**Publishing LoRA adapters** (docs/plan.md 5.4) follows Apache-2.0 section 4. With each adapter, include:
- a copy of the licence;
- a note that the files were changed (fine-tuned) and from which base model;
- the upstream copyright and attribution notices, and the NOTICE file for t0-gamma.

## Obligations checklist

- [ ] Dashboard: "Bundesnetzagentur | SMARD.de" next to generation data; "Weather data by
      Open-Meteo.com" link next to weather data; a no-warranty note.
- [ ] Published dataset card: both credits, CC BY 4.0 links, a statement of what was changed, and the
      Open-Meteo citation.
- [x] SMARD client: one request at a time with a pause, raw responses cached, only recent weeks downloaded again
      (`rfl.ingest.smard`).
- [x] Open-Meteo client: stays within the rate limits, logs every request, retries with back-off
      (`rfl.ingest.openmeteo`).
- [x] Weather model fixed: DWD ICON-EU (CC BY).
- [x] Marktstammdatenregister: one export at a time, resumable download, units kept local
      (`rfl.ingest.mastr`).
- [ ] Dashboard and dataset card: Marktstammdatenregister credit with the DL-DE-BY-2.0 link.
- [ ] LoRA adapters on the Hub: Apache-2.0 licence, change note, upstream notices (t0-gamma NOTICE).
- [ ] Recheck this page before the first public release.

## Sources

- SMARD: [data use (English)](https://www.smard.de/en/datennutzung),
  [data use (German)](https://www.smard.de/home/datennutzung), [imprint](https://www.smard.de/en/impressum)
- Marktstammdatenregister: [download page](https://www.marktstammdatenregister.de/MaStR/Datendownload),
  [terms of use](https://www.marktstammdatenregister.de/MaStR/Startseite/Impressum),
  [DL-DE-BY-2.0](https://www.govdata.de/dl-de/by-2-0)
- Open-Meteo: [terms](https://open-meteo.com/en/terms), [licence](https://open-meteo.com/en/licence),
  [pricing](https://open-meteo.com/en/pricing), [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api)
- Models: [Chronos-2](https://huggingface.co/amazon/chronos-2),
  [TiRex-2](https://huggingface.co/NX-AI/TiRex-2) ([LICENSE](https://huggingface.co/NX-AI/TiRex-2/blob/main/LICENSE)),
  [t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma) ([LICENSE](https://huggingface.co/theforecastingcompany/t0-gamma/blob/main/LICENSE)),
  [TTM-R3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3)
- Package licences: the installed packages' metadata
