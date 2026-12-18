"""The daily job: download, forecast, score and publish (README phase 3, 6.1).

Runs on GitHub Actions (.github/workflows/daily.yml) into a store: a checkout of the live-data
branch, which keeps everything that must outlive a run:

    capacity/capacity_daily.parquet   daily capacity per area and technology, and source.json (its export)
    models/lightgbm/<pv|wind>/        the trained LightGBM models (rfl.live.models)
    forecasts/<D>.parquet, <D>.json   every issued day, never changed (rfl.live.forecast)
    scores.parquet                    every scored issue day, site and model (rfl.live.score)
    index.html                        the last 14 days, forecasts against actuals, and the run log
    runs.jsonl                        one line per run: what each step did

Steps, each recorded; a failed step is logged and the next one still runs:

1. download  SMARD for the last SMARD_DAYS days, Open-Meteo `_previous_day2` for the forecast
             window (and `_previous_day3` for its gaps). A failed download leaves that input
             missing; the checks then make the models that need it unavailable, and the
             fallbacks issue the day.
2. forecast  today's issue (09:00 Europe/Berlin cut-off) unless it is already stored. Inputs are
             cut at the cut-off whenever the job runs, so a late run uses no later data.
3. score     every stored issue day of the last SCORE_DAYS days, again (SMARD revises recent
             days); older scores are kept as they are.
4. report    index.html.

Raw downloads stay on the runner (the workflow keeps them as an artifact for 30 days).

Usage:
    python -m rfl.live.daily --store live
    python -m rfl.live.daily --store live --day 2026-12-18 --offline   # from data/raw as it is
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from rfl import areas, build, config
from rfl.core import dataset as ds
from rfl.ingest import capacity, openmeteo, smard
from rfl.ingest.common import Client
from rfl.live import forecast as live_forecast
from rfl.live import models as live_models
from rfl.live import report as live_report
from rfl.live import score as live_score

log = logging.getLogger(__name__)

SMARD_DAYS = 21  # generation downloaded: the context (8 days) and the scoring window
SCORE_DAYS = 16  # issue days scored again on every run
REPORT_DAYS = 14
CAPACITY_MAX_AGE_DAYS = 45  # an older capacity series is used, with a warning in the run log


@dataclass
class Run:
    day: date
    steps: list[tuple[str, bool, str]] = field(default_factory=list)

    def step(self, name: str, fn: Callable[[], str]) -> bool:
        t = time.monotonic()
        try:
            detail, ok = fn(), True
        except Exception as e:  # recorded; the run goes on with what it has
            log.exception("step %s failed", name)
            detail, ok = f"{type(e).__name__}: {e}", False
        self.steps.append((name, ok, f"{detail} ({time.monotonic() - t:.0f} s)"))
        log.info("%s: %s", name, self.steps[-1][2])
        return ok


def today_berlin() -> date:
    return pd.Timestamp.now(tz=ds.TZ).date()


def load_capacity(store: Path, day: date) -> tuple[pd.DataFrame, str, int]:
    """The stored capacity series held at its last value to D+2; its export and its age in days."""
    table = pd.read_parquet(store / "capacity" / "capacity_daily.parquet")
    source = json.loads((store / "capacity" / "source.json").read_text(encoding="utf-8"))
    last = pd.Timestamp(table["day"].max()).date()
    return capacity.extend(table, day + timedelta(days=2)), str(source["export"]), (day - last).days


def download(day: date, offline: bool = False) -> str:
    if offline:
        return "offline: skipped"
    notes, errors = [], []
    start = datetime.combine(day - timedelta(days=SMARD_DAYS), datetime.min.time(), UTC)
    try:
        c = Client(smard.USER_AGENT, pause_s=smard.PAUSE_S)
        sm = smard.sync(c, smard.RawStore(), smard.DEFAULT_SERIES, smard.REGIONS, start)
        notes.append(f"SMARD {len(sm.downloaded)} weeks ({c.requests} requests)")
    except Exception as e:
        errors.append(f"SMARD: {type(e).__name__}: {e}")
    try:
        c = Client(openmeteo.USER_AGENT, pause_s=openmeteo.PAUSE_S)
        first = day - timedelta(days=live_forecast.CONTEXT_DAYS + 1)
        om = openmeteo.sync(c, openmeteo.RawStore(), areas.all_points(), first, day + timedelta(days=2))
        if om.stopped:
            raise RuntimeError(om.stopped)
        missing = openmeteo.missing_days(openmeteo.load(use_fallback=False))
        filled = openmeteo.fill(c, openmeteo.RawStore(offset=openmeteo.FALLBACK), missing)
        notes.append(f"Open-Meteo {len(om.downloaded)} files ({om.calls:.0f} calls), {openmeteo.FALLBACK} for "
                     f"{len(missing)} points with gaps ({len(filled.downloaded)} files)")
        if filled.stopped:
            raise RuntimeError(f"{openmeteo.FALLBACK}: {filled.stopped}")
    except Exception as e:
        errors.append(f"Open-Meteo: {type(e).__name__}: {e}")
    if errors:
        raise RuntimeError("; ".join(notes + errors))
    return "; ".join(notes)


def score_recent(store: Path, day: date, gen: pd.DataFrame) -> pd.DataFrame:
    """Scores of the last SCORE_DAYS issue days, recomputed, with older stored scores kept."""
    forecasts, records = live_forecast.load_stored(store)
    first = (day - timedelta(days=SCORE_DAYS)).isoformat()
    recent = [r for r in records if r["issue_day"] >= first]
    path = store / "scores.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=live_score.COLUMNS)
    old = old[old["issue_day"] < first]
    new = live_score.score(forecasts, recent, gen) if recent else pd.DataFrame(columns=live_score.COLUMNS)
    out = pd.concat([d for d in (old, new) if not d.empty] or [new], ignore_index=True)
    out.to_parquet(path, index=False)
    return out


def run(store: Path, day: date | None = None, offline: bool = False, device: str | None = None) -> Run:
    day = day or today_berlin()
    store.mkdir(parents=True, exist_ok=True)
    r = Run(day)
    r.step("download", lambda: download(day, offline))

    state: dict[str, Any] = {}

    def inputs() -> str:
        cap, export, age = load_capacity(store, day)
        state["inp"] = live_forecast.load_inputs(cap, export)
        note = f"capacity from the {export} export, {age} days old"
        if age > CAPACITY_MAX_AGE_DAYS:
            raise RuntimeError(note + f": older than {CAPACITY_MAX_AGE_DAYS} days, refresh it (rfl.rebuild, then the store)")
        return note + f"; generation up to {state['inp'].gen['time_utc'].max()}"

    r.step("inputs", inputs)

    def issue() -> str:
        if (store / "forecasts" / f"{day}.json").exists():
            return f"{day} already stored: nothing to do"
        if "inp" not in state:
            raise RuntimeError("no inputs")
        models = live_models.build(config.live(), sorted(set(build.ASSET_TYPE.values())), root=store / "models", device=device)
        f, rec = live_forecast.issue(day, state["inp"], models)
        live_forecast.store(f, rec, store)
        issued = sorted({f"{s['site']}: {s['live_model']} (level {s['fallback_level']})" for s in rec["sites"]})
        failed = [f"{x['model']} ({x['asset_type']})" for x in rec["models_failed_to_load"] + rec["model_errors"]]
        return f"stored {day}: " + "; ".join(issued) + (f"; failed: {', '.join(failed)}" if failed else "")

    r.step("forecast", issue)

    def score() -> str:
        if "inp" not in state:
            raise RuntimeError("no inputs")
        s = score_recent(store, day, state["inp"].gen)
        state["scores"] = s
        return f"{int((s['status'] == 'scored').sum())} site-model-days scored in all, {len(s)} rows"

    r.step("score", score)

    def page() -> str:
        forecasts, records = live_forecast.load_stored(store)
        first = (day - timedelta(days=REPORT_DAYS)).isoformat()
        records = [x for x in records if x["issue_day"] >= first]
        if not forecasts.empty:
            forecasts = forecasts[forecasts["issue_time"].dt.date.astype(str) >= first]
        scores = state.get("scores", pd.DataFrame(columns=live_score.COLUMNS))
        scores = scores[scores["issue_day"] >= first]
        act = live_score.actuals(state["inp"].gen) if "inp" in state else pd.DataFrame(columns=["site", "time_utc", "mw"])
        intro = ("Day-ahead forecasts of solar and onshore-wind generation for Germany's four grid areas, issued at 09:00 "
                 "Europe/Berlin and committed before their delivery day starts; scored once SMARD publishes the actuals.")
        html = live_report.render(forecasts, records, scores, act, "Renewable Forecast Live", intro, r.steps)
        (store / "index.html").write_text(html, encoding="utf-8")
        return f"{len(records)} issue days"

    r.step("report", page)
    with (store / "runs.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"day": day.isoformat(), "run_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                             "steps": [{"name": n, "ok": ok, "detail": d} for n, ok, d in r.steps]}) + "\n")
    return r


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True, help="checkout of the live-data branch")
    p.add_argument("--day", type=date.fromisoformat, default=None, help="issue day (default: today, Europe/Berlin)")
    p.add_argument("--offline", action="store_true", help="no downloads: use data/raw as it is")
    p.add_argument("--device", default=None, help="cpu or cuda for Chronos-2 (default: cuda if available)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    r = run(args.store, args.day, args.offline, args.device)
    for name, ok, detail in r.steps:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    # A day without a stored forecast fails the job, so the missing day is visible in Actions.
    return 0 if (args.store / "forecasts" / f"{r.day}.json").exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
