"""The daily job: download, forecast, score and publish (docs/plan.md phase 3, 6.1).

Runs on GitHub Actions (.github/workflows/daily.yml) into a store: a checkout of the live-data
branch, which keeps everything that must outlive a run:

    capacity/capacity_daily.parquet   daily capacity per area and technology, and source.json (its export)
    models/lightgbm/<pv|wind>/        the trained LightGBM models (rfl.live.models)
    forecasts/<D>.parquet, <D>.json   every day issued live, never changed (rfl.live.forecast)
    backfill/forecasts/<D>.*          past days issued later on request (--backfill), the same way but
                                      not live: their records say mode "backfill"
    weather/<D>.parquet               the hourly area weather the forecast of D used (D-7 .. D+1), as issued
    actuals/<day>.parquet             SMARD generation per area and technology for one day: MW, share of
                                      capacity, download time; rewritten while SMARD revises it
    scores.parquet                    every scored issue day, site and model, live or backfill (rfl.live.score)
    index.html                        the last 14 days, forecasts against actuals, and the run log
    runs.jsonl                        one line per run: what each step did

Steps, each recorded; a failed step is logged and the next one still runs:

1. download  SMARD for the last SMARD_DAYS days, Open-Meteo `_previous_day2` for the forecast
             window (and `_previous_day3` for its gaps). A failed download leaves that input
             missing; the checks then make the models that need it unavailable, and the
             fallbacks issue the day.
2. inputs    the capacity, and the stored actuals of every complete day in the download.
3. forecast  today's issue (09:00 Europe/Berlin cut-off) unless it is already stored, with its
             weather. Inputs are cut at the cut-off whenever the job runs, so a late run uses no
             later data. With --backfill N, also the N days before today that have no forecast,
             into backfill/: the same code and models, inputs as known at each cut-off
             (weather `_previous_day2` was final then; SMARD values may include later revisions).
4. score     every stored issue day of the last SCORE_DAYS days, again (SMARD revises recent
             days); older scores are kept as they are.
5. report    index.html.

Raw downloads stay on the runner (the workflow keeps them as an artifact for 30 days).

Usage:
    python -m rfl.live.daily --store live
    python -m rfl.live.daily --store live --day 2026-12-18 --offline   # from data/raw as it is
    python -m rfl.live.daily --store live --backfill 14                # and the 14 days before today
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


def download(day: date, offline: bool = False, backfill: int = 0) -> str:
    if offline:
        return "offline: skipped"
    notes, errors = [], []
    days_back = max(SMARD_DAYS, backfill + live_forecast.CONTEXT_DAYS + 2)
    start = datetime.combine(day - timedelta(days=days_back), datetime.min.time(), UTC)
    try:
        c = Client(smard.USER_AGENT, pause_s=smard.PAUSE_S)
        sm = smard.sync(c, smard.RawStore(), smard.DEFAULT_SERIES, smard.REGIONS, start)
        notes.append(f"SMARD {len(sm.downloaded)} weeks ({c.requests} requests)")
    except Exception as e:
        errors.append(f"SMARD: {type(e).__name__}: {e}")
    try:
        c = Client(openmeteo.USER_AGENT, pause_s=openmeteo.PAUSE_S)
        first = day - timedelta(days=backfill + live_forecast.CONTEXT_DAYS + 1)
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


MODES = {"live": Path("."), "backfill": Path("backfill")}  # where each kind of forecast is stored in the store
SCORE_COLUMNS = ["mode", *live_score.COLUMNS]


def weather_used(inp: live_forecast.Inputs, day: date) -> pd.DataFrame:
    """The hourly area weather of the forecast window D-7 .. D+1, and how many of its points were filled
    from the older run (`_previous_day3`)."""
    first, stop = build._berlin(day - timedelta(days=live_forecast.CONTEXT_DAYS)), build._berlin(day + timedelta(days=2))
    w = inp.weather[(inp.weather["time_utc"] >= first) & (inp.weather["time_utc"] < stop)]
    filled = inp.points.groupby(["area", "time_utc"])["filled"].sum().rename("points_filled").reset_index()
    return w.merge(filled, on=["area", "time_utc"], how="left").assign(issue_day=day.isoformat(), offset=openmeteo.OFFSET)


def save_actuals(store: Path, inp: live_forecast.Inputs, first: date) -> int:
    """actuals/<day>.parquet for every complete day from first on; a file is rewritten only when SMARD
    changed a value. Returns how many files were written."""
    last = build.last_complete_day(inp.gen, live_forecast.SERIES)
    act = live_score.actuals(inp.gen).merge(inp.gen[["time_utc", "series", "region", "downloaded_utc"]]
                                            .assign(site=lambda g: g["region"] + "_" + g["series"]), on=["site", "time_utc"])
    act["day"] = act["time_utc"].dt.tz_convert(ds.TZ).dt.date
    out_dir = store / "actuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    d = first
    while d <= last:
        g = act[act["day"] == d].sort_values(["site", "time_utc"]).reset_index(drop=True)
        if not g.empty:
            times = pd.DatetimeIndex(g["time_utc"])
            g["capacity_mw"] = 0.0
            for (series, region), idx in g.groupby(["series", "region"]).groups.items():
                g.loc[idx, "capacity_mw"] = capacity.capacity_at(inp.cap, series, region, times[g.index.get_indexer(idx)]).to_numpy()
            g["share"] = g["mw"] / g["capacity_mw"]
            g = g[["site", "region", "series", "time_utc", "mw", "capacity_mw", "share", "downloaded_utc"]]
            path = out_dir / f"{d}.parquet"
            old = pd.read_parquet(path) if path.exists() else None
            if old is None or len(old) != len(g) or not (old["mw"].to_numpy() == g["mw"].to_numpy()).all():
                g.to_parquet(path, index=False)
                written += 1
        d += timedelta(days=1)
    return written


def score_recent(store: Path, day: date, gen: pd.DataFrame) -> pd.DataFrame:
    """Scores of the last SCORE_DAYS issue days, live and backfill, recomputed; older stored scores kept."""
    first = (day - timedelta(days=SCORE_DAYS)).isoformat()
    parts = []
    for mode, sub in MODES.items():
        forecasts, records = live_forecast.load_stored(store / sub)
        recent = [r for r in records if r["issue_day"] >= first]
        if recent:
            parts.append(live_score.score(forecasts, recent, gen).assign(mode=mode))
    path = store / "scores.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=SCORE_COLUMNS)
    if "mode" not in old.columns:
        old = old.assign(mode="live")
    old = old[old["issue_day"] < first]
    out = pd.concat([d for d in (old, *parts) if not d.empty] or [pd.DataFrame(columns=SCORE_COLUMNS)], ignore_index=True)
    out = out[SCORE_COLUMNS]
    out.to_parquet(path, index=False)
    return out


def run(store: Path, day: date | None = None, offline: bool = False, device: str | None = None, backfill: int = 0) -> Run:
    day = day or today_berlin()
    store.mkdir(parents=True, exist_ok=True)
    r = Run(day)
    r.step("download", lambda: download(day, offline, backfill))

    state: dict[str, Any] = {}

    def inputs() -> str:
        cap, export, age = load_capacity(store, day)
        state["inp"] = live_forecast.load_inputs(cap, export)
        note = f"capacity from the {export} export, {age} days old"
        if age > CAPACITY_MAX_AGE_DAYS:
            raise RuntimeError(note + f": older than {CAPACITY_MAX_AGE_DAYS} days, refresh it (rfl.rebuild, then the store)")
        n = save_actuals(store, state["inp"], day - timedelta(days=max(SCORE_DAYS, backfill) + 1))
        return note + f"; generation up to {state['inp'].gen['time_utc'].max()}; {n} actuals files written"

    r.step("inputs", inputs)

    def models() -> live_models.ModelSet:
        if "models" not in state:
            state["models"] = live_models.build(config.live(), sorted(set(build.ASSET_TYPE.values())), root=store / "models",
                                                device=device)
        return state["models"]

    def issue_one(d: date, mode: str) -> str:
        f, rec = live_forecast.issue(d, state["inp"], models(), mode=mode)
        if mode == "backfill":
            rec["note"] = ("made after the fact with the inputs as known at the cut-off: not a live forecast. Weather "
                           f"`{openmeteo.OFFSET}` was final at the cut-off; SMARD values may include later revisions.")
        live_forecast.store(f, rec, store / MODES[mode])
        weather_dir = store / "weather"
        weather_dir.mkdir(parents=True, exist_ok=True)
        weather_used(state["inp"], d).to_parquet(weather_dir / f"{d}.parquet", index=False)
        issued = sorted({f"{s['site']}: {s['live_model']} (level {s['fallback_level']})" for s in rec["sites"]})
        failed = [f"{x['model']} ({x['asset_type']})" for x in rec["models_failed_to_load"] + rec["model_errors"]]
        return f"stored {d}: " + "; ".join(issued) + (f"; failed: {', '.join(failed)}" if failed else "")

    def issue() -> str:
        if "inp" not in state:
            raise RuntimeError("no inputs")
        if (store / "forecasts" / f"{day}.json").exists():
            weather = store / "weather" / f"{day}.parquet"
            if not weather.exists():  # a day stored before weather was saved: the as-issued values are the same now
                weather.parent.mkdir(parents=True, exist_ok=True)
                weather_used(state["inp"], day).to_parquet(weather, index=False)
                return f"{day} already stored; its weather saved"
            return f"{day} already stored: nothing to do"
        return issue_one(day, "live")

    r.step("forecast", issue)

    def fill_past() -> str:
        if "inp" not in state:
            raise RuntimeError("no inputs")
        done, skipped = [], 0
        for k in range(backfill, 0, -1):
            d = day - timedelta(days=k)
            if any((store / sub / "forecasts" / f"{d}.json").exists() for sub in MODES.values()):
                skipped += 1
                continue
            issue_one(d, "backfill")
            done.append(d.isoformat())
        return f"{len(done)} past days issued as backfill ({', '.join(done) or 'none'}), {skipped} already stored"

    if backfill:
        r.step("backfill", fill_past)

    def score() -> str:
        if "inp" not in state:
            raise RuntimeError("no inputs")
        s = score_recent(store, day, state["inp"].gen)
        state["scores"] = s
        return f"{int((s['status'] == 'scored').sum())} site-model-days scored in all, {len(s)} rows"

    r.step("score", score)

    def page() -> str:
        loaded = [live_forecast.load_stored(store / sub) for sub in MODES.values()]
        forecasts = pd.concat([f for f, _ in loaded if not f.empty] or [pd.DataFrame()], ignore_index=True)
        records = sorted([x for _, recs in loaded for x in recs], key=lambda x: x["issue_day"])
        first = (day - timedelta(days=REPORT_DAYS)).isoformat()
        records = [x for x in records if x["issue_day"] >= first]
        if not forecasts.empty:
            forecasts = forecasts[forecasts["issue_time"].dt.date.astype(str) >= first]
        scores = state.get("scores", pd.DataFrame(columns=SCORE_COLUMNS))
        scores = scores[scores["issue_day"] >= first]
        act = live_score.actuals(state["inp"].gen) if "inp" in state else pd.DataFrame(columns=["site", "time_utc", "mw"])
        intro = ("Day-ahead forecasts of solar and onshore-wind generation for Germany's four grid areas, issued at 09:00 "
                 "Europe/Berlin and committed before their delivery day starts; scored once SMARD publishes the actuals. "
                 "Days marked backfill were made later, the same way, with the inputs as known at each cut-off: they are "
                 "not live forecasts and are scored apart.")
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
    p.add_argument("--backfill", type=int, default=0, help="also issue the N days before today that have no forecast, as backfill")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    r = run(args.store, args.day, args.offline, args.device, args.backfill)
    for name, ok, detail in r.steps:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    # A day without a stored forecast fails the job, so the missing day is visible in Actions.
    return 0 if (args.store / "forecasts" / f"{r.day}.json").exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
