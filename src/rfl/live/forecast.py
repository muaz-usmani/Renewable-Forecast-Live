"""One daily forecast: issued at 09:00 Europe/Berlin on day D for day D+1 (docs/plan.md phase 3, 6.1, 6.2).

1. Inputs as known at the cut-off, per site, for days D-7 .. D+1 (the same pieces as rfl.build):
   generation only for intervals published by 09:00 (an interval counts as published
   PUBLICATION_LAG after it ends; measured about 17 minutes, 2026-12-15), weather
   `_previous_day2` (made at least 48 hours before its time, so before the cut-off), capacity
   as registered by D-1.
2. Checks on those inputs (rfl.checks). An error makes every model that needs that input
   unavailable for the day.
3. Every configured model that can run (config.toml [live]: the live model, then the
   baselines), each through the same interface (rfl.live.models.Window in, 156 x 9 quantiles
   per site out). A model whose inputs failed their checks is not run. Per site, the first model
   in that order with a valid forecast is the issued ("live") one; its fallback level is its
   position (0 = the intended model). Others are stored as shadow forecasts. If none can run,
   the day is stored with no forecast and counts as a failure when scored.
4. Stored, one file per issue day: forecasts/<D>.parquet (156 steps x 9 quantiles per site and
   model, as fractions of capacity, plus the capacity) and forecasts/<D>.json (inputs, checks,
   models, code commit). A live forecast is never overwritten; a second run that day does nothing.

In replay (rfl.live.replay) the same code runs for past days. Its inputs were downloaded later,
so generation is cut at the cut-off by time; weather `_previous_day2` values were already final
at the cut-off (docs/plan.md 3.3), so downloading them later changes nothing.

Usage:
    python -m rfl.live.forecast                  # today, from stored data, to data/live/
    python -m rfl.live.forecast --day 2026-12-14
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rfl import build, checks, config
from rfl.areas import centre
from rfl.core import dataset as ds
from rfl.core.evaluate import QCOLS
from rfl.ingest import capacity, openmeteo, smard
from rfl.live import models as live_models

log = logging.getLogger(__name__)

LIVE_DIR = Path("data/live")
PUBLICATION_LAG = pd.Timedelta(minutes=30)  # after an interval ends, before it counts as published (assumed; phase 1 measures it)
CONTEXT_DAYS = 7
MAX_GENERATION_AGE = pd.Timedelta(hours=3)  # the newest usable value must be at most this old at the cut-off
SERIES = build.SERIES


@dataclass
class Inputs:
    """Everything loaded once; a run (or a replay of many days) slices it per day."""

    gen: pd.DataFrame
    points: pd.DataFrame
    cap: pd.DataFrame
    weather: pd.DataFrame  # openmeteo.area_weather(points)
    versions: dict[str, Any]


def load_inputs(cap: pd.DataFrame | None = None, capacity_export: str | None = None) -> Inputs:
    """Generation and weather from data/raw; capacity from the latest extracted export, or the given table."""
    gen = smard.load(series=SERIES)
    points = openmeteo.load()
    if cap is None:
        cap, capacity_export = capacity.load(), capacity.path().parent.name
    weather = openmeteo.area_weather(points[["area", "point", "time_utc", *openmeteo.VARIABLES]])
    versions = {"generation_last_download_utc": str(gen["downloaded_utc"].max()), "capacity_export": capacity_export,
                "weather_point_hours_filled": int(points["filled"].sum())}
    return Inputs(gen, points, cap, weather, versions)


def issue_time(day: date) -> pd.Timestamp:
    """09:00 Europe/Berlin on day, in UTC."""
    return pd.Timestamp(datetime(day.year, day.month, day.day, 9), tz=ds.TZ).tz_convert(UTC)


def published(gen: pd.DataFrame, cutoff: pd.Timestamp, lag: pd.Timedelta = PUBLICATION_LAG) -> pd.DataFrame:
    """Generation rows whose 15-min interval had been published by the cut-off."""
    return gen[gen["time_utc"] + ds.STEP + lag <= cutoff]


def site_meta() -> list[dict[str, Any]]:
    out = []
    for s in SERIES:
        for area in smard.REGIONS_BY_SERIES[s]:
            lat, lon = centre(area)
            out.append({"site": build.site_name(area, s), "asset_type": build.ASSET_TYPE[s], "area": area, "technology": s,
                        "latitude": lat, "longitude": lon})
    return out


def input_checks(inp: Inputs, gen_cut: pd.DataFrame, day: date, cutoff: pd.Timestamp) -> list[checks.Issue]:
    first = build._berlin(day - timedelta(days=CONTEXT_DAYS))
    stop = build._berlin(day + timedelta(days=2))
    issues = checks.check_capacity(inp.cap, first, stop, SERIES)
    if not checks.errors(issues):
        issues += checks.check_generation(gen_cut, inp.cap, first, cutoff, SERIES, as_of=cutoff, max_age=MAX_GENERATION_AGE)
    window = inp.points[(inp.points["time_utc"] >= first - pd.Timedelta(hours=2)) & (inp.points["time_utc"] < stop + pd.Timedelta(hours=2))]
    issues += checks.check_weather(window, first, stop)
    return issues


def available(issues: list[checks.Issue]) -> dict[str, bool]:
    """Which inputs pass: an error in a source makes it unavailable."""
    bad = {i.source for i in checks.errors(issues)}
    return {"generation": "generation" not in bad and "capacity" not in bad, "weather": "weather" not in bad and "capacity" not in bad}


def window_series(inp: Inputs, gen_cut: pd.DataFrame, day: date) -> pd.DataFrame:
    """rfb series rows for days D-7 .. D+1, every site, with the target cut at the cut-off."""
    first, last = day - timedelta(days=CONTEXT_DAYS), day + timedelta(days=1)
    rows = [build.site_rows(area, s, gen_cut, inp.weather, inp.cap, first, last) for s in SERIES for area in smard.REGIONS_BY_SERIES[s]]
    return ds.build_series(pd.concat(rows, ignore_index=True), {"sites": site_meta()})


def windows(series: pd.DataFrame, day: date) -> list[live_models.Window]:
    """The standard model input, one per technology."""
    issue_local = pd.Timestamp(datetime(day.year, day.month, day.day, 9))
    weather = build.weather_columns()
    return [live_models.Window(str(a), rows.reset_index(drop=True), issue_local,
                               tuple(c for c, info in weather.items() if a in info["available_for"]))
            for a, rows in series.groupby("asset_type", sort=True)]


def issue(day: date, inp: Inputs, models: live_models.ModelSet, mode: str = "live") -> tuple[pd.DataFrame, dict[str, Any]]:
    """The forecasts of one issue day and their record; nothing is written."""
    cutoff = issue_time(day)
    gen_cut = published(inp.gen, cutoff)
    issues = input_checks(inp, gen_cut, day, cutoff)
    ok = available(issues)
    series = window_series(inp, gen_cut, day)
    frames, sites_record, model_errors = [], [], []
    seconds: dict[str, dict[str, float]] = {}
    for window in windows(series, day):
        order = models.models.get(window.asset_type, [])
        names = [m.name for m in order]
        results: dict[str, live_models.Quantiles] = {}
        for m in order:
            if not all(ok[n] for n in m.needs):
                continue
            t = time.monotonic()
            try:
                results[m.name] = m.predict(window)
            except Exception as e:  # recorded; the next model in the order issues the day
                log.exception("%s failed for %s", m.name, window.asset_type)
                model_errors.append({"asset_type": window.asset_type, "model": m.name, "error": f"{type(e).__name__}: {e}"})
            seconds.setdefault(window.asset_type, {})[m.name] = round(time.monotonic() - t, 3)
        versions = {m.name: m.version for m in order}
        for site in window.sites():
            horizon = window.horizon(site)
            candidates = [(n, results[n][site]) for n in names if n in results and site in results[n] and live_models.valid(results[n][site])]
            live = candidates[0][0] if candidates else None
            sites_record.append({"site": site, "live_model": live, "fallback_level": names.index(live) if live else None,
                                 "models": [c[0] for c in candidates]})
            for name, q in candidates:
                f = pd.DataFrame({"site": site, "asset_type": window.asset_type, "model": name, "model_version": versions[name],
                                  "role": "live" if name == live else "shadow", "fallback_level": names.index(name),
                                  "issue_time": horizon["time"].iloc[0], "time": horizon["time"].to_numpy(),
                                  "time_utc": horizon["time_utc"].to_numpy(), "step": np.arange(ds.HORIZON_STEPS, dtype="int16"),
                                  "capacity_mw": horizon["installed_capacity_kw"].to_numpy() / 1000.0,
                                  "scored_step": horizon["scored_step"].to_numpy(dtype=bool)})
                f[QCOLS] = np.clip(q, 0.0, None)
                frames.append(f)
    forecasts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    record = {
        "issue_day": day.isoformat(), "delivery_day": (day + timedelta(days=1)).isoformat(), "mode": mode,
        "cutoff_utc": str(cutoff), "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": live_models.code_commit(), "inputs": {**inp.versions, "available": ok,
        "latest_generation_used_utc": str(gen_cut["time_utc"].max()), "publication_lag_minutes": PUBLICATION_LAG.total_seconds() / 60},
        "checks": checks.table(issues).to_dict(orient="records"),
        "sites": sorted(sites_record, key=lambda r: str(r["site"])),
        "models": {a: [{"name": m.name, "version": m.version, "role": "live" if k == 0 else "baseline", **m.summary()}
                       for k, m in enumerate(order)] for a, order in models.models.items()},
        "models_failed_to_load": models.failed, "model_errors": model_errors, "model_seconds": seconds,
    }
    return forecasts, record


def store(forecasts: pd.DataFrame, record: dict[str, Any], out_dir: Path, overwrite: bool = False) -> Path:
    """forecasts/<D>.parquet and .json; refuses to replace a stored day unless overwrite (replay only)."""
    d = out_dir / "forecasts"
    d.mkdir(parents=True, exist_ok=True)
    pq, js = d / f"{record['issue_day']}.parquet", d / f"{record['issue_day']}.json"
    if not overwrite and (pq.exists() or js.exists()):
        raise FileExistsError(f"{pq} is already stored; stored forecasts are never changed")
    forecasts.to_parquet(pq, index=False)
    js.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return pq


def stored(out_dir: Path) -> list[date]:
    return sorted(date.fromisoformat(p.stem) for p in (out_dir / "forecasts").glob("*.json"))


def load_stored(out_dir: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    days = stored(out_dir)
    frames = [pd.read_parquet(out_dir / "forecasts" / f"{d}.parquet") for d in days]
    records = [json.loads((out_dir / "forecasts" / f"{d}.json").read_text(encoding="utf-8")) for d in days]
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--day", type=date.fromisoformat, default=None, help="issue day (default: today, Europe/Berlin)")
    p.add_argument("--out", type=Path, default=LIVE_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    day = args.day or pd.Timestamp.now(tz=ds.TZ).date()
    if (args.out / "forecasts" / f"{day}.json").exists():
        log.info("forecast for %s already stored; nothing to do", day)
        return 0
    inp = load_inputs()
    models = live_models.build(config.live(), sorted(set(build.ASSET_TYPE.values())))
    forecasts, record = issue(day, inp, models)
    path = store(forecasts, record, args.out)
    log.info("stored %s: %s", path, [(s["site"], s["live_model"]) for s in record["sites"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
