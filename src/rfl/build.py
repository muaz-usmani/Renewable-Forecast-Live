"""Build data/benchmark from SMARD, Open-Meteo and the Marktstammdatenregister (docs/plan.md 3, 4.3).

Writes the three files of rfb's benchmark format, so rfb's models, evaluation and report read
them unchanged (rfl.core.dataset.load_benchmark):

- series.parquet:    one row per site and 15-min step (Europe/Berlin wall clock, 96 steps every
                     day), with the target, weather, sun position and calendar columns
- forecasts.parquet: one row per site and issue time (09:00 on day N for day N+1)
- metadata.json:     settings, sites, weather columns, inputs, check warnings and counts

A site is one area and technology, e.g. "TenneT_solar". The target is generation divided by
the installed capacity of that day (docs/plan.md 3.2). Steps:

1. Load generation (rfl.ingest.smard), weather per point (rfl.ingest.openmeteo, with the
   previous_day3 fill) and the daily capacity (rfl.ingest.capacity).
2. Run rfl.checks on the range; any error stops the build. Warnings go into metadata.json.
3. Per site, on the UTC 15-min grid: generation, capacity, and the area's weather interpolated
   to the middle of each interval. Radiation and gusts describe the preceding hour, so each
   hourly value is placed half an hour before its time stamp; the others are instantaneous.
   Wind directions become sine and cosine.
4. To Berlin wall clock, 96 steps every day (docs/plan.md 3.4): the repeated October hour is
   averaged, the missing March hour interpolated. Both days are never scored.
5. rfl.core.dataset.build_series and build_forecasts, as in rfb.

Each technology starts on the first full day with all its weather (2024-01-21 for solar,
2024-02-18 for wind, as of 2026-12-16); the series ends on the last day every site has
complete up to 23:45.

Usage:
    python -m rfl.build                         # to data/benchmark
    python -m rfl.build --end 2026-11-30        # last delivery day (inclusive)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rfl import checks, config
from rfl.areas import AREAS, centre
from rfl.core import dataset as ds
from rfl.ingest import capacity, openmeteo, smard

TZ = ds.TZ
OUT_DIR = Path("data/benchmark")
SERIES = smard.DEFAULT_SERIES
ASSET_TYPE = {"solar": "pv", "wind_onshore": "wind"}
PRECEDING_HOUR = {"shortwave_radiation", "direct_radiation", "diffuse_radiation", "wind_gusts_10m"}  # mean or max over the hour before
UNITS = {"shortwave_radiation": "W/m2", "direct_radiation": "W/m2", "diffuse_radiation": "W/m2", "cloud_cover": "%",
         "temperature_2m": "degC", "wind_speed_10m": "km/h", "wind_speed_80m": "km/h", "wind_speed_120m": "km/h",
         "wind_gusts_10m": "km/h", "surface_pressure": "hPa", "wind_direction_10m": "sine or cosine of the direction the wind comes from",
         "wind_direction_80m": "sine or cosine of the direction the wind comes from",
         "wind_direction_120m": "sine or cosine of the direction the wind comes from"}
MAX_GAP = pd.Timedelta(hours=1)  # weather is never interpolated across a longer gap
CREDITS = [
    "Generation: Bundesnetzagentur | SMARD.de (CC BY 4.0)",
    "Weather: Weather data by Open-Meteo.com (CC BY 4.0), DWD ICON-EU",
    "Capacity: Marktstammdatenregister, (c) Bundesnetzagentur, dl-de/by-2-0",
]


class BuildError(RuntimeError):
    """The inputs fail a check, or do not cover the requested range."""


def site_name(area: str, series: str) -> str:
    return f"{area}_{series}"


# ---------------------------------------------------------------- weather columns


def weather_columns() -> dict[str, dict[str, Any]]:
    """Column name -> {available_for, unit, source}, rfb's metadata format."""
    out: dict[str, dict[str, Any]] = {}
    for v, techs in openmeteo.VARIABLES.items():
        unit = UNITS[v]
        names = [f"{v}_sin", f"{v}_cos"] if v in openmeteo.DIRECTIONS else [v]
        for n in names:
            out[n] = {"available_for": list(techs), "unit": unit, "source": f"{v}_{openmeteo.OFFSET} (area mean)"}
    for v in openmeteo.SPREAD:
        unit = UNITS[v]
        out[f"{v}_spread"] = {"available_for": list(openmeteo.VARIABLES[v]), "unit": unit,
                              "source": f"{v}_{openmeteo.OFFSET} (standard deviation between the area's points)"}
    return out


def _interp(stamps: pd.DatetimeIndex, values: np.ndarray, at: pd.DatetimeIndex, max_gap: pd.Timedelta = MAX_GAP) -> np.ndarray:
    """Linear interpolation; NaN outside the stamps, across missing values and across gaps over max_gap."""
    ok = ~np.isnan(values)
    x = stamps[ok].as_unit("ns").asi8
    y = values[ok]
    c = at.as_unit("ns").asi8
    out = np.interp(c, x, y, left=np.nan, right=np.nan) if len(x) else np.full(len(c), np.nan)
    if len(x) > 1:
        j = np.clip(np.searchsorted(x, c), 1, len(x) - 1)
        out[(x[j] - x[j - 1] > max_gap.value) & (c > x[0]) & (c < x[-1])] = np.nan
    return out


def weather_15min(hourly: pd.DataFrame, times: pd.DatetimeIndex) -> pd.DataFrame:
    """One area's hourly weather (openmeteo.area_weather rows) at the middle of each 15-min interval."""
    h = hourly.sort_values("time_utc")
    stamps = pd.DatetimeIndex(h["time_utc"])
    centres = times + ds.STEP / 2
    cols: dict[str, np.ndarray] = {}
    for name in weather_columns():
        base = name.removesuffix("_sin").removesuffix("_cos").removesuffix("_spread")
        if name.endswith(("_sin", "_cos")):
            rad = np.deg2rad(h[base].to_numpy(dtype=float))
            values = np.sin(rad) if name.endswith("_sin") else np.cos(rad)
        else:
            values = h[name].to_numpy(dtype=float)
        shift = pd.Timedelta(minutes=30) if base in PRECEDING_HOUR else pd.Timedelta(0)
        cols[name] = _interp(stamps - shift, values, centres)
    return pd.DataFrame(cols, index=times)


# ---------------------------------------------------------------- wall clock


def to_wall_clock(df: pd.DataFrame, first_day: date, last_day: date) -> pd.DataFrame:
    """UTC-indexed rows to Berlin wall clock with 96 steps a day: repeated hour averaged, missing hour interpolated."""
    wall = pd.DatetimeIndex(df.index).tz_convert(TZ).tz_localize(None)
    g = df.groupby(wall).mean()
    full = pd.date_range(pd.Timestamp(first_day), pd.Timestamp(last_day) + pd.Timedelta(days=1), freq=ds.STEP, inclusive="left")
    inserted = ~full.isin(g.index)
    g = g.reindex(full)
    if inserted.any():
        g.loc[inserted] = g.interpolate(limit_area="inside").loc[inserted]
    return g


# ---------------------------------------------------------------- range


def first_weather_day(points: pd.DataFrame, series: str) -> date:
    """The first Berlin day on which every area has all of the technology's weather variables."""
    variables = [v for v, techs in openmeteo.VARIABLES.items() if ASSET_TYPE[series] in techs]
    first = max(points.loc[points[v].notna(), "time_utc"].min() for v in variables)
    return (first + pd.Timedelta(hours=2)).tz_convert(TZ).date() + timedelta(days=1)


def last_complete_day(gen: pd.DataFrame, series: tuple[str, ...]) -> date:
    """The last Berlin day on which every site has its 23:45 value."""
    days = []
    for s in series:
        for r in smard.REGIONS_BY_SERIES[s]:
            t = gen.loc[(gen["series"] == s) & (gen["region"] == r), "time_utc"].max()
            local = t.tz_convert(TZ)
            days.append(local.date() if (local.hour, local.minute) == (23, 45) else local.date() - timedelta(days=1))
    return min(days)


def _berlin(d: date) -> pd.Timestamp:
    return pd.Timestamp(d, tz=TZ).tz_convert(UTC)


# ---------------------------------------------------------------- sites


def site_rows(area: str, series: str, gen: pd.DataFrame, weather: pd.DataFrame, cap: pd.DataFrame,
              first_day: date, last_day: date) -> pd.DataFrame:
    """Source rows of one site in rfb's format (site, asset_type, date, time, step, target_kw, capacity, weather)."""
    grid = pd.date_range(_berlin(first_day), _berlin(last_day + timedelta(days=1)), freq=ds.STEP, inclusive="left")
    mw = gen[(gen["series"] == series) & (gen["region"] == area)].drop_duplicates("time_utc").set_index("time_utc")["mw"]
    df = pd.DataFrame(index=grid)
    df["target_kw"] = mw.reindex(grid).to_numpy() * 1000.0
    df["installed_capacity_kw"] = capacity.capacity_at(cap, series, area, grid).to_numpy() * 1000.0
    df = df.join(weather_15min(weather[weather["area"] == area], grid))
    out = to_wall_clock(df, first_day, last_day)
    out.insert(0, "site", site_name(area, series))
    out.insert(1, "asset_type", ASSET_TYPE[series])
    out.insert(2, "time", out.index)
    out.insert(2, "date", out.index.date)
    out.insert(4, "step", np.tile(np.arange(ds.STEPS_PER_DAY, dtype="int16"), len(out) // ds.STEPS_PER_DAY))
    return out.reset_index(drop=True)


def sites_meta(cap: pd.DataFrame, first: dict[str, date], last_day: date, series: tuple[str, ...]) -> list[dict[str, Any]]:
    out = []
    for s in series:
        for area in smard.REGIONS_BY_SERIES[s]:
            lat, lon = centre(area)
            c = capacity.capacity_at(cap, s, area, pd.DatetimeIndex([_berlin(first[s]), _berlin(last_day)]))
            out.append({"site": site_name(area, s), "asset_type": ASSET_TYPE[s], "area": area, "technology": s,
                        "latitude": round(lat, 4), "longitude": round(lon, 4), "weather_points": len(AREAS[area]),
                        "first_day": first[s].isoformat(), "installed_capacity_mw": {"first": round(float(c.iloc[0]), 1), "last": round(float(c.iloc[1]), 1)}})
    return out


# ---------------------------------------------------------------- build


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tables(gen: pd.DataFrame, points: pd.DataFrame, cap: pd.DataFrame, end: date | None = None,
                 series: tuple[str, ...] = SERIES, inputs: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """series, forecasts and the metadata (without file hashes) from loaded inputs; reads nothing from disk.

    inputs: extra facts about the inputs for the metadata, e.g. which capacity export was used.
    """
    first = {s: first_weather_day(points, s) for s in series}
    last_day = last_complete_day(gen, series)
    if end is not None:
        if end > last_day:
            raise BuildError(f"--end {end} is after the last complete day {last_day}")
        last_day = end
    start, stop = _berlin(min(first.values())), _berlin(last_day + timedelta(days=1))
    issues = checks.check_all(gen, points, cap, start, stop, series)
    if checks.errors(issues):
        raise BuildError("checks failed:\n" + checks.table(checks.errors(issues)).to_string(index=False))
    weather = openmeteo.area_weather(points[["area", "point", "time_utc", *openmeteo.VARIABLES]])
    rows = [site_rows(area, s, gen, weather, cap, first[s], last_day) for s in series for area in smard.REGIONS_BY_SERIES[s]]
    source = pd.concat(rows, ignore_index=True)
    ds.check_source(source)
    sites = sites_meta(cap, first, last_day, series)
    series_df = ds.build_series(source, {"sites": sites})
    forecasts = ds.build_forecasts(series_df)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "range": {"first_day": {s: d.isoformat() for s, d in first.items()}, "last_day": last_day.isoformat()},
        "settings": {
            "timezone": f"{TZ} wall-clock (naive), every day 96 steps",
            "issue_time": "09:00 on day N",
            "context_steps": ds.CONTEXT_STEPS,
            "lead_steps_not_scored": ds.LEAD_STEPS,
            "horizon_steps": ds.HORIZON_STEPS,
            "min_context_coverage": ds.MIN_CONTEXT_COVERAGE,
            "min_delivery_coverage": ds.MIN_DELIVERY_COVERAGE,
            "split_by_delivery_year": {str(k): v for k, v in config.splits().by_year().items()},
            "target": "generation (SMARD, MW) / installed capacity of that day (Marktstammdatenregister as known 2 days before, MW)",
            "weather": f"Open-Meteo ICON-EU {openmeteo.OFFSET} (filled from {openmeteo.FALLBACK} where missing), mean of each area's points, "
                       "interpolated to the middle of each 15-min interval; radiation and gusts placed at the middle of their hour",
            "sun_position": "NOAA equations at interval centre, geometric elevation, at the mean of the area's weather points",
            "solar_night": "pv steps with solar_elevation <= 0 have scored_step = False",
            "dst_days": "October repeated hour averaged, March missing hour interpolated; never scored",
        },
        "sites": sites,
        "weather_columns": weather_columns(),
        "inputs": {
            "generation_last_download_utc": str(gen["downloaded_utc"].max()) if "downloaded_utc" in gen else None,
            "weather_point_hours_filled": int(points["filled"].sum()) if "filled" in points else 0,
            **(inputs or {}),
        },
        "checks": checks.table(issues).astype({"count": int}).to_dict(orient="records"),
        "credits": CREDITS,
        "counts": ds.summarize(forecasts),
    }
    return series_df, forecasts, meta


def build(out_dir: Path = OUT_DIR, end: date | None = None) -> dict[str, Any]:
    """Load every input from data/, build and write the three files; returns the metadata."""
    series_df, forecasts, meta = build_tables(smard.load(series=SERIES), openmeteo.load(), capacity.load(), end,
                                              inputs={"capacity_export": capacity.path().parent.name})
    out_dir.mkdir(parents=True, exist_ok=True)
    series_df.to_parquet(out_dir / "series.parquet", index=False)
    forecasts.to_parquet(out_dir / "forecasts.parquet", index=False)
    meta["files"] = {n: _sha256(out_dir / n) for n in ("series.parquet", "forecasts.parquet")}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--end", type=date.fromisoformat, default=None, help="last delivery day, inclusive (default: the last complete day)")
    args = p.parse_args(argv)
    try:
        meta = build(args.out, args.end)
    except BuildError as e:
        raise SystemExit(f"build stopped: {e}") from None
    print(f"wrote {args.out}: {meta['range']}")
    for site, splits in meta["counts"].items():
        print(f"  {site:24s} " + "  ".join(f"{k}: {v['scored']}/{v['forecasts']}" for k, v in sorted(splits.items())))
    print(f"{len(meta['checks'])} check warnings (in metadata.json)")


if __name__ == "__main__":
    main()
