"""Checks on every input before a dataset is built or a forecast is issued (docs/plan.md 4.3).

Each check returns Issues. An "error" stops the build (live: the run uses its fallback);
a "warning" is reported and kept in the build's metadata. Thresholds were set from the data
as checked 2026-12-16; the numbers seen then are in the comments.

Inputs and what is checked:
- generation (SMARD, rfl.ingest.smard.load): schema, 15-min grid, duplicates, negative values,
  missing steps, output above installed capacity, flat lines, solar output at night, freshness.
- weather (Open-Meteo, rfl.ingest.openmeteo.load): schema, hourly grid, duplicates, every point
  present, missing hours after the archive start, physical ranges, shortwave = direct + diffuse,
  radiation at night; hours filled from the fallback offset are reported.
- capacity (rfl.ingest.capacity.load): every day present, positive, day-to-day jumps.

The inventory is one row per input, area and year (like rfb's site inventory, protocol 1.8).

Usage:
    python -m rfl.checks                      # 2024-01-01 to today; exit code 1 if any error
    python -m rfl.checks --start 2025-01-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date

import numpy as np
import pandas as pd

from rfl.areas import AREAS, all_points, centre
from rfl.core.solar import solar_position
from rfl.ingest import capacity, openmeteo, smard

STEP = pd.Timedelta(minutes=15)
HOUR = pd.Timedelta(hours=1)
SERIES = smard.DEFAULT_SERIES  # solar and onshore wind; offshore comes later (docs/plan.md 3.1)

# generation
MAX_CAPACITY_FACTOR = 1.0  # net output above net installed capacity is impossible (max seen: 0.88)
FLAT_STEPS = 8  # identical values for 2 h or more ...
FLAT_MIN_FACTOR = 0.02  # ... above 2 % of capacity (night floors of 1-5 MW and calm wind are normal)
NIGHT_ELEVATION = -6.0  # degrees: sun below this at the area's centre ...
NIGHT_MAX_FACTOR = 0.01  # ... and solar above 1 % of capacity (seen once, 1.3 %, Amprion)
MAX_MISSING_SHARE = 0.01  # more missing steps than this in the range is an error (seen: 7 of 105,000)

# weather: first hour of the ICON-EU _previous_day2 archive (docs/plan.md 3.3), and physical ranges
WEATHER_FROM = pd.Timestamp("2024-01-20 12:00", tz=UTC)
WEATHER_FROM_BY_VARIABLE = {v: pd.Timestamp("2024-02-17 12:00", tz=UTC) for v in
                            ("wind_speed_80m", "wind_speed_120m", "wind_direction_80m", "wind_direction_120m")}
RANGES = {  # inclusive; wind speeds in km/h (Open-Meteo's default), pressure in hPa
    "shortwave_radiation": (0, 1400), "direct_radiation": (0, 1200), "diffuse_radiation": (0, 800),
    "cloud_cover": (0, 100), "temperature_2m": (-40, 50),
    "wind_speed_10m": (0, 250), "wind_speed_80m": (0, 300), "wind_speed_120m": (0, 300), "wind_gusts_10m": (0, 400),
    "wind_direction_10m": (0, 360), "wind_direction_80m": (0, 360), "wind_direction_120m": (0, 360),
    "surface_pressure": (850, 1080),
}
RADIATION_SUM_TOLERANCE = 2.0  # W/m2: shortwave = direct + diffuse (seen: exactly equal)
NIGHT_RADIATION = 5.0  # W/m2 at sun elevation below -3 degrees in the middle of the hour (seen: none above 1)

# capacity
MAX_DAILY_CHANGE = 0.02  # solar and onshore wind (seen: at most 1.2 %); offshore steps up when a farm starts


@dataclass(frozen=True)
class Issue:
    source: str  # generation, weather or capacity
    check: str
    key: str  # what it concerns, e.g. "solar TenneT"
    severity: str  # "error" or "warning"
    count: int
    detail: str


def table(issues: Iterable[Issue]) -> pd.DataFrame:
    return pd.DataFrame([asdict(i) for i in issues], columns=["source", "check", "key", "severity", "count", "detail"])


def errors(issues: Iterable[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity == "error"]


def _schema(df: pd.DataFrame, columns: Iterable[str], source: str) -> list[Issue]:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        return [Issue(source, "schema", "columns", "error", len(missing), f"missing columns: {missing}")]
    t = df["time_utc"]
    if not isinstance(t.dtype, pd.DatetimeTZDtype) or str(t.dt.tz) != "UTC":
        return [Issue(source, "schema", "time_utc", "error", 1, f"time_utc must be tz-aware UTC, is {t.dtype}")]
    return []


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start index, length) of each run of True."""
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), (ends - starts).tolist(), strict=True))


# ---------------------------------------------------------------- generation


def check_generation(
    gen: pd.DataFrame,
    cap: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    series: Iterable[str] = SERIES,
    as_of: pd.Timestamp | None = None,
    max_age: pd.Timedelta | None = None,
) -> list[Issue]:
    """gen: smard.load() rows; cap: capacity.load(); [start, end) in UTC.

    With as_of and max_age (live), the latest value must be no older than max_age at as_of.
    """
    src = "generation"
    issues = _schema(gen, ["series", "region", "time_utc", "mw"], src)
    if issues:
        return issues
    g_all = gen[(gen["time_utc"] >= start) & (gen["time_utc"] < end)]
    off_grid = g_all["time_utc"].dt.floor("15min") != g_all["time_utc"]
    if off_grid.any():
        issues.append(Issue(src, "grid", "time_utc", "error", int(off_grid.sum()), "times not on the 15-min grid"))
    dup = g_all.duplicated(["series", "region", "time_utc"])
    if dup.any():
        issues.append(Issue(src, "duplicates", "series region time", "error", int(dup.sum()), "duplicate rows"))
    for s in series:
        for r in smard.REGIONS_BY_SERIES[s]:
            key = f"{s} {r}"
            g = g_all[(g_all["series"] == s) & (g_all["region"] == r)].drop_duplicates("time_utc").set_index("time_utc").sort_index()["mw"]
            expected = pd.date_range(start, end - STEP, freq=STEP)
            if as_of is not None:
                expected = expected[expected <= as_of]
            if g.empty:
                issues.append(Issue(src, "missing", key, "error", len(expected), "no values in the range"))
                continue
            neg = g < 0
            if neg.any():
                issues.append(Issue(src, "negative", key, "error", int(neg.sum()), f"first at {g.index[neg][0]}"))
            # missing steps: inside the range, up to the last value (later steps are not published yet)
            inside = expected[expected <= g.index.max()]
            gaps = ~inside.isin(g.index)
            if gaps.any():
                runs = _runs(np.asarray(gaps))
                longest = max(n for _, n in runs)
                share = gaps.sum() / len(inside)
                first = inside[runs[0][0]]
                issues.append(Issue(src, "missing", key, "error" if share > MAX_MISSING_SHARE else "warning", int(gaps.sum()),
                                    f"{len(runs)} gaps, longest {longest * 15} min, first at {first}"))
            c = capacity.capacity_at(cap, s, r, pd.DatetimeIndex(g.index)).to_numpy()
            factor = g.to_numpy() / c
            over = factor > MAX_CAPACITY_FACTOR
            if over.any():
                issues.append(Issue(src, "above_capacity", key, "error", int(over.sum()),
                                    f"max {factor.max():.2f} x capacity at {g.index[factor.argmax()]}"))
            v = g.to_numpy()
            consecutive = np.asarray(g.index[1:] - g.index[:-1] == STEP)  # not .asi8: its unit varies (ns or us)
            same = np.r_[False, (v[1:] == v[:-1]) & consecutive]
            flat = [(i, n) for i, n in _runs(same) if n + 1 >= FLAT_STEPS and factor[i] > FLAT_MIN_FACTOR]
            if flat:
                i, n = max(flat, key=lambda x: x[1])
                issues.append(Issue(src, "flat", key, "warning", len(flat),
                                    f"{len(flat)} runs of identical values >= {FLAT_STEPS} steps; longest {n + 1} steps from {g.index[i - 1]}"))
            if s == "solar":
                lat, lon = centre(r)
                elevation, _ = solar_position(pd.DatetimeIndex(g.index) + STEP / 2, lat, lon)
                night = (np.asarray(elevation) < NIGHT_ELEVATION) & (factor > NIGHT_MAX_FACTOR)
                if night.any():
                    issues.append(Issue(src, "solar_at_night", key, "warning", int(night.sum()),
                                        f"max {factor[night].max():.3f} x capacity at {g.index[night][factor[night].argmax()]}"))
            if as_of is not None and max_age is not None and as_of - g.index.max() > max_age:
                issues.append(Issue(src, "stale", key, "error", 1, f"latest value {g.index.max()}, {as_of - g.index.max()} before {as_of}"))
    return issues


# ---------------------------------------------------------------- weather


def check_weather(points: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, areas: Iterable[str] = AREAS) -> list[Issue]:
    """points: openmeteo.load() rows; [start, end) in UTC."""
    src = "weather"
    issues = _schema(points, ["area", "point", "time_utc", *openmeteo.VARIABLES], src)
    if issues:
        return issues
    wanted = set(areas)
    w = points[(points["time_utc"] >= start) & (points["time_utc"] < end) & points["area"].isin(wanted)]
    off_grid = w["time_utc"].dt.floor("h") != w["time_utc"]
    if off_grid.any():
        issues.append(Issue(src, "grid", "time_utc", "error", int(off_grid.sum()), "times not on the hour"))
    dup = w.duplicated(["area", "point", "time_utc"])
    if dup.any():
        issues.append(Issue(src, "duplicates", "area point time", "error", int(dup.sum()), "duplicate rows"))
    have = set(map(tuple, w[["area", "point"]].drop_duplicates().to_numpy()))
    absent = [f"{a} {p.name}" for a, p in all_points() if a in wanted and (a, p.name) not in have]
    if absent:
        issues.append(Issue(src, "points", "areas", "error", len(absent), f"no data for {absent[:5]}{' ...' if len(absent) > 5 else ''}"))
    if "filled" in w.columns and w["filled"].any():
        f = w[w["filled"]]
        issues.append(Issue(src, "filled", openmeteo.FALLBACK, "warning", len(f),
                            f"point-hours taken from {openmeteo.FALLBACK}, {f['time_utc'].min()} to {f['time_utc'].max()}"))
    for (area, point), g in w.groupby(["area", "point"], sort=True):
        g = g.drop_duplicates("time_utc").set_index("time_utc").sort_index()
        last = g.index.max()
        for v in openmeteo.VARIABLES:
            key = f"{area} {point} {v}"
            first = max(start, WEATHER_FROM_BY_VARIABLE.get(v, WEATHER_FROM))
            hours = pd.date_range(first.ceil("h"), last, freq="h")
            col = g[v].reindex(hours)
            if col.isna().any():
                runs = _runs(col.isna().to_numpy())
                issues.append(Issue(src, "missing", key, "error", int(col.isna().sum()),
                                    f"{len(runs)} gaps, longest {max(n for _, n in runs)} h, first at {hours[runs[0][0]]}"))
            lo, hi = RANGES[v]
            bad = (g[v] < lo) | (g[v] > hi)
            if bad.any():
                issues.append(Issue(src, "range", key, "error", int(bad.sum()), f"outside [{lo}, {hi}], e.g. {g.loc[bad, v].iloc[0]} at {g.index[bad][0]}"))
        rad = g[["shortwave_radiation", "direct_radiation", "diffuse_radiation"]].dropna()
        diff = (rad["shortwave_radiation"] - rad["direct_radiation"] - rad["diffuse_radiation"]).abs()
        if (diff > RADIATION_SUM_TOLERANCE).any():
            issues.append(Issue(src, "radiation_sum", f"{area} {point}", "warning", int((diff > RADIATION_SUM_TOLERANCE).sum()),
                                f"shortwave differs from direct + diffuse by up to {diff.max():.1f} W/m2"))
        p = next(q for q in AREAS[area] if q.name == point)
        sw = g["shortwave_radiation"].dropna()
        elevation, _ = solar_position(pd.DatetimeIndex(sw.index) - HOUR / 2, p.lat, p.lon)  # mean over the preceding hour
        night = (np.asarray(elevation) < -3) & (sw.to_numpy() > NIGHT_RADIATION)
        if night.any():
            issues.append(Issue(src, "radiation_at_night", f"{area} {point}", "warning", int(night.sum()),
                                f"up to {sw.to_numpy()[night].max():.0f} W/m2"))
    return issues


# ---------------------------------------------------------------- capacity


def check_capacity(cap: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, series: Iterable[str] = SERIES) -> list[Issue]:
    """cap: capacity.load(); every Berlin day touched by [start, end) must be present."""
    src = "capacity"
    first = start.tz_convert("Europe/Berlin").tz_localize(None).normalize()
    last = (end - pd.Timedelta(seconds=1)).tz_convert("Europe/Berlin").tz_localize(None).normalize()
    days = pd.date_range(first, last, freq="D")
    issues: list[Issue] = []
    for s in series:
        for r in smard.REGIONS_BY_SERIES[s]:
            key = f"{s} {r}"
            g = cap[(cap["technology"] == s) & (cap["zone"] == r)].set_index("day")["mw"].sort_index()
            g.index = pd.DatetimeIndex(g.index).normalize()
            absent = ~days.isin(g.index)
            if absent.any():
                issues.append(Issue(src, "missing", key, "error", int(absent.sum()), f"no capacity for {days[absent][0].date()} ..."))
            g = g[(g.index >= first) & (g.index <= last)]
            if (g <= 0).any():
                issues.append(Issue(src, "not_positive", key, "error", int((g <= 0).sum()), f"first at {g.index[g <= 0][0].date()}"))
            change = g.pct_change().abs()
            if (change > MAX_DAILY_CHANGE).any():
                issues.append(Issue(src, "jump", key, "warning", int((change > MAX_DAILY_CHANGE).sum()),
                                    f"up to {change.max():.1%} on {change.idxmax().date()}"))
    return issues


# ---------------------------------------------------------------- inventory


def inventory(gen: pd.DataFrame, points: pd.DataFrame, cap: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
              series: Iterable[str] = SERIES) -> pd.DataFrame:
    """One row per input, area and year: first and last value, present, missing, and extras."""
    rows = []
    gen = gen[(gen["time_utc"] >= start) & (gen["time_utc"] < end)]
    gen = gen.assign(year=gen["time_utc"].dt.tz_convert("Europe/Berlin").dt.year)
    for s in series:
        for r in smard.REGIONS_BY_SERIES[s]:
            g = gen[(gen["series"] == s) & (gen["region"] == r)]
            for y, gy in g.groupby("year"):
                first, last = gy["time_utc"].min(), gy["time_utc"].max()
                expected = int((last - first) / STEP) + 1
                c = capacity.capacity_at(cap, s, r, pd.DatetimeIndex([first, last]))
                rows.append({"input": f"generation {s}", "area": r, "year": int(y), "first": first, "last": last,
                             "present": len(gy), "missing": expected - len(gy),
                             "extra": f"capacity {c.iloc[0]:,.0f} to {c.iloc[1]:,.0f} MW; peak {gy['mw'].max():,.0f} MW"})
    w = points[(points["time_utc"] >= start) & (points["time_utc"] < end)]
    w = w.assign(year=w["time_utc"].dt.tz_convert("Europe/Berlin").dt.year)
    for (area, y), g in w.groupby(["area", "year"]):
        first, last = g["time_utc"].min(), g["time_utc"].max()
        n_points = g["point"].nunique()
        expected = (int((last - first) / HOUR) + 1) * n_points
        cells = g[list(openmeteo.VARIABLES)]
        filled = int(g["filled"].sum()) if "filled" in g.columns else 0
        rows.append({"input": "weather", "area": area, "year": int(y), "first": first, "last": last,
                     "present": len(g), "missing": expected - len(g),
                     "extra": f"{n_points} points; {int(cells.isna().sum().sum()):,} empty values; {filled:,} point-hours from {openmeteo.FALLBACK}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run


def check_all(gen: pd.DataFrame, points: pd.DataFrame, cap: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
              series: Iterable[str] = SERIES) -> list[Issue]:
    """Every check on [start, end); generation is checked only if capacity passes (it needs every day)."""
    series = tuple(series)
    issues = check_capacity(cap, start, end, series)
    if not errors(issues):
        issues += check_generation(gen, cap, start, end, series)
    issues += check_weather(points, max(start, WEATHER_FROM), end)
    return issues


def run(start: pd.Timestamp, end: pd.Timestamp) -> tuple[list[Issue], pd.DataFrame]:
    """Load every input from data/ and check [start, end); also the inventory if capacity passes."""
    gen = smard.load(series=SERIES)
    points = openmeteo.load()
    cap = capacity.load()
    issues = check_all(gen, points, cap, start, end)
    capacity_ok = not any(i.source == "capacity" and i.severity == "error" for i in issues)
    return issues, inventory(gen, points, cap, start, end) if capacity_ok else pd.DataFrame()


def _day(s: str) -> pd.Timestamp:
    return pd.Timestamp(date.fromisoformat(s), tz="Europe/Berlin").tz_convert(UTC)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=_day, default=_day("2024-01-01"), help="first day (Europe/Berlin)")
    p.add_argument("--end", type=_day, default=None, help="last day, inclusive (default: yesterday)")
    args = p.parse_args(argv)
    today = pd.Timestamp.now(tz="Europe/Berlin").date()
    end = (args.end + pd.Timedelta(days=1)) if args.end is not None else _day(today.isoformat())
    issues, inv = run(args.start, end)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 120):
        if not inv.empty:
            print(inv.to_string(index=False))
            print()
        print(table(issues).to_string(index=False) if issues else "no issues")
    n_err = len(errors(issues))
    print(f"\n{n_err} errors, {len(issues) - n_err} warnings")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
