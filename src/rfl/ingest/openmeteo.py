"""Open-Meteo client: weather forecasts as issued, from DWD ICON-EU (README 3.3).

Every value is a `_previous_day2` variable of the Previous Runs API: the forecast made
48 hours before its valid time. That is before the 09:00 Europe/Berlin cut-off for every
step of a day-ahead forecast (docs/terms.md), so the backtest and the live run use the
same definition. ICON-EU, because ICON-D2 does not reach 48 hours ahead.

Archive coverage of ICON-EU `_previous_day2` (checked 2026-12-15): from 2024-01-20 12:00 UTC;
wind at 80 m and 120 m from 2024-02-17 12:00 UTC. Not archived as `_previous_day2`: low,
mid and high cloud cover, snow depth (so not used).

Values are hourly, times in UTC. Radiation is the mean over the preceding hour; the
other variables are instantaneous. Licence: CC BY 4.0, "Weather data by Open-Meteo.com".

One request per point and calendar month. Raw store, append only, responses as received:

    data/raw/openmeteo/icon_eu/<area>/<point>/<first day>_<last day>_<downloaded>.json
    data/raw/openmeteo/requests.jsonl   one line per request: time, url, weight, file

A month is downloaded until a copy exists that was taken at least FINAL_AFTER_DAYS
after its last day. Requests are weighted the way Open-Meteo counts them and kept
under BUDGET (per minute, hour and day, below the free limits); at the daily limit
the sync stops and the next run carries on.

Usage:
    python -m rfl.ingest.openmeteo sync --start 2024-01-01 --end 2026-12-15
    python -m rfl.ingest.openmeteo coverage
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from rfl.areas import AREAS, Point, all_points
from rfl.ingest.common import Client, parse_stamp, stamp

log = logging.getLogger(__name__)

BASE_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODEL = "icon_eu"
OFFSET = "previous_day2"

# variable -> technologies it is a feature for (the rfb metadata.json format: "pv", "wind")
VARIABLES: dict[str, tuple[str, ...]] = {
    "shortwave_radiation": ("pv",),
    "direct_radiation": ("pv",),
    "diffuse_radiation": ("pv",),
    "cloud_cover": ("pv",),
    "temperature_2m": ("pv", "wind"),
    "wind_speed_10m": ("wind",),
    "wind_speed_80m": ("wind",),
    "wind_speed_120m": ("wind",),
    "wind_direction_10m": ("wind",),
    "wind_direction_80m": ("wind",),
    "wind_direction_120m": ("wind",),
    "wind_gusts_10m": ("wind",),
    "surface_pressure": ("wind",),
}
DIRECTIONS = [v for v in VARIABLES if v.startswith("wind_direction_")]
SPREAD = ["shortwave_radiation", "wind_speed_120m"]  # also reported as the spread between an area's points

FINAL_AFTER_DAYS = 3
MAX_AHEAD_DAYS = 2  # a request never asks beyond this many days after today
BUDGET = {60: 500.0, 3600: 4000.0, 86400: 9000.0}  # weighted calls per window (free: 600, 5,000, 10,000)
PAUSE_S = 0.5
USER_AGENT = "rfl-openmeteo-client/0.1"

RAW_DIR = Path("data/raw/openmeteo")
FILE = re.compile(r"^(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})_(?P<downloaded>\d{8}T\d{6}Z)\.json$")


class OpenMeteoError(RuntimeError):
    """A response that is not what the API normally sends."""


class BudgetExhausted(RuntimeError):
    """The daily request budget is used up; run again later to carry on."""


# ---------------------------------------------------------------- requests


def request_url(point: Point, start: date, end: date, variables: Iterable[str] = VARIABLES) -> str:
    params = {
        "latitude": f"{point.lat:.4f}",
        "longitude": f"{point.lon:.4f}",
        "hourly": ",".join(f"{v}_{OFFSET}" for v in variables),
        "models": MODEL,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "GMT",
        "timeformat": "unixtime",
    }
    return f"{BASE_URL}?{urlencode(params, safe=',')}"


def weight(start: date, end: date, n_variables: int = len(VARIABLES)) -> float:
    """API calls a request counts as: more than 2 weeks or 10 variables count proportionally more."""
    days = (end - start).days + 1
    return max(1.0, days / 14) * max(1.0, n_variables / 10)


def months(start: date, end: date) -> list[tuple[date, date]]:
    """Calendar months from start to end (inclusive), cut to that range."""
    out = []
    m = date(start.year, start.month, 1)
    while m <= end:
        nxt = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        out.append((max(m, start), min(nxt - timedelta(days=1), end)))
        m = nxt
    return out


def parse(payload: bytes, start: date, end: date, variables: Iterable[str] = VARIABLES) -> pd.DataFrame:
    """time_utc plus one column per variable (suffix removed); None becomes NaN."""
    what = f"{start}..{end}"
    try:
        data: Any = json.loads(payload)
    except ValueError as e:
        raise OpenMeteoError(f"{what}: not JSON ({payload[:80]!r})") from e
    if not isinstance(data, dict) or data.get("error"):
        raise OpenMeteoError(f"{what}: error response: {data.get('reason') if isinstance(data, dict) else data!r}")
    hourly = data.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        raise OpenMeteoError(f"{what}: no hourly data")
    if data.get("utc_offset_seconds") != 0:
        raise OpenMeteoError(f"{what}: times are not UTC")
    t = hourly["time"]
    first = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp())
    expected = [first + 3600 * i for i in range(24 * ((end - start).days + 1))]
    if t != expected:
        raise OpenMeteoError(f"{what}: times are not every hour from {start} 00:00 to {end} 23:00 UTC")
    cols: dict[str, Any] = {"time_utc": pd.to_datetime(t, unit="s", utc=True)}
    for v in variables:
        values = hourly.get(f"{v}_{OFFSET}")
        if not isinstance(values, list) or len(values) != len(t):
            raise OpenMeteoError(f"{what}: {v}_{OFFSET} missing or of the wrong length")
        if any(x is not None and (not isinstance(x, int | float) or isinstance(x, bool)) for x in values):
            raise OpenMeteoError(f"{what}: {v}_{OFFSET} has non-numeric values")
        cols[v] = pd.array(values, dtype="Float64").to_numpy(dtype="float64", na_value=np.nan)
    return pd.DataFrame(cols)


# ---------------------------------------------------------------- budget


class Budget:
    """Weighted calls per sliding window. Waits for the minute and hour windows; stops at the daily one."""

    def __init__(
        self,
        limits: dict[int, float] = BUDGET,
        history: Iterable[tuple[float, float]] = (),
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.limits, self.now, self.sleep = limits, now, sleep
        self.history: list[tuple[float, float]] = sorted(history)  # (unix time, weight)

    def used(self, window: int, at: float) -> float:
        return sum(w for t, w in self.history if t > at - window)

    def acquire(self, w: float) -> None:
        day = max(self.limits)
        while True:
            at = self.now()
            if self.used(day, at) + w > self.limits[day]:
                raise BudgetExhausted(f"daily budget of {self.limits[day]:g} calls used up")
            wait = 0.0
            for window, limit in self.limits.items():
                if window == day:
                    continue
                inside = [(t, x) for t, x in self.history if t > at - window]
                total = sum(x for _, x in inside)
                for t, x in inside:  # wait until enough of the oldest calls have left the window
                    if total + w <= limit:
                        break
                    total -= x
                    wait = max(wait, t + window - at)
            if wait <= 0:
                self.history.append((at, w))
                return
            log.info("request budget: waiting %.0f s", wait)
            self.sleep(wait)


# ---------------------------------------------------------------- raw store


@dataclass(frozen=True)
class StoredFile:
    area: str
    point: str
    start: date
    end: date
    downloaded: datetime
    path: Path


class RawStore:
    """Append-only store of responses, plus the request log the budget is restored from."""

    def __init__(self, root: Path | str = RAW_DIR):
        self.root = Path(root)
        self.log_path = self.root / "requests.jsonl"

    def dir(self, area: str, point: str) -> Path:
        return self.root / MODEL / area / point

    def save(self, area: str, point: str, start: date, end: date, payload: bytes, downloaded: datetime) -> Path:
        path = self.dir(area, point) / f"{start}_{end}_{stamp(downloaded)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as f:  # never overwrite a stored response
            f.write(payload)
        return path

    def log_request(self, url: str, w: float, downloaded: datetime, path: Path) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"downloaded": stamp(downloaded), "url": url, "weight": round(w, 4), "file": path.relative_to(self.root).as_posix()}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def history(self, since: datetime) -> list[tuple[float, float]]:
        """(unix time, weight) of the logged requests after `since`."""
        if not self.log_path.exists():
            return []
        out = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            t = parse_stamp(e["downloaded"])
            if t > since:
                out.append((t.timestamp(), float(e["weight"])))
        return out

    def files(self, area: str | None = None, point: str | None = None) -> list[StoredFile]:
        out = []
        for path in sorted(self.root.glob(f"{MODEL}/{area or '*'}/{point or '*'}/*.json")):
            m = FILE.match(path.name)
            if m:
                out.append(StoredFile(path.parent.parent.name, path.parent.name, date.fromisoformat(m["start"]),
                                      date.fromisoformat(m["end"]), parse_stamp(m["downloaded"]), path))
        return out


def is_final(chunk: tuple[date, date], stored: Iterable[StoredFile]) -> bool:
    """A stored copy covers the chunk and was taken FINAL_AFTER_DAYS or more after its last day."""
    s, e = chunk
    return any(f.start <= s and f.end >= e and f.downloaded.date() >= e + timedelta(days=FINAL_AFTER_DAYS) for f in stored)


# ---------------------------------------------------------------- sync


@dataclass
class SyncReport:
    downloaded: list[Path] = field(default_factory=list)
    skipped: int = 0
    calls: float = 0.0
    stopped: str | None = None  # why the sync stopped early, if it did


def sync(
    client: Client,
    store: RawStore,
    points: Iterable[tuple[str, Point]],
    start: date,
    end: date,
    budget: Budget | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> SyncReport:
    """Download every month of every point that has no final copy yet."""
    t0 = now()
    end = min(end, t0.date() + timedelta(days=MAX_AHEAD_DAYS))
    budget = budget or Budget(history=store.history(t0 - timedelta(days=1)))
    report = SyncReport()
    points = list(points)
    for i, (area, p) in enumerate(points, start=1):
        stored = store.files(area, p.name)
        for s, e in months(start, end):
            if is_final((s, e), stored):
                report.skipped += 1
                continue
            w = weight(s, e)
            try:
                budget.acquire(w)
            except BudgetExhausted as err:
                report.stopped = str(err)
                log.warning("%s; stopped at %s/%s %s. Run again later to carry on.", err, area, p.name, s)
                return report
            url = request_url(p, s, e)
            t = now()
            payload = client.get(url)
            parse(payload, s, e)  # refuse to store anything malformed
            path = store.save(area, p.name, s, e, payload, t)
            store.log_request(url, w, t, path)
            report.downloaded.append(path)
            report.calls += w
        log.info("%d/%d points done (%s %s); %.0f calls so far", i, len(points), area, p.name, report.calls)
    return report


# ---------------------------------------------------------------- load


def load_point(store: RawStore, area: str, point: str, as_of: datetime | None = None) -> pd.DataFrame:
    """Hourly values of one point: per variable, the latest download (up to as_of) that has one."""
    frames = []
    for f in store.files(area, point):
        if as_of is not None and f.downloaded > as_of:
            continue
        frames.append(parse(f.path.read_bytes(), f.start, f.end).assign(downloaded_utc=f.downloaded))
    if not frames:
        return pd.DataFrame(columns=["time_utc", *VARIABLES])
    df = pd.concat(frames, ignore_index=True).sort_values("downloaded_utc", kind="stable")
    out = df.groupby("time_utc", sort=True)[list(VARIABLES)].last()  # last() skips NaN: latest non-missing value
    return out.dropna(how="all").reset_index()


def load(
    root: Path | str = RAW_DIR,
    areas: Iterable[str] | None = None,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """One row per area, point and hour with any value."""
    store = RawStore(root)
    wanted = set(areas) if areas is not None else set(AREAS)
    frames = []
    for area, p in all_points():
        if area in wanted:
            df = load_point(store, area, p.name, as_of)
            if not df.empty:
                frames.append(df.assign(area=area, point=p.name))
    if not frames:
        return pd.DataFrame(columns=["area", "point", "time_utc", *VARIABLES])
    return pd.concat(frames, ignore_index=True)[["area", "point", "time_utc", *VARIABLES]]


def area_weather(points: pd.DataFrame) -> pd.DataFrame:
    """Mean over each area's points per hour; wind directions as the direction of the mean unit vector.

    Adds <variable>_spread (standard deviation between points) for SPREAD, and n_points.
    """
    df = points.copy()
    for d in DIRECTIONS:
        rad = np.deg2rad(df[d])
        df[f"{d}_sin"], df[f"{d}_cos"] = np.sin(rad), np.cos(rad)
    plain = [v for v in VARIABLES if v not in DIRECTIONS]
    g = df.groupby(["area", "time_utc"], sort=True)
    out = g[plain].mean()
    for d in DIRECTIONS:
        s, c = g[f"{d}_sin"].mean(), g[f"{d}_cos"].mean()
        out[d] = np.rad2deg(np.arctan2(s, c)) % 360
    for v in SPREAD:
        out[f"{v}_spread"] = g[v].std(ddof=0)
    out["n_points"] = g["point"].count()
    return out.reset_index()[["area", "time_utc", *VARIABLES, *(f"{v}_spread" for v in SPREAD), "n_points"]]


def coverage(points: pd.DataFrame) -> pd.DataFrame:
    """Per area and variable: first hour with a value, and hours missing after it (any point)."""
    rows = []
    for area, g in points.groupby("area"):
        for v in VARIABLES:
            have = g.loc[g[v].notna(), ["point", "time_utc"]]
            if have.empty:
                rows.append({"area": area, "variable": v, "first": None, "last": None, "points": 0, "missing_hours": None})
                continue
            first, last = have["time_utc"].min(), have["time_utc"].max()
            hours = int((last - first) / pd.Timedelta(hours=1)) + 1
            n_points = have["point"].nunique()
            rows.append({"area": area, "variable": v, "first": first, "last": last, "points": n_points,
                         "missing_hours": hours * n_points - len(have)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sync", help="download months without a final copy")
    s.add_argument("--start", type=date.fromisoformat, required=True)
    s.add_argument("--end", type=date.fromisoformat, default=None, help="last day (default: today + 2 days)")
    s.add_argument("--areas", nargs="+", choices=sorted(AREAS), default=sorted(AREAS))
    s.add_argument("--pause", type=float, default=PAUSE_S, help="seconds between requests")
    sub.add_parser("coverage", help="first hour and missing hours per area and variable")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command == "sync":
        client = Client(USER_AGENT, pause_s=args.pause)
        end = args.end or datetime.now(UTC).date() + timedelta(days=MAX_AHEAD_DAYS)
        points = [(a, pt) for a, pt in all_points() if a in args.areas]
        t = time.monotonic()
        report = sync(client, RawStore(args.raw), points, args.start, end)
        log.info("done: %d files downloaded (%.0f calls), %d final months skipped, %.0f s%s", len(report.downloaded),
                 report.calls, report.skipped, time.monotonic() - t, f"; stopped: {report.stopped}" if report.stopped else "")
    else:
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(coverage(load(args.raw)).to_string(index=False))


if __name__ == "__main__":
    main()
