"""SMARD client: realised solar and wind generation per German control area (README 3.1).

SMARD (Bundesnetzagentur) serves each series as weekly JSON files of 15-min values,
listed in an index file. Values are MWh per quarter hour; times are UTC milliseconds.
Weeks start on Monday 00:00 Europe/Berlin. Data licence: CC BY 4.0, credit
"Bundesnetzagentur | SMARD.de" (docs/terms.md).

Raw store, append only, one file per response, exactly as received:

    data/raw/smard/<series>/<region>/index_<downloaded>.json
    data/raw/smard/<series>/<region>/week_<week start, ms>_<downloaded>.json

<downloaded> is the UTC download time, e.g. 20261215T143012Z. A week is downloaded
if no copy is stored yet, or if it ended less than --refresh-days ago (the open week
and late revisions). --refresh-all downloads every week again, to look for older
revisions. Requests go one at a time, with a pause between them.

load() merges the stored copies: for each step, the value of the latest download
that has one. With as_of, only downloads up to that time count, which gives the
values as they were known then.

Usage:
    python -m rfl.ingest.smard sync --start 2024-01-01
    python -m rfl.ingest.smard sync --start 2024-01-01 --series wind_offshore --regions 50Hertz TenneT
    python -m rfl.ingest.smard coverage
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://www.smard.de/app/chart_data"
SERIES = {"solar": 4068, "wind_onshore": 4067, "wind_offshore": 1225}
REGIONS = ("50Hertz", "Amprion", "TenneT", "TransnetBW")
REGIONS_BY_SERIES = {"solar": REGIONS, "wind_onshore": REGIONS, "wind_offshore": ("50Hertz", "TenneT")}
DEFAULT_SERIES = ("solar", "wind_onshore")

STEP_MS = 15 * 60 * 1000
WEEK_MS = 7 * 24 * 3600 * 1000
WEEK_STEPS = {668, 672, 676}  # 7 days of 15-min steps; a week with a clock change has one hour less or more
MWH_PER_QUARTER_HOUR_TO_MW = 4.0

RAW_DIR = Path("data/raw/smard")
STAMP = "%Y%m%dT%H%M%SZ"
WEEK_FILE = re.compile(r"^week_(?P<start>\d+)_(?P<downloaded>\d{8}T\d{6}Z)\.json$")

USER_AGENT = "rfl-smard-client/0.1"
TIMEOUT_S = 30
PAUSE_S = 1.0  # minimum time between two requests
RETRIES = 5
BACKOFF_S = 2.0  # doubles after each failed attempt
RETRY_STATUS = {429, 500, 502, 503, 504}


class SmardError(RuntimeError):
    """A request that failed for good, or a response that is not what SMARD normally sends."""


# ---------------------------------------------------------------- urls and parsing


def check_series_region(series: str, region: str) -> None:
    if series not in SERIES:
        raise ValueError(f"unknown series {series!r}; known: {sorted(SERIES)}")
    if region not in REGIONS_BY_SERIES[series]:
        raise ValueError(f"{series} is not published for {region!r}; regions: {REGIONS_BY_SERIES[series]}")


def index_url(series: str, region: str) -> str:
    f = SERIES[series]
    return f"{BASE_URL}/{f}/{region}/index_quarterhour.json"


def week_url(series: str, region: str, start_ms: int) -> str:
    f = SERIES[series]
    return f"{BASE_URL}/{f}/{region}/{f}_{region}_quarterhour_{start_ms}.json"


def _json(payload: bytes, what: str) -> Any:
    try:
        return json.loads(payload)
    except ValueError as e:
        raise SmardError(f"{what}: not JSON ({payload[:80]!r})") from e


def parse_index(payload: bytes) -> list[int]:
    """Week start times (UTC ms), oldest first."""
    data = _json(payload, "index")
    ts = data.get("timestamps") if isinstance(data, dict) else None
    if not isinstance(ts, list) or not ts or not all(isinstance(t, int) for t in ts):
        raise SmardError("index: no list of integer 'timestamps'")
    if any(b <= a for a, b in zip(ts, ts[1:], strict=False)):
        raise SmardError("index: timestamps are not increasing")
    return ts


def parse_week(payload: bytes, start_ms: int) -> list[tuple[int, float | None]]:
    """(time in UTC ms, MWh per quarter hour or None) for every step of the week."""
    what = f"week {start_ms}"
    data = _json(payload, what)
    rows = data.get("series") if isinstance(data, dict) else None
    if not isinstance(rows, list) or len(rows) not in WEEK_STEPS:
        raise SmardError(f"{what}: expected 'series' with {sorted(WEEK_STEPS)} steps")
    out: list[tuple[int, float | None]] = []
    for row in rows:
        if not (isinstance(row, list) and len(row) == 2 and isinstance(row[0], int)):
            raise SmardError(f"{what}: malformed row {row!r}")
        t, v = row
        if v is not None:
            if not isinstance(v, int | float) or isinstance(v, bool) or v < 0:
                raise SmardError(f"{what}: invalid value {v!r} at {t}")
            v = float(v)
        out.append((t, v))
    if out[0][0] != start_ms:
        raise SmardError(f"{what}: first step is {out[0][0]}, not the week start")
    if any(b[0] - a[0] != STEP_MS for a, b in zip(out, out[1:], strict=False)):
        raise SmardError(f"{what}: steps are not 15 minutes apart")
    return out


# ---------------------------------------------------------------- http


class Client:
    """GET with a pause between requests and retries with exponential backoff."""

    def __init__(
        self,
        session: requests.Session | None = None,
        pause_s: float = PAUSE_S,
        retries: int = RETRIES,
        backoff_s: float = BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self.pause_s, self.retries, self.backoff_s = pause_s, retries, backoff_s
        self.sleep, self.clock = sleep, clock
        self._last: float | None = None
        self.requests = 0

    def _wait(self) -> None:
        if self._last is not None:
            left = self.pause_s - (self.clock() - self._last)
            if left > 0:
                self.sleep(left)
        self._last = self.clock()

    def get(self, url: str) -> bytes:
        delay = self.backoff_s
        for attempt in range(1, self.retries + 1):
            self._wait()
            self.requests += 1
            try:
                r = self.session.get(url, timeout=TIMEOUT_S)
            except (requests.ConnectionError, requests.Timeout) as e:
                problem = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    return r.content
                if r.status_code not in RETRY_STATUS:
                    raise SmardError(f"GET {url}: HTTP {r.status_code}")
                problem = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            if attempt == self.retries:
                raise SmardError(f"GET {url}: {problem}, gave up after {attempt} attempts")
            log.warning("GET %s: %s; retry %d/%d in %.0f s", url, problem, attempt, self.retries - 1, delay)
            self.sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")


# ---------------------------------------------------------------- raw store


def stamp(t: datetime) -> str:
    return t.astimezone(UTC).strftime(STAMP)


def parse_stamp(s: str) -> datetime:
    return datetime.strptime(s, STAMP).replace(tzinfo=UTC)


@dataclass(frozen=True)
class StoredWeek:
    series: str
    region: str
    start_ms: int
    downloaded: datetime
    path: Path


class RawStore:
    """Append-only store of SMARD responses."""

    def __init__(self, root: Path | str = RAW_DIR):
        self.root = Path(root)

    def dir(self, series: str, region: str) -> Path:
        return self.root / series / region

    def save(self, series: str, region: str, name: str, payload: bytes, downloaded: datetime) -> Path:
        path = self.dir(series, region) / f"{name}_{stamp(downloaded)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as f:  # never overwrite a stored response
            f.write(payload)
        return path

    def weeks(self, series: str | None = None, region: str | None = None) -> list[StoredWeek]:
        out = []
        for path in sorted(self.root.glob(f"{series or '*'}/{region or '*'}/week_*.json")):
            m = WEEK_FILE.match(path.name)
            if m:
                out.append(StoredWeek(path.parent.parent.name, path.parent.name, int(m["start"]), parse_stamp(m["downloaded"]), path))
        return out


# ---------------------------------------------------------------- sync


@dataclass
class SyncReport:
    downloaded: list[Path] = field(default_factory=list)
    skipped: int = 0


def weeks_in_range(index: list[int], start: datetime, end: datetime) -> list[tuple[int, int]]:
    """(start, end) in UTC ms of the indexed weeks that overlap [start, end)."""
    start_ms, end_ms = _ms(start), _ms(end)
    ends = index[1:] + [index[-1] + WEEK_MS]
    return [(w, e) for w, e in zip(index, ends, strict=True) if e > start_ms and w < end_ms]


def needs_download(week_end_ms: int, stored: bool, now: datetime, refresh_days: float, refresh_all: bool = False) -> bool:
    """A week is downloaded if no copy is stored, or if it ended less than refresh_days ago."""
    return refresh_all or not stored or week_end_ms > _ms(now - timedelta(days=refresh_days))


def _ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def sync(
    client: Client,
    store: RawStore,
    series: Iterable[str],
    regions: Iterable[str],
    start: datetime,
    end: datetime | None = None,
    refresh_days: float = 14,
    refresh_all: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> SyncReport:
    """Download the index and the weeks that need it, for every series and region."""
    report = SyncReport()
    regions = list(regions)
    for s in series:
        for region in regions:
            check_series_region(s, region)
            t = now()
            payload = client.get(index_url(s, region))
            index = parse_index(payload)
            store.save(s, region, "index", payload, t)
            stored = {w.start_ms for w in store.weeks(s, region)}
            weeks = weeks_in_range(index, start, end or t)
            todo = [w for w, e in weeks if needs_download(e, w in stored, t, refresh_days, refresh_all)]
            report.skipped += len(weeks) - len(todo)
            log.info("%s %s: %d weeks to download", s, region, len(todo))
            for i, w in enumerate(todo, start=1):
                t = now()
                payload = client.get(week_url(s, region, w))
                parse_week(payload, w)  # refuse to store anything malformed
                report.downloaded.append(store.save(s, region, f"week_{w}", payload, t))
                if i % 25 == 0:
                    log.info("%s %s: %d/%d weeks", s, region, i, len(todo))
    return report


# ---------------------------------------------------------------- load


COLUMNS = ["series", "region", "time_utc", "mwh", "mw", "downloaded_utc"]


def load(
    root: Path | str = RAW_DIR,
    series: Iterable[str] | None = None,
    regions: Iterable[str] | None = None,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """One row per series, region and 15-min step that has a value.

    The value comes from the latest download (up to as_of, if given) that has one.
    A step that no download has a value for is left out.
    """
    store = RawStore(root)
    want_series = set(series) if series is not None else None
    want_regions = set(regions) if regions is not None else None
    frames = []
    for w in store.weeks():
        if want_series is not None and w.series not in want_series:
            continue
        if want_regions is not None and w.region not in want_regions:
            continue
        if as_of is not None and w.downloaded > as_of:
            continue
        rows = [(t, v) for t, v in parse_week(w.path.read_bytes(), w.start_ms) if v is not None]
        if rows:
            df = pd.DataFrame(rows, columns=["t_ms", "mwh"])
            frames.append(df.assign(series=w.series, region=w.region, downloaded_utc=w.downloaded))
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("downloaded_utc", kind="stable").drop_duplicates(["series", "region", "t_ms"], keep="last")
    df["time_utc"] = pd.to_datetime(df["t_ms"], unit="ms", utc=True)
    df["mw"] = df["mwh"] * MWH_PER_QUARTER_HOUR_TO_MW
    return df.sort_values(["series", "region", "time_utc"]).reset_index(drop=True)[COLUMNS]


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Per series, region and year (UTC): first and last value, values present, steps missing in between."""
    rows = []
    for (s, region, year), g in df.groupby(["series", "region", df["time_utc"].dt.year]):
        first, last = g["time_utc"].min(), g["time_utc"].max()
        expected = int((last - first) / pd.Timedelta(minutes=15)) + 1
        rows.append({"series": s, "region": region, "year": int(year), "first": first, "last": last,
                     "values": len(g), "missing": expected - len(g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main


def _date(s: str) -> datetime:
    """ISO date or time; without a time zone it is taken as UTC."""
    t = datetime.fromisoformat(s)
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sync", help="download new and recent weeks")
    s.add_argument("--start", type=_date, required=True, help="first day to cover, e.g. 2024-01-01 (UTC)")
    s.add_argument("--end", type=_date, default=None, help="end, exclusive (default: now)")
    s.add_argument("--series", nargs="+", choices=sorted(SERIES), default=list(DEFAULT_SERIES))
    s.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    s.add_argument("--refresh-days", type=float, default=14, help="download weeks that ended less than this many days ago again")
    s.add_argument("--refresh-all", action="store_true", help="download every week in the range again (revision check)")
    s.add_argument("--pause", type=float, default=PAUSE_S, help="seconds between requests")
    sub.add_parser("coverage", help="values per series, region and year in the raw store")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command == "sync":
        client = Client(pause_s=args.pause)
        t = time.monotonic()
        report = sync(client, RawStore(args.raw), args.series, args.regions, args.start, args.end,
                      args.refresh_days, args.refresh_all)
        log.info("done: %d files downloaded, %d stored weeks skipped, %d requests in %.0f s",
                 len(report.downloaded), report.skipped, client.requests, time.monotonic() - t)
    else:
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(coverage(load(args.raw)).to_string(index=False))


if __name__ == "__main__":
    main()
