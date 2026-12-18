"""Installed capacity per German control area from SMARD, once a year: the cross-check (docs/plan.md 3.2).

SMARD publishes the installed capacity (net nominal capacity, MW) of each technology and
control area once a year, for 1 January 00:00 Europe/Berlin. The TSOs deliver it to the
ENTSO-E transparency platform (Art. 14(1)(a) of Regulation (EU) 543/2013) at least one
week before the year starts; values for renewables may be updated in August. Since 2025
the TSOs take them from the Marktstammdatenregister. Filters: 188 solar, 186 onshore
wind, 4076 offshore wind; resolution "year". Licence: CC BY 4.0, credit
"Bundesnetzagentur | SMARD.de" (docs/terms.md).

Checked 2026-12-15: as a normaliser these yearly values are too coarse and too noisy (a
growth rule built on them jumped by up to 19 % at New Year). The capacity series comes from
the Marktstammdatenregister (rfl.ingest.capacity); these values only check it.

Raw store, append only, one file per response, exactly as received:

    data/raw/smard_capacity/<series>/<region>/index_<downloaded>.json
    data/raw/smard_capacity/<series>/<region>/year_<1 January, UTC ms>_<downloaded>.json

A year is downloaded if no copy is stored, and the latest --refresh years in the index
are downloaded again on every sync (new values and the August update).

Usage:
    python -m rfl.ingest.smard_capacity sync
    python -m rfl.ingest.smard_capacity show
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from rfl.ingest.common import Client, parse_stamp, stamp
from rfl.ingest.smard import BASE_URL, PAUSE_S, REGIONS, REGIONS_BY_SERIES, USER_AGENT, SmardError, parse_index

log = logging.getLogger(__name__)

FILTERS = {"solar": 188, "wind_onshore": 186, "wind_offshore": 4076}
BERLIN = ZoneInfo("Europe/Berlin")
START_YEAR = 2020  # earliest year downloaded by default
REFRESH = 2  # the latest years in the index, downloaded on every sync

RAW_DIR = Path("data/raw/smard_capacity")
YEAR_FILE = re.compile(r"^year_(?P<start>\d+)_(?P<downloaded>\d{8}T\d{6}Z)\.json$")


# ---------------------------------------------------------------- urls and parsing


def index_url(series: str, region: str) -> str:
    f = FILTERS[series]
    return f"{BASE_URL}/{f}/{region}/index_year.json"


def year_url(series: str, region: str, start_ms: int) -> str:
    f = FILTERS[series]
    return f"{BASE_URL}/{f}/{region}/{f}_{region}_year_{start_ms}.json"


def year_of(start_ms: int) -> int:
    """The year that starts at start_ms (1 January 00:00 Berlin); anything else is an error."""
    t = datetime.fromtimestamp(start_ms / 1000, BERLIN)
    if (t.month, t.day, t.hour, t.minute, t.second) != (1, 1, 0, 0, 0):
        raise SmardError(f"{start_ms} is not 1 January 00:00 Europe/Berlin ({t.isoformat()})")
    return t.year


def parse_year(payload: bytes, start_ms: int) -> float | None:
    """The capacity in MW for the year starting at start_ms, or None if not published."""
    what = f"year {start_ms}"
    try:
        data: Any = json.loads(payload)
    except ValueError as e:
        raise SmardError(f"{what}: not JSON ({payload[:80]!r})") from e
    rows = data.get("series") if isinstance(data, dict) else None
    if not (isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], list) and len(rows[0]) == 2):
        raise SmardError(f"{what}: expected 'series' with one [time, value] row")
    t, v = rows[0]
    if t != start_ms:
        raise SmardError(f"{what}: row time is {t}, not the year start")
    if v is None:
        return None
    if not isinstance(v, int | float) or isinstance(v, bool) or v <= 0:
        raise SmardError(f"{what}: invalid capacity {v!r}")
    return float(v)


# ---------------------------------------------------------------- raw store


@dataclass(frozen=True)
class StoredYear:
    series: str
    region: str
    start_ms: int
    downloaded: datetime
    path: Path


class RawStore:
    """Append-only store of SMARD capacity responses."""

    def __init__(self, root: Path | str = RAW_DIR):
        self.root = Path(root)

    def save(self, series: str, region: str, name: str, payload: bytes, downloaded: datetime) -> Path:
        path = self.root / series / region / f"{name}_{stamp(downloaded)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "xb") as f:  # never overwrite a stored response
            f.write(payload)
        return path

    def years(self, series: str | None = None, region: str | None = None) -> list[StoredYear]:
        out = []
        for path in sorted(self.root.glob(f"{series or '*'}/{region or '*'}/year_*.json")):
            m = YEAR_FILE.match(path.name)
            if m:
                out.append(StoredYear(path.parent.parent.name, path.parent.name, int(m["start"]), parse_stamp(m["downloaded"]), path))
        return out


# ---------------------------------------------------------------- sync


@dataclass
class SyncReport:
    downloaded: list[Path] = field(default_factory=list)
    skipped: int = 0


def sync(
    client: Client,
    store: RawStore,
    series: Iterable[str],
    regions: Iterable[str],
    start_year: int = START_YEAR,
    refresh: int = REFRESH,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> SyncReport:
    """Download the index and the years that need it, for every series and region it is published for."""
    report = SyncReport()
    regions = list(regions)
    for s in series:
        if s not in FILTERS:
            raise ValueError(f"unknown series {s!r}; known: {sorted(FILTERS)}")
        for region in regions:
            if region not in REGIONS_BY_SERIES[s]:
                continue  # offshore only for 50Hertz and TenneT
            t = now()
            payload = client.get(index_url(s, region))
            index = [ms for ms in parse_index(payload) if year_of(ms) >= start_year]
            store.save(s, region, "index", payload, t)
            stored = {y.start_ms for y in store.years(s, region)}
            latest = set(index[-refresh:]) if refresh > 0 else set()
            todo = [ms for ms in index if ms not in stored or ms in latest]
            report.skipped += len(index) - len(todo)
            for ms in todo:
                t = now()
                payload = client.get(year_url(s, region, ms))
                parse_year(payload, ms)  # refuse to store anything malformed
                report.downloaded.append(store.save(s, region, f"year_{ms}", payload, t))
            log.info("%s %s: %d years downloaded", s, region, len(todo))
    return report


# ---------------------------------------------------------------- load


COLUMNS = ["series", "region", "year", "start_utc", "mw", "downloaded_utc"]


def load(root: Path | str = RAW_DIR, as_of: datetime | None = None) -> pd.DataFrame:
    """One row per series, region and year that has a value.

    The value comes from the latest download (up to as_of, if given) that has one.
    """
    rows = []
    for y in RawStore(root).years():
        if as_of is not None and y.downloaded > as_of:
            continue
        mw = parse_year(y.path.read_bytes(), y.start_ms)
        if mw is not None:
            rows.append((y.series, y.region, year_of(y.start_ms), pd.Timestamp(y.start_ms, unit="ms", tz=UTC), mw, y.downloaded))
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.sort_values("downloaded_utc", kind="stable").drop_duplicates(["series", "region", "year"], keep="last")
    return df.sort_values(["series", "region", "year"]).reset_index(drop=True)


def summary(table: pd.DataFrame) -> pd.DataFrame:
    """Capacity per year (columns) for each series and region (rows), in MW."""
    return table.pivot_table(index=["series", "region"], columns="year", values="mw")


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sync", help="download new and recent years")
    s.add_argument("--start-year", type=int, default=START_YEAR)
    s.add_argument("--series", nargs="+", choices=sorted(FILTERS), default=sorted(FILTERS))
    s.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    s.add_argument("--refresh", type=int, default=REFRESH, help="download the latest this many years again")
    s.add_argument("--pause", type=float, default=PAUSE_S, help="seconds between requests")
    sub.add_parser("show", help="yearly values in the raw store")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command == "sync":
        client = Client(USER_AGENT, pause_s=args.pause)
        report = sync(client, RawStore(args.raw), args.series, args.regions, args.start_year, args.refresh)
        log.info("done: %d files downloaded, %d stored years skipped, %d requests",
                 len(report.downloaded), report.skipped, client.requests)
        return
    with pd.option_context("display.width", 200, "display.float_format", "{:,.0f}".format):
        print(summary(load(args.raw)).to_string())


if __name__ == "__main__":
    main()
