"""One command: download what is new, then rebuild data/benchmark from it (docs/plan.md phase 1).

Steps, in order; the first that fails stops the run:

1. smard      generation: new weeks, and the weeks of the last 14 days again (revisions)
2. openmeteo  weather: months without a final copy; then previous_day3 for any hours that
              previous_day2 lacks
3. mastr      capacity: today's Marktstammdatenregister export if the latest is older than
              --mastr-max-age days (3.3 GB, about 12 minutes), extracted if not yet; then the
              daily capacity series, always (it runs to today)
4. build      the checks, then data/benchmark

Every step skips what is already stored, so from nothing it downloads everything (the weather
alone is about 6,500 calls, over 2 hours under the hourly budget) and on later runs only what
changed. If Open-Meteo's daily budget runs out, the run stops before the build: run it again
later and it carries on. --offline skips every download and rebuilds from what is stored.

Old Marktstammdatenregister exports are not deleted (3.3 GB each, plus about 0.5 GB extracted).

Usage:
    python -m rfl.rebuild
    python -m rfl.rebuild --offline --end 2026-11-30
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import requests

from rfl import areas, build
from rfl.ingest import capacity, mastr, openmeteo, smard
from rfl.ingest.common import Client

log = logging.getLogger(__name__)

SMARD_START = datetime(2023, 12, 1, tzinfo=UTC)  # a month before the first weather, for context
WEATHER_START = date(2024, 1, 1)
MASTR_MAX_AGE_DAYS = 7  # a week-old export undercounts capacity by about 0.3 % more (docs/plan.md 3.2)


class RebuildError(RuntimeError):
    """A step failed or could not finish; the message says what to do."""


@dataclass
class Step:
    name: str
    seconds: float
    summary: str


@dataclass
class Options:
    offline: bool = False
    end: date | None = None
    mastr_max_age_days: int = MASTR_MAX_AGE_DAYS
    today: date | None = None  # for tests


# ---------------------------------------------------------------- steps


def step_smard(opts: Options) -> str:
    if opts.offline:
        return "offline: skipped"
    client = Client(smard.USER_AGENT, pause_s=smard.PAUSE_S)
    report = smard.sync(client, smard.RawStore(), smard.DEFAULT_SERIES, smard.REGIONS, SMARD_START)
    return f"{len(report.downloaded)} files downloaded, {report.skipped} stored weeks skipped, {client.requests} requests"


def step_openmeteo(opts: Options) -> str:
    if opts.offline:
        return "offline: skipped"
    today = opts.today or datetime.now(UTC).date()
    client = Client(openmeteo.USER_AGENT, pause_s=openmeteo.PAUSE_S)
    report = openmeteo.sync(client, openmeteo.RawStore(), areas.all_points(), WEATHER_START, today + timedelta(days=openmeteo.MAX_AHEAD_DAYS))
    if report.stopped:
        raise RebuildError(f"Open-Meteo stopped after {len(report.downloaded)} files: {report.stopped}. Run again later to carry on.")
    missing = openmeteo.missing_days(openmeteo.load(use_fallback=False))
    fill = openmeteo.fill(client, openmeteo.RawStore(offset=openmeteo.FALLBACK), missing)
    if fill.stopped:
        raise RebuildError(f"Open-Meteo stopped while filling gaps: {fill.stopped}. Run again later to carry on.")
    return (f"{len(report.downloaded)} files ({report.calls:.0f} calls), {report.skipped} final months skipped; "
            f"{openmeteo.FALLBACK} for {len(missing)} points with gaps: {len(fill.downloaded)} files downloaded, {fill.skipped} already stored")


def step_mastr(opts: Options) -> str:
    today = opts.today or datetime.now(UTC).date()
    zips = mastr.exports()
    age = (today - mastr.export_date(zips[-1])).days if zips else None
    notes = []
    if not opts.offline and (age is None or age > opts.mastr_max_age_days):
        s = requests.Session()
        s.headers["User-Agent"] = mastr.USER_AGENT
        url = mastr.latest_export_url(s)
        log.info("downloading %s", url)
        zips.append(mastr.download(url, session=s))
        notes.append(f"downloaded {zips[-1].name}")
    elif zips:
        notes.append(f"kept {zips[-1].name} ({age} days old)")
    if not zips:
        raise RebuildError("no Marktstammdatenregister export stored, and --offline forbids downloading one")
    latest = zips[-1]
    units = mastr.OUT_DIR / f"{mastr.export_date(latest):%Y%m%d}" / "units.parquet"
    if not units.exists():
        mastr.extract(latest)
        notes.append("extracted")
    capacity.build(export=units.parent.name)
    notes.append("daily capacity rebuilt")
    return "; ".join(notes)


def step_build(opts: Options) -> str:
    try:
        meta = build.build(end=opts.end)
    except build.BuildError as e:
        raise RebuildError(str(e)) from e
    scored = sum(v["scored"] for splits in meta["counts"].values() for v in splits.values())
    return (f"{meta['range']['first_day']} to {meta['range']['last_day']}; {len(meta['sites'])} sites, "
            f"{scored} scored forecasts, {len(meta['checks'])} check warnings")


STEPS: list[tuple[str, Callable[[Options], str]]] = [
    ("smard", step_smard), ("openmeteo", step_openmeteo), ("mastr", step_mastr), ("build", step_build),
]


def run(opts: Options) -> list[Step]:
    """Every step in order; raises RebuildError at the first that fails."""
    done = []
    for name, fn in STEPS:
        log.info("%s ...", name)
        t = time.monotonic()
        try:
            summary = fn(opts)
        except RebuildError:
            raise
        except Exception as e:  # any other failure: say which step, keep the cause
            raise RebuildError(f"step {name} failed: {type(e).__name__}: {e}") from e
        done.append(Step(name, time.monotonic() - t, summary))
        log.info("%s done in %.0f s: %s", name, done[-1].seconds, summary)
    return done


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offline", action="store_true", help="no downloads: rebuild from what is stored")
    p.add_argument("--end", type=date.fromisoformat, default=None, help="last delivery day, inclusive (default: the last complete day)")
    p.add_argument("--mastr-max-age", type=int, default=MASTR_MAX_AGE_DAYS, help="days before a new capacity export is downloaded")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        steps = run(Options(offline=args.offline, end=args.end, mastr_max_age_days=args.mastr_max_age))
    except RebuildError as e:
        log.error("rebuild stopped: %s", e)
        return 1
    print("\n".join(f"{s.name:10s} {s.seconds:6.0f} s  {s.summary}" for s in steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
