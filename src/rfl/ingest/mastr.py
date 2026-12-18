"""Installed solar and wind capacity per control area from the Marktstammdatenregister (docs/plan.md 3.2).

The Marktstammdatenregister (MaStR) is Germany's official register of generating units. Its
daily bulk export (Gesamtdatenexport, about 3.3 GB of zipped UTF-16 XML) lists every unit with
its net nominal capacity, commissioning, registration and shutdown dates. Licence: Datenlizenz
Deutschland - Namensnennung - Version 2.0, credit "Marktstammdatenregister, (c) Bundesnetzagentur"
(docs/terms.md). Only totals per control area derived from it are published, never units.

Control area of a unit, first that applies:
  1. its location's grid connection points (Netzanschlusspunkte: RegelzoneNetzanschlusspunkt);
     with several, the zone of the point with the largest capacity;
  2. the unit's own VorlaeufigeRegelzonenDerEinheit, if it names exactly one zone;
  3. the zone that holds most of the mapped capacity in the unit's municipality.
Capacity that none of these assign is reported, not guessed.

Checked 2026-12-16 on the export of that day: 6.8 million units; 87 % of solar capacity gets
its zone from a connection point, 10 % from the unit, 2 % from the municipality; 0.02 GW of
offshore wind none. VorlaeufigeRegelzonenDerEinheit (spelled so in the XML, "Vorlauefige" in
the documentation) is filled for few units so far.

Steps:
    python -m rfl.ingest.mastr download            # today's export to data/raw/mastr/
    python -m rfl.ingest.mastr extract             # units and zones to data/standard/mastr/<date>/
    python -m rfl.ingest.capacity build            # the daily capacity series
"""

from __future__ import annotations

import argparse
import io
import logging
import re
import time
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import IO, Any
from xml.etree import ElementTree as ET

import pandas as pd
import requests

log = logging.getLogger(__name__)

PAGE_URL = "https://www.marktstammdatenregister.de/MaStR/Datendownload"
USER_AGENT = "rfl-mastr-client/0.1"
RAW_DIR = Path("data/raw/mastr")
OUT_DIR = Path("data/standard/mastr")
EXPORT_FILE = re.compile(r"^Gesamtdatenexport_(?P<date>\d{8})_(?P<version>[\d.]+)\.zip$")

ZONES = {"1000001": "50Hertz", "1000010": "Amprion", "1001564": "TenneT", "1001572": "TransnetBW"}
WIND_ONSHORE, WIND_OFFSHORE = "888", "889"  # WindAnLandOderAufSee
STATUS = {"31": "planned", "35": "operating", "37": "paused", "38": "decommissioned"}  # EinheitBetriebsstatus

UNIT_FIELDS = {
    "EinheitMastrNummer": "unit",
    "LokationMaStRNummer": "location",
    "VorlaeufigeRegelzonenDerEinheit": "zone_unit",
    "Nettonennleistung": "net_kw",
    "Bruttoleistung": "gross_kw",
    "Inbetriebnahmedatum": "commissioned",
    "Registrierungsdatum": "registered",
    "DatumEndgueltigeStilllegung": "decommissioned",
    "EinheitBetriebsstatus": "status",
    "EinheitSystemstatus": "system_status",
    "Gemeindeschluessel": "municipality",
    "WindAnLandOderAufSee": "wind_site",
    "Breitengrad": "lat",
    "Laengengrad": "lon",
}
DATE_COLUMNS = ["commissioned", "registered", "decommissioned"]


# ---------------------------------------------------------------- download


def latest_export_url(session: requests.Session) -> str:
    """The URL of today's full export, read from the download page."""
    html = session.get(PAGE_URL, timeout=60).text
    m = re.search(r'href="(https://download\.marktstammdatenregister\.de/Gesamtdatenexport_\d{8}_[\d.]+\.zip)"', html)
    if not m:
        raise RuntimeError(f"no export link on {PAGE_URL}")
    return m.group(1)


def download(url: str, raw_dir: Path = RAW_DIR, session: requests.Session | None = None, tries: int = 6,
             sleep: Callable[[float], None] = time.sleep) -> Path:
    """Download an export, resuming after a dropped connection; returns the zip's path."""
    session = session or requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    dest = raw_dir / url.rsplit("/", 1)[1]
    if dest.exists():
        return dest
    part = dest.with_suffix(".zip.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            with session.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=120) as r:
                if r.status_code == 416:  # nothing left to fetch
                    break
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0  # the server ignored the range: start again
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except (requests.ConnectionError, requests.Timeout) as e:
            log.warning("download attempt %d failed (%s); resuming in 30 s", attempt, e)
            sleep(30)
    else:
        raise RuntimeError(f"download of {url} failed after {tries} attempts")
    zipfile.ZipFile(part).close()  # refuse a truncated file
    part.rename(dest)
    return dest


def exports(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Downloaded exports, oldest first."""
    return sorted(p for p in raw_dir.glob("Gesamtdatenexport_*.zip") if EXPORT_FILE.match(p.name))


def export_date(path: Path) -> date:
    m = EXPORT_FILE.match(path.name)
    if not m:
        raise ValueError(f"not an export file name: {path.name}")
    return datetime.strptime(m["date"], "%Y%m%d").date()


# ---------------------------------------------------------------- parsing


def records(stream: IO[Any], tag: str) -> Iterator[dict[str, str | None]]:
    """Each <tag> element of an export XML file as {child tag: text}."""
    for _, el in ET.iterparse(stream, events=("end",)):
        if el.tag == tag:
            yield {c.tag: c.text for c in el}
            el.clear()


def _open(z: zipfile.ZipFile, name: str) -> io.TextIOWrapper:
    return io.TextIOWrapper(z.open(name), encoding="utf-16")


def parse_units(stream: Any, tag: str, technology: str | None) -> pd.DataFrame:
    """Units of one file: the columns of UNIT_FIELDS plus 'technology'.

    technology None means wind: onshore or offshore from WindAnLandOderAufSee.
    """
    rows = [{v: r.get(k) for k, v in UNIT_FIELDS.items()} for r in records(stream, tag)]
    df = pd.DataFrame(rows, columns=list(UNIT_FIELDS.values()))
    if technology is None:
        df["technology"] = df["wind_site"].map({WIND_ONSHORE: "wind_onshore", WIND_OFFSHORE: "wind_offshore"})
    else:
        df["technology"] = technology
    for c in ("net_kw", "gross_kw", "lat", "lon"):
        df[c] = pd.to_numeric(df[c])
    for c in DATE_COLUMNS:
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d")
    df["status"] = df["status"].map(STATUS)
    return df.drop(columns="wind_site")


def parse_connection_points(stream: Any) -> pd.DataFrame:
    """location, zone and capacity (kW) of each grid connection point with a known zone."""
    rows = [(r.get("LokationMaStRNummer"), ZONES.get(r.get("RegelzoneNetzanschlusspunkt") or ""), r.get("Nettoengpassleistung"))
            for r in records(stream, "Netzanschlusspunkt")]
    df = pd.DataFrame(rows, columns=["location", "zone", "kw"])
    df["kw"] = pd.to_numeric(df["kw"])
    return df.dropna(subset=["location", "zone"])


def _parse_member(zip_path: str, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z, _open(z, name) as f:
        if name.startswith("EinheitenSolar"):
            return parse_units(f, "EinheitSolar", "solar")
        if name.startswith("EinheitenWind"):
            return parse_units(f, "EinheitWind", None)
        if name.startswith("Netzanschlusspunkte"):
            return parse_connection_points(f)
    raise ValueError(name)


# ---------------------------------------------------------------- zones


def zone_by_location(points: pd.DataFrame) -> pd.Series:
    """Zone per location: that of its connection point with the largest capacity."""
    p = points.sort_values("kw", ascending=False, na_position="last", kind="stable")
    return p.drop_duplicates("location").set_index("location")["zone"]


def single_zone(value: object) -> str | None:
    """The zone named by VorlaeufigeRegelzonenDerEinheit, if it names exactly one."""
    if not isinstance(value, str) or not value:
        return None
    codes = set(value.split())
    return ZONES.get(codes.pop()) if len(codes) == 1 else None


def assign_zones(units: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Adds 'zone' and 'zone_source' (connection_point, unit, municipality, or None) to units."""
    out = units.copy()
    by_location = zone_by_location(points)
    out["zone"] = out["location"].map(by_location)
    out["zone_source"] = pd.Series(None, index=out.index, dtype=object)
    out.loc[out["zone"].notna(), "zone_source"] = "connection_point"
    own = out["zone_unit"].map(single_zone)
    fill = out["zone"].isna() & own.notna()
    out.loc[fill, "zone"] = own[fill]
    out.loc[fill, "zone_source"] = "unit"
    mapped = out[out["zone"].notna() & out["municipality"].notna()]
    shares = mapped.groupby(["municipality", "zone"])["net_kw"].sum().reset_index()
    by_municipality = shares.sort_values("net_kw", ascending=False, kind="stable").drop_duplicates("municipality").set_index("municipality")["zone"]
    fill = out["zone"].isna()
    guess = out.loc[fill, "municipality"].map(by_municipality)
    out.loc[guess.index, "zone"] = guess
    out.loc[guess.index[guess.notna()], "zone_source"] = "municipality"
    return out


# ---------------------------------------------------------------- extract


def extract(zip_path: Path, out_dir: Path = OUT_DIR, workers: int = 8, reparse: bool = False) -> Path:
    """Parse the solar, wind and connection point files; write units.parquet with zones.

    The parsed files (units_parsed.parquet, connection_points.parquet) are kept, so the
    zones can be assigned again without parsing the XML again.
    """
    d = out_dir / f"{export_date(zip_path):%Y%m%d}"
    parsed, cp = d / "units_parsed.parquet", d / "connection_points.parquet"
    if reparse or not (parsed.exists() and cp.exists()):
        with zipfile.ZipFile(zip_path) as z:
            names = [n for n in z.namelist() if n.startswith(("EinheitenSolar", "EinheitenWind", "Netzanschlusspunkte"))]
        t = time.monotonic()
        units: list[pd.DataFrame] = []
        points: list[pd.DataFrame] = []
        with ProcessPoolExecutor(workers) as pool:
            for name, df in zip(names, pool.map(_parse_member, [str(zip_path)] * len(names), names), strict=True):
                (points if name.startswith("Netzanschlusspunkte") else units).append(df)
        log.info("parsed %d files in %.0f s", len(names), time.monotonic() - t)
        d.mkdir(parents=True, exist_ok=True)
        pd.concat(units, ignore_index=True).to_parquet(parsed, index=False)
        pd.concat(points, ignore_index=True).to_parquet(cp, index=False)
    dest = d / "units.parquet"
    assign_zones(pd.read_parquet(parsed), pd.read_parquet(cp)).to_parquet(dest, index=False)
    return dest


def load_units(out_dir: Path = OUT_DIR, export: str | None = None) -> pd.DataFrame:
    """Units of an extracted export (default: the latest)."""
    dirs = sorted(p for p in out_dir.glob("*") if (p / "units.parquet").exists())
    if not dirs:
        raise FileNotFoundError(f"no extracted export in {out_dir}")
    d = out_dir / export if export else dirs[-1]
    return pd.read_parquet(d / "units.parquet")


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="download today's export")
    d.add_argument("--url", default=None, help="an export URL (default: the latest, from the download page)")
    e = sub.add_parser("extract", help="parse an export into units.parquet")
    e.add_argument("--zip", type=Path, default=None, help="default: the latest download")
    e.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command == "download":
        s = requests.Session()
        s.headers["User-Agent"] = USER_AGENT
        url = args.url or latest_export_url(s)
        log.info("downloading %s", url)
        log.info("saved %s", download(url, session=s))
    else:
        zip_path = args.zip or exports()[-1]
        log.info("wrote %s", extract(zip_path, workers=args.workers))


if __name__ == "__main__":
    main()
