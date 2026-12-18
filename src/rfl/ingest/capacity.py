"""Installed capacity per control area and day, from the Marktstammdatenregister (docs/plan.md 3.2).

Rule (chosen 2026-12-16): a unit counts towards day d (Europe/Berlin) if it was commissioned
on or before d, was not shut down for good on or before d, and was registered at least
LAG_DAYS days before d. Planned units never count; temporarily stopped units do (as in
SMARD's definition of installed capacity).

The registration condition makes the series what was known at the time. A forecast issued
at 09:00 on day D for day D+1 uses registrations up to D-1, which the export dated D holds.
Registration dates in a later export reproduce what an earlier one showed (apart from later
edits and deletions), so the backtest and the live job compute the same numbers.

Checked 2026-12-16 against the full register: capacity as known with this rule is 1.8 %
lower for solar (0.6-3.2 %) and 0.3 % lower for onshore wind than with today's knowledge,
and the difference changes slowly. Against SMARD's yearly values (rfl.ingest.smard_capacity)
most 1 January values from 2022 on agree within 3 %. Before 2022 the rule undercounts badly:
the register opened in 2019 and existing units had until 31 January 2021 to be registered,
so the series starts in 2023.

Usage:
    python -m rfl.ingest.capacity build              # from the latest extracted export
    python -m rfl.ingest.capacity show --at 2025-07-01
    python -m rfl.ingest.capacity compare            # against SMARD's yearly values
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from rfl.ingest import mastr, smard_capacity

LAG_DAYS = 2
TECHNOLOGIES = ("solar", "wind_onshore", "wind_offshore")
ZONES = tuple(mastr.ZONES.values())
START = date(2023, 1, 1)  # before 2022 the register was still being filled: existing units had until 31 January 2021
COLUMNS = ["day", "technology", "zone", "mw"]


def counts_from(units: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.Series:
    """First day each unit counts: commissioning, or registration + lag_days if later."""
    return np.maximum(units["commissioned"], units["registered"] + pd.Timedelta(days=lag_days))


def daily(units: pd.DataFrame, start: date = START, end: date | None = None, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    """Capacity in MW per day, technology and zone (long table, COLUMNS).

    units: mastr.load_units() or the same columns. Units without a zone are left out.
    """
    end = end or date.today()
    days = pd.date_range(start, end, freq="D")
    u = units[(units["status"] != "planned") & units["commissioned"].notna() & units["zone"].notna()
              & units["technology"].isin(TECHNOLOGIES)]
    on, off = counts_from(u, lag_days), u["decommissioned"]
    live = off.isna() | (off > on)  # a unit shut down before it counts never counts
    u, on, off = u[live], on[live], off[live]
    frames = []
    for (tech, zone), g in u.groupby(["technology", "zone"]):
        added = pd.Series(g["net_kw"].to_numpy(), index=on[g.index].to_numpy()).groupby(level=0).sum()
        gone = off[g.index].dropna()
        removed = pd.Series(g.loc[gone.index, "net_kw"].to_numpy(), index=gone.to_numpy(), dtype=float).groupby(level=0).sum()
        delta = added.sub(removed, fill_value=0.0).sort_index()
        level = delta.cumsum()
        mw = level.reindex(level.index.union(days)).ffill().reindex(days).fillna(0.0) / 1000.0
        frames.append(pd.DataFrame({"day": days, "technology": tech, "zone": zone, "mw": mw.to_numpy()}))
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def path(out_dir: Path = mastr.OUT_DIR, export: str | None = None) -> Path:
    # an extracted export, or only its daily capacity (as in the replay's ClearML dataset)
    dirs = sorted(p for p in out_dir.glob("*") if (p / "units.parquet").exists() or (p / "capacity_daily.parquet").exists())
    if not dirs:
        raise FileNotFoundError(f"no extracted export in {out_dir}")
    return (out_dir / export if export else dirs[-1]) / "capacity_daily.parquet"


def build(out_dir: Path = mastr.OUT_DIR, export: str | None = None) -> Path:
    units = mastr.load_units(out_dir, export)
    dest = path(out_dir, export)
    daily(units).to_parquet(dest, index=False)
    return dest


def load(out_dir: Path = mastr.OUT_DIR, export: str | None = None) -> pd.DataFrame:
    return pd.read_parquet(path(out_dir, export))


def extend(table: pd.DataFrame, until: date) -> pd.DataFrame:
    """The series held at its last value per technology and zone up to until (docs/plan.md 3.2: when no
    newer export is at hand, keep using the last series)."""
    frames = [table]
    for (tech, zone), g in table.groupby(["technology", "zone"]):
        last = pd.Timestamp(g["day"].max())
        days = pd.date_range(last + pd.Timedelta(days=1), pd.Timestamp(until), freq="D")
        if len(days):
            frames.append(pd.DataFrame({"day": days, "technology": tech, "zone": zone,
                                        "mw": float(g.loc[g["day"] == g["day"].max(), "mw"].iloc[0])}))
    return pd.concat(frames, ignore_index=True)[table.columns]


def capacity_at(table: pd.DataFrame, technology: str, zone: str, times: pd.DatetimeIndex) -> pd.Series:
    """Capacity in MW at each time (tz-aware): the value of its day in Europe/Berlin."""
    if times.tz is None:
        raise ValueError("times must be tz-aware")
    g = table[(table["technology"] == technology) & (table["zone"] == zone)]
    if g.empty:
        raise ValueError(f"no capacity for {technology} {zone}")
    by_day = pd.Series(g["mw"].to_numpy(), index=pd.DatetimeIndex(g["day"]).normalize())
    day = times.tz_convert("Europe/Berlin").tz_localize(None).normalize()
    missing = ~day.isin(by_day.index)
    if missing.any():
        raise ValueError(f"{technology} {zone}: no capacity for {day[missing][0].date()} (series {by_day.index[0].date()}..{by_day.index[-1].date()})")
    return pd.Series(by_day.reindex(day).to_numpy(), index=times, name="capacity_mw")


def compare(table: pd.DataFrame, smard_table: pd.DataFrame) -> pd.DataFrame:
    """SMARD's 1 January value against this series on the same day, per technology, zone and year."""
    t = table.assign(year=pd.DatetimeIndex(table["day"]).year)
    d = pd.DatetimeIndex(t["day"])
    jan1 = t[(d.month == 1) & (d.day == 1)][["technology", "zone", "year", "mw"]]
    s = smard_table.rename(columns={"series": "technology", "region": "zone", "mw": "smard_mw"})[["technology", "zone", "year", "smard_mw"]]
    out = jan1.merge(s, on=["technology", "zone", "year"])
    out["smard_ratio"] = out["smard_mw"] / out["mw"]
    return out.sort_values(["technology", "zone", "year"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", default=None, help="export date, e.g. 20261216 (default: the latest)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="write capacity_daily.parquet next to units.parquet")
    sh = sub.add_parser("show", help="capacity per technology and zone on given days")
    sh.add_argument("--at", nargs="+", default=None, help="days, e.g. 2025-07-01 (default: first of each year)")
    sub.add_parser("compare", help="against SMARD's yearly values")
    args = p.parse_args(argv)

    if args.command == "build":
        print(f"wrote {build(export=args.export)}")
        return
    table = load(export=args.export)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:,.0f}".format):
        if args.command == "show":
            days = pd.DatetimeIndex(args.at) if args.at else pd.DatetimeIndex(sorted({d for d in table["day"] if d.month == 1 and d.day == 1}))
            sel = table[table["day"].isin(days)]
            print(sel.pivot_table(index=["technology", "zone"], columns="day", values="mw").to_string())
        else:
            out = compare(table, smard_capacity.load())
            out["smard_ratio"] = out["smard_ratio"].map("{:.3f}".format)
            print(out.to_string(index=False))


if __name__ == "__main__":
    main()
