"""Build the benchmark dataset defined in docs/benchmark/protocol.md.

Reads the standardized source files, re-splits them by calendar year and writes:

- series.parquet:    one row per site and 15-min step, with the normalised target,
                     weather columns, sun position and calendar features
- forecasts.parquet: one row per site and issue time (09:00 on day N for day N+1),
                     with the split and whether the forecast is scored
- metadata.json:     settings, capacities, source hashes and counts

Usage:
    python -m rfl.core.dataset --source data/standardized --out data/benchmark
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from rfl import config
from rfl.core.solar import solar_position

TZ = "Europe/Berlin"
STEPS_PER_DAY = 96
STEP = pd.Timedelta(minutes=15)

ISSUE_STEP = 36  # 09:00 on day N
CONTEXT_STEPS = 672  # 7 days
LEAD_STEPS = STEPS_PER_DAY - ISSUE_STEP  # 60: rest of day N, not scored
HORIZON_STEPS = LEAD_STEPS + STEPS_PER_DAY  # 156
MIN_DELIVERY_COVERAGE = 0.9
MIN_CONTEXT_COVERAGE = 0.5

SOURCE_FILES = ("train.parquet", "val.parquet", "test.parquet")


@dataclass(frozen=True)
class Window:
    """One forecast: context before the issue time and the 156 steps after it."""

    context: pd.DataFrame  # CONTEXT_STEPS rows, ending just before the issue time
    future: pd.DataFrame  # HORIZON_STEPS rows, starting at the issue time
    delivery: pd.DataFrame  # the last STEPS_PER_DAY rows of future (scored part)


# ---------------------------------------------------------------- source


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source(source_dir: Path, verify_hashes: bool = True) -> tuple[pd.DataFrame, dict]:
    meta = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    frames = []
    for name in SOURCE_FILES:
        path = source_dir / name
        if verify_hashes:
            expected = next(s["sha256"] for s in meta["splits"].values() if s["file"] == name)
            if sha256(path) != expected:
                raise ValueError(f"{name}: sha256 does not match metadata.json")
        frames.append(pd.read_parquet(path))
    df = pd.concat(frames, ignore_index=True)
    return df, meta


def plain_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Text columns as plain str, so results computed from them stay numpy-backed.

    With pandas 3 the source text columns load as the nullable string type, and
    lookups or comparisons on them return pyarrow-backed columns that LightGBM
    and numpy code do not accept.
    """
    for c in ("site", "asset_type"):
        df[c] = df[c].astype(str)
    return df


def check_source(df: pd.DataFrame) -> None:
    """Every site must have every day, each with steps 0..95 at 15-min spacing."""
    expected_time = pd.to_datetime(df["date"]) + df["step"].astype("int64") * STEP
    if not (df["time"] == expected_time).all():
        raise ValueError("time column does not match date + step * 15 min")
    for site, g in df.groupby("site"):
        days = pd.to_datetime(g["date"])
        n_days = (days.max() - days.min()).days + 1
        if len(g) != n_days * STEPS_PER_DAY or g["time"].duplicated().any():
            raise ValueError(f"{site}: rows are not one complete 96-step day per date")


# ---------------------------------------------------------------- series


def dst_changeover_dates(years) -> set[date]:
    """Last Sunday of March and of October for each year."""
    out = set()
    for y in years:
        for month in (3, 10):
            d = date(y, month, 31)
            out.add(d - timedelta(days=(d.weekday() - 6) % 7))
    return out


def to_utc(local: pd.Series) -> pd.Series:
    """Naive Europe/Berlin wall-clock times to UTC.

    The source fills the non-existent March hour by interpolation (shifted forward
    here) and averages the repeated October hour (treated as summer time here).
    Both only touch night hours on changeover days, which are not scored.
    """
    ambiguous = np.ones(len(local), dtype=bool)
    aware = local.dt.tz_localize(TZ, ambiguous=ambiguous, nonexistent="shift_forward")
    return aware.dt.tz_convert("UTC")


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    t = df["time"]
    hour = t.dt.hour + t.dt.minute / 60.0
    doy = t.dt.day_of_year
    df["hour_of_day"] = hour
    df["day_of_week"] = t.dt.day_of_week
    df["month"] = t.dt.month
    df["day_of_year"] = doy
    df["tod_sin"] = np.sin(2 * np.pi * hour / 24)
    df["tod_cos"] = np.cos(2 * np.pi * hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * (doy - 1) / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * (doy - 1) / 365.25)
    return df


def build_series(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Series rows from the source rows.

    Capacity: an installed_capacity_kw column in df (one value per row, for capacity that
    changes over time) or, without it, one constant per site from the metadata.
    """
    sites = {s["site"]: s for s in meta["sites"]}
    per_row = "installed_capacity_kw" in df.columns
    if per_row:
        bad = df["installed_capacity_kw"].isna() | (df["installed_capacity_kw"] <= 0)
        if bad.any():
            raise ValueError(f"installed_capacity_kw missing or not positive in {int(bad.sum())} rows")
    else:
        missing = [s for s, info in sites.items() if "installed_capacity_kw" not in info]
        if missing:
            raise ValueError(f"installed_capacity_kw missing in metadata for: {missing}")

    df = plain_dtypes(df.sort_values(["site", "time"], kind="stable").reset_index(drop=True))
    df["date"] = pd.to_datetime(df["date"]).dt.date
    if per_row:
        df["installed_capacity_kw"] = df["installed_capacity_kw"].astype("float64")
    else:
        capacity = {s: float(info["installed_capacity_kw"]) for s, info in sites.items()}
        df["installed_capacity_kw"] = df["site"].map(capacity).astype("float64")
    df["target"] = (df["target_kw"] / df["installed_capacity_kw"]).astype("float64")

    df["time_utc"] = to_utc(df["time"])
    centre = df["time_utc"] + STEP / 2  # sun position at the middle of the interval
    elevation = np.empty(len(df))
    azimuth = np.empty(len(df))
    for site, idx in df.groupby("site").indices.items():
        e, a = solar_position(centre.iloc[idx], sites[site]["latitude"], sites[site]["longitude"])
        elevation[idx], azimuth[idx] = e, a
    df["solar_elevation"] = elevation
    df["solar_azimuth"] = azimuth

    df = add_calendar(df)
    years = {d.year for d in df["date"]}
    df["is_dst_changeover_day"] = df["date"].isin(dst_changeover_dates(years))
    split_by_year = config.splits().by_year()
    df["split"] = df["date"].map(lambda d: split_by_year.get(d.year))
    # Solar night steps are not scored (protocol 5.3). Wind is scored at all hours.
    df["scored_step"] = (~((df["asset_type"] == "pv") & (df["solar_elevation"] <= 0))).astype(bool)
    return df


# ---------------------------------------------------------------- forecasts


def build_forecasts(series: pd.DataFrame) -> pd.DataFrame:
    """One row per site and delivery day N+1 whose issue day N is in the data."""
    rows = []
    for site, idx in series.groupby("site", sort=True).indices.items():
        start = idx[0]
        g = series.iloc[idx]
        target_ok = g["target"].notna().to_numpy()
        n_days = len(g) // STEPS_PER_DAY
        for n in range(n_days - 1):  # issue day n, delivery day n + 1
            issue_pos = n * STEPS_PER_DAY + ISSUE_STEP
            delivery_pos = (n + 1) * STEPS_PER_DAY
            delivery = g.iloc[delivery_pos]
            history_ok = issue_pos >= CONTEXT_STEPS
            ctx = target_ok[max(issue_pos - CONTEXT_STEPS, 0) : issue_pos]
            delivery_cov = target_ok[delivery_pos : delivery_pos + STEPS_PER_DAY].mean()
            rows.append(
                {
                    "site": site,
                    "asset_type": delivery["asset_type"],
                    "issue_time": g["time"].iloc[issue_pos],
                    "delivery_date": delivery["date"],
                    "split": delivery["split"],
                    "issue_row": int(start + issue_pos),
                    "history_ok": history_ok,
                    "context_coverage": float(ctx.mean()) if history_ok else np.nan,
                    "delivery_coverage": float(delivery_cov),
                    "is_dst_changeover_day": bool(delivery["is_dst_changeover_day"]),
                }
            )
    f = pd.DataFrame(rows)
    f["scored"] = (
        f["split"].notna()
        & f["history_ok"]
        & (f["context_coverage"] >= MIN_CONTEXT_COVERAGE)
        & (f["delivery_coverage"] >= MIN_DELIVERY_COVERAGE)
        & ~f["is_dst_changeover_day"]
    )
    return f


def get_window(series: pd.DataFrame, forecast: pd.Series) -> Window:
    """Slice the context and future of one forecast row out of the series."""
    i = int(forecast["issue_row"])
    if series["time"].iloc[i] != forecast["issue_time"] or series["site"].iloc[i] != forecast["site"]:
        raise ValueError("issue_row does not point at this forecast; series must be loaded unsorted")
    if i < CONTEXT_STEPS:
        raise ValueError("not enough history for a full context")
    future = series.iloc[i : i + HORIZON_STEPS]
    return Window(
        context=series.iloc[i - CONTEXT_STEPS : i],
        future=future,
        delivery=future.iloc[LEAD_STEPS:],
    )


def delivery_rows(forecasts: pd.DataFrame) -> np.ndarray:
    """Series row numbers of each forecast's delivery day: shape (n_forecasts, 96)."""
    return (forecasts["issue_row"].to_numpy() + LEAD_STEPS)[:, None] + np.arange(STEPS_PER_DAY)


def load_benchmark(out_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    out_dir = Path(out_dir)
    series = pd.read_parquet(out_dir / "series.parquet")
    forecasts = pd.read_parquet(out_dir / "forecasts.parquet")
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    return series, forecasts, meta


# ---------------------------------------------------------------- main


def summarize(forecasts: pd.DataFrame) -> dict:
    out: dict[str, dict[str, dict[str, int]]] = {}
    for (site, split), g in forecasts[forecasts["split"].notna()].groupby(["site", "split"]):
        out.setdefault(site, {})[split] = {
            "forecasts": int(len(g)),
            "scored": int(g["scored"].sum()),
            "not_scored_history": int((~g["history_ok"]).sum()),
            "not_scored_context": int((g["history_ok"] & (g["context_coverage"] < MIN_CONTEXT_COVERAGE)).sum()),
            "not_scored_coverage": int((g["delivery_coverage"] < MIN_DELIVERY_COVERAGE).sum()),
            "not_scored_dst_day": int(g["is_dst_changeover_day"].sum()),
        }
    return out


def build(source_dir: Path, out_dir: Path, verify_hashes: bool = True) -> dict:
    df, meta = load_source(source_dir, verify_hashes)
    check_source(df)
    series = build_series(df, meta)
    forecasts = build_forecasts(series)

    out_dir.mkdir(parents=True, exist_ok=True)
    series.to_parquet(out_dir / "series.parquet", index=False)
    forecasts.to_parquet(out_dir / "forecasts.parquet", index=False)
    out_meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": "docs/benchmark/protocol.md",
        "source": {
            "dir": str(source_dir),
            "dataset": meta.get("dataset"),
            "version": meta.get("version"),
            "files": {s["file"]: s["sha256"] for s in meta["splits"].values()},
        },
        "settings": {
            "timezone": f"{TZ} wall-clock (naive), every day 96 steps",
            "issue_time": "09:00 on day N",
            "context_steps": CONTEXT_STEPS,
            "lead_steps_not_scored": LEAD_STEPS,
            "horizon_steps": HORIZON_STEPS,
            "min_context_coverage": MIN_CONTEXT_COVERAGE,
            "min_delivery_coverage": MIN_DELIVERY_COVERAGE,
            "split_by_delivery_year": {str(k): v for k, v in config.splits().by_year().items()},
            "target": "target_kw / installed_capacity_kw",
            "sun_position": "NOAA equations at interval centre, geometric elevation",
            "solar_night": "pv steps with solar_elevation <= 0 have scored_step = False",
        },
        "sites": [
            {k: s[k] for k in ("site", "asset_type", "latitude", "longitude", "installed_capacity_kw")}
            for s in meta["sites"]
        ],
        "weather_columns": meta["weather_columns"],
        "counts": summarize(forecasts),
    }
    (out_dir / "metadata.json").write_text(json.dumps(out_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=Path("data/standardized"))
    p.add_argument("--out", type=Path, default=Path("data/benchmark"))
    p.add_argument("--no-verify", action="store_true", help="skip sha256 checks of the source files")
    args = p.parse_args()
    meta = build(args.source, args.out, verify_hashes=not args.no_verify)
    print(f"Wrote {args.out}")
    for site, splits in meta["counts"].items():
        print(f"  {site:15s} " + "  ".join(f"{k}: {v['scored']}/{v['forecasts']}" for k, v in sorted(splits.items())))


if __name__ == "__main__":
    main()
