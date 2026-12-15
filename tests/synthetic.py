"""Synthetic data in the standardized source format, shared by the tests."""

import numpy as np
import pandas as pd

from rfl.core import dataset as ds

SITES = [
    {"site": "SunA", "asset_type": "pv", "latitude": 49.4, "longitude": 7.1, "installed_capacity_kw": 1000.0},
    {"site": "WindB", "asset_type": "wind", "latitude": 50.0, "longitude": 6.5, "installed_capacity_kw": 2000.0},
]


def make_source(start: str, end: str, sites=SITES) -> tuple[pd.DataFrame, dict]:
    """Every day 96 steps, naive local time, target at half of capacity."""
    days = pd.date_range(start, end, freq="D")
    frames = []
    for s in sites:
        time = pd.DatetimeIndex(np.concatenate([d + np.arange(96) * ds.STEP for d in days]))
        frames.append(
            pd.DataFrame(
                {
                    "site": s["site"],
                    "asset_type": s["asset_type"],
                    "date": time.normalize().date,
                    "time": time,
                    "step": np.tile(np.arange(96, dtype="int16"), len(days)),
                    "target_kw": s["installed_capacity_kw"] * 0.5,
                    "temperature_2m": 10.0,
                }
            )
        )
    meta = {"sites": list(sites), "weather_columns": {}, "splits": {}}
    df = pd.concat(frames, ignore_index=True)
    # Same text type as the real source files: pandas' nullable string.
    df[["site", "asset_type"]] = df[["site", "asset_type"]].astype("string")
    return df, meta


def build(start: str, end: str, sites=SITES, edit=None):
    """Build series and forecasts; edit(df) may change the source first."""
    df, meta = make_source(start, end, sites)
    if edit is not None:
        edit(df)
    series = ds.build_series(df, meta)
    return series, ds.build_forecasts(series)
