"""Persistence baseline (protocol 3.1): day N+1 is a copy of day N-1, matched by step.

If a step is missing on day N-1, the same step is taken from the most recent
earlier day that has it, going back no further than day N-6 so it stays inside
the 7-day context. A step with no value in any of those days stays NaN, and the
evaluation then rejects the forecast.

Only delivery-day rows are written; lead steps are not scored.

Usage:
    python -m rfl.core.persistence --split val
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rfl.core.dataset import ISSUE_STEP, STEPS_PER_DAY, delivery_rows, load_benchmark
from rfl.core.evaluate import point_forecast_to_quantiles

MAX_DAYS_BACK = 6  # day N-6: the oldest full day inside the 7-day context


def persistence(series: pd.DataFrame, forecasts: pd.DataFrame, split: str) -> pd.DataFrame:
    """Predictions in the evaluation format for every scored forecast of a split."""
    f = forecasts[forecasts["scored"] & (forecasts["split"] == split)]
    issue_rows = f["issue_row"].to_numpy()
    steps = np.arange(STEPS_PER_DAY)
    day_n_start = issue_rows - ISSUE_STEP  # row of 00:00 on day N

    target = series["target"].to_numpy(dtype=float)
    values = np.full((len(f), STEPS_PER_DAY), np.nan)
    for days_back in range(1, MAX_DAYS_BACK + 1):
        source = target[(day_n_start - days_back * STEPS_PER_DAY)[:, None] + steps]
        fill = np.isnan(values)
        values[fill] = source[fill]

    pred = pd.DataFrame(
        {
            "site": np.repeat(f["site"].to_numpy(), STEPS_PER_DAY),
            "issue_time": np.repeat(f["issue_time"].to_numpy(), STEPS_PER_DAY),
            "time": series["time"].to_numpy()[delivery_rows(f).ravel()],
            "point": values.ravel(),
        }
    )
    return point_forecast_to_quantiles(pred)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--out", type=Path, default=Path("data/predictions"))
    args = p.parse_args()

    series, forecasts, _ = load_benchmark(args.data)
    pred = persistence(series, forecasts, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"persistence_{args.split}.parquet"
    pred.to_parquet(path, index=False)
    n_nan = pred.groupby(["site", "issue_time"])["q50"].apply(lambda s: s.isna().any()).sum()
    print(f"Wrote {path}: {pred[['site', 'issue_time']].drop_duplicates().shape[0]} forecasts, {n_nan} with gaps")


if __name__ == "__main__":
    main()
