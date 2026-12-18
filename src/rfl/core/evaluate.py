"""Score forecasts as defined in docs/benchmark/protocol.md, section 5.

Prediction format, the same for every model and baseline:

    site        str
    issue_time  naive Europe/Berlin timestamp (09:00 on day N)
    time        naive Europe/Berlin timestamp of the forecast step
    q10 .. q90  the 9 quantiles 0.1 .. 0.9, in units of installed capacity

Rows for the 60 lead steps may be included and are ignored: only the delivery
day is scored. A point forecast puts the same value in all 9 columns
(see point_forecast_to_quantiles); its CRPS then equals its absolute error.

Usage:
    python -m rfl.core.evaluate predictions.parquet --split val
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rfl.core.dataset import STEPS_PER_DAY, delivery_rows, load_benchmark

QUANTILES = np.round(np.arange(1, 10) / 10, 1)
QCOLS = [f"q{int(round(q * 100))}" for q in QUANTILES]
MEDIAN = "q50"
KEY = ["site", "issue_time", "time"]


@dataclass
class Result:
    sites: pd.DataFrame  # one row per site
    technologies: pd.DataFrame  # one row per technology: equal-weight mean over its sites
    n_crossing_rows: int  # rows whose quantiles were out of order and got sorted


def point_forecast_to_quantiles(df: pd.DataFrame, column: str = "point") -> pd.DataFrame:
    """Turn a point forecast column into the 9 quantile columns."""
    out = df.drop(columns=[column]).copy()
    for c in QCOLS:
        out[c] = df[column].to_numpy()
    return out


def crps_from_quantiles(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """CRPS per point: (2/9) * sum of pinball losses over the 9 quantile levels."""
    diff = y[:, None] - q
    pinball = np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff)
    return 2 * pinball.mean(axis=1)


def scoring_points(series: pd.DataFrame, forecasts: pd.DataFrame, split: str) -> pd.DataFrame:
    """Every (site, issue_time, time) that is scored in this split, with its actual value.

    A point is scored if its forecast is scored, it lies on the delivery day,
    the step is scored (not a solar night step) and the actual value is present.
    """
    f = forecasts[forecasts["scored"] & (forecasts["split"] == split)]
    if f.empty:
        raise ValueError(f"no scored forecasts in split {split!r}")
    issue_rows = f["issue_row"].to_numpy()
    if not (series["time"].to_numpy()[issue_rows] == f["issue_time"].to_numpy()).all():
        raise ValueError("issue_row does not match the series; load both with load_benchmark")

    rows = delivery_rows(f).ravel()
    pts = series.iloc[rows][["site", "asset_type", "time", "target", "scored_step"]].reset_index(drop=True)
    pts["issue_time"] = np.repeat(f["issue_time"].to_numpy(), STEPS_PER_DAY)
    pts = pts[pts["scored_step"] & pts["target"].notna()]
    return pts.drop(columns="scored_step").reset_index(drop=True)


def score_points(
    predictions: pd.DataFrame,
    series: pd.DataFrame,
    forecasts: pd.DataFrame,
    split: str,
) -> tuple[pd.DataFrame, int]:
    """Every scored point with its actual value, sorted quantiles, CRPS and squared error of the median.

    Returns the points and the number of rows whose quantiles crossed (sorted before scoring).
    Every scored forecast must be complete.
    """
    missing_cols = [c for c in KEY + QCOLS if c not in predictions.columns]
    if missing_cols:
        raise ValueError(f"predictions lack columns: {missing_cols}")
    pred = predictions[KEY + QCOLS].copy()
    if pred.duplicated(KEY).any():
        raise ValueError("predictions have duplicate (site, issue_time, time) rows")

    pts = scoring_points(series, forecasts, split)
    for df in (pred, pts):  # parquet files may store different time resolutions
        for c in ("issue_time", "time"):
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
    pts = pts.merge(pred, on=KEY, how="left")

    incomplete = pts[QCOLS].isna().any(axis=1)
    if incomplete.any():
        bad = pts.loc[incomplete, ["site", "issue_time"]].drop_duplicates()
        raise ValueError(
            f"{len(bad)} scored forecasts are missing or incomplete, e.g.\n{bad.head().to_string(index=False)}"
        )

    q = pts[QCOLS].to_numpy(dtype=float)
    crossing = (np.diff(q, axis=1) < 0).any(axis=1)
    q = np.sort(q, axis=1)

    y = pts["target"].to_numpy(dtype=float)
    pts[QCOLS] = q
    pts = pts.assign(crps=crps_from_quantiles(y, q), sq_err=(y - q[:, QCOLS.index(MEDIAN)]) ** 2)
    return pts, int(crossing.sum())


def evaluate(
    predictions: pd.DataFrame,
    series: pd.DataFrame,
    forecasts: pd.DataFrame,
    split: str,
) -> Result:
    """Score predictions on one split. Every scored forecast must be complete."""
    pts, n_crossing = score_points(predictions, series, forecasts, split)
    sites = (
        pts.groupby(["asset_type", "site"])
        .agg(
            n_forecasts=("issue_time", "nunique"),
            n_points=("crps", "size"),
            crps=("crps", "mean"),
            mse=("sq_err", "mean"),
        )
        .reset_index()
    )
    sites["nrmse"] = np.sqrt(sites.pop("mse"))
    technologies = (
        sites.groupby("asset_type")
        .agg(n_sites=("site", "size"), crps=("crps", "mean"), nrmse=("nrmse", "mean"))
        .reset_index()
    )
    return Result(
        sites=sites,
        technologies=technologies,
        n_crossing_rows=n_crossing,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", type=Path, help="parquet file in the prediction format")
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    args = p.parse_args()

    series, forecasts, _ = load_benchmark(args.data)
    r = evaluate(pd.read_parquet(args.predictions), series, forecasts, args.split)
    pct = {"crps": lambda v: f"{100 * v:.2f}%", "nrmse": lambda v: f"{100 * v:.2f}%"}
    print(f"Split: {args.split}   (metrics in % of installed capacity)\n")
    print(r.sites.to_string(index=False, formatters=pct))
    print()
    print(r.technologies.to_string(index=False, formatters=pct))
    print(f"\nRows with crossing quantiles (sorted before scoring): {r.n_crossing_rows}")


if __name__ == "__main__":
    main()
