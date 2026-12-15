"""Model-independent input batches for the zero-shot runs (protocol 4.1).

Every model reads the same arrays:

    target      [B, 672]       context target ending just before the issue time, NaN where missing
    covariates  [B, F, 828]    future-known covariates over context + horizon (672 + 156)
    times       [B, 156]       timestamps of the 156 forecast steps (60 lead + 96 delivery)

Adapters only translate these arrays into each library's own input format.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS

SUN = ["solar_elevation", "solar_azimuth"]
TIME_OF_DAY = ["tod_sin", "tod_cos"]


@dataclass
class Batch:
    asset_type: str
    keys: pd.DataFrame  # columns site, issue_time; one row per forecast
    times: np.ndarray  # [B, HORIZON_STEPS] datetime64
    target: np.ndarray  # [B, CONTEXT_STEPS] float32
    covariates: np.ndarray | None  # [B, F, CONTEXT_STEPS + HORIZON_STEPS] float32
    covariate_names: list[str]

    def __len__(self) -> int:
        return len(self.keys)


def covariate_columns(meta: dict, asset_type: str) -> list[str]:
    """Default covariate set: the technology's weather columns, sun position, time of day."""
    weather = [c for c, info in meta["weather_columns"].items() if asset_type in info["available_for"]]
    return weather + SUN + TIME_OF_DAY


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """Fill NaN along the last axis by linear interpolation, holding the edge values."""
    out = x.reshape(-1, x.shape[-1]).copy()
    idx = np.arange(out.shape[1])
    for row in out:
        bad = np.isnan(row)
        if bad.any() and not bad.all():
            row[bad] = np.interp(idx[bad], idx[~bad], row[~bad])
    return out.reshape(x.shape)


def iter_batches(
    series: pd.DataFrame,
    forecasts: pd.DataFrame,
    split: str,
    asset_type: str,
    covariates: list[str] | None,
    batch_size: int = 256,
) -> Iterator[Batch]:
    """Batches for every scored forecast of one split and technology.

    covariates=None gives batches without covariates. Covariate gaps are filled
    (all models get the same filled values); target gaps stay NaN for the adapter.
    """
    f = forecasts[forecasts["scored"] & (forecasts["split"] == split) & (forecasts["asset_type"] == asset_type)]
    issue = f["issue_row"].to_numpy()
    target_all = series["target"].to_numpy(dtype=np.float32)
    time_all = series["time"].to_numpy()
    cov_all = series[covariates].to_numpy(dtype=np.float32) if covariates else None

    for start in range(0, len(f), batch_size):
        rows = issue[start : start + batch_size]
        ctx = rows[:, None] + np.arange(-CONTEXT_STEPS, 0)
        fut = rows[:, None] + np.arange(HORIZON_STEPS)
        cov = None
        if cov_all is not None:
            full = np.concatenate([ctx, fut], axis=1)  # [B, 828]
            cov = fill_gaps(np.transpose(cov_all[full], (0, 2, 1)))  # [B, F, 828]
        yield Batch(
            asset_type=asset_type,
            keys=f.iloc[start : start + batch_size][["site", "issue_time"]].reset_index(drop=True),
            times=time_all[fut],
            target=target_all[ctx],
            covariates=cov,
            covariate_names=list(covariates or []),
        )
