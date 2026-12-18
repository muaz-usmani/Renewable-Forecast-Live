"""Score stored forecasts once their delivery day is published (docs/plan.md phase 3, 6.1).

For every issue day, site and model: the delivery day's 96 steps against SMARD's actual
generation divided by the capacity stored with the forecast, on the same points as the backtest
(solar night steps are not scored; steps without an actual value are skipped). A day is scored
once at least MIN_COVERAGE of its scored steps have actual values, as in rfb.

Measures, in units of installed capacity: CRPS (rfb's, from the 9 quantiles), MAE and bias of
the median, and how often the actual value lies inside the 10-90 % band (80 % if calibrated).
A site with no forecast for a day gets a row with status "no forecast": it counts as a failure.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rfl.core import dataset as ds
from rfl.core.evaluate import MEDIAN, QCOLS, crps_from_quantiles

MIN_COVERAGE = ds.MIN_DELIVERY_COVERAGE
COLUMNS = ["issue_day", "site", "model", "role", "fallback_level", "status", "n_points", "crps", "mae", "bias", "inside_80"]


def actuals(gen: pd.DataFrame) -> pd.DataFrame:
    """site, time_utc, mw: the latest SMARD values, keyed by site name (area_series)."""
    out = gen[["series", "region", "time_utc", "mw"]].copy()
    out["site"] = out["region"] + "_" + out["series"]
    return out[["site", "time_utc", "mw"]]


def score(forecasts: pd.DataFrame, records: list[dict[str, Any]], gen: pd.DataFrame) -> pd.DataFrame:
    """One row per issue day, site and model (and one per site without a forecast)."""
    act = actuals(gen)
    rows = []
    for rec in records:
        day = rec["issue_day"]
        f = forecasts[forecasts["issue_time"].dt.date.astype(str) == day] if not forecasts.empty else forecasts
        for site in rec["sites"]:
            if not site["models"]:
                rows.append({"issue_day": day, "site": site["site"], "model": None, "role": "live", "fallback_level": None,
                             "status": "no forecast"})
                continue
            for model, g in f[f["site"] == site["site"]].groupby("model"):
                d = g[(g["step"] >= ds.LEAD_STEPS) & g["scored_step"]]
                m = d.merge(act[act["site"] == site["site"]], on="time_utc", how="left")
                have = m["mw"].notna()
                row: dict[str, Any] = {"issue_day": day, "site": site["site"], "model": model, "role": g["role"].iloc[0],
                                       "fallback_level": int(g["fallback_level"].iloc[0])}
                if len(m) == 0 or have.mean() < MIN_COVERAGE:
                    rows.append(row | {"status": "waiting for actuals", "n_points": int(have.sum())})
                    continue
                m = m[have]
                y = (m["mw"] / m["capacity_mw"]).to_numpy(dtype=float)
                q = np.sort(m[QCOLS].to_numpy(dtype=float), axis=1)
                med = q[:, QCOLS.index(MEDIAN)]
                rows.append(row | {"status": "scored", "n_points": len(m), "crps": float(crps_from_quantiles(y, q).mean()),
                                   "mae": float(np.abs(y - med).mean()), "bias": float((med - y).mean()),
                                   "inside_80": float(((y >= q[:, 0]) & (y <= q[:, -1])).mean())})
    return pd.DataFrame(rows, columns=COLUMNS)


def summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean scores per model and technology over the scored days; days without a forecast counted."""
    s = scores.copy()
    s["technology"] = s["site"].str.split("_", n=1).str[1]
    scored = s[s["status"] == "scored"]
    keys = ["mode", "technology", "model"] if "mode" in s.columns else ["technology", "model"]  # live and backfill apart
    out = scored.groupby(keys).agg(days=("issue_day", "nunique"), crps=("crps", "mean"), mae=("mae", "mean"),
                                                      bias=("bias", "mean"), inside_80=("inside_80", "mean")).reset_index()
    fkeys = keys[:-1]
    failures = s[s["status"] == "no forecast"].groupby(fkeys).size()
    idx = pd.MultiIndex.from_frame(out[fkeys]) if len(fkeys) > 1 else out[fkeys[0]]
    out["site_days_without_forecast"] = pd.Series(failures.reindex(idx).to_numpy(), index=out.index).fillna(0).astype(int)
    return out
