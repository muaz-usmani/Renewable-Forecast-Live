"""Added rigour for the backtest (docs/plan.md 5, phase 2): is one model really better, and are its
quantiles honest?

All three work on the scored points of rfl.core.evaluate.score_points, so they score exactly what
the headline CRPS scores (delivery day only, no solar night steps, no missing actuals).

- daily_losses: one CRPS value per technology and delivery day. A site's day is weighted by its
  number of scored points, so the mean over days equals the headline CRPS (sites weighted
  equally, points within a site equally) whenever every site has every day.
- diebold_mariano: two models' daily losses, paired by day. The test statistic uses a
  Newey-West (Bartlett) variance, since errors on neighbouring days are correlated through the
  weather, and the Harvey-Leybourne-Newbold small-sample factor. Two-sided p-value from the
  normal distribution (a year gives over 300 days).
- bootstrap_ci: a percentile interval for the mean daily CRPS from a circular moving-block
  bootstrap with weekly blocks, again for the correlation between neighbouring days.
- calibration: the share of actuals at or below each quantile (0.1 for q10 if calibrated) and
  the coverage of the central 80 % (q10 to q90) and 60 % (q20 to q80) bands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from rfl.core.evaluate import QCOLS, QUANTILES

BLOCK_DAYS = 7
N_BOOT = 2000
BANDS = {"80": ("q10", "q90"), "60": ("q20", "q80")}


def daily_losses(points: pd.DataFrame) -> pd.DataFrame:
    """CRPS per technology and issue day: columns asset_type, issue_time, crps.

    Per site, a day's value is its CRPS sum over the site's mean number of points per day; the
    sites of a technology are then averaged day by day.
    """
    g = points.groupby(["asset_type", "site", "issue_time"])["crps"].agg(["sum", "size"]).reset_index()
    g["per_day"] = g.groupby(["asset_type", "site"])["size"].transform("mean")
    g["crps"] = g["sum"] / g["per_day"]
    return g.groupby(["asset_type", "issue_time"])["crps"].mean().reset_index()


def newey_west_variance(d: np.ndarray, lags: int | None = None) -> float:
    """Long-run variance of a series (Bartlett kernel)."""
    n = len(d)
    if lags is None:
        lags = int(math.floor(4 * (n / 100) ** (2 / 9)))
    e = d - d.mean()
    var = float(e @ e) / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * float(e[k:] @ e[:-k]) / n
    return var


@dataclass(frozen=True)
class DMResult:
    mean_diff: float  # mean daily CRPS of A minus B; negative: A is better
    statistic: float
    p_value: float
    n_days: int


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, horizon: int = 1) -> DMResult:
    """Test equal accuracy of two models from their daily losses (indexed by day; paired on the days both have)."""
    a, b = loss_a.align(loss_b, join="inner")
    d = (a - b).to_numpy(dtype=float)
    n = len(d)
    if n < 10:
        raise ValueError(f"only {n} paired days: too few for a Diebold-Mariano test")
    var = newey_west_variance(d)
    if var <= 0:
        return DMResult(float(d.mean()), 0.0 if d.mean() == 0 else math.copysign(math.inf, d.mean()),
                        1.0 if d.mean() == 0 else 0.0, n)
    stat = d.mean() / math.sqrt(var / n)
    stat *= math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)  # Harvey-Leybourne-Newbold
    return DMResult(float(d.mean()), float(stat), math.erfc(abs(stat) / math.sqrt(2)), n)


def bootstrap_ci(losses: np.ndarray, level: float = 0.95, block: int = BLOCK_DAYS, n_boot: int = N_BOOT,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile interval of the mean, circular moving-block bootstrap over days (in time order)."""
    x = np.asarray(losses, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("no days to bootstrap")
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n] % n
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def calibration(points: pd.DataFrame) -> pd.DataFrame:
    """Per technology: share of actuals at or below each quantile, and band coverage."""
    rows = []
    for asset_type, g in points.groupby("asset_type"):
        y = g["target"].to_numpy(dtype=float)
        q = g[QCOLS].to_numpy(dtype=float)
        row: dict[str, object] = {"asset_type": asset_type, "n_points": len(y)}
        below = (y[:, None] <= q).mean(axis=0)
        row.update({f"below_{c}": float(v) for c, v in zip(QCOLS, below, strict=True)})
        row["max_abs_dev"] = float(np.abs(below - QUANTILES).max())
        for name, (lo, hi) in BANDS.items():
            row[f"cover_{name}"] = float(((g[lo] <= g["target"]) & (g["target"] <= g[hi])).mean())
        rows.append(row)
    return pd.DataFrame(rows)
