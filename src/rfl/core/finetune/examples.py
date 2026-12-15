"""Training examples for fine-tuning (stage 2).

An example has the shape of a benchmark forecast: 672 context steps, then 156
forecast steps, of which the last 96 (lead time 15 to 39 h) carry the loss, like
the scored delivery day. Examples start every hour, not only at 09:00, which
gives about 24 times more training data than one example per day.

Rules, as for scored forecasts (protocol 1.7, 1.8, 5.3):
- the whole example lies inside one site's data,
- every loss step lies in the training years,
- at least 50% of the context and 90% of the loss steps have a target value,
- solar night steps and missing targets carry no loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS, LEAD_STEPS, MIN_CONTEXT_COVERAGE, MIN_DELIVERY_COVERAGE
from rfl.core.zeroshot.batch import fill_gaps

STEPS_PER_HOUR = 4
LOSS_STEPS = HORIZON_STEPS - LEAD_STEPS  # 96


@dataclass
class TrainBatch:
    target: np.ndarray  # [B, 672] context, NaN where missing
    covariates: np.ndarray  # [B, F, 828] over context + horizon, gaps filled
    future: np.ndarray  # [B, 156] target over the horizon, NaN where missing
    loss_mask: np.ndarray  # [B, 156] 1 where the step carries loss


class ExampleSource:
    """Arrays of one technology, and the start rows of its training examples."""

    def __init__(self, series: pd.DataFrame, asset_type: str, covariates: list[str]):
        self.series = series
        self.asset_type = asset_type
        self.covariates = covariates
        self.target = series["target"].to_numpy(dtype=np.float32)
        self.cov = series[covariates].to_numpy(dtype=np.float32)
        self.scored_step = series["scored_step"].to_numpy(dtype=bool)

    def start_rows(self, splits: tuple[str, ...], stride: int = STEPS_PER_HOUR) -> np.ndarray:
        """Row of the first forecast step of every valid example in the given splits."""
        s = self.series
        observed = np.concatenate([[0], np.cumsum(~np.isnan(self.target))])  # observed[i] = count before row i
        in_splits = s["split"].isin(splits).to_numpy()
        steps = s["step"].to_numpy()
        out = []
        tech = s[s["asset_type"] == self.asset_type]
        for _, idx in tech.groupby("site", sort=True).indices.items():
            rows = tech.index[idx]  # row numbers in the full series (idx are positions within `tech`)
            first, last = int(rows[0]), int(rows[-1])
            p = np.arange(first + CONTEXT_STEPS, last - HORIZON_STEPS + 2)
            p = p[steps[p] % stride == 0]
            loss_start, loss_end = p + LEAD_STEPS, p + HORIZON_STEPS - 1
            ok = in_splits[loss_start] & in_splits[loss_end]
            ctx_cov = (observed[p] - observed[p - CONTEXT_STEPS]) / CONTEXT_STEPS
            loss_cov = (observed[loss_end + 1] - observed[loss_start]) / LOSS_STEPS
            ok &= (ctx_cov >= MIN_CONTEXT_COVERAGE) & (loss_cov >= MIN_DELIVERY_COVERAGE)
            out.append(p[ok])
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    def batch(self, starts: np.ndarray) -> TrainBatch:
        ctx = starts[:, None] + np.arange(-CONTEXT_STEPS, 0)
        fut = starts[:, None] + np.arange(HORIZON_STEPS)
        full = np.concatenate([ctx, fut], axis=1)
        future = self.target[fut]
        mask = (np.arange(HORIZON_STEPS) >= LEAD_STEPS)[None, :] & ~np.isnan(future) & self.scored_step[fut]
        return TrainBatch(
            target=self.target[ctx],
            covariates=fill_gaps(np.transpose(self.cov[full], (0, 2, 1))),
            future=future,
            loss_mask=mask.astype(np.float32),
        )
