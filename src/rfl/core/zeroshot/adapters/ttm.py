"""Granite TTM-R3 (ibm-granite/granite-timeseries-ttm-r3), via get_model.

Runs from its own environment (.venv-ttm): granite-tsfm from GitHub needs an
older torch than the other models. The PyPI release (0.3.2) does not match the
R3 weights and silently initialises part of the model at random.

Exceptions to the protocol, which hold for every TTM-R3 run:
- Context: the R3 variant for a 156-step horizon takes 512 steps, so the model
  gets the last 512 of the 672 context steps.
- Horizon: that variant forecasts 336 steps in one pass; the first 156 are kept
  (get_model sets prediction_filter_length = 156).
- Covariates: exogenous channels are switched off in the released checkpoints,
  so there is no with-covariates run.

NaN in the context is set to 0 and marked as unobserved via past_observed_mask.
"""

import numpy as np
import torch

from rfl.core.dataset import HORIZON_STEPS
from rfl.core.evaluate import QUANTILES
from rfl.core.zeroshot.batch import Batch
from rfl.core.zeroshot.models import Adapter


class TTM(Adapter):
    name = "ttm"
    display_name = "TTM-R3"
    checkpoint = "ibm-granite/granite-timeseries-ttm-r3"
    supports_covariates = False
    context_steps = 512

    def __init__(self, device=None):
        super().__init__(device)
        from tsfm_public.toolkit.get_model import get_model

        self.model = get_model(self.checkpoint, context_length=self.context_steps, prediction_length=HORIZON_STEPS)
        cfg = self.model.config
        if cfg.context_length != self.context_steps or getattr(cfg, "prediction_filter_length", None) != HORIZON_STEPS:
            raise RuntimeError(
                f"unexpected TTM-R3 variant: context {cfg.context_length}, filter {cfg.prediction_filter_length}"
            )
        if not np.allclose(cfg.quantile_levels, QUANTILES):
            raise RuntimeError(f"TTM-R3 quantile levels {cfg.quantile_levels} differ from {QUANTILES}")
        self.revision = getattr(cfg, "_name_or_path", None)
        self.model = self.model.eval().to(self.device)

    def predict(self, batch: Batch) -> np.ndarray:
        if batch.covariates is not None:
            raise ValueError("TTM-R3 takes no covariates zero-shot")
        x = torch.from_numpy(batch.target[:, -self.context_steps :])[:, :, None]  # [B, 512, 1]
        observed = ~torch.isnan(x)
        with torch.no_grad():
            out = self.model(
                past_values=torch.nan_to_num(x).to(self.device), past_observed_mask=observed.to(self.device)
            )
        q = out.quantile_outputs[..., 0]  # [B, 9, H]
        if q.shape[-1] != HORIZON_STEPS:
            raise RuntimeError(f"TTM-R3 returned {q.shape[-1]} steps, expected {HORIZON_STEPS}")
        return q.transpose(1, 2).float().cpu().numpy()  # [B, H, 9]
