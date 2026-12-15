"""t0-gamma (theforecastingcompany/t0-gamma), via T0Forecaster.predict.

Future covariates have shape [B, F, 672 + 156]. NaN in the context is read as a
missing observation. 0.1 .. 0.9 are among t0's 21 trained quantile levels.
"""

import numpy as np
import torch

from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS
from rfl.core.evaluate import QUANTILES
from rfl.core.zeroshot.batch import Batch
from rfl.core.zeroshot.models import Adapter


class T0(Adapter):
    name = "t0"
    display_name = "t0-gamma"
    checkpoint = "theforecastingcompany/t0-gamma"
    supports_covariates = True
    context_steps = CONTEXT_STEPS

    def __init__(self, device=None, model=None, drop_constant_covariates: bool = True):
        """model: an already loaded (e.g. fine-tuned) T0Forecaster to use instead.

        drop_constant_covariates: t0's default drops covariates that are constant over a
        forecast's context (e.g. snowfall in summer). The zero-shot runs keep that default;
        fine-tuned models switch it off, because training sees every covariate.
        """
        super().__init__(device)
        if model is None:
            from t0 import T0Forecaster

            model = T0Forecaster.from_pretrained(self.checkpoint).eval().to(self.device)
        self.model = model
        self.drop_constant_covariates = drop_constant_covariates

    def predict(self, batch: Batch) -> np.ndarray:
        context = torch.from_numpy(batch.target).to(self.device)
        cov = None if batch.covariates is None else torch.from_numpy(batch.covariates).to(self.device)
        with torch.no_grad():
            out = self.model.predict(
                context,
                horizon=HORIZON_STEPS,
                quantile_levels=[float(q) for q in QUANTILES],
                future_covariates=cov,
                drop_constant_covariates=self.drop_constant_covariates,
            )
        return out.quantiles.float().cpu().numpy()
