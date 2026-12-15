"""Chronos-2 (amazon/chronos-2), via Chronos2Pipeline.predict_quantiles.

Covariates go in as past values (over the context) and future values (over the
horizon) of the same named series. NaN in the target context is passed through.
"""

import numpy as np
import torch

from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS
from rfl.core.evaluate import QUANTILES
from rfl.core.zeroshot.batch import Batch
from rfl.core.zeroshot.models import Adapter


class Chronos2(Adapter):
    name = "chronos2"
    display_name = "Chronos-2"
    checkpoint = "amazon/chronos-2"
    supports_covariates = True
    context_steps = CONTEXT_STEPS

    def __init__(self, device=None, pipeline=None):
        """pipeline: an already loaded (e.g. fine-tuned) Chronos2Pipeline to use instead."""
        super().__init__(device)
        if pipeline is None:
            from chronos import Chronos2Pipeline

            pipeline = Chronos2Pipeline.from_pretrained(self.checkpoint, device_map=self.device)
        self.pipeline = pipeline

    def predict(self, batch: Batch) -> np.ndarray:
        inputs = []
        for b in range(len(batch)):
            item = {"target": batch.target[b]}
            if batch.covariates is not None:
                cov = batch.covariates[b]
                item["past_covariates"] = {n: cov[i, :CONTEXT_STEPS] for i, n in enumerate(batch.covariate_names)}
                item["future_covariates"] = {n: cov[i, CONTEXT_STEPS:] for i, n in enumerate(batch.covariate_names)}
            inputs.append(item)
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs, prediction_length=HORIZON_STEPS, quantile_levels=[float(q) for q in QUANTILES]
        )
        return torch.stack([q[0] for q in quantiles]).float().cpu().numpy()
