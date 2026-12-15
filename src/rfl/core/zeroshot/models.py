"""Adapter interface and registry of zero-shot models.

An adapter turns a Batch into quantile forecasts of shape [B, 156, 9] for the
levels 0.1 .. 0.9. Each adapter imports its own library only when loaded, so
models with conflicting dependencies can run from separate environments
(TTM-R3 runs from .venv-ttm).
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

import numpy as np

from rfl.core.evaluate import QUANTILES
from rfl.core.zeroshot.batch import Batch


class Adapter(ABC):
    name: str  # registry key, used in prediction file names
    display_name: str
    checkpoint: str
    supports_covariates: bool
    context_steps: int  # context actually given to the model (protocol 4.3: 672 unless noted)

    def __init__(self, device: str | None = None):
        self.device = device or self.default_device()

    @staticmethod
    def default_device() -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @abstractmethod
    def predict(self, batch: Batch) -> np.ndarray:
        """Quantile forecasts [B, 156, len(QUANTILES)] for the batch's 156 steps."""

    def info(self) -> dict:
        return {
            "model": self.display_name,
            "checkpoint": self.checkpoint,
            "device": self.device,
            "context_steps": self.context_steps,
            "quantiles": [float(q) for q in QUANTILES],
        }


REGISTRY = {
    "chronos2": "rfl.core.zeroshot.adapters.chronos2:Chronos2",
    "tirex2": "rfl.core.zeroshot.adapters.tirex2:TiRex2",
    "t0": "rfl.core.zeroshot.adapters.t0:T0",
    "ttm": "rfl.core.zeroshot.adapters.ttm:TTM",
}


def load(name: str, device: str | None = None) -> Adapter:
    if name not in REGISTRY:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}")
    module, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(module), cls)(device)
