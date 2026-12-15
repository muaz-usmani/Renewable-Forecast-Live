"""TiRex-2 (NX-AI/TiRex-2), via load_model(...).forecast with TimeseriesType inputs.

Kernels: TiRex-2's fast recurrent kernels (Triton) need a GPU with compute
capability 8.0 (Ampere) or newer and an installed Triton. Elsewhere it uses its
plain-PyTorch kernels (the library's CPU path), which run on CPU or on any CUDA GPU.
The default device is CUDA only where the Triton kernels work; pass device="cuda"
to run the plain-PyTorch kernels on an older GPU (e.g. a V100).

torch.compile (TiRex-2 compiles its residual blocks) needs a C++ compiler on CPU
and Triton on GPU. Without them, and whenever the plain-PyTorch kernels run on a
GPU, compilation is switched off: eager mode, same results.

Future covariates cover context + horizon (F, 672 + 156). NaN in the target context
is passed through. Native quantiles are 0.1 .. 0.9, the same as the benchmark's.

forecaster= wraps an already loaded model (the fine-tuned one, rfl.core.finetune) instead
of loading the released checkpoint.
"""

import shutil

import numpy as np
import torch

from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS
from rfl.core.evaluate import QUANTILES
from rfl.core.zeroshot.batch import Batch
from rfl.core.zeroshot.models import Adapter


def kernel_device(device: str) -> str:
    """The device TiRex-2 picks its recurrent kernels for: 'cuda' (Triton) or 'cpu' (plain PyTorch)."""
    from tirex2.model.component import kernel

    if device.startswith("cuda") and torch.cuda.get_device_capability(device) >= (8, 0) and kernel.triton_available():
        return "cuda"
    return "cpu"


class TiRex2(Adapter):
    name = "tirex2"
    display_name = "TiRex-2"
    checkpoint = "NX-AI/TiRex-2"
    supports_covariates = True
    context_steps = CONTEXT_STEPS

    @staticmethod
    def default_device() -> str:
        if torch.cuda.is_available() and kernel_device("cuda") == "cuda":
            return "cuda"
        return "cpu"

    def __init__(self, device=None, forecaster=None):
        super().__init__(device)
        from tirex2 import TimeseriesType, load_model

        self._ts = TimeseriesType
        if forecaster is not None:
            self.kernels, self.eager = "as loaded", True  # rfl.core.finetune loads it without torch.compile
            self.model = forecaster
        else:
            self.kernels = kernel_device(self.device)
            no_compiler = shutil.which("cl") is None and shutil.which("gcc") is None
            self.eager = (self.device == "cpu" and no_compiler) or (self.device != "cpu" and self.kernels == "cpu")
            if self.eager:
                import torch._dynamo

                torch._dynamo.config.disable = True
            self.model = load_model(self.checkpoint, device=self.kernels)
            self.model.model.to(self.device)
        native = getattr(self.model, "quantiles", None)
        if native is None and hasattr(self.model, "model"):
            native = getattr(self.model.model, "quantiles", None)
        if native is None or not np.allclose(np.asarray(native.cpu()), QUANTILES):
            raise RuntimeError(f"TiRex-2 quantile levels {native} differ from {QUANTILES}")

    def predict(self, batch: Batch) -> np.ndarray:
        items = [
            self._ts(
                target=torch.from_numpy(batch.target[b][None]),
                past_covariates=None,
                future_covariates=None if batch.covariates is None else torch.from_numpy(batch.covariates[b]),
            )
            for b in range(len(batch))
        ]
        out = self.model.forecast(items, prediction_length=HORIZON_STEPS, output_type="numpy")
        return np.stack([o[0].T for o in out]).astype(np.float32)  # (1, 9, H) -> (H, 9)

    def info(self) -> dict:
        return {**super().info(), "kernels": self.kernels, "torch_compile": not self.eager}
