"""LoRA fine-tuning wrappers for Chronos-2, t0-gamma and TiRex-2.

Each gets LoRA with rank 8 and alpha 16 (Chronos-2's own default) on the projections
of its mixing layers, over time and over variates; all other weights stay frozen.
In Chronos-2 and t0-gamma these are all attention layers. TiRex-2 mixes over time
with xLSTM cells and over variates with attention: see TiRex2FT. Each wrapper offers:

- forward(batch): differentiable quantile forecasts [B, 156, 9] in target units,
  computed exactly like the library's predict() (checked in the tests).
- adapter(): a zero-shot-style adapter around the fine-tuned model, so fine-tuned
  forecasts go through the same code as the zero-shot runs.
- lora_state() / load_lora_state(): copy and restore the trainable weights.
- save(path, **meta) and load_finetuned(path): store a fine-tuned model on disk and
  rebuild it later. The file holds the LoRA weights and everything needed to rebuild
  the model: the pretrained checkpoint (downloaded from Hugging Face or taken from
  its local cache), the LoRA settings and the run settings.

Reuse a saved model:
    from rfl.core.finetune.models import load_finetuned
    model = load_finetuned("data/finetune/models/chronos2_pv_refit.pt")
    forecasts = model.adapter().predict(batch)  # batch from rfl.core.zeroshot.batch.iter_batches
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from rfl.core.dataset import CONTEXT_STEPS, HORIZON_STEPS
from rfl.core.evaluate import QUANTILES
from rfl.core.finetune.examples import TrainBatch

LORA_RANK = 8
LORA_ALPHA = 16


def inject_lora(model: torch.nn.Module, target_modules: list[str]) -> int:
    """Add LoRA layers in place; freeze everything else. Returns the trainable parameter count."""
    from peft import LoraConfig, inject_adapter_in_model

    inject_adapter_in_model(LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=target_modules), model)
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad = "lora_" in name
        n += p.numel() if p.requires_grad else 0
    if n == 0:
        raise RuntimeError(f"no LoRA layers matched {target_modules}")
    return n


def _level_index(levels: np.ndarray) -> list[int]:
    idx = [int(np.argmin(np.abs(levels - q))) for q in QUANTILES]
    if not np.allclose(levels[idx], QUANTILES):
        raise RuntimeError(f"model quantile levels {levels} do not contain {QUANTILES}")
    return idx


class FineTunable:
    name: str
    display_name: str
    checkpoint: str  # Hugging Face id of the pretrained weights
    targets: list[str]  # module names that get LoRA layers
    saved: dict  # contents of the saved file, set by load_finetuned

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.reset()

    def reset(self) -> None:
        """Pretrained weights with fresh LoRA layers."""
        raise NotImplementedError

    @property
    def module(self) -> torch.nn.Module:
        raise NotImplementedError

    def forward(self, batch: TrainBatch) -> torch.Tensor:
        raise NotImplementedError

    def adapter(self):
        raise NotImplementedError

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.module.parameters() if p.requires_grad]

    def lora_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.module.named_parameters() if p.requires_grad}

    def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
        params = dict(self.module.named_parameters())
        missing = set(state) - set(params)
        if missing:
            raise KeyError(f"{len(missing)} saved weights have no matching parameter, e.g. {sorted(missing)[:3]}")
        with torch.no_grad():
            for n, v in state.items():
                params[n].copy_(v.to(params[n].device))

    def save(self, path: Path | str, **meta) -> Path:
        """Store the LoRA weights and the settings needed to rebuild this model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.name,
                "checkpoint": self.checkpoint,
                "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "target_modules": self.targets},
                "quantiles": [float(q) for q in QUANTILES],
                "saved": datetime.now().isoformat(timespec="seconds"),
                "meta": meta,
                "lora_state": {n: v.detach().cpu() for n, v in self.lora_state().items()},
            },
            path,
        )
        return path


class Chronos2FT(FineTunable):
    name = "chronos2"
    display_name = "Chronos-2"
    checkpoint = "amazon/chronos-2"
    targets = ["self_attention.q", "self_attention.k", "self_attention.v", "self_attention.o"]

    def reset(self) -> None:
        from chronos import Chronos2Pipeline

        self.pipeline = Chronos2Pipeline.from_pretrained(self.checkpoint, device_map=self.device)
        self.n_trainable = inject_lora(self.pipeline.model, self.targets)
        self.qi = _level_index(np.asarray(self.pipeline.model.chronos_config.quantiles))
        self.n_patches = math.ceil(HORIZON_STEPS / self.pipeline.model_output_patch_size)

    @property
    def module(self) -> torch.nn.Module:
        return self.pipeline.model

    def forward(self, batch: TrainBatch) -> torch.Tensor:
        """One row per target and per covariate, grouped per example (as Chronos2Pipeline.predict does)."""
        b, f = batch.covariates.shape[:2]
        rows = 1 + f
        ctx = np.concatenate([batch.target[:, None, :], batch.covariates[:, :, :CONTEXT_STEPS]], axis=1)
        fut = np.concatenate(
            [np.full((b, 1, HORIZON_STEPS), np.nan, np.float32), batch.covariates[:, :, CONTEXT_STEPS:]], axis=1
        )
        out = self.module(
            context=torch.from_numpy(ctx.reshape(b * rows, -1)).to(self.device),
            group_ids=torch.arange(b).repeat_interleave(rows).to(self.device),
            future_covariates=torch.from_numpy(fut.reshape(b * rows, -1)).to(self.device),
            num_output_patches=self.n_patches,
        )
        q = out.quantile_preds.reshape(b, rows, -1, out.quantile_preds.shape[-1])[:, 0]  # target rows [B, 21, H']
        return q[:, self.qi, :HORIZON_STEPS].transpose(1, 2)

    def adapter(self):
        from rfl.core.zeroshot.adapters.chronos2 import Chronos2

        return Chronos2(self.device, pipeline=self.pipeline)


class T0FT(FineTunable):
    name = "t0"
    display_name = "t0-gamma"
    checkpoint = "theforecastingcompany/t0-gamma"
    targets = ["attention.wQKV", "attention.wO"]

    def reset(self) -> None:
        from t0 import T0Forecaster

        self.model = T0Forecaster.from_pretrained(self.checkpoint).to(self.device)
        self.n_trainable = inject_lora(self.model, self.targets)
        self.qi = _level_index(self.model.head.quantile_levels.detach().cpu().numpy())
        ps = self.model.patch_size
        self.width = math.ceil(CONTEXT_STEPS / ps) * ps + math.ceil(HORIZON_STEPS / ps) * ps

    @property
    def module(self) -> torch.nn.Module:
        return self.model

    def forward(self, batch: TrainBatch) -> torch.Tensor:
        """The single pass that t0's predict() runs for a 156-step horizon (rollout buffer, NaN padding)."""
        from t0 import TimeSeries
        from t0.rollout import prepare_rollout_buffer

        b = batch.target.shape[0]
        series = TimeSeries.from_array(
            torch.from_numpy(batch.target).to(self.device),
            future_covariates=torch.from_numpy(batch.covariates).to(self.device),
            horizon=HORIZON_STEPS,
        )
        ps = self.model.patch_size
        buffer = prepare_rollout_buffer(series, HORIZON_STEPS, CONTEXT_STEPS, ps)
        horizon = self.width - math.ceil(CONTEXT_STEPS / ps) * ps
        q = self.model._predict_step(buffer.time_slice(0, self.width), horizon)  # [rows, 160, 21], targets first
        return q[:b, :HORIZON_STEPS][..., self.qi]

    def adapter(self):
        from rfl.core.zeroshot.adapters.t0 import T0

        return T0(self.device, model=self.model, drop_constant_covariates=False)


class TiRex2FT(FineTunable):
    """TiRex-2 has no fine-tuning code of its own; this follows its predict() exactly.

    LoRA targets, the counterpart of the attention layers of the other two models:
    - variate mixing: the attention projections WQ, WK, WV, WO (all 12 blocks);
    - time mixing: the mLSTM input projection (q, k, v and gates) and output
      projection (6 blocks), and the projection combining the forward and backward
      passes (all 12 blocks, so the sLSTM blocks are covered too; their own gate
      projection is a head-wise layer that LoRA cannot wrap).

    Kernels: TiRex-2's Triton kernels have no backward pass and need an Ampere GPU,
    so training runs the library's plain-PyTorch kernels (any GPU). Inference
    uses them too unless the GPU is Ampere or newer with Triton installed.
    torch.compile (TiRex-2 compiles its residual blocks) is switched off for this
    process: same results, no Triton needed, no recompiling for every batch shape.
    """

    name = "tirex2"
    display_name = "TiRex-2"
    checkpoint = "NX-AI/TiRex-2"
    targets = ["attn.WQ", "attn.WK", "attn.WV", "attn.WO", "fwd_cell.in_proj", "fwd_cell.out_proj",
               "time_mixer.combination"]

    def kernel_family(self) -> str:
        """The device TiRex-2 picks its recurrent kernels for: 'cuda' (Triton) or 'cpu' (plain PyTorch)."""
        from rfl.core.zeroshot.adapters.tirex2 import kernel_device

        return kernel_device(self.device)

    def reset(self) -> None:
        import torch._dynamo
        from tirex2 import load_model

        torch._dynamo.config.disable = True
        self.forecaster = load_model(self.checkpoint, device=self.kernel_family(), cuda_graphs=False)
        self.model = self.forecaster.model.to(self.device)
        self.n_trainable = inject_lora(self.model, self.targets)
        if not np.allclose(self.model.quantiles.cpu().numpy(), QUANTILES):
            raise RuntimeError(f"TiRex-2 quantile levels {self.model.quantiles} differ from {QUANTILES}")

    @property
    def module(self) -> torch.nn.Module:
        return self.model

    def forward(self, batch: TrainBatch) -> torch.Tensor:
        """predict() without its no_grad wrapper; preserve_grad keeps the postprocessing differentiable."""
        from tirex2 import TimeseriesType

        items = [
            TimeseriesType(
                target=torch.from_numpy(batch.target[b][None]).to(self.device),
                past_covariates=None,
                future_covariates=torch.from_numpy(batch.covariates[b]).to(self.device),
            )
            for b in range(batch.target.shape[0])
        ]
        out = type(self.model).predict.__wrapped__(self.model, items, HORIZON_STEPS, preserve_grad=True)
        return torch.stack([o[0].T for o in out])  # each (1, 9, H) -> [B, H, 9]

    def adapter(self):
        from rfl.core.zeroshot.adapters.tirex2 import TiRex2

        return TiRex2(self.device, forecaster=self.forecaster)


MODELS = {"chronos2": Chronos2FT, "t0": T0FT, "tirex2": TiRex2FT}


def load_finetuned(path: Path | str, device: str | None = None) -> FineTunable:
    """Rebuild a saved fine-tuned model: pretrained weights, LoRA layers, saved LoRA weights.

    Its settings (technology, covariates, learning rate, steps, training years) are in `.saved`.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cls = MODELS[saved["model"]]
    if saved["checkpoint"] != cls.checkpoint or saved["lora"]["target_modules"] != cls.targets:
        raise ValueError(f"{path} was saved with a different checkpoint or LoRA layout than {cls.__name__} uses now")
    if (saved["lora"]["rank"], saved["lora"]["alpha"]) != (LORA_RANK, LORA_ALPHA):
        raise ValueError(f"{path} was saved with LoRA rank/alpha {saved['lora']}, code uses {LORA_RANK}/{LORA_ALPHA}")
    model = cls(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.module.to(model.device)
    model.load_lora_state(saved["lora_state"])
    model.module.eval()
    model.saved = saved
    return model
