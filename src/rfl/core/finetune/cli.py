"""The fine-tuning arguments, without importing torch, so a run can be queued on ClearML
(rfl.core.remote.launch) from a machine that has no torch. rfl.core.finetune.run uses them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SEED = 42
LEARNING_RATES = (2e-5, 1e-4, 5e-4)
MODEL_NAMES = ("chronos2", "t0", "tirex2")  # the keys of rfl.core.finetune.models.MODELS


def run_name(model: str, seed: int) -> str:
    """File name stem of a run: the model, plus _seed<n> for any seed but the default."""
    return model if seed == SEED else f"{model}_seed{seed}"


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODEL_NAMES))
    p.add_argument("--tech", choices=["pv", "wind", "both"], default="both")
    p.add_argument("--lrs", type=float, nargs="+", default=list(LEARNING_RATES))
    p.add_argument("--batch-size", type=int, default=4, help="training examples per step (4 fits 8 GB for Chronos-2 and t0-gamma; TiRex-2 needs about 14 GB)")
    p.add_argument("--predict-batch-size", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--patience", type=int, default=5, help="evaluations without improvement before stopping")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=SEED, help=f"LoRA initialisation and example order; any seed but {SEED} adds _seed<n> to the file names")
    p.add_argument("--fixed-lr", type=float, default=None,
                   help="fixed mode: no learning-rate search and no validation run; one training on train + val years "
                        "with this learning rate, for --fixed-epochs-pv/-wind epochs; gives test predictions only")
    p.add_argument("--fixed-epochs-pv", type=float, default=None, help="fixed mode: epochs over the solar examples")
    p.add_argument("--fixed-epochs-wind", type=float, default=None, help="fixed mode: epochs over the wind examples")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--work", type=Path, default=Path("data/finetune"))
    p.add_argument("--out", type=Path, default=Path("data/predictions"))
    return p
