"""Transfer test: models fine-tuned in the earlier private benchmark, scored here as they are.

No training happens. Each model's LoRA weights from the earlier benchmark (the refit: trained on
all of that benchmark's years) are loaded onto the pretrained model and predict the val and test
years of data/benchmark, with this dataset's weather columns (rfl.core.zeroshot.batch.covariate_columns).
Those differ from the columns the weights were trained with; the models take any set of
covariates, and the prediction info records both lists.

Writes data/predictions/<model>_transfer_cov_<split>.parquet and .json, which rfl.core.report
and rfl.backtest.select pick up like any other model.

Runs where the weights and a GPU are: queue it on ClearML with rfl.backtest.jobs transfer, which
finds the weights' tasks. Locally (needs torch and the model packages):
    python -m rfl.backtest.transfer --model chronos2 --pv-weights a.pt --wind-weights b.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

MODEL_NAMES = ("chronos2", "t0", "tirex2")
TECHS = ("pv", "wind")
SPLITS = ("val", "test")


def stem(model: str) -> str:
    return f"{model}_transfer_cov"


def weights_name(model: str, tech: str) -> str:
    """The artifact (and file) name of a refit model in the earlier benchmark."""
    return f"{model}_{tech}_refit.pt"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--pv-weights", type=Path, help="local .pt file (the ClearML task passes --pv-task instead)")
    p.add_argument("--wind-weights", type=Path)
    p.add_argument("--pv-task", help="ClearML task of the earlier benchmark holding <model>_pv_refit.pt")
    p.add_argument("--wind-task", help="ClearML task holding <model>_wind_refit.pt")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--out", type=Path, default=Path("data/predictions"))
    return p


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args: argparse.Namespace, weights: Callable[[str], Path], source: Callable[[str], dict],
        saved: Callable[[Path], None] = lambda path: None) -> None:
    """Predict val and test with the earlier weights; weights(tech) gives the .pt file, source(tech) what to record about it."""
    import torch

    from rfl.core.dataset import load_benchmark
    from rfl.core.finetune.models import load_finetuned
    from rfl.core.finetune.run import predict_forecasts
    from rfl.core.zeroshot.batch import covariate_columns
    from rfl.core.zeroshot.run import library_versions

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    series, forecasts, meta = load_benchmark(args.data)
    preds: dict[str, list[pd.DataFrame]] = {s: [] for s in SPLITS}
    techs: dict[str, dict] = {}
    for tech in TECHS:
        path = weights(tech)
        model = load_finetuned(path, device)
        trained = model.saved["meta"]
        if trained.get("technology") not in (None, tech):
            raise ValueError(f"{path} is a {trained['technology']} model, not {tech}")
        cov = covariate_columns(meta, tech)
        t = time.time()
        for split in SPLITS:
            preds[split].append(predict_forecasts(model, series, forecasts, split, tech, cov, args.batch_size))
        trained_cov = list(trained.get("covariates") or [])
        techs[tech] = {
            "weights": {**source(tech), "sha256": sha256(path)},
            "trained": {k: trained.get(k) for k in ("trained_on", "steps", "learning_rate", "used_for")},
            "covariates_used": cov,
            "covariates_trained_with": trained_cov,
            "covariates_in_both": [c for c in cov if c in trained_cov],
            "seconds": round(time.time() - t, 1),
        }
        print(f"{args.model} [{tech}]: {len(cov)} covariates here, {len(trained_cov)} in training, "
              f"{len(techs[tech]['covariates_in_both'])} in both", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        out = args.out / f"{stem(args.model)}_{split}.parquet"
        pd.concat(preds[split], ignore_index=True).to_parquet(out, index=False)
        saved(out)
        info = {
            "model": args.model,
            "training": "LoRA fine-tuned in an earlier private benchmark (other sites); not trained on these areas",
            "split": split,
            "device": device,
            "technologies": techs,
            "libraries": library_versions(),
        }
        info_path = args.out / f"{stem(args.model)}_{split}.json"
        info_path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        saved(info_path)
        print(f"Wrote {out.name}", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    files = {"pv": args.pv_weights, "wind": args.wind_weights}
    if not all(files.values()):
        raise SystemExit("locally, give --pv-weights and --wind-weights (or queue it with rfl.backtest.jobs transfer)")
    run(args, weights=lambda tech: files[tech], source=lambda tech: {"file": str(files[tech])})


if __name__ == "__main__":
    main()
