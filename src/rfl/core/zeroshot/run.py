"""Run one zero-shot model and write its predictions (protocol 4.1).

Writes data/predictions/<model>_<cov|nocov>_<split>.parquet in the evaluation
format (delivery-day rows only), plus a .json file with the run settings.

Usage (TTM-R3 from its own environment, the others from .venv):
    .venv\\Scripts\\python -m rfl.core.zeroshot --model chronos2
    .venv\\Scripts\\python -m rfl.core.zeroshot --model tirex2 --covariates no --split val
    .venv-ttm\\Scripts\\python -m rfl.core.zeroshot --model ttm --covariates no
"""

from __future__ import annotations

import argparse
import json
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from rfl.core.dataset import LEAD_STEPS, load_benchmark
from rfl.core.evaluate import QCOLS
from rfl.core.zeroshot import models
from rfl.core.zeroshot.batch import covariate_columns, iter_batches

TECHS = ("pv", "wind")


def postprocess(q: np.ndarray) -> np.ndarray:
    """Same for every model: quantiles in order, no negative power."""
    if not np.isfinite(q).all():
        raise ValueError("model returned non-finite values")
    return np.clip(np.sort(q, axis=-1), 0.0, None)


def predict_split(
    adapter: models.Adapter,
    series: pd.DataFrame,
    forecasts: pd.DataFrame,
    meta: dict,
    split: str,
    with_covariates: bool,
    batch_size: int = 256,
    progress: bool = False,
) -> tuple[pd.DataFrame, dict]:
    if with_covariates and not adapter.supports_covariates:
        raise ValueError(f"{adapter.display_name} takes no covariates zero-shot: run it with covariates off")
    scored = forecasts[forecasts["scored"] & (forecasts["split"] == split)]
    total, done, start = len(scored), 0, time.time()
    label = f"{adapter.name}_{'cov' if with_covariates else 'nocov'}_{split}"
    frames, used = [], {}
    for tech in TECHS:
        cov = covariate_columns(meta, tech) if with_covariates else None
        used[tech] = cov or []
        for batch in iter_batches(series, forecasts, split, tech, cov, batch_size):
            q = postprocess(adapter.predict(batch))
            done += len(batch)
            if progress:
                report_progress(label, tech, done, total, time.time() - start)
            if q.shape != (len(batch), batch.times.shape[1], len(QCOLS)):
                raise ValueError(f"{adapter.name}: prediction shape {q.shape}")
            q, times = q[:, LEAD_STEPS:], batch.times[:, LEAD_STEPS:]  # keep the scored delivery day
            n_steps = times.shape[1]
            df = pd.DataFrame(
                {
                    "site": np.repeat(batch.keys["site"].to_numpy(), n_steps),
                    "issue_time": np.repeat(batch.keys["issue_time"].to_numpy(), n_steps),
                    "time": times.ravel(),
                }
            )
            df[QCOLS] = q.reshape(-1, len(QCOLS))
            frames.append(df)
    return pd.concat(frames, ignore_index=True), used


def report_progress(label: str, tech: str, done: int, total: int, elapsed: float) -> None:
    left = elapsed / done * (total - done)
    print(
        f"  {label} [{tech}] {done}/{total} forecasts ({100 * done / total:.0f}%), "
        f"{elapsed / 60:.1f} min elapsed, ~{left / 60:.1f} min left",
        flush=True,
    )


def library_versions() -> dict:
    out = {}
    for pkg in ("torch", "chronos-forecasting", "tirex-2", "tfc-t0", "granite-tsfm", "transformers"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(models.REGISTRY))
    p.add_argument("--covariates", choices=["yes", "no", "both"], default="both")
    p.add_argument("--split", choices=["val", "test", "both"], default="both")
    p.add_argument("--device", default=None, help="override the model's default device")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--out", type=Path, default=Path("data/predictions"))
    return p


def run(args: argparse.Namespace, saved=lambda path: None) -> None:
    """Zero-shot predictions for the chosen modes and splits; saved(path) is called for every file written."""
    series, forecasts, meta = load_benchmark(args.data)
    adapter = models.load(args.model, args.device)
    modes = {"yes": [True], "no": [False], "both": [False, True]}[args.covariates]
    if not adapter.supports_covariates and True in modes:
        if args.covariates == "yes":
            raise SystemExit(f"{adapter.display_name} takes no covariates zero-shot")
        print(f"{adapter.display_name} takes no covariates zero-shot: running without covariates only")
        modes = [False]
    splits = ["val", "test"] if args.split == "both" else [args.split]

    args.out.mkdir(parents=True, exist_ok=True)
    for with_cov in modes:
        for split in splits:
            stem = f"{adapter.name}_{'cov' if with_cov else 'nocov'}_{split}"
            t = time.time()
            pred, used = predict_split(
                adapter, series, forecasts, meta, split, with_cov, args.batch_size, progress=not args.quiet
            )
            seconds = time.time() - t
            pred.to_parquet(args.out / f"{stem}.parquet", index=False)
            saved(args.out / f"{stem}.parquet")
            info = {
                **adapter.info(),
                "training": "none (zero-shot): pretrained weights as released, not trained on our sites",
                "split": split,
                "covariates": used,
                "forecasts": int(pred[["site", "issue_time"]].drop_duplicates().shape[0]),
                "seconds": round(seconds, 1),
                "libraries": library_versions(),
            }
            (args.out / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            saved(args.out / f"{stem}.json")
            print(f"Wrote {stem}: {info['forecasts']} forecasts in {seconds:.0f} s")


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
