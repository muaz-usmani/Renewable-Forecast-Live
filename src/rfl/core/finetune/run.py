"""Stage 2: LoRA fine-tuning of one foundation model, per technology (protocol 4.2).

For each technology:
1. Validation runs, one per learning rate: fine-tune on train-year examples and
   evaluate the val-year CRPS on a fixed subset of scored val-year forecasts every
   --eval-every steps (step 0 = zero-shot). Stop after --patience evaluations
   without improvement; keep the best step.
2. The learning rate with the lowest validation CRPS wins. Its best weights give
   the val-year predictions (all scored forecasts).
3. Refit: fresh LoRA on the pretrained weights, trained on train- and val-year
   examples with the winning learning rate for the same number of epochs as the
   best validation run (best step x refit examples / validation-run examples). It
   gives the test-year predictions.

Fixed mode (--fixed-lr with --fixed-epochs-pv/-wind): no search and no validation run. One
training per technology on train- and val-year examples, with that learning rate for that many
epochs (steps = epochs x examples / batch size), gives the refit weights and the test-year
predictions only. For settings carried over from an earlier run.

--seed sets the LoRA initialisation and the order of the training examples. The
default seed writes the usual file names; any other seed adds _seed<n> to every file
(e.g. chronos2_ft_cov_seed1_val.parquet), so the runs of several seeds sit side by
side and rfl.core.report gives their mean and spread.

The years come from config.toml.

Progress: one line per evaluation (and every --log-every steps) on screen and in
data/finetune/<model>.log; the current state, with time estimates, in
data/finetune/<model>_status.json.

Usage:
    .venv\\Scripts\\python -m rfl.core.finetune --model chronos2
    .venv\\Scripts\\python -m rfl.core.finetune --model t0
    .venv\\Scripts\\python -m rfl.core.finetune --model tirex2   # needs about 14 GB of GPU memory at batch size 4
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from rfl import config
from rfl.core.dataset import LEAD_STEPS, delivery_rows, load_benchmark
from rfl.core.evaluate import QCOLS, QUANTILES
from rfl.core.finetune.cli import LEARNING_RATES, SEED, run_name
from rfl.core.finetune.cli import build_parser as _build_parser
from rfl.core.finetune.examples import ExampleSource
from rfl.core.finetune.models import LORA_ALPHA, LORA_RANK, MODELS, FineTunable
from rfl.core.zeroshot.batch import covariate_columns, iter_batches
from rfl.core.zeroshot.run import postprocess

__all__ = ["LEARNING_RATES", "SEED", "Progress", "build_parser", "run", "run_name", "train"]
TECHS = ("pv", "wind")
VAL_EVERY_NTH_DAY = 7  # validation subset: scored val-year forecasts on every 7th delivery day
MIN_DELTA = 1e-5  # CRPS improvement (in capacity units) that resets the patience


def fmt_duration(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "unknown yet"
    seconds = max(0, int(seconds))
    h, rest = divmod(seconds, 3600)
    return f"{h}h{rest // 60:02d}m" if h else f"{rest // 60}m{rest % 60:02d}s"


class Progress:
    """Log lines and a JSON status file with time estimates."""

    def __init__(self, out_dir: Path, model: str, plan: dict):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = out_dir / f"{model}.log"
        self.status_path = out_dir / f"{model}_status.json"
        self.start = time.time()
        self.status = {"model": model, "started": datetime.now().isoformat(timespec="seconds"), "plan": plan}
        self.step_seconds: list[float] = []
        self.eval_seconds: list[float] = []

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def update(self, **fields) -> None:
        self.status.update(fields)
        self.status["elapsed"] = fmt_duration(time.time() - self.start)
        self.status["updated"] = datetime.now().isoformat(timespec="seconds")
        self.status_path.write_text(json.dumps(self.status, indent=2, default=str), encoding="utf-8")

    # Hooks for a tracking layer (rfl.core.remote): no-ops here.
    def metric(self, title: str, series: str, step: int, value: float) -> None:
        """A scalar to plot (validation CRPS, training loss)."""

    def saved(self, path: Path) -> None:
        """A result file was written (model, predictions, info, log)."""

    def sec_per_step(self) -> float:
        recent = self.step_seconds[-50:]
        return float(np.mean(recent)) if recent else float("nan")

    def sec_per_eval(self) -> float:
        return float(np.mean(self.eval_seconds)) if self.eval_seconds else float("nan")


def pinball(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    q = torch.as_tensor(QUANTILES, dtype=pred.dtype, device=pred.device)
    diff = torch.nan_to_num(y).unsqueeze(-1) - pred
    loss = torch.maximum(q * diff, (q - 1) * diff).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def predict_forecasts(model: FineTunable, series, forecasts, split, tech, covariates, batch_size) -> pd.DataFrame:
    """Predictions in the evaluation format (delivery-day rows) for the given forecasts."""
    model.module.eval()
    adapter = model.adapter()
    frames = []
    for batch in iter_batches(series, forecasts, split, tech, covariates, batch_size):
        q = postprocess(adapter.predict(batch))[:, LEAD_STEPS:]
        times = batch.times[:, LEAD_STEPS:]
        n = times.shape[1]
        df = pd.DataFrame(
            {
                "site": np.repeat(batch.keys["site"].to_numpy(), n),
                "issue_time": np.repeat(batch.keys["issue_time"].to_numpy(), n),
                "time": times.ravel(),
            }
        )
        df[QCOLS] = q.reshape(-1, len(QCOLS))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def subset_crps(pred: pd.DataFrame, series: pd.DataFrame, forecasts: pd.DataFrame) -> float:
    """CRPS of predictions on the given forecasts: per site first, then mean over sites."""
    rows = delivery_rows(forecasts).ravel()
    y = series["target"].to_numpy()[rows]
    keep = series["scored_step"].to_numpy()[rows] & ~np.isnan(y)
    q = pred[QCOLS].to_numpy()
    diff = y[:, None] - q
    crps = 2 * np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).mean(axis=1)
    site = series["site"].to_numpy()[rows]
    per_site = pd.Series(crps[keep]).groupby(site[keep]).mean()
    return float(per_site.mean())


def fresh(model: FineTunable, seed: int) -> None:
    """Pretrained weights with LoRA layers initialised from the seed."""
    torch.manual_seed(seed)
    model.reset()
    model.module.to(model.device)


def train(
    model: FineTunable,
    source: ExampleSource,
    starts: np.ndarray,
    lr: float,
    batch_size: int,
    progress: Progress,
    label: str,
    *,
    max_steps: int,
    seed: int = SEED,
    evaluate=None,
    eval_every: int = 0,
    patience: int = 0,
    log_every: int = 50,
    remaining_after=0.0,
) -> dict:
    """Fine-tune for max_steps, or until early stopping when evaluate is given.

    remaining_after: time expected after this run, in seconds, or a function giving it.
    """
    after = remaining_after if callable(remaining_after) else (lambda: remaining_after)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=0.0)
    history: list[dict] = []
    best: dict[str, Any] = {"crps": np.inf, "step": 0, "state": model.lora_state()}
    losses: list[float] = []
    order, pos, wait = rng.permutation(len(starts)), 0, 0

    def do_eval(step: int) -> bool:
        nonlocal wait
        t = time.time()
        crps = evaluate()
        progress.eval_seconds.append(time.time() - t)
        improved = crps < best["crps"] - MIN_DELTA
        if crps < best["crps"]:
            best.update(crps=crps, step=step, state=model.lora_state())
        wait = 0 if improved else wait + 1
        history.append({"step": step, "val_crps": crps, "train_loss": float(np.mean(losses)) if losses else None})
        progress.metric("val CRPS (%)", label, step, 100 * crps)
        if losses:
            progress.metric("train loss", label, step, history[-1]["train_loss"])
        losses.clear()
        left = (max_steps - step) * progress.sec_per_step() + (max_steps - step) / eval_every * progress.sec_per_eval()
        progress.log(
            f"{label} step {step}/{max_steps}: val CRPS {100 * crps:.3f}% (best {100 * best['crps']:.3f}% at step "
            f"{best['step']}), patience {wait}/{patience}, {progress.sec_per_step():.2f} s/step"
        )
        progress.update(
            current={"phase": label, "step": step, "max_steps": max_steps, "lr": lr, "val_crps": crps,
                     "best_crps": best["crps"], "best_step": best["step"], "patience_used": f"{wait}/{patience}"},
            eta_this_run_at_most=fmt_duration(left),
            eta_total_at_most=fmt_duration(left + after()),
        )
        return wait >= patience

    if evaluate is not None and do_eval(0):
        return {"best": best, "history": history, "steps": 0}

    step = 0
    for step in range(1, max_steps + 1):
        if pos + batch_size > len(order):
            order, pos = rng.permutation(len(starts)), 0
        idx = order[pos : pos + batch_size]
        pos += batch_size
        t = time.time()
        model.module.train()
        batch = source.batch(starts[idx])
        pred = model.forward(batch)
        loss = pinball(pred, torch.from_numpy(batch.future).to(pred.device), torch.from_numpy(batch.loss_mask).to(pred.device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        progress.step_seconds.append(time.time() - t)
        losses.append(loss.item())

        if evaluate is not None and step % eval_every == 0:
            if do_eval(step):
                break
        elif step % log_every == 0:
            left = (max_steps - step) * progress.sec_per_step()
            progress.metric("train loss", label, step, float(np.mean(losses[-log_every:])))
            progress.log(f"{label} step {step}/{max_steps}: train loss {np.mean(losses[-log_every:]):.5f}, "
                         f"{progress.sec_per_step():.2f} s/step, ~{fmt_duration(left)} left in this run")
            progress.update(current={"phase": label, "step": step, "max_steps": max_steps, "lr": lr},
                            eta_this_run=fmt_duration(left), eta_total_at_most=fmt_duration(left + after()))
    return {"best": best, "history": history, "steps": step}


def training_description() -> dict[str, str]:
    s = config.splits()
    return {"val": f"LoRA fine-tuned on {s.span('train')}, steps and learning rate tuned on {s.span('val')}",
            "test": f"LoRA fine-tuned on {s.span('train', 'val')}"}


def run_tech(model, series, forecasts, meta, tech, args, progress: Progress, techs_left: int) -> dict:
    years = config.splits()
    run = run_name(model.name, args.seed)
    covariates = covariate_columns(meta, tech)
    source = ExampleSource(series, tech, covariates)
    train_starts, refit_starts = source.start_rows(("train",)), source.start_rows(("train", "val"))
    f = forecasts[forecasts["scored"] & (forecasts["asset_type"] == tech)]
    val_all = f[f["split"] == "val"]
    val_subset = val_all[pd.to_datetime(val_all["delivery_date"]).map(pd.Timestamp.toordinal) % VAL_EVERY_NTH_DAY == 0]
    progress.log(
        f"{model.display_name} [{tech}]: {len(train_starts)} training examples ({years.span('train')}), {len(refit_starts)} refit "
        f"examples ({years.span('train', 'val')}), validation subset {len(val_subset)} of {len(val_all)} forecasts, "
        f"{len(covariates)} covariates, {model.n_trainable / 1e6:.2f}M LoRA parameters"
    )

    def evaluate():
        pred = predict_forecasts(model, series, val_subset, "val", tech, covariates, args.predict_batch_size)
        return subset_crps(pred, series, val_subset)

    # Upper bounds (no early stopping) for the time after the current run.
    def per_run() -> float:
        return args.max_steps * progress.sec_per_step() + args.max_steps / args.eval_every * progress.sec_per_eval()

    def refit_estimate() -> float:
        return args.max_steps * len(refit_starts) / max(len(train_starts), 1) * progress.sec_per_step()

    def later_techs() -> float:
        return techs_left * (len(args.lrs) * per_run() + refit_estimate())

    def remaining(lr_runs_left: int) -> float:
        return lr_runs_left * per_run() + refit_estimate() + later_techs()

    runs = {}
    for i, lr in enumerate(args.lrs, start=1):
        fresh(model, args.seed)
        label = f"{run} [{tech}] lr {lr:g} ({i}/{len(args.lrs)})"
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        t = time.time()
        result = train(model, source, train_starts, lr, args.batch_size, progress, label, max_steps=args.max_steps,
                       seed=args.seed, evaluate=evaluate, eval_every=args.eval_every, patience=args.patience,
                       remaining_after=lambda i=i: remaining(len(args.lrs) - i))
        result["seconds"] = round(time.time() - t, 1)
        result["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
        runs[lr] = result
        progress.log(f"{label} done: best val CRPS {100 * result['best']['crps']:.3f}% at step "
                     f"{result['best']['step']} ({fmt_duration(result['seconds'])})")

    best_lr = min(runs, key=lambda lr: runs[lr]["best"]["crps"])
    best_step = runs[best_lr]["best"]["step"]
    progress.log(f"{run} [{tech}]: best lr {best_lr:g}, step {best_step}; predicting all {years.val} forecasts")
    fresh(model, args.seed)
    model.load_lora_state(runs[best_lr]["best"]["state"])
    common = {"technology": tech, "covariates": covariates, "learning_rate": best_lr, "batch_size": args.batch_size,
              "seed": args.seed}
    val_path = model.save(args.work / "models" / f"{run}_{tech}_val.pt", **common, steps=best_step,
                          trained_on=years.span("train"), used_for=f"{years.val} predictions (validation run, best step)")
    progress.log(f"Saved {val_path}")
    progress.saved(val_path)
    val_pred = predict_forecasts(model, series, val_all, "val", tech, covariates, args.predict_batch_size)

    refit_steps = int(round(best_step * len(refit_starts) / max(len(train_starts), 1)))
    label = f"{run} [{tech}] refit lr {best_lr:g}"
    fresh(model, args.seed)
    t = time.time()
    if refit_steps > 0:
        train(model, source, refit_starts, best_lr, args.batch_size, progress, label, max_steps=refit_steps,
              seed=args.seed, log_every=args.log_every, remaining_after=later_techs)
    refit_seconds = round(time.time() - t, 1)
    refit_path = model.save(args.work / "models" / f"{run}_{tech}_refit.pt", **common, steps=refit_steps,
                            trained_on=years.span("train", "val"), used_for=f"{years.test} predictions; the model to reuse")
    progress.log(f"{label}: {refit_steps} steps done ({fmt_duration(refit_seconds)}); saved {refit_path}; predicting {years.test}")
    progress.saved(refit_path)
    test_pred = predict_forecasts(model, series, f[f["split"] == "test"], "test", tech, covariates, args.predict_batch_size)
    return {
        "val_pred": val_pred,
        "test_pred": test_pred,
        "info": {
            "covariates": covariates,
            "examples": {"validation_run": int(len(train_starts)), "refit": int(len(refit_starts))},
            "validation_subset_forecasts": int(len(val_subset)),
            "learning_rates": {
                f"{lr:g}": {
                    "best_val_crps": r["best"]["crps"],
                    "best_step": r["best"]["step"],
                    "steps_run": r["steps"],
                    "seconds": r["seconds"],
                    "peak_gpu_gb": r["peak_gpu_gb"],
                    "history": r["history"],
                }
                for lr, r in runs.items()
            },
            "best_lr": best_lr,
            "best_step": best_step,
            "refit_steps": refit_steps,
            "refit_seconds": refit_seconds,
            "saved_models": {"val": str(val_path), "refit": str(refit_path)},
        },
    }


def fixed_steps(epochs: float, n_examples: int, batch_size: int) -> int:
    return max(1, int(round(epochs * n_examples / batch_size)))


def run_tech_fixed(model, series, forecasts, meta, tech, args, progress: Progress, techs_left: int) -> dict:
    """Fixed mode: one training on train + val with the given learning rate and epochs; test predictions only."""
    years = config.splits()
    run = run_name(model.name, args.seed)
    covariates = covariate_columns(meta, tech)
    source = ExampleSource(series, tech, covariates)
    starts = source.start_rows(("train", "val"))
    epochs = args.fixed_epochs_pv if tech == "pv" else args.fixed_epochs_wind
    steps = fixed_steps(epochs, len(starts), args.batch_size)
    lr = args.fixed_lr
    progress.log(f"{model.display_name} [{tech}] fixed: lr {lr:g}, {epochs:g} epochs = {steps} steps over {len(starts)} examples "
                 f"({years.span('train', 'val')}), {len(covariates)} covariates, {model.n_trainable / 1e6:.2f}M LoRA parameters")
    label = f"{run} [{tech}] fixed lr {lr:g}"
    fresh(model, args.seed)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t = time.time()
    train(model, source, starts, lr, args.batch_size, progress, label, max_steps=steps, seed=args.seed, log_every=args.log_every,
          remaining_after=lambda: techs_left * steps * progress.sec_per_step())
    seconds = round(time.time() - t, 1)
    path = model.save(args.work / "models" / f"{run}_{tech}_refit.pt", technology=tech, covariates=covariates, learning_rate=lr,
                      batch_size=args.batch_size, seed=args.seed, steps=steps, epochs=epochs, settings="fixed",
                      trained_on=years.span("train", "val"), used_for=f"{years.test} predictions; the model to reuse")
    progress.log(f"{label}: {steps} steps done ({fmt_duration(seconds)}); saved {path}; predicting {years.test}")
    progress.saved(path)
    f = forecasts[forecasts["scored"] & (forecasts["asset_type"] == tech)]
    test_pred = predict_forecasts(model, series, f[f["split"] == "test"], "test", tech, covariates, args.predict_batch_size)
    return {
        "val_pred": None,
        "test_pred": test_pred,
        "info": {
            "covariates": covariates,
            "mode": "fixed",
            "examples": {"refit": int(len(starts))},
            "learning_rate": lr,
            "epochs": epochs,
            "refit_steps": steps,
            "refit_seconds": seconds,
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            "saved_models": {"refit": str(path)},
        },
    }


def check_fixed(args: argparse.Namespace, techs: list[str]) -> None:
    if args.fixed_lr is None:
        if args.fixed_epochs_pv is not None or args.fixed_epochs_wind is not None:
            raise SystemExit("--fixed-epochs-pv/-wind need --fixed-lr")
        return
    missing = [t for t in techs if (args.fixed_epochs_pv if t == "pv" else args.fixed_epochs_wind) is None]
    if missing:
        raise SystemExit(f"--fixed-lr needs --fixed-epochs-{'/'.join(missing)}")


def build_parser() -> argparse.ArgumentParser:
    return _build_parser(__doc__)


def run(args: argparse.Namespace, progress_cls=Progress) -> None:
    """Fine-tune one model for the chosen technologies; progress_cls(work_dir, model, plan) tracks it."""
    techs = list(TECHS) if args.tech == "both" else [args.tech]
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    check_fixed(args, techs)
    fixed = args.fixed_lr is not None
    run_stem = run_name(args.model, args.seed)
    if fixed:
        plan = {"techs": techs, "seed": args.seed, "mode": "fixed", "learning_rate": args.fixed_lr,
                "epochs": {"pv": args.fixed_epochs_pv, "wind": args.fixed_epochs_wind}, "batch_size": args.batch_size,
                "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA}}
    else:
        plan = {"techs": techs, "seed": args.seed, "learning_rates": args.lrs, "max_steps": args.max_steps, "eval_every": args.eval_every,
                "patience": args.patience, "batch_size": args.batch_size, "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA}}
    progress = progress_cls(args.work, run_stem, plan)
    progress.log(f"Fine-tuning {run_stem}: {json.dumps(plan)}")
    series, forecasts, meta = load_benchmark(args.data)
    model = MODELS[args.model](args.device)

    for i, tech in enumerate(techs):
        res = (run_tech_fixed if fixed else run_tech)(model, series, forecasts, meta, tech, args, progress, techs_left=len(techs) - i - 1)
        for split in ("val", "test"):
            if res[f"{split}_pred"] is None:
                continue
            path = args.work / f"{run_stem}_{tech}_{split}.parquet"
            res[f"{split}_pred"].to_parquet(path, index=False)
            progress.saved(path)
        info_path = args.work / f"{run_stem}_{tech}_info.json"
        info_path.write_text(json.dumps(res["info"], indent=2, default=float), encoding="utf-8")
        progress.saved(info_path)
        progress.update(done_techs=techs[: i + 1])

    # Assemble the benchmark prediction files once both technologies exist (fixed mode: test only).
    splits = ("test",) if fixed else ("val", "test")
    parts = {t: [args.work / f"{run_stem}_{t}_{s}.parquet" for s in splits] for t in TECHS}
    if all(path.exists() for paths in parts.values() for path in paths):
        args.out.mkdir(parents=True, exist_ok=True)
        stem = "_".join([f"{args.model}_ft_cov", *([] if args.seed == SEED else [f"seed{args.seed}"])])
        for j, split in enumerate(splits):
            path = args.out / f"{stem}_{split}.parquet"
            pd.concat([pd.read_parquet(parts[t][j]) for t in TECHS], ignore_index=True).to_parquet(path, index=False)
            progress.saved(path)
        years = config.splits()
        training = ({"test": f"LoRA fine-tuned on {years.span('train', 'val')}, learning rate and epochs carried over from an "
                             "earlier benchmark"} if fixed else training_description())
        info = {
            "model": model.display_name,
            "checkpoint": model.checkpoint,
            "training": training,
            "seed": args.seed,
            "plan": plan,
            "technologies": {t: json.loads((args.work / f"{run_stem}_{t}_info.json").read_text(encoding="utf-8")) for t in TECHS},
        }
        (args.out / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        progress.saved(args.out / f"{stem}.json")
        progress.log(f"Wrote {stem}_val.parquet and {stem}_test.parquet to {args.out}")
    progress.update(finished=datetime.now().isoformat(timespec="seconds"))
    progress.log(f"Finished in {fmt_duration(time.time() - progress.start)}")
    progress.saved(progress.log_path)
    progress.saved(progress.status_path)


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
