"""Run phase 2's backtest: training and GPU work on ClearML, the rest here (README 5).

Steps, in order; each records what it did in data/backtest/jobs.json:

    upload     data/benchmark -> a ClearML dataset (again after every rebuild)
    local      persistence for val and test (a rule, nothing is trained: runs here in seconds)
    zeroshot   queue Chronos-2, TiRex-2 and t0-gamma, with and without weather, val and test
    lgbm       queue LightGBM (CPU)
    fetch      download the results of every finished task into data/predictions and data/finetune
    finetune   rank the zero-shot models on validation CRPS (with weather where the model takes it)
               and queue LoRA fine-tuning of the best --top, each with every --seeds
    status     the state of every recorded task

Then python -m rfl.backtest.select chooses the live model and python -m rfl.core.report writes
docs/results.md. The agent clones the pushed commit, so commit and push before queuing.

    python -m rfl.backtest.jobs upload
    python -m rfl.backtest.jobs local
    python -m rfl.backtest.jobs zeroshot --queue v100-1
    python -m rfl.backtest.jobs lgbm --queue default
    python -m rfl.backtest.jobs fetch
    python -m rfl.backtest.jobs finetune --queue v100-1 --top 3 --seeds 42 1 2
    python -m rfl.backtest.jobs fetch
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from rfl.core.evaluate import evaluate
from rfl.core.finetune.cli import SEED

STATE = Path("data/backtest/jobs.json")
ZEROSHOT_MODELS = ("chronos2", "tirex2", "t0")
FINETUNE_SEEDS = (SEED, 1, 2)
DONE = {"completed", "published"}
FAILED = {"failed", "stopped", "closed"}


def load_state(path: Path = STATE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"dataset_id": None, "tasks": []}


def save_state(state: dict[str, Any], path: Path = STATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def queue(state: dict[str, Any], args: argparse.Namespace, job: str, model: str | None = None, extra: list[str] | None = None,
          **record: Any) -> None:
    """Queue one run with rfl.core.remote.launch and record its task id."""
    from rfl.core.remote import launch

    if not state.get("dataset_id"):
        raise SystemExit("no dataset id: run `python -m rfl.backtest.jobs upload` first")
    argv = ["--job", job, "--queue", args.queue, "--dataset-id", state["dataset_id"]]
    argv += ["--model", model] if model else []
    argv += ["--", *extra] if extra else []
    if args.dry_run:
        argv.append("--dry-run")
    task_id = launch.main(argv)
    if task_id:
        state["tasks"].append({"id": task_id, "job": job, "model": model, "queue": args.queue,
                               "dataset_id": state["dataset_id"], "queued": now(), "fetched": None, **record})
        save_state(state, args.state)


def rank_zeroshot(pred_dir: Path, data_dir: Path, models=ZEROSHOT_MODELS) -> list[tuple[str, float]]:
    """Zero-shot models by validation CRPS (mean over technologies), best first.

    The weather variant is used where it exists, since fine-tuning always uses weather.
    """
    from rfl.core.dataset import load_benchmark

    series, forecasts, _ = load_benchmark(data_dir)
    out = []
    for m in models:
        path = next((p for p in (pred_dir / f"{m}_cov_val.parquet", pred_dir / f"{m}_nocov_val.parquet") if p.exists()), None)
        if path is None:
            continue
        r = evaluate(pd.read_parquet(path), series, forecasts, "val")
        out.append((m, float(r.technologies["crps"].mean())))
    return sorted(out, key=lambda x: x[1])


def cmd_upload(state: dict[str, Any], args: argparse.Namespace) -> None:
    from rfl.core.remote import upload_data

    state["dataset_id"] = upload_data.main(["--data", str(args.data)])
    state["dataset_uploaded"] = now()
    save_state(state, args.state)
    print(f"Recorded dataset {state['dataset_id']} in {args.state}")


def cmd_local(state: dict[str, Any], args: argparse.Namespace) -> None:
    from rfl.core.dataset import load_benchmark
    from rfl.core.persistence import persistence

    series, forecasts, _ = load_benchmark(args.data)
    args.predictions.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        path = args.predictions / f"persistence_{split}.parquet"
        persistence(series, forecasts, split).to_parquet(path, index=False)
        print(f"Wrote {path}")


def cmd_zeroshot(state: dict[str, Any], args: argparse.Namespace) -> None:
    for m in args.models:
        queue(state, args, "zeroshot", m)


def cmd_lgbm(state: dict[str, Any], args: argparse.Namespace) -> None:
    queue(state, args, "lgbm")


def cmd_finetune(state: dict[str, Any], args: argparse.Namespace) -> None:
    ranked = rank_zeroshot(args.predictions, args.data)
    if not ranked:
        raise SystemExit("no zero-shot validation predictions to rank: queue zeroshot and fetch first")
    print("Zero-shot validation CRPS: " + ", ".join(f"{m} {100 * c:.2f} %" for m, c in ranked))
    chosen = [m for m, _ in ranked[: args.top]]
    for m in chosen:
        for seed in args.seeds:
            queue(state, args, "finetune", m, ["--seed", str(seed)], seed=seed)


def cmd_fetch(state: dict[str, Any], args: argparse.Namespace) -> None:
    from clearml import Task

    from rfl.core.remote import fetch

    for t in state["tasks"]:
        status: str = str(Task.get_task(task_id=t["id"]).get_status())
        t["status"] = status
        if status in DONE and (args.force or not t.get("fetched")):
            fetch.main([t["id"], *(["--force"] if args.force else [])])
            t["fetched"] = now()
        elif status in FAILED:
            print(f"Task {t['id']} ({t['job']} {t.get('model') or ''}) {status}: not fetched")
        save_state(state, args.state)


def cmd_status(state: dict[str, Any], args: argparse.Namespace) -> None:
    from clearml import Task

    print(f"Dataset: {state.get('dataset_id')}")
    for t in state["tasks"]:
        status: str = str(Task.get_task(task_id=t["id"]).get_status())
        seed = f" seed {t['seed']}" if t.get("seed") is not None else ""
        print(f"  {t['id']}  {t['job']:<9} {t.get('model') or '':<9}{seed:<9} {status:<11} fetched: {t.get('fetched') or 'no'}")


COMMANDS = {"upload": cmd_upload, "local": cmd_local, "zeroshot": cmd_zeroshot, "lgbm": cmd_lgbm,
            "fetch": cmd_fetch, "finetune": cmd_finetune, "status": cmd_status}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--queue", help="ClearML queue (zeroshot, finetune: a GPU queue; lgbm: any)")
    p.add_argument("--models", nargs="+", default=list(ZEROSHOT_MODELS), choices=list(ZEROSHOT_MODELS), help="zeroshot")
    p.add_argument("--top", type=int, default=3, help="finetune: how many of the best zero-shot models")
    p.add_argument("--seeds", type=int, nargs="+", default=list(FINETUNE_SEEDS), help="finetune: one run per seed")
    p.add_argument("--force", action="store_true", help="fetch: download again, overwriting local files")
    p.add_argument("--dry-run", action="store_true", help="print what would be queued, queue nothing")
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--predictions", type=Path, default=Path("data/predictions"))
    p.add_argument("--state", type=Path, default=STATE)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in ("zeroshot", "lgbm", "finetune") and not args.queue:
        raise SystemExit(f"{args.command} needs --queue")
    COMMANDS[args.command](load_state(args.state), args)


if __name__ == "__main__":
    main()
