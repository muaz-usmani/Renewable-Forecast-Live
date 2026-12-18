"""Run phase 2's backtest: training and GPU work on ClearML, the rest here (docs/plan.md 5).

Steps; each records what it did in data/backtest/jobs.json:

    upload     data/benchmark -> a ClearML dataset (again after every rebuild)
    local      persistence for val and test (a rule, nothing is trained: runs here in seconds)
    zeroshot   queue Chronos-2, TiRex-2 and t0-gamma, with and without weather, val and test
    transfer   queue the transfer test (rfl.backtest.transfer): the same three models with the LoRA
               weights fine-tuned in the earlier private benchmark, as they are, with this
               dataset's weather. The weights are the refit of the newest finished task in that
               benchmark's ClearML project (--source-project) that holds them.
    lgbm       queue LightGBM (CPU)
    finetune   queue the LoRA fine-tuning of Chronos-2 on this data (phase 5, rfl.core.finetune), in
               fixed mode: the learning rate and epochs the earlier benchmark chose (CARRIED_OVER),
               one training per technology on train + val, with weather; test predictions and the
               adapter to go live. --search runs the full search instead.
    replay-upload  the replay's inputs (SMARD, weather, daily capacity, trained LightGBM) -> a ClearML dataset
    replay     queue the replay (rfl.live.replay) with --live (default chronos2), --device, --threads
    fetch      download the results of every finished task into data/predictions
    status     the state of every recorded task

Then python -m rfl.backtest.select chooses the live model and python -m rfl.core.report writes
docs/results.md. The agent clones the pushed commit, so commit and push before queuing.

    python -m rfl.backtest.jobs upload
    python -m rfl.backtest.jobs local
    python -m rfl.backtest.jobs zeroshot --queue v100-1
    python -m rfl.backtest.jobs transfer --queue v100-1
    python -m rfl.backtest.jobs lgbm --queue default
    python -m rfl.backtest.jobs finetune --queue v100-1
    python -m rfl.backtest.jobs fetch
    python -m rfl.backtest.jobs replay-upload
    python -m rfl.backtest.jobs replay --queue v100-1 --device cpu --threads 2
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rfl.backtest.transfer import weights_name

STATE = Path("data/backtest/jobs.json")
ZEROSHOT_MODELS = ("chronos2", "tirex2", "t0")
SOURCE_PROJECT = "Renewable-Forecast-Benchmark"  # the earlier benchmark's ClearML project
DONE = {"completed", "published"}
FAILED = {"failed", "stopped", "closed"}


def load_state(path: Path = STATE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"dataset_id": None, "tasks": []}


def save_state(state: dict[str, Any], path: Path = STATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


REPLAY_INPUTS = ("raw/smard", "raw/openmeteo", "models/lightgbm")  # under data/; plus the daily capacity


def queue(state: dict[str, Any], args: argparse.Namespace, job: str, model: str | None = None, extra: list[str] | None = None,
          dataset_key: str = "dataset_id", **record: Any) -> None:
    """Queue one run with rfl.core.remote.launch and record its task id."""
    from rfl.core.remote import launch

    if not state.get(dataset_key):
        upload = "replay-upload" if dataset_key == "replay_dataset_id" else "upload"
        raise SystemExit(f"no dataset id: run `python -m rfl.backtest.jobs {upload}` first")
    argv = ["--job", job, "--queue", args.queue, "--dataset-id", state[dataset_key]]
    argv += ["--model", model] if model else []
    argv += ["--", *extra] if extra else []
    if args.dry_run:
        argv.append("--dry-run")
    task_id = launch.main(argv)
    if task_id:
        state["tasks"].append({"id": task_id, "job": job, "model": model, "queue": args.queue,
                               "dataset_id": state[dataset_key], "queued": now(), "fetched": None, **record})
        save_state(state, args.state)


def newest_with(tasks: list[dict[str, Any]], artifact: str) -> dict[str, Any] | None:
    """The most recently completed task that holds the artifact."""
    have = [t for t in tasks if artifact in t["artifacts"]]
    return max(have, key=lambda t: t["completed"]) if have else None


def source_tasks(project: str, model: str) -> dict[str, str]:
    """Per technology, the id of the newest finished task in the project with the model's refit weights."""
    from clearml import Task

    found = [{"id": t.id, "completed": str(t.data.completed), "artifacts": set(t.artifacts)}
             for t in Task.get_tasks(project_name=project, task_filter={"status": ["completed", "published"]})]
    out = {}
    for tech in ("pv", "wind"):
        t = newest_with(found, weights_name(model, tech))
        if t is None:
            raise SystemExit(f"no finished task in {project} holds {weights_name(model, tech)}")
        out[tech] = t["id"]
    return out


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


FINETUNE_MODEL = "chronos2"  # docs/plan.md phase 5: only Chronos-2 is fine-tuned
# Decided 2026-12-18: no search here. The earlier benchmark's Chronos-2 fine-tuning chose learning
# rate 1e-4 for both technologies, best at step 1400 of 42770 solar examples and step 800 of 25662
# wind examples, batch size 4: 0.1309 and 0.1247 epochs. Epochs, not steps, carry over (as its refit).
CARRIED_OVER = {"lr": 1e-4, "epochs_pv": 0.1309, "epochs_wind": 0.1247}


def cmd_finetune(state: dict[str, Any], args: argparse.Namespace) -> None:
    extra = [] if args.search else ["--fixed-lr", f"{CARRIED_OVER['lr']:g}", "--fixed-epochs-pv", str(CARRIED_OVER["epochs_pv"]),
                                    "--fixed-epochs-wind", str(CARRIED_OVER["epochs_wind"])]
    extra += ["--seed", str(args.seed)] if args.seed is not None else []
    queue(state, args, "finetune", FINETUNE_MODEL, extra, seed=args.seed)


def cmd_transfer(state: dict[str, Any], args: argparse.Namespace) -> None:
    for m in args.models:
        src = source_tasks(args.source_project, m)
        print(f"{m}: weights from task {src['pv']} (pv) and {src['wind']} (wind)")
        queue(state, args, "transfer", m, ["--pv-task", src["pv"], "--wind-task", src["wind"]], weights_from=src)


def replay_files(root: Path = Path("data")) -> list[tuple[Path, str]]:
    """(local folder or file, path in the dataset) for the replay's inputs; refuses if one is missing."""
    from rfl.ingest import capacity

    out = [(root / d, d) for d in REPLAY_INPUTS]
    cap = capacity.path(root / "standard" / "mastr")
    out.append((cap, cap.relative_to(root).parent.as_posix()))
    missing = [str(p) for p, _ in out if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run python -m rfl.rebuild, and python -m rfl.live.replay once (trains LightGBM)")
    return out


def cmd_replay_upload(state: dict[str, Any], args: argparse.Namespace) -> None:
    from clearml import Dataset

    from rfl.core.remote import PROJECT

    files = replay_files()
    ds = Dataset.create(dataset_name="replay inputs", dataset_project=PROJECT,
                        description="rfl.live.replay inputs: " + ", ".join(d for _, d in files))
    for path, dest in files:
        ds.add_files(path, dataset_path=dest)
    ds.upload()
    ds.finalize()
    state["replay_dataset_id"] = str(ds.id)
    state["replay_dataset_uploaded"] = now()
    save_state(state, args.state)
    print(f"Recorded replay inputs {ds.id} in {args.state}")


def cmd_replay(state: dict[str, Any], args: argparse.Namespace) -> None:
    extra = ["--live", args.live, "--out", f"data/replay_{args.live}"]
    extra += ["--device", args.device] if args.device else []
    extra += ["--threads", str(args.threads)] if args.threads else []
    queue(state, args, "replay", None, extra, dataset_key="replay_dataset_id", live=args.live, device=args.device,
          threads=args.threads)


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


COMMANDS = {"upload": cmd_upload, "local": cmd_local, "zeroshot": cmd_zeroshot, "transfer": cmd_transfer,
            "lgbm": cmd_lgbm, "finetune": cmd_finetune, "fetch": cmd_fetch, "status": cmd_status, "replay-upload": cmd_replay_upload, "replay": cmd_replay}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--queue", help="ClearML queue (zeroshot, transfer: a GPU queue; lgbm: any)")
    p.add_argument("--models", nargs="+", default=list(ZEROSHOT_MODELS), choices=list(ZEROSHOT_MODELS), help="zeroshot, transfer")
    p.add_argument("--source-project", default=SOURCE_PROJECT, help="transfer: ClearML project holding the earlier weights")
    p.add_argument("--force", action="store_true", help="fetch: download again, overwriting local files")
    p.add_argument("--dry-run", action="store_true", help="print what would be queued, queue nothing")
    p.add_argument("--seed", type=int, default=None, help="finetune: another seed than the default")
    p.add_argument("--search", action="store_true", help="finetune: learning-rate search and validation run instead of fixed mode")
    p.add_argument("--live", default="chronos2", help="replay: the live model for the run")
    p.add_argument("--device", default=None, help="replay: cpu or cuda (default: cuda if available)")
    p.add_argument("--threads", type=int, default=None, help="replay: torch CPU threads, e.g. 2 as on a GitHub runner")
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--predictions", type=Path, default=Path("data/predictions"))
    p.add_argument("--state", type=Path, default=STATE)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command in ("zeroshot", "transfer", "lgbm", "finetune", "replay") and not args.queue:
        raise SystemExit(f"{args.command} needs --queue")
    COMMANDS[args.command](load_state(args.state), args)


if __name__ == "__main__":
    main()
