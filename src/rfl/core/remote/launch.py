"""Queue a fine-tuning (default), zero-shot, transfer-test or LightGBM run on a ClearML agent.

The agent clones this repository at the current commit, so commit and push first.
Arguments after -- go unchanged to rfl.core.finetune, or with --job zeroshot to
rfl.core.zeroshot (e.g. -- --batch-size 8, or -- --covariates yes --split test).

    .venv\\Scripts\\python -m rfl.core.remote.launch --model chronos2 --queue <queue> --dataset-id <id>
    .venv\\Scripts\\python -m rfl.core.remote.launch --model t0 --queue <queue> --dataset-id <id> -- --batch-size 8
    .venv\\Scripts\\python -m rfl.core.remote.launch --job zeroshot --model tirex2 --queue <queue> --dataset-id <id> -- --covariates yes
    .venv\\Scripts\\python -m rfl.core.remote.launch --model chronos2 --queue <queue> --dataset-id <id> -- --seed 1
    .venv\\Scripts\\python -m rfl.core.remote.launch --job lgbm --queue <cpu queue> --dataset-id <id>
    .venv\\Scripts\\python -m rfl.core.remote.launch --job replay --queue <queue> --dataset-id <inputs id> -- --live chronos2

rfl.backtest.jobs queues all of phase 2's runs with this module.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tomllib

from rfl.core.remote import PROJECT, ROOT

REMOTE_SCRIPTS = {"finetune": "src/rfl/core/remote/task.py", "zeroshot": "src/rfl/core/remote/zeroshot_task.py",
                  "lgbm": "src/rfl/core/remote/lgbm_task.py", "transfer": "src/rfl/core/remote/transfer_task.py",
                  "replay": "src/rfl/core/remote/replay_task.py"}
MODELS = ["chronos2", "t0", "tirex2"]  # TTM-R3 needs its own environment (docs/plan.md)
# PyTorch >= 2.8 for tirex-2 (chronos-forecasting 3 needs >= 2.7). CUDA 12.6 builds still
# run on V100 (Volta); the CUDA 12.8 builds of PyTorch >= 2.8 do not.
DEFAULT_DOCKER = "pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime"
SKIP_PACKAGES: set[str] = set()


def package_name(requirement: str) -> str:
    return re.split(r"[\[<>=!~; ]", requirement, maxsplit=1)[0].lower()


def requirements(job: str = "finetune") -> list[str]:
    """The packages the agent installs: pyproject dependencies + remote extra, + zeroshot extra for the GPU jobs."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    reqs = project["dependencies"] + ([] if job == "lgbm" else extras["zeroshot"]) + extras["remote"]
    return [r for r in reqs if package_name(r) not in SKIP_PACKAGES]


def arg_overrides(parser: argparse.ArgumentParser, model: str, extra: list[str]) -> list[tuple[str, str]]:
    """Arguments as ClearML Args (dest, value); the model always, defaults left out."""
    defaults = vars(parser.parse_args(["--model", model]))
    given = vars(parser.parse_args(["--model", model, *extra]))
    return [(k, str(v)) for k, v in given.items() if k == "model" or v != defaults[k]]


def finetune_overrides(model: str, tech: str, extra: list[str]) -> list[tuple[str, str]]:
    """rfl.core.finetune arguments as ClearML Args."""
    from rfl.core.finetune.cli import build_parser

    return arg_overrides(build_parser(), model, ["--tech", tech, *extra])


def zeroshot_overrides(model: str, extra: list[str]) -> list[tuple[str, str]]:
    """rfl.core.zeroshot arguments as ClearML Args."""
    from rfl.core.zeroshot.run import build_parser

    return arg_overrides(build_parser(), model, extra)


def task_spec(job: str, model: str | None, tech: str, extra: list[str]) -> tuple[str, list[tuple[str, str]]]:
    """The task name and its ClearML Args (without the dataset id)."""
    if job == "replay":
        if model or tech != "both":
            raise SystemExit("--job replay takes no --model or --tech; give the replay's own arguments after --, e.g. -- --live chronos2")
        from rfl.live.replay import build_parser as rp_parser

        parser = rp_parser()
        defaults, given = vars(parser.parse_args([])), vars(parser.parse_args(extra))
        name = f"replay live={given['live'] or 'config'} device={given['device'] or 'auto'} threads={given['threads'] or 'all'}"
        return name, [(k, str(v)) for k, v in given.items() if v != defaults[k]]
    if job == "lgbm":
        if model or tech != "both" or extra:
            raise SystemExit("--job lgbm takes no --model, --tech or extra arguments")
        return "lightgbm", []
    if not model:
        raise SystemExit(f"--job {job} needs --model")
    if job == "transfer":
        if tech != "both":
            raise SystemExit("--tech is for fine-tuning; a transfer run covers both technologies")
        from rfl.backtest.transfer import build_parser as tr_parser

        return f"transfer {model}", arg_overrides(tr_parser(), model, extra)
    if job == "finetune":
        from rfl.core.finetune.cli import build_parser as ft_parser

        d = vars(ft_parser().parse_args(["--model", model, *extra]))
        fixed = f" fixed lr={d['fixed_lr']:g}" if d["fixed_lr"] is not None else ""
        return f"finetune {model} {tech} seed={d['seed']}{fixed}", finetune_overrides(model, tech, extra)
    if tech != "both":
        raise SystemExit("--tech is for fine-tuning; a zero-shot run covers both technologies")
    from rfl.core.zeroshot.run import build_parser as zs_parser

    d = vars(zs_parser().parse_args(["--model", model, *extra]))
    return f"zeroshot {model} covariates={d['covariates']} split={d['split']}", zeroshot_overrides(model, extra)


def secret(name: str) -> str | None:
    """An environment variable, else a NAME=value line of the git-ignored .env file."""
    if os.environ.get(name):
        return os.environ[name]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip("'\"") or None
    return None


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def git_state() -> dict:
    """Repository, branch and commit the agent will clone; refuses what it could not see."""
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Uncommitted changes: the agent would not see them. Commit and push first.")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "--remotes", "--contains", commit):
        raise SystemExit(f"Commit {commit[:8]} is not pushed: the agent could not check it out. Push first.")
    return {"repo": git("remote", "get-url", "origin"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "commit": commit}


def main(argv: list[str] | None = None) -> str | None:
    """Queue one run; returns its task id (None on --dry-run)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--job", choices=sorted(REMOTE_SCRIPTS), default="finetune")
    p.add_argument("--model", choices=MODELS, help="for the finetune, zeroshot and transfer jobs")
    p.add_argument("--tech", choices=["pv", "wind", "both"], default="both", help="fine-tuning only")
    p.add_argument("--queue", required=True, help="ClearML queue served by a GPU agent")
    p.add_argument("--dataset-id", required=True, help="from rfl.core.remote.upload_data")
    p.add_argument("--docker", default=DEFAULT_DOCKER, help="image the agent runs in (docker mode)")
    p.add_argument("--git-token-env", default=None,
                   help="variable (environment or .env) holding a GitHub token for the agent's clone. Only needed when the "
                        "agent has no git credentials of its own; the token is then stored in the task's docker "
                        "arguments, visible to everyone on the server.")
    p.add_argument("--dry-run", action="store_true", help="print what would be queued, queue nothing")
    args, extra = p.parse_known_args(argv)
    extra = [a for a in extra if a != "--"]

    task_name, overrides = task_spec(args.job, args.model, args.tech, extra)
    git_info = git_state()
    overrides += [("dataset_id", args.dataset_id)]
    docker_args = None
    if args.git_token_env:
        token = secret(args.git_token_env)
        if not token:
            raise SystemExit(f"{args.git_token_env} is set neither in the environment nor in .env.")
        docker_args = f"-e CLEARML_AGENT_GIT_USER=oauth2 -e CLEARML_AGENT_GIT_PASS={token}"

    spec = dict(
        project_name=PROJECT,
        task_name=task_name,
        task_type="inference" if args.job in ("zeroshot", "transfer", "replay") else "training",
        repo=git_info["repo"],
        branch=git_info["branch"],
        commit=git_info["commit"],
        script=REMOTE_SCRIPTS[args.job],
        packages=requirements(args.job),
        docker=args.docker,
        docker_args=docker_args,
        argparse_args=overrides,
        add_task_init_call=False,
    )
    shown = {k: ("<token>" if k == "docker_args" and v else v) for k, v in spec.items()}
    print("\n".join(f"{k}: {v}" for k, v in shown.items()))
    if args.dry_run:
        return None

    from clearml import Task

    task = Task.create(**spec)
    Task.enqueue(task, queue_name=args.queue)
    print(f"Queued task {task.id} on {args.queue}")
    print(task.get_output_log_web_page())
    return task.id


if __name__ == "__main__":
    main()
