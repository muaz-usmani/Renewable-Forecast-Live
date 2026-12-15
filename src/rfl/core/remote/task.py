"""What the ClearML agent runs: fetch the dataset, fine-tune, upload the results.

Do not run this locally; queue it with rfl.core.remote.launch. The arguments are the
ones of rfl.core.finetune plus --dataset-id; they show up (and can be edited before a
re-run) under the task's Configuration > Args in the ClearML web UI.

On the server:
- console: the same progress lines as a local run;
- Scalars: validation CRPS (%) and training loss per learning-rate run;
- Artifacts: every file the local run writes (models/*.pt, per-technology
  predictions and info, the assembled data/predictions files, log, status),
  each uploaded as soon as it is written. rfl.core.remote.fetch puts them back in place.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repository root
if str(ROOT / "src") not in sys.path:  # the agent runs this file as a script from the cloned repo
    sys.path.insert(0, str(ROOT / "src"))

from rfl.core.finetune.run import Progress, build_parser, run  # noqa: E402
from rfl.core.remote import PROJECT  # noqa: E402


def upload_result(task, path: Path) -> None:
    """Upload a result file as a task artifact, recording its folder for rfl.core.remote.fetch."""
    path = Path(path).resolve()
    task.upload_artifact(
        name=path.name,
        artifact_object=path,
        metadata={"dir": path.parent.relative_to(ROOT).as_posix()},
        wait_on_upload=True,
    )


class ClearMLProgress(Progress):
    """Progress that also plots metrics and uploads result files to the ClearML task."""

    def __init__(self, out_dir: Path, model: str, plan: dict, *, task):
        super().__init__(out_dir, model, plan)
        self.task = task
        self.logger = task.get_logger()

    def metric(self, title: str, series: str, step: int, value: float) -> None:
        self.logger.report_scalar(title=title, series=series, value=value, iteration=step)

    def saved(self, path: Path) -> None:
        upload_result(self.task, path)


def main() -> None:
    from clearml import Dataset, Task

    os.chdir(ROOT)
    # On the agent this attaches to the queued task; its Args override the defaults below.
    task = Task.init(project_name=PROJECT, task_name="finetune", auto_connect_frameworks={"pytorch": False})
    parser = build_parser()
    parser.add_argument("--dataset-id", required=True, help="ClearML dataset id from rfl.core.remote.upload_data")
    args = parser.parse_args()
    args.data = Path(Dataset.get(dataset_id=args.dataset_id).get_local_copy())
    print(f"Dataset {args.dataset_id} at {args.data}", flush=True)
    run(args, progress_cls=lambda out_dir, model, plan: ClearMLProgress(out_dir, model, plan, task=task))


if __name__ == "__main__":
    main()
