"""What the ClearML agent runs for the transfer test (rfl.backtest.transfer): fetch the dataset
and the earlier benchmark's refit weights, predict, upload.

Do not run this locally; queue it with rfl.backtest.jobs transfer. The weights come from the
ClearML tasks given by --pv-task and --wind-task; their ids and file hashes are recorded in the
prediction info. Prediction files are uploaded as artifacts; rfl.core.remote.fetch puts them in
data/predictions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repository root
if str(ROOT / "src") not in sys.path:  # the agent runs this file as a script from the cloned repo
    sys.path.insert(0, str(ROOT / "src"))

from rfl.backtest.transfer import build_parser, run, weights_name  # noqa: E402
from rfl.core.remote import PROJECT  # noqa: E402
from rfl.core.remote.task import upload_result  # noqa: E402


def main() -> None:
    from clearml import Dataset, Task

    os.chdir(ROOT)
    task = Task.init(project_name=PROJECT, task_name="transfer", auto_connect_frameworks={"pytorch": False})
    parser = build_parser()
    parser.add_argument("--dataset-id", required=True, help="ClearML dataset id from rfl.core.remote.upload_data")
    args = parser.parse_args()
    tasks = {"pv": args.pv_task, "wind": args.wind_task}
    if not all(tasks.values()):
        raise SystemExit("--pv-task and --wind-task are required on the agent")
    args.data = Path(Dataset.get(dataset_id=args.dataset_id).get_local_copy())
    print(f"Dataset {args.dataset_id} at {args.data}", flush=True)

    def weights(tech: str) -> Path:
        name = weights_name(args.model, tech)
        return Path(Task.get_task(task_id=tasks[tech]).artifacts[name].get_local_copy(raise_on_error=True))

    def source(tech: str) -> dict:
        return {"clearml_task": tasks[tech], "artifact": weights_name(args.model, tech)}

    run(args, weights, source, saved=lambda path: upload_result(task, path))


if __name__ == "__main__":
    main()
