"""What the ClearML agent runs for the replay (rfl.live.replay) with a model that needs torch.

Do not run this locally; queue it with python -m rfl.backtest.jobs replay. The dataset holds the
replay's inputs (rfl.backtest.jobs replay-upload): data/raw/smard, data/raw/openmeteo, the daily
capacity and the trained LightGBM models, in the same folders under data/. The report, the scores,
timing.json and every stored day are uploaded as artifacts; rfl.core.remote.fetch puts them back
in the same folder (--out) here.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repository root
if str(ROOT / "src") not in sys.path:  # the agent runs this file as a script from the cloned repo
    sys.path.insert(0, str(ROOT / "src"))

from rfl.core.remote import PROJECT  # noqa: E402
from rfl.core.remote.task import upload_result  # noqa: E402
from rfl.live import replay  # noqa: E402


def main() -> None:
    from clearml import Dataset, Task

    os.chdir(ROOT)
    task = Task.init(project_name=PROJECT, task_name="replay", auto_connect_frameworks=False)
    parser = replay.build_parser()
    parser.add_argument("--dataset-id", required=True, help="from rfl.backtest.jobs replay-upload")
    args = parser.parse_args()
    inputs = Path(Dataset.get(dataset_id=args.dataset_id).get_local_copy())
    shutil.copytree(inputs, ROOT / "data", dirs_exist_ok=True)
    print(f"Inputs {args.dataset_id} copied from {inputs} to {ROOT / 'data'}", flush=True)
    path = replay.run(args.days, args.end, args.out, live_model=args.live, device=args.device, threads=args.threads)
    out = path.parent
    for f in [path, out / "scores.parquet", out / "timing.json", *sorted((out / "forecasts").glob("*"))]:
        upload_result(task, f)
    print((out / "timing.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
