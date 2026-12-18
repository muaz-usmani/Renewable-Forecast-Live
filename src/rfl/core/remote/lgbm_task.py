"""What the ClearML agent runs for the LightGBM baseline: fetch the dataset, train, upload.

Do not run this locally; queue it with rfl.core.remote.launch --job lgbm. It runs on CPU.
The prediction files and lightgbm_info.json are uploaded as artifacts as they are written;
rfl.core.remote.fetch puts them in data/predictions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repository root
if str(ROOT / "src") not in sys.path:  # the agent runs this file as a script from the cloned repo
    sys.path.insert(0, str(ROOT / "src"))

from rfl.core.lgbm import build_parser, write  # noqa: E402
from rfl.core.remote import PROJECT  # noqa: E402
from rfl.core.remote.task import upload_result  # noqa: E402


def main() -> None:
    from clearml import Dataset, Task

    os.chdir(ROOT)
    task = Task.init(project_name=PROJECT, task_name="lightgbm", auto_connect_frameworks=False)
    parser = build_parser()
    parser.add_argument("--dataset-id", required=True, help="ClearML dataset id from rfl.core.remote.upload_data")
    args = parser.parse_args()
    args.data = Path(Dataset.get(dataset_id=args.dataset_id).get_local_copy())
    print(f"Dataset {args.dataset_id} at {args.data}", flush=True)
    write(args, saved=lambda path: upload_result(task, path))


if __name__ == "__main__":
    main()
