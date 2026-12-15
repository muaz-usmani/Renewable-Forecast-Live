"""What the ClearML agent runs for a zero-shot job: fetch the dataset, predict, upload.

Do not run this locally; queue it with rfl.core.remote.launch --job zeroshot. The
arguments are the ones of rfl.core.zeroshot plus --dataset-id. On the server the model
runs on the GPU unless --device says otherwise; the console shows the device and
GPU, and ClearML's resource monitor plots GPU utilization and memory.
Each prediction file (.parquet and .json) is uploaded as an artifact as soon as it
is written; rfl.core.remote.fetch puts them in data/predictions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # repository root
if str(ROOT / "src") not in sys.path:  # the agent runs this file as a script from the cloned repo
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from rfl.core.remote import PROJECT  # noqa: E402
from rfl.core.remote.task import upload_result  # noqa: E402
from rfl.core.zeroshot.run import build_parser, run  # noqa: E402


def main() -> None:
    from clearml import Dataset, Task

    os.chdir(ROOT)
    # On the agent this attaches to the queued task; its Args override the defaults below.
    task = Task.init(project_name=PROJECT, task_name="zeroshot", auto_connect_frameworks={"pytorch": False})
    parser = build_parser()
    parser.add_argument("--dataset-id", required=True, help="ClearML dataset id from rfl.core.remote.upload_data")
    args = parser.parse_args()
    if args.device is None and torch.cuda.is_available():
        args.device = "cuda"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    print(f"Device {args.device or 'model default'}; GPU: {gpu}", flush=True)
    args.data = Path(Dataset.get(dataset_id=args.dataset_id).get_local_copy())
    print(f"Dataset {args.dataset_id} at {args.data}", flush=True)
    run(args, saved=lambda path: upload_result(task, path))


if __name__ == "__main__":
    main()
