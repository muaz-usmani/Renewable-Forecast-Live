"""Upload the benchmark dataset (data/benchmark) to the ClearML server.

Run once, and again whenever data/benchmark is rebuilt. Prints the dataset id to
pass to rfl.core.remote.launch.

    .venv\\Scripts\\python -m rfl.core.remote.upload_data
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from rfl.core.remote import DATASET_NAME, PROJECT

FILES = ("series.parquet", "forecasts.parquet", "metadata.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> str:
    """Upload; returns the dataset id."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/benchmark"))
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--name", default=DATASET_NAME)
    p.add_argument("--version", default=None, help="dataset version label (default: ClearML picks the next one)")
    args = p.parse_args(argv)

    paths = [args.data / f for f in FILES]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}: build it with python -m rfl.rebuild")

    from clearml import Dataset

    hashes = {path.name: sha256(path) for path in paths}
    ds = Dataset.create(
        dataset_name=args.name,
        dataset_project=args.project,
        dataset_version=args.version,
        description="Benchmark dataset (rfl.core.dataset). sha256: " + ", ".join(f"{k} {v[:12]}" for k, v in hashes.items()),
    )
    for path in paths:
        ds.add_files(path)
    ds.upload()
    ds.finalize()
    print(f"Uploaded {', '.join(FILES)}")
    print(f"Dataset id: {ds.id}")
    return str(ds.id)


if __name__ == "__main__":
    main()
