"""Download a remote fine-tuning run's results to where a local run writes them.

Afterwards python -m rfl.core.report picks up the fine-tuned models as usual, and
rfl.core.finetune.models.load_finetuned loads the downloaded weights.

    .venv\\Scripts\\python -m rfl.core.remote.fetch <task-id>           # skips files that exist
    .venv\\Scripts\\python -m rfl.core.remote.fetch <task-id> --force   # overwrites them
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from rfl.core.remote import ROOT


def destination(name: str, directory: str | None) -> Path | None:
    """Local path of an artifact, or None if it is not a result file under data/."""
    if not directory:
        return None
    data = (ROOT / "data").resolve()
    dest = (ROOT / directory / name).resolve()
    return dest if data in dest.parents else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task_id")
    p.add_argument("--force", action="store_true", help="overwrite existing local files")
    args = p.parse_args(argv)

    from clearml import Task

    task = Task.get_task(task_id=args.task_id)
    print(f"Task {task.id}: {task.name} ({task.get_status()})")
    for name, artifact in task.artifacts.items():
        dest = destination(name, (artifact.metadata or {}).get("dir"))
        if dest is None:
            continue
        rel = dest.relative_to(ROOT)
        if dest.exists() and not args.force:
            print(f"  exists, skipped: {rel}")
            continue
        src = artifact.get_local_copy(extract_archive=False, raise_on_error=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        print(f"  {rel}")


if __name__ == "__main__":
    main()
