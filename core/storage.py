"""Resolve paired raw and LeRobot batch paths, including older nested exports."""

from datetime import date
from pathlib import Path


def export_path(batch):
    if batch.parent.parent.name == "raw":
        return batch.parent.parent.parent / "lerobot" / batch.parent.name / batch.name
    return batch / "lerobot"


def raw_path(export):
    if export.parent.parent.name == "lerobot":
        return export.parent.parent.parent / "raw" / export.parent.name / export.name
    if export.name == "lerobot":
        return export.parent
    return None


def new_batch(task):
    parent = Path("data/raw") / task
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        batch = parent / f"{date.today():%d_%m_%Y}_{index:02d}"
        try:
            batch.mkdir()
        except FileExistsError:
            index += 1
            continue
        if export_path(batch).exists():
            batch.rmdir()
            index += 1
            continue
        return batch


def resolve_export(path):
    """Accept a raw batch, its episodes directory, or a direct LeRobot export."""
    root = Path(path).resolve()
    if root.name == "episodes" and root.is_dir():
        root = root.parent
    if (root / "episodes").is_dir():
        return export_path(root)
    if (root / "lerobot").is_dir():
        return root / "lerobot"
    return root
