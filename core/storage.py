"""Resolve paired raw and LeRobot batch paths, including older nested exports."""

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
