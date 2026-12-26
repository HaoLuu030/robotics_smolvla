"""Inspect a local LeRobot export or the export paired with a raw batch."""

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.storage import raw_path, resolve_export
from scripts.append_episodes import successful_episode_paths
from tasks.registry import DEFAULT_TASK, TASKS


def load_batch(path, repo_id):
    from lerobot.datasets import LeRobotDataset

    root = resolve_export(path)
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["total_episodes"] < 1:
        raise ValueError(f"Expected a nonempty LeRobot v3.0 export at {root}")
    batch = raw_path(root)
    if batch and (batch / "episodes").is_dir():
        if len(successful_episode_paths(batch / "episodes")) != info["total_episodes"]:
            raise ValueError(f"Outdated export. Refresh the export for {batch} before continuing.")
    if not (root / "data").is_dir() or not (root / "videos").is_dir():
        raise ValueError(f"Missing data or videos directory in {root}")
    return LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Raw batch or LeRobot export directory")
    args = parser.parse_args(argv)
    try:
        dataset = load_batch(args.batch, TASKS[DEFAULT_TASK].training().DATASET_REPO_ID)
        sample = dataset[0]
        print("Export:", dataset.root)
        print("Episodes:", dataset.num_episodes)
        print("Frames:", len(dataset))
        print("Features:", list(dataset.features.keys()))
        print("Sample keys:", list(sample))
        for label, key in (
            ("State", "observation.state"),
            ("Action", "action"),
            ("Front camera", "observation.images.front"),
            ("Wrist camera", "observation.images.wrist"),
        ):
            print(f"{label} shape:", sample[key].shape)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
