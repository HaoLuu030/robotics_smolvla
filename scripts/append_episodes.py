"""Append successful raw SO-101 episodes to an existing local batch."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lerobot_tools.convert_to_lerobot import CAMERAS, load_recordings


def episode_root(path):
    path = path.resolve()
    root = path if path.name == "episodes" else path / "episodes"
    if not root.is_dir():
        raise ValueError(f"Expected a raw batch folder or its episodes directory: {path}")
    return root


def episode_paths(root):
    paths = [path for path in root.glob("episode_*")
             if path.is_dir() and path.name.removeprefix("episode_").isascii()
             and path.name.removeprefix("episode_").isdigit()]
    return sorted(paths, key=lambda path: int(path.name.removeprefix("episode_")))


def successful_episode_paths(root):
    """Select completed recordings in numeric episode order."""
    successful = []
    for path in episode_paths(root):
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("status") == "completed" and metadata.get("success") is True:
            successful.append(path)
    return successful


def recording_key(path):
    # Copies retain the original episode metadata and recorded joint arrays.
    return tuple(sha256((path / name).read_bytes()).digest()
                 for name in ("metadata.json", "states.npy", "actions.npy"))


def validate_destination(path, task_type):
    """Check a raw batch and return its episodes directory and highest recorded spawn seed."""
    root = episode_root(path)
    episodes = episode_paths(root)
    if not episodes:
        raise ValueError(f"No raw episodes found in {root}.")
    highest_seed = None
    for episode in episodes:
        metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError(f"{episode}: invalid metadata.")
        recorded_task = metadata.get("task_type")
        # Older recordings identify the active cubes but only store free-form instruction text.
        target_index = metadata.get("target_cube_index")
        if (recorded_task is None and type(target_index) is int
                and metadata.get("active_cube_indices") == [target_index]):
            recorded_task = "single-pick-and-place"
        if recorded_task != task_type:
            raise ValueError(f"{episode}: expected {task_type}, found {recorded_task or 'unknown task'}.")
        seed = metadata.get("randomizer_seed")
        if seed is not None:
            if type(seed) is not int or seed < 0:
                raise ValueError(f"{episode}: invalid randomizer_seed.")
            if highest_seed is None or seed > highest_seed:
                highest_seed = seed
        if metadata.get("status") == "completed" and metadata.get("success") is True:
            validated_recordings([episode])
        elif metadata.get("status") == "failed" and metadata.get("success") is False:
            recording_key(episode)
        else:
            raise ValueError(f"{episode}: invalid recording status.")
    return root, highest_seed


@contextmanager
def lock_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def validated_recordings(paths):
    recordings = load_recordings(paths)
    for source, _, _, actions in recordings:
        for camera in CAMERAS:
            frames = source / "images" / camera
            if any(not (frames / f"{index:06d}.png").is_file() for index in range(len(actions))):
                raise ValueError(f"{source}: missing {camera} frames.")
    return recordings


def append_episodes(destination, sources):
    destination = episode_root(destination)
    source_roots = [episode_root(source) for source in sources]
    if destination in source_roots:
        raise ValueError("The destination cannot also be a source.")

    recordings = validated_recordings([path for root in source_roots for path in episode_paths(root)])

    added = 0
    skipped = 0
    with lock_directory(destination):
        existing = episode_paths(destination)
        known = {recording_key(path) for path in existing}
        next_index = max((int(path.name.removeprefix("episode_")) for path in existing), default=0) + 1
        with TemporaryDirectory(prefix=".append-", dir=destination) as staging:
            pending = []
            for source, _, _, _ in recordings:
                key = recording_key(source)
                if key in known:
                    skipped += 1
                    continue
                name = f"episode_{next_index:03d}"
                staged = Path(staging) / name
                copytree(source, staged)
                pending.append(staged)
                known.add(key)
                next_index += 1

            # Publish complete copies only. If interrupted during publication,
            # rerunning skips the recordings already published.
            for staged in pending:
                target = destination / staged.name
                if target.exists() or target.is_symlink():
                    raise FileExistsError(f"Episode already exists: {target}")
                staged.rename(target)
                added += 1
    print(f"Appended {added} raw episodes to {destination}. Skipped {skipped} duplicates.")
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Existing raw batch or its episodes folder")
    parser.add_argument("sources", type=Path, nargs="+", help="New raw batches or their episodes folders")
    args = parser.parse_args()
    try:
        append_episodes(args.destination, args.sources)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Append failed: {error}\n")


if __name__ == "__main__":
    main()
