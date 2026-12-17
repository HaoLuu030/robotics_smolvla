"""Convert successful SO-101 recordings into a local LeRobot dataset."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

CAMERAS = ("front", "wrist")
JOINT_NAMES = [f"joint_{i}" for i in range(6)]


def check_dependencies():
    import av
    import pyarrow.parquet
    from lerobot.datasets import LeRobotDataset

    return LeRobotDataset, av, pyarrow.parquet


def load_recordings(sources):
    recordings = []
    for source in sources:
        metadata = json.loads((source / "metadata.json").read_text())
        if metadata.get("status") != "completed" or metadata.get("success") is not True:
            print(f"Skipping {source.name}: no successful placement.")
            continue
        states = np.load(source / "states.npy")
        actions = np.load(source / "actions.npy")
        if (
            not len(actions)
            or actions.shape != (len(actions), 6)
            or states.shape != (len(actions) + 1, 6)
            or metadata["num_actions"] != len(actions)
            or metadata["num_observations"] != len(states)
            or not np.isfinite(actions).all()
            or not np.isfinite(states).all()
        ):
            raise ValueError(f"{source.name}: invalid state/action alignment or metadata.")
        recordings.append((source, metadata, states, actions))
    if not recordings:
        raise ValueError("No successful episodes to convert.")
    return recordings


def convert(sources, output):
    dataset_type, av, parquet = check_dependencies()
    if output.exists():
        raise FileExistsError(f"The output already exists: {output}")
    recordings = load_recordings(sources)
    first_source, first_metadata, _, _ = recordings[0]
    fps = first_metadata["fps"]
    if not float(fps).is_integer() or fps <= 0 or any(r[1]["fps"] != fps for r in recordings):
        raise ValueError("Successful recordings must have the same positive integer FPS.")

    features = {
        name: {"dtype": "float32", "shape": (6,), "names": {"axes": JOINT_NAMES}}
        for name in ("observation.state", "action")
    }
    for camera in CAMERAS:
        with Image.open(first_source / "images" / camera / "000000.png") as image:
            features[f"observation.images.{camera}"] = {
                "dtype": "video",
                "shape": (image.height, image.width, 3),
                "names": ["height", "width", "channels"],
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lerobot-", dir=output.parent) as staging:
        root = Path(staging) / output.name
        dataset = dataset_type.create(
            repo_id="local/so101-pick-and-place",
            root=root,
            fps=int(fps),
            robot_type="so_follower",
            features=features,
            image_writer_threads=4,
            encoder_threads=4,
        )
        try:
            for source, metadata, states, actions in recordings:
                for i, action in enumerate(actions):
                    frame = {
                        "observation.state": states[i].astype(np.float32, copy=False),
                        "action": action.astype(np.float32, copy=False),
                        "task": metadata["task"],
                    }
                    for camera in CAMERAS:
                        key = f"observation.images.{camera}"
                        with Image.open(source / "images" / camera / f"{i:06d}.png") as image:
                            rgb = np.asarray(image.convert("RGB"))
                        if rgb.shape != features[key]["shape"]:
                            raise ValueError(f"{source.name}: unexpected {camera} image size at frame {i}.")
                        frame[key] = rgb
                    dataset.add_frame(frame)
                dataset.save_episode(parallel_encoding=False)
                print(f"Converted {source.name}: {len(actions)} frames.", flush=True)
        finally:
            dataset.finalize()

        frames = sum(len(r[3]) for r in recordings)
        info = json.loads((root / "meta/info.json").read_text())
        data_files = list((root / "data").rglob("*.parquet"))
        if (
            info["codebase_version"] != "v3.0"
            or info["total_episodes"] != len(recordings)
            or info["total_frames"] != frames
            or sum(parquet.ParquetFile(p).metadata.num_rows for p in data_files) != frames
        ):
            raise ValueError("LeRobot dataset counts did not match the source recordings.")
        for camera in CAMERAS:
            count = 0
            for path in (root / "videos" / f"observation.images.{camera}").rglob("*.mp4"):
                with av.open(str(path)) as video:
                    stream = video.streams.video[0]
                    count += stream.frames or sum(1 for _ in video.decode(stream))
            if count != frames:
                raise ValueError(f"Expected {frames} {camera} video frames, found {count}.")

        sources_by_index = [
            {"episode_index": i, "recording": source.name, "frames": len(actions)}
            for i, (source, _, _, actions) in enumerate(recordings)
        ]
        (root / "source_episodes.json").write_text(json.dumps(sources_by_index, indent=2) + "\n")
        root.rename(output)
    print(f"LeRobot dataset: {output.resolve()} ({len(recordings)} episodes, {frames} frames).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="*", help="Raw episode directories in collection order.")
    parser.add_argument("--output", type=Path, help="New directory for the converted dataset.")
    parser.add_argument("--check", action="store_true", help="Check the converter dependencies and exit.")
    args = parser.parse_args(argv)
    if not args.check and (not args.episodes or args.output is None):
        parser.error("Pass the episode directories and --output.")
    try:
        if args.check:
            check_dependencies()
        else:
            convert(args.episodes, args.output)
    except (ImportError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"LeRobot conversion failed: {error}\n")


if __name__ == "__main__":
    main()
