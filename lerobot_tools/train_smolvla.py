"""Fine-tune SmolVLA on a local single-pick-and-place LeRobot export."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


CAMERA_MAP = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Batch directory or its lerobot/ export")
    parser.add_argument("--output-dir", type=Path, required=True, help="New checkpoint directory")
    parser.add_argument("--steps", type=positive_int, default=20_000)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--save-freq", type=positive_int, default=1_000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Check metadata and print the command")
    args = parser.parse_args()

    root = args.dataset.resolve()
    if (root / "lerobot").is_dir():
        root /= "lerobot"
    try:
        info = json.loads((root / "meta" / "info.json").read_text())
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read LeRobot metadata in {root}: {exc}")

    if info.get("codebase_version") != "v3.0" or not info.get("total_episodes"):
        parser.error(f"{root} must be a nonempty LeRobot v3.0 export")
    required = {"observation.state", "action", *CAMERA_MAP}
    missing = required.difference(info.get("features", {}))
    if missing:
        parser.error(f"Dataset is missing features: {', '.join(sorted(missing))}")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() or output_dir.is_relative_to(root):
        parser.error("--output-dir must be a new path outside the dataset export")

    command = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        "--policy.path=lerobot/smolvla_base",
        f"--policy.device={args.device}",
        "--policy.push_to_hub=false",
        "--save_checkpoint_to_hub=false",
        "--trackio.enable=false",
        "--dataset.repo_id=local/so101-pick-and-place",
        f"--dataset.root={root}",
        "--dataset.video_backend=pyav",
        f"--rename_map={json.dumps(CAMERA_MAP)}",
        f"--output_dir={output_dir}",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--save_freq={args.save_freq}",
    ]
    if args.dry_run:
        print(shlex.join(command))
        return 0
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
