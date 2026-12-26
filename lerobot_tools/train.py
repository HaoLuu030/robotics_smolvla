"""Fine-tune a pretrained LeRobot policy on a local export for a registered task."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.storage import export_path, raw_path
from scripts.append_episodes import successful_episode_paths
from tasks.registry import DEFAULT_TASK, TASKS

DEFAULT_MODEL = "lerobot/smolvla_base"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def default_output_dir(model, task, episodes):
    name = f"so101_{model.split('/')[-1]}_{task}_{episodes}ep"
    base = Path("outputs/train") / name
    output = base
    suffix = 2
    while output.exists() or output.is_symlink():
        output = base.with_name(f"{name}_{suffix}")
        suffix += 1
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Raw batch directory or its LeRobot export")
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK,
                        help="Training task (default: %(default)s)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Hugging Face model ID (default: %(default)s). See https://huggingface.co/lerobot/models")
    parser.add_argument("--output-dir", type=Path,
                        help="New run directory (default: outputs/train/so101_<model>_<task>_<episodes>ep)")
    parser.add_argument("--steps", type=positive_int, default=20_000)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--save-freq", type=positive_int, default=1_000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Check metadata and print the command")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.model) or any(
            part in {".", ".."} for part in args.model.split("/")):
        parser.error("--model must be a Hugging Face model ID such as lerobot/smolvla_base")
    training = TASKS[args.task].training()

    root = args.dataset.resolve()
    if (root / "episodes").is_dir():
        root = export_path(root)
    elif (root / "lerobot").is_dir():
        root /= "lerobot"
    try:
        info = json.loads((root / "meta" / "info.json").read_text())
        batch = raw_path(root)
        if batch and (batch / "episodes").is_dir():
            sources = successful_episode_paths(batch / "episodes")
            if len(sources) != info["total_episodes"]:
                parser.error(f"Outdated export. Run convert_to_lerobot.py --batch {batch} --refresh")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Cannot read LeRobot metadata in {root}: {exc}")

    episodes = info.get("total_episodes")
    if info.get("codebase_version") != "v3.0" or type(episodes) is not int or episodes < 1:
        parser.error(f"{root} must be a nonempty LeRobot v3.0 export")
    required = {"observation.state", "action", *training.CAMERA_MAP}
    missing = required.difference(info.get("features", {}))
    if missing:
        parser.error(f"Dataset is missing features: {', '.join(sorted(missing))}")

    output_dir = (args.output_dir or default_output_dir(args.model, args.task, episodes)).resolve()
    if output_dir.exists() or output_dir.is_relative_to(root):
        parser.error("--output-dir must be a new path outside the dataset export")

    command = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--policy.path={args.model}",
        f"--policy.device={args.device}",
        "--policy.push_to_hub=false",
        "--save_checkpoint_to_hub=false",
        "--trackio.enable=false",
        f"--dataset.repo_id={training.DATASET_REPO_ID}",
        f"--dataset.root={root}",
        "--dataset.video_backend=pyav",
        f"--rename_map={json.dumps(training.CAMERA_MAP)}",
        f"--output_dir={output_dir}",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--save_freq={args.save_freq}",
    ]
    if args.dry_run:
        print(shlex.join(command))
        return 0
    print(f"Training output: {output_dir}", flush=True)
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
