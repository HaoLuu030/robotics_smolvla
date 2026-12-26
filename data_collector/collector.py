"""Collect recorded SO-101 single-pick-and-place episodes."""

import argparse
from itertools import cycle
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
import shlex
from tempfile import mkdtemp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import DEFAULT_TASK_NAME, GRIPPER_CLOSED
from core.randomizer import DEFAULT_SPAWN_DISTRIBUTION, SPAWN_DISTRIBUTIONS
from tasks.registry import DEFAULT_TASK, TASKS


def grid_scenes(scene, distribution, rows=None, *, spawn_seed=None):
    if spawn_seed is None:
        spawn_seed = scene.seed
    grid = scene.load_grid()
    valid = []
    for cell in sorted(grid["cells"], key=lambda cell: (cell["row"], cell["column"])):
        row, column = cell["row"], cell["column"]
        if rows is not None and not rows[0] <= row <= rows[1]:
            continue
        cell_scene = scene.with_grid_cell(grid, row, column)
        try:
            cell_scene.positions(spawn_seed, distribution=distribution)
        except ValueError as error:
            print(f"Skipping cell ({row}, {column}): {error}")
            continue
        valid.append((row, column, cell_scene))
    if not valid:
        raise ValueError("No grid cells have valid spawn clearance.")
    return valid


def finish_collection(staging, successful_count):
    name = f"{date.today():%d_%m_%Y}_{successful_count}ep"
    destination = staging.parent / name
    suffix = 2
    while True:
        try:
            destination.mkdir()
            break
        except FileExistsError:
            destination = staging.parent / f"{name}_{suffix}"
            suffix += 1
    (staging / "episodes").rename(destination / "episodes")
    staging.rmdir()
    return destination


def combined_output_path(batch):
    output = batch / "lerobot_combined"
    suffix = 2
    while output.exists() or output.is_symlink():
        output = batch / f"lerobot_combined_{suffix}"
        suffix += 1
    return output


def export_recordings(converter, offline_env, output, sources):
    subprocess.run([*converter, "--output", str(output), *map(str, sources)],
                   env=offline_env, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "legacy_task",
        nargs="?",
        choices=(*TASKS, "pick-and-place"),
        help="Positional alias for --task."
    )
    parser.add_argument("--task", choices=TASKS, help=f"Collection task (default: {DEFAULT_TASK}).")
    parser.add_argument("--scene", type=Path, help="Override the saved task scene.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target-position", nargs=2, type=float, metavar=("X", "Y"),
                        help="Fixed target cube spawn coordinates in meters.")
    target.add_argument("--target-cell", nargs=2, type=int, metavar=("ROW", "COLUMN"),
                        help="Uniformly sample the target in a one-based grid cell.")
    target.add_argument("--cycle-grid", action="store_true",
                        help="Cycle through valid grid cells with a new spawn seed each attempt.")
    parser.add_argument("--grid-rows", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Inclusive range of grid rows to cycle through.")
    parser.add_argument(
        "--distribution", choices=SPAWN_DISTRIBUTIONS, default=DEFAULT_SPAWN_DISTRIBUTION,
        help="Cube spawn distribution for randomized scenes (default: %(default)s).",
    )
    parser.add_argument("--task-description", "--task-name", dest="task_name", default=DEFAULT_TASK_NAME,
                        help="Instruction text saved in each recording.")
    parser.add_argument("--episodes", type=int, help="Number of successful placements to collect. Defaults to one.")
    parser.add_argument("--append-to", type=Path, metavar="BATCH",
                        help="Append new successes to an existing raw batch or its episodes directory.")
    parser.add_argument("--log-grasp-handoff", action="store_true",
                        help="Log TCP error and velocity at the approach-to-descent handoff.")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--keep-failed", dest="keep_failed", action="store_true", default=True,
                           help="Keep failed attempts in the raw batch (default).")
    retention.add_argument("--discard-failed", dest="keep_failed", action="store_false",
                           help="Save only successful attempts in the raw batch.")
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--convert", action="store_true",
                        help="Export to LeRobot after recording. With --append-to, export the combined batch.")
    export.add_argument("--raw-only", action="store_true", help="Save only raw recordings (the default).")
    parser.add_argument("--lerobot-python", type=Path, help="Python interpreter for local LeRobot conversion.")
    parser.add_argument(
        "--max-attempts",
        type=int,
        help="Attempt limit. Defaults to three per requested episode in a batch, or one for a bare run."
    )
    args = parser.parse_args(argv)
    if args.task and args.legacy_task:
        parser.error("Specify the task once, either positionally or with --task.")
    task_name_arg = args.task or args.legacy_task or DEFAULT_TASK
    task = TASKS[DEFAULT_TASK if task_name_arg == "pick-and-place" else task_name_arg]
    if args.grid_rows is not None and (not args.cycle_grid or not 1 <= args.grid_rows[0] <= args.grid_rows[1]):
        parser.error("--grid-rows requires --cycle-grid and 1 <= FIRST <= LAST.")
    task_name = args.task_name.strip()
    if not task_name:
        parser.error("--task-description cannot be empty.")
    episodes = args.episodes if args.episodes is not None else 1
    if episodes < 1:
        parser.error("--episodes must be at least 1.")
    max_attempts = args.max_attempts
    if max_attempts is None:
        max_attempts = 3 * episodes if args.episodes is not None else 1
    if max_attempts < episodes:
        parser.error("--max-attempts must be at least --episodes.")
    try:
        scene = task.load_scene(args.scene)
        start_seed = scene.seed
        if args.append_to is not None:
            from scripts.append_episodes import validate_destination

            append_root, highest_seed = validate_destination(args.append_to, task.name)
            if highest_seed is not None:
                start_seed = highest_seed + 1
        cells = None
        if args.target_position is not None:
            scene = scene.with_target_position(*args.target_position)
        elif args.target_cell is not None:
            scene = scene.with_target_cell(*args.target_cell)
            scene.positions(start_seed, distribution=args.distribution)
        elif args.cycle_grid:
            cells = cycle(grid_scenes(scene, args.distribution, args.grid_rows, spawn_seed=start_seed))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Invalid collection settings: {error}")

    if args.convert:
        project = Path(__file__).resolve().parent.parent
        local_python = project / ".venv/so101-lerobot/bin/python"
        python = args.lerobot_python or (local_python if local_python.is_file() else Path(sys.executable))
        converter = [str(python.absolute()), str(project / "lerobot_tools" / "convert_to_lerobot.py")]
        offline_env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
        try:
            subprocess.run([*converter, "--check"], env=offline_env, check=True)
        except (OSError, subprocess.CalledProcessError):
            parser.error("LeRobot conversion is unavailable. Set --lerobot-python or omit --convert.")

    implementation = task.implementation()
    TaskState = implementation.TaskState
    from core.simulator import Simulator

    if args.append_to is not None:
        if cells is not None or scene.uses_spawn_seed:
            print(f"Starting spawn seed: {start_seed}")
        else:
            print("Fixed cube position. The spawn seed does not affect placement.")

    data_root = Path("data") / task.name
    data_root.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".collection-", dir=data_root))
    print(f"Recording to {staging / 'episodes'}")
    sim = Simulator(capture_images=True, box_center=scene.tray_center)

    try:
        collector = implementation.Collector(
            sim, scene=scene, task_name=task_name, recording_root=staging / "episodes",
            keep_failed=args.keep_failed,
            log_grasp_handoff=args.log_grasp_handoff,
        )
        successful_episodes = []
        for attempt in range(1, max_attempts + 1):
            seed_offset = attempt - 1
            spawn_seed = start_seed + seed_offset
            if cells is not None:
                row, column, collector.scene = next(cells)
                print(f"Grid cell ({row}, {column})")
                try:
                    collector.scene.positions(spawn_seed, distribution=args.distribution)
                except ValueError as error:
                    print(f"Skipping spawn: {error}")
                    continue
            print(f"Attempt {attempt}/{max_attempts}. Successful placements: {len(successful_episodes)}/{episodes}")
            obs, _ = collector.initialize_episode(randomizer_seed=spawn_seed, distribution=args.distribution)
            while collector.state not in (TaskState.DONE, TaskState.FAILED):
                obs = collector.execute_state(obs)

            print("Final state:", collector.state.name)
            print("Gripper target:", GRIPPER_CLOSED)
            print("Actual gripper:", obs["agent_pos"][0][5])
            print("Cube position:", sim.get_cube_poses()[0][scene.target_index])
            if collector.state == TaskState.DONE:
                successful_episodes.append(collector.recorder.episode_dir.name)
                if len(successful_episodes) == episodes:
                    break
    finally:
        sim.close()

    count = len(successful_episodes)
    destination = finish_collection(staging, count)
    print(f"Collected {count}/{episodes} successful placements in {attempt} attempts.")
    print(f"Raw episodes: {destination / 'episodes'}")
    if successful_episodes and args.append_to is not None:
        from scripts.append_episodes import append_episodes, lock_directory, successful_episode_paths

        try:
            added = append_episodes(append_root, [destination])
        except (OSError, KeyError, ValueError, TypeError) as error:
            print(f"Append failed: {error}. New recordings are saved in {destination / 'episodes'}.",
                  file=sys.stderr)
            return 1
        if args.convert and added:
            try:
                with lock_directory(append_root.parent):
                    output = combined_output_path(append_root.parent)
                    sources = successful_episode_paths(append_root)
                    export_recordings(converter, offline_env, output, sources)
            except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
                print(f"Combined export failed: {error}. Raw recordings are saved in {append_root}.",
                      file=sys.stderr)
                retry = shlex.join([*converter, "--output", str(combined_output_path(append_root.parent))])
                print(f"Retry without collecting again: {retry} {shlex.quote(str(append_root))}/episode_*",
                      file=sys.stderr)
                return 1
            print(f"Exported {len(sources)} successful episodes to {output}.")
        elif args.convert:
            print("No new episodes appended. Skipping combined export.")
    elif successful_episodes and args.convert:
        sources = [destination / "episodes" / name for name in successful_episodes]
        try:
            export_recordings(converter, offline_env, destination / "lerobot", sources)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"Local conversion failed: {error}. Raw episodes are saved in {destination / 'episodes'}.", file=sys.stderr)
            return 1
    return 0 if count == episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
