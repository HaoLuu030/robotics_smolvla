"""Compare SmolVLA checkpoints on identical, stratified cube placements."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np

from core.config import CUBE_SIZE, DEFAULT_TASK_NAME, HOME_JOINTS
from core.motion import move_to_joint_configuration
from core.randomizer import has_cube_clearance
from core.scene import DEFAULT_GRID_PATH, DEFAULT_SCENE_PATH, CubeScene, make_grid
from evaluation.rollout import ema_alpha_value, nonnegative_int, positive_int, run_rollout
from lerobot_tools.inference import SmolVLAInference, resolve_checkpoint
from tasks.registry import DEFAULT_TASK, TASKS

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def load_grid(path, rows=None, columns=None, *, scene_path=None, task_name=DEFAULT_TASK):
    if path is None:
        task = TASKS[task_name]
        scene = task.load_scene(scene_path or task.default_scene(DEFAULT_SCENE_PATH))
        if scene.spawn_grid is None:
            path = DEFAULT_GRID_PATH
        else:
            grid = scene.load_grid()
    if path is not None:
        grid = json.loads(path.read_text())
        scene = CubeScene.from_data({
            "target": grid["target"],
            "cubes": [grid["target"]],
            "tray": grid["tray"],
            "spawn_bounds": {"x": [grid["x_edges"][0], grid["x_edges"][-1]],
                             "y": [grid["y_edges"][0], grid["y_edges"][-1]]},
        })
    if rows is not None or columns is not None:
        grid = make_grid(scene, rows or grid["rows"], columns or grid["columns"])
    return scene, grid


def sample_trials(grid, spawns_per_cell, seed, robot_overlap):
    """Select well-spaced, collision-free spawns by greedy maximin sampling."""
    rng = np.random.default_rng(seed)
    trials, skipped = [], []
    for cell in grid["cells"]:
        row, column = cell["row"], cell["column"]
        lower = np.array([cell["x_range"][0], cell["y_range"][0]])
        upper = np.array([cell["x_range"][1], cell["y_range"][1]])
        candidates = rng.uniform(lower, upper, size=(2000, 2))
        candidates = np.array([xy for xy in candidates
                               if has_cube_clearance(xy, [], box_center=grid["tray"])])
        positions = []
        # Start in random candidate order; subsequent choices maximize their
        # distance to the nearest accepted spawn. Check robot overlap lazily.
        candidates = rng.permutation(candidates)
        distances = np.full(len(candidates), np.inf)
        while len(positions) < spawns_per_cell and np.any(distances >= 0):
            index = np.argmax(distances)
            xy = candidates[index]
            distances[index] = -np.inf
            if robot_overlap([*xy, CUBE_SIZE / 2]) is not None:
                continue
            positions.append(xy.tolist())
            distances = np.minimum(distances, np.linalg.norm(candidates - xy, axis=1))
        if not positions:
            skipped.append({"row": row, "column": column,
                            "reason": "No collision-free spawn found in 2000 samples"})
            continue
        if len(positions) != spawns_per_cell:
            raise ValueError(f"Cell ({row}, {column}) has too few valid samples; reduce --spawns-per-cell.")
        for index, (x, y) in enumerate(positions, 1):
            trials.append({"trial_id": f"r{row:02d}_c{column:02d}_s{index:02d}",
                           "row": row, "column": column, "spawn": index, "x": x, "y": y})
    return trials, skipped


def prepare_home(simulator, seed):
    observation, _ = simulator.reset_without_cubes(seed=seed)
    observation, reached = move_to_joint_configuration(
        simulator, simulator.step, observation, HOME_JOINTS, duration=1.5,
    )
    if not reached or np.max(np.abs(observation["agent_pos"][0] - HOME_JOINTS)) >= 0.5:
        raise RuntimeError("Could not reach home for benchmark spawn validation.")


def trial_metrics(recording):
    path = Path(recording)
    metadata = json.loads((path / "metadata.json").read_text())
    fps = metadata["fps"]
    actions = np.load(path / "actions.npy")
    states = np.load(path / "states.npy")
    metrics = {"duration_s": len(actions) / fps}
    # Exclude the gripper, whose contact-constrained motion and open/close transitions
    # would obscure arm smoothness. Keep per-joint values and an overall RMS.
    for label, positions in (("commanded", actions), ("measured", states)):
        for quantity, order in (("velocity", 1), ("acceleration", 2)):
            differences = np.diff(positions[:, :5], n=order, axis=0) * fps ** order
            rms = np.sqrt(np.mean(differences ** 2, axis=0)) if len(differences) else [None] * 5
            for joint, value in zip(JOINT_NAMES, rms):
                metrics[f"{label}_{joint}_{quantity}_rms"] = float(value) if value is not None else None
            metrics[f"{label}_arm_{quantity}_rms"] = (
                float(np.sqrt(np.mean(differences ** 2))) if len(differences) else None
            )
    return metrics


def write_results(output, results):
    with (output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summaries = []
    for checkpoint in dict.fromkeys(result["checkpoint"] for result in results):
        runs = [result for result in results if result["checkpoint"] == checkpoint]
        for row, column in [(None, None), *sorted({(r["row"], r["column"]) for r in runs})]:
            group = runs if row is None else [r for r in runs if (r["row"], r["column"]) == (row, column)]
            successes = [r for r in group if r["success"]]
            summary = {"checkpoint": checkpoint, "row": row, "column": column,
                       "trials": len(group), "successes": len(successes),
                       "success_rate": len(successes) / len(group)}
            for metric in ("duration_s", "commanded_arm_acceleration_rms", "measured_arm_acceleration_rms"):
                values = [r[metric] for r in successes if r[metric] is not None]
                summary[f"successful_mean_{metric}"] = float(np.mean(values)) if values else None
            summaries.append(summary)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="Checkpoint or pretrained_model directories")
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--scene", type=Path, help="Use the grid embedded in this scene")
    parser.add_argument("--grid", type=Path, help="Override the scene with a standalone grid")
    parser.add_argument("--rows", type=positive_int, help="Override grid rows along Y")
    parser.add_argument("--columns", type=positive_int, help="Override grid columns along X")
    parser.add_argument("--spawns-per-cell", type=positive_int, default=2)
    parser.add_argument("--spawn-seed", type=nonnegative_int, default=100)
    parser.add_argument("--simulator-seed", type=nonnegative_int, default=42)
    parser.add_argument("--policy-seed", type=nonnegative_int, default=42)
    parser.add_argument("--max-steps", type=positive_int, default=900)
    parser.add_argument("--ema-alpha", type=ema_alpha_value, default=1.0,
                        help="Arm action EMA weight for all checkpoints (0 < alpha <= 1; 1 disables smoothing)")
    parser.add_argument("--success-hold-steps", type=positive_int, default=10)
    parser.add_argument("--require-home", action="store_true")
    parser.add_argument("--task-name", default=DEFAULT_TASK_NAME)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True, help="New benchmark output directory")
    parser.add_argument("--no-save-images", action="store_true",
                        help="Skip saving camera frames while retaining rollout data and metrics")
    args = parser.parse_args(argv)
    try:
        scene, grid = load_grid(args.grid, args.rows, args.columns, scene_path=args.scene, task_name=args.task)
        checkpoints = [resolve_checkpoint(path) for path in args.checkpoints]
        if len(set(checkpoints)) != len(checkpoints):
            raise ValueError("Specify distinct checkpoints.")
        if not args.task_name.strip():
            raise ValueError("Task instruction cannot be empty.")
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    from core.simulator import Simulator

    simulator = Simulator(capture_images=True, box_center=scene.tray_center)
    try:
        prepare_home(simulator, args.simulator_seed)
        trials, skipped = sample_trials(grid, args.spawns_per_cell, args.spawn_seed,
                                        simulator.robot_overlap_at_spawn)
        manifest = {"grid": grid, "trials": trials, "skipped_cells": skipped,
                    "checkpoints": [str(p) for p in checkpoints],
                    "spawns_per_cell": args.spawns_per_cell, "spawn_seed": args.spawn_seed,
                    "simulator_seed": args.simulator_seed, "policy_seed": args.policy_seed,
                    "task_name": args.task_name, "max_steps": args.max_steps,
                    "success_hold_steps": args.success_hold_steps, "require_home": args.require_home,
                    "ema_alpha": args.ema_alpha, "save_images": not args.no_save_images}
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if not trials:
            raise ValueError("No valid spawn cells found.")
        print(f"{len(trials)} paired trials per checkpoint; {len(skipped)} skipped cells.", flush=True)
        results = []
        for index, checkpoint in enumerate(checkpoints, 1):
            policy = SmolVLAInference(checkpoint, device=args.device)
            for trial in trials:
                print(f"Checkpoint {index}/{len(checkpoints)}: {trial['trial_id']}", flush=True)
                result = run_rollout(
                    simulator, policy, scene.with_target_position(trial["x"], trial["y"]),
                    task_name=args.task_name, simulator_seed=args.simulator_seed,
                    policy_seed=args.policy_seed, max_steps=args.max_steps,
                    success_hold_steps=args.success_hold_steps, require_home=args.require_home,
                    ema_alpha=args.ema_alpha,
                    save_images=not args.no_save_images,
                    record_dir=args.output_dir / f"checkpoint_{index:02d}" / trial["trial_id"],
                )
                results.append({"checkpoint": str(checkpoint), **trial, **result,
                                **trial_metrics(result["recording"])})
                write_results(args.output_dir, results)
                if result["steps"] == 0:
                    raise RuntimeError(f"Invalid initialization for {trial['trial_id']}: {result['failure_reason']}")
            del policy
            gc.collect()
        print(f"Benchmark results saved to {args.output_dir}", flush=True)
    finally:
        simulator.close()


if __name__ == "__main__":
    main()
