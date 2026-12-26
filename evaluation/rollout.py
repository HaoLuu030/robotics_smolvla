"""Run a single SmolVLA episode in the saved tabletop scene."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import CUBE_SIZE, DEFAULT_TASK_NAME, HOME_JOINTS, POSITION_TOLERANCE
from core.episode import initialize_scene
from core.randomizer import DEFAULT_SPAWN_DISTRIBUTION, SPAWN_DISTRIBUTIONS
from core.recorder import EpisodeRecorder
from core.scene import DEFAULT_SCENE_PATH
from tasks.registry import DEFAULT_TASK, TASKS
from lerobot_tools.inference import BASE_MODEL_ID, SmolVLAInference, resolve_checkpoint


def released_in_tray(simulator, cube_index):
    if not simulator.cube_is_in_box(cube_index):
        return False
    cube_positions, _ = simulator.get_cube_poses()
    tcp_position, _ = simulator.get_tcp_pose()
    cube_clearance = simulator.get_cube_table_clearance(cube_index)
    floor_clearance = simulator.tray_floor_height - simulator.table_height
    return bool(
        cube_clearance <= floor_clearance + POSITION_TOLERANCE
        and np.linalg.norm(tcp_position - cube_positions[cube_index]) >= 1.5 * CUBE_SIZE
    )


def run_rollout(simulator, policy, scene, *, task_name=DEFAULT_TASK_NAME, simulator_seed=42,
                randomizer_seed=None, policy_seed=42, distribution=DEFAULT_SPAWN_DISTRIBUTION,
                max_steps=900, success_hold_steps=10, require_home=False, record_dir=None,
                ema_alpha=1.0, save_images=True):
    if max_steps < 1 or success_hold_steps < 1:
        raise ValueError("Step limits must be positive.")
    if not 0.0 < ema_alpha <= 1.0:
        raise ValueError("EMA alpha must be in (0, 1].")
    observation, _, metadata, failure_reason = initialize_scene(
        simulator, scene, task_name=task_name, simulator_seed=simulator_seed,
        randomizer_seed=randomizer_seed, distribution=distribution,
    )
    images = simulator.get_camera_images()
    recorder = None
    if record_dir is not None:
        recorder = EpisodeRecorder(record_dir, fps=simulator.env.envs[0].fps,
                                   save_images=save_images)
        recorder.start_episode(
            observation, images,
            {**metadata, "source": "policy_rollout", "policy_seed": policy_seed,
             "checkpoint": str(policy.checkpoint), "require_home": require_home,
             "ema_alpha": ema_alpha},
        )

    success = False
    placement_succeeded = False
    returned_home = False
    stable_steps = 0
    steps = 0
    try:
        if failure_reason is None:
            policy.reset(seed=policy_seed)
            lower, upper = simulator.get_joint_limits()
            lower = np.append(lower, 0.0)
            upper = np.append(upper, 100.0)
            previous_arm_action = None
            while steps < max_steps:
                action = np.asarray(policy.select_action(observation, images, task_name), dtype=np.float32)
                if action.shape != (6,) or not np.isfinite(action).all():
                    raise ValueError("Policy action must contain six finite joint targets.")
                action = np.clip(action, lower, upper).astype(np.float32)
                if ema_alpha < 1.0:
                    if previous_arm_action is not None:
                        action[:5] = ema_alpha * action[:5] + (1.0 - ema_alpha) * previous_arm_action
                    previous_arm_action = action[:5].copy()
                observation, _, terminated, truncated, _ = simulator.step(action)
                steps += 1
                images = simulator.get_camera_images()

                placed = released_in_tray(simulator, scene.target_index)
                stable_steps = stable_steps + 1 if placed else 0
                placement_succeeded = stable_steps >= success_hold_steps
                returned_home = bool(np.max(np.abs(observation["agent_pos"][0] - HOME_JOINTS)) < 0.5)
                success = placement_succeeded and (not require_home or returned_home)
                ended = bool(terminated[0] or truncated[0])
                if recorder is not None:
                    recorder.record_transition(action, observation, images,
                                               done=success or ended or steps == max_steps)
                if success:
                    break
                if ended:
                    failure_reason = "Simulation terminated or timed out before success."
                    break
            if not success and failure_reason is None:
                failure_reason = f"Rollout reached its {max_steps}-step limit before success."
    except BaseException as error:
        if recorder is not None:
            recorder.finish_episode(False, failure_reason=f"Rollout interrupted: {error}")
        raise

    result = {
        "success": success,
        "placement_succeeded": placement_succeeded,
        "returned_home": returned_home,
        "steps": steps,
        "failure_reason": failure_reason,
    }
    if recorder is not None:
        recorder.metadata.update(result)
        recorder.finish_episode(success, failure_reason=failure_reason)
        result["recording"] = str(recorder.episode_dir)
    return result


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def ema_alpha_value(value):
    number = float(value)
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help=f"Local checkpoint, its pretrained_model directory, or {BASE_MODEL_ID}")
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--scene", type=Path, help="Override the saved task scene.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target-position", nargs=2, type=float, metavar=("X", "Y"),
                        help="Fixed target cube spawn coordinates in meters")
    target.add_argument("--target-cell", nargs=2, type=int, metavar=("ROW", "COLUMN"),
                        help="Uniformly sample the target in a one-based grid cell.")
    parser.add_argument("--grid", type=Path, default=Path(__file__).resolve().parent.parent / "grid_spawns.json",
                        help="Saved grid bounds for --target-cell.")
    parser.add_argument("--task-name", help="Task instruction supplied to the policy")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--simulator-seed", type=nonnegative_int, default=42)
    parser.add_argument("--spawn-seed", type=nonnegative_int, help="Override the scene seed")
    parser.add_argument("--policy-seed", type=nonnegative_int, default=42)
    parser.add_argument("--distribution", choices=SPAWN_DISTRIBUTIONS, default=DEFAULT_SPAWN_DISTRIBUTION)
    parser.add_argument("--max-steps", type=positive_int, default=900)
    parser.add_argument("--ema-alpha", type=ema_alpha_value, default=1.0,
                        help="Arm action EMA weight (0 < alpha <= 1; 1 disables smoothing)")
    parser.add_argument("--success-hold-steps", type=positive_int, default=10)
    parser.add_argument("--require-home", action="store_true", help="Also require the robot to return home")
    parser.add_argument("--record-dir", type=Path, help="Save the live rollout as a raw episode")
    args = parser.parse_args(argv)
    try:
        task = TASKS[args.task]
        scene = task.load_scene(args.scene or task.default_scene(DEFAULT_SCENE_PATH))
        if args.target_position is not None:
            scene = scene.with_target_position(*args.target_position)
        elif args.target_cell is not None:
            scene = scene.with_target_cell(args.grid, *args.target_cell)
            scene.positions(scene.seed, distribution=args.distribution)
        task_name = DEFAULT_TASK_NAME if args.task_name is None else args.task_name.strip()
        if not task_name:
            raise ValueError("Task instruction cannot be empty.")
        if find_spec("lerobot") is None or find_spec("transformers") is None:
            raise ValueError("Run with the LeRobot environment containing the smolvla training extra.")
        checkpoint = resolve_checkpoint(args.checkpoint)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    from core.simulator import Simulator

    simulator = Simulator(capture_images=True, box_center=scene.tray_center)
    try:
        policy = SmolVLAInference(checkpoint, device=args.device)
        result = run_rollout(
            simulator, policy, scene, task_name=task_name, simulator_seed=args.simulator_seed,
            randomizer_seed=args.spawn_seed, policy_seed=args.policy_seed, distribution=args.distribution,
            max_steps=args.max_steps, success_hold_steps=args.success_hold_steps,
            require_home=args.require_home, record_dir=args.record_dir, ema_alpha=args.ema_alpha,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["success"] else 1
    finally:
        simulator.close()


if __name__ == "__main__":
    raise SystemExit(main())
