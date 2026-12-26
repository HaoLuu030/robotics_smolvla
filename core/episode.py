"""Initialize an episode identically for expert collection and model rollouts."""

import numpy as np

from .config import CUBE_NAMES, HOME_JOINTS
from .motion import move_to_joint_configuration
from .randomizer import DEFAULT_SPAWN_DISTRIBUTION


def reset_at_home(simulator, simulator_seed):
    observation, info = simulator.reset_without_cubes(seed=simulator_seed)
    observation, reached_home = move_to_joint_configuration(
        simulator, simulator.step, observation, HOME_JOINTS, duration=1.5,
    )
    joint_error = np.max(np.abs(HOME_JOINTS - observation["agent_pos"][0]))
    print("Initial HOME joint error:", joint_error)

    return observation, info, reached_home and joint_error < 0.5


def prepare_scene(simulator, scene, cube_positions, *, simulator_seed=42):
    """Use the same home pose, collision checks and settling for every preview and episode."""
    simulator.tcp_offset = np.asarray(scene.tcp_offset, dtype=float)
    observation, info, reached_home = reset_at_home(simulator, simulator_seed)
    failure_reason = None
    if not reached_home:
        failure_reason = "Could not reach the initial home pose before spawning cubes."
    else:
        for index, position in cube_positions.items():
            hit = simulator.robot_overlap_at_spawn(position)
            if hit is not None:
                x, y = position[:2]
                failure_reason = (
                    f"Cannot spawn the {CUBE_NAMES[index]} cube at ({x:.3f}, {y:.3f}) m: "
                    f"it overlaps the robot at home ({hit})."
                )
                break

    if failure_reason is None:
        simulator.spawn_cubes(cube_positions)
        observation = simulator.settle(observation, hold_action=HOME_JOINTS)
    return observation, info, failure_reason


def initialize_scene(simulator, scene, *, task_name, simulator_seed=42, randomizer_seed=None,
                     distribution=DEFAULT_SPAWN_DISTRIBUTION):
    if randomizer_seed is None:
        randomizer_seed = scene.seed
    cube_positions = scene.positions(randomizer_seed, distribution=distribution)
    observation, info, failure_reason = prepare_scene(
        simulator, scene, cube_positions, simulator_seed=simulator_seed,
    )
    settled_positions = {}
    if failure_reason is None:
        positions, _ = simulator.get_cube_poses()
        settled_positions = {
            CUBE_NAMES[index]: positions[index].tolist() for index in scene.active_indices
        }

    metadata = {
        "task": task_name,
        "simulator_seed": simulator_seed,
        "randomizer_seed": randomizer_seed if scene.target_cell_bounds is not None or
        (scene.fixed_positions is None and
         (scene.target_position is None or len(scene.active_indices) > 1)) else None,
        "spawn_distribution": distribution if scene.fixed_positions is None and
        (scene.target_position is None or len(scene.active_indices) > 1) else None,
        "active_cube_indices": list(scene.active_indices),
        "target_cube_index": scene.target_index,
        "target_cube": CUBE_NAMES[scene.target_index],
        "requested_cube_positions_m": {
            CUBE_NAMES[index]: list(position) for index, position in cube_positions.items()
        },
        "initial_cube_positions_m": settled_positions,
    }
    if scene.target_cell_bounds is not None:
        metadata["target_cell_bounds_m"] = {
            "x": list(scene.target_cell_bounds[0]),
            "y": list(scene.target_cell_bounds[1]),
        }
        metadata["target_spawn_distribution"] = "uniform"
    return observation, info, metadata, failure_reason
