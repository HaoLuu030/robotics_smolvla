"""Shared joint motion and settling used when resetting an episode."""

import numpy as np

from .config import MAX_IK_ITERATIONS, TCP_SETTLE_STEPS, TCP_VELOCITY_TOLERANCE


def quintic_progress(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def generate_joint_trajectory(initial, target, duration, control_frequency=60):
    # Preserve the expert's existing joint-motion timing.
    num_steps = max(1, int(duration * control_frequency))
    return np.array([
        initial + quintic_progress((i + 1) / num_steps) * (target - initial)
        for i in range(num_steps)
    ])


def settle_tcp(simulator, step, observation, action):
    previous_tcp, _ = simulator.get_tcp_pose()
    stable_steps = 0
    fps = simulator.env.envs[0].fps
    for _ in range(MAX_IK_ITERATIONS):
        observation, _, terminated, truncated, _ = step(action)
        if terminated[0] or truncated[0]:
            return observation, False
        tcp_position, _ = simulator.get_tcp_pose()
        speed = np.linalg.norm(tcp_position - previous_tcp) * fps
        previous_tcp = tcp_position.copy()
        stable_steps = stable_steps + 1 if speed <= TCP_VELOCITY_TOLERANCE else 0
        if stable_steps >= TCP_SETTLE_STEPS:
            print(f"TCP settled: {speed * 1000:.2f} mm/s")
            return observation, True
    print("TCP settling timeout:", speed * 1000, "mm/s")
    return observation, False


def move_to_joint_configuration(simulator, step, observation, target_joints, duration=1.0,
                                *, control_frequency=60):
    trajectory = generate_joint_trajectory(
        observation["agent_pos"][0].copy(), target_joints, duration, control_frequency,
    )
    for action in trajectory:
        observation, _, terminated, truncated, _ = step(action)
        if terminated[0] or truncated[0]:
            return observation, False
    return settle_tcp(simulator, step, observation, trajectory[-1])
