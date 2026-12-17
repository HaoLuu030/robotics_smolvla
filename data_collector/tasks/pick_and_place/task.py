from enum import Enum, auto

import numpy as np
from scipy.spatial.transform import Rotation

from ...config import (
    DESIRED_AXIS,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    HOME_JOINTS,
    IK_DAMPING,
    MAX_IK_ITERATIONS,
    MAX_JOINT_STEP,
    ORIENTATION_TOLERANCE,
    ORIENTATION_WEIGHT,
    POSITION_TOLERANCE,
)
from ...controller import Controller, quintic_progress
from ...randomizer import DEFAULT_SPAWN_DISTRIBUTION
from ...recorder import EpisodeRecorder
from .config import (
    APPROACH_HEIGHT,
    CUBE_NAMES,
    GRASP_HEIGHT,
    LIFT_HEIGHT,
    MIN_CUBE_LIFT,
)
from .scene import CubeScene


DEFAULT_TASK_NAME = "Pick up the selected cube and place it in the box."


class TaskState(Enum):

    HOME = auto()
    READY = auto()
    APPROACH = auto()
    DESCEND = auto()
    CLOSE = auto()
    LIFT = auto()
    TRANSFER = auto()
    RELEASE = auto()
    RETURN_READY = auto()
    RETURN_HOME = auto()
    DONE = auto()
    FAILED = auto()


class Collector:

    def __init__(self, simulator, scene=None, *, task_name=DEFAULT_TASK_NAME, recording_root="data/episodes"):

        self.sim = simulator
        self.scene = CubeScene() if scene is None else scene
        self.task_name = task_name
        self.controller = None
        self.ready_joints = None
        self.home_joints = HOME_JOINTS.copy()

        self.state = None
        self.recorder = EpisodeRecorder(
            root_dir=recording_root,
            fps=self.sim.env.envs[0].fps
        )

    def initialize_episode(
    self,
    simulator_seed=42,
    randomizer_seed=None,
    *,
    distribution=DEFAULT_SPAWN_DISTRIBUTION
):
        if randomizer_seed is None:
            randomizer_seed = self.scene.seed
        cube_positions = self.scene.positions(randomizer_seed, distribution=distribution)

        observation, info = self.sim.initialize_environment(
            simulator_seed=simulator_seed,
            cube_positions=cube_positions
        )

        # Refresh scene and camera buffers
        hold_action = observation["agent_pos"][0].copy()

        observation, reward, terminated, truncated, info = (
            self.sim.step(hold_action)
        )

        # Initialize controller BEFORE moving the robot
        self.controller = Controller(
            joint_limits=self.sim.get_joint_limits()
        )

        # Move robot to HOME before recording
        observation, reached_home = self.move_to_joint_configuration(
            observation,
            self.home_joints,
            duration=1.5
        )

        # Verify HOME position
        joint_error = np.max(
            np.abs(
                self.home_joints - observation["agent_pos"][0]
            )
        )

        print("Initial HOME joint error:", joint_error)

        self.ready_joints = observation["agent_pos"][0].copy()

        # Capture images after reaching HOME
        initial_images = self.sim.get_camera_images()
        settled_positions, _ = self.sim.get_cube_poses()

        # Set initial FSM state
        self.state = TaskState.HOME

        # Start recording
        self.recorder.start_episode(
            initial_observation=observation,
            initial_images=initial_images,
            metadata={
                "task": self.task_name,
                "simulator_seed": simulator_seed,
                "randomizer_seed": randomizer_seed if self.scene.fixed_positions is None else None,
                "spawn_distribution": distribution if self.scene.fixed_positions is None else None,
                "active_cube_indices": list(self.scene.active_indices),
                "target_cube_index": self.scene.target_index,
                "target_cube": CUBE_NAMES[self.scene.target_index],
                "requested_cube_positions_m": {
                    CUBE_NAMES[i]: list(position) for i, position in cube_positions.items()
                },
                "initial_cube_positions_m": {
                    CUBE_NAMES[i]: settled_positions[i].tolist() for i in self.scene.active_indices
                }
            }
        )

        if not reached_home or joint_error >= 0.5:
            self.transition_to(TaskState.FAILED, failure_reason="Could not reach the initial home pose.")

        return observation, info

    def move_to_joint_configuration(
        self,
        observation,
        target_joints,
        duration=1.0
    ):

        current_joints = observation["agent_pos"][0].copy()

        trajectory = self.controller.generate_joint_trajectory(
            current_joints,
            target_joints,
            duration
        )

        for action in trajectory:

            observation, reward, terminated, truncated, info = (
                self.step_and_record(action)
            )

            if terminated[0] or truncated[0]:
                return observation, False

        return observation, True

    def transition_to(self, next_state, *, failure_reason=None):
        print(f"{self.state.name} -> {next_state.name}")

        self.state = next_state
        if failure_reason:
            print("Failure reason:", failure_reason)
        if self.recorder.active and next_state in (TaskState.DONE, TaskState.FAILED):
            self.recorder.finish_episode(
                success=next_state == TaskState.DONE,
                failure_reason=failure_reason
            )


    def execute_state(self, observation):
        if self.state == TaskState.HOME:

            cube_positions, _ = self.sim.get_cube_poses()

            target_position = (
                cube_positions[self.scene.target_index]
                + np.array([0., 0., APPROACH_HEIGHT])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN,
                gripper_tolerance=2.0,
                trajectory_duration=4.0,
                gripper_duration=0.4
            )

            if success:
                self.transition_to(TaskState.APPROACH)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Approach did not reach its target.")


        elif self.state == TaskState.APPROACH:

            cube_positions, _ = self.sim.get_cube_poses()

            target_position = (
                cube_positions[self.scene.target_index]
                + np.array([0., 0., GRASP_HEIGHT])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN,
                trajectory_duration=0.8
            )

            if success:
                self.transition_to(TaskState.DESCEND)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Descent did not reach its target.")
        elif self.state == TaskState.DESCEND:

            observation, success = self.close_gripper(observation)

            if success:
                self.transition_to(TaskState.CLOSE)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Gripper close movement was interrupted.")


        elif self.state == TaskState.CLOSE:

            cube_positions, _ = self.sim.get_cube_poses()
            initial_cube_z = cube_positions[self.scene.target_index][2]

            tcp_position, _ = self.sim.get_tcp_pose()

            target_position = (
                tcp_position + np.array([0., 0., LIFT_HEIGHT])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=0.8
            )

            cube_positions, _ = self.sim.get_cube_poses()
            final_cube_z = cube_positions[self.scene.target_index][2]

            cube_lift = final_cube_z - initial_cube_z

            print("Cube lifted:", cube_lift)

            if success and cube_lift >= MIN_CUBE_LIFT:
                self.transition_to(TaskState.LIFT)
            else:
                reason = "Lift did not reach its target." if not success else "Cube did not lift high enough."
                self.transition_to(TaskState.FAILED, failure_reason=reason)

        elif self.state == TaskState.LIFT:

            # Get current TCP position
            tcp_position, _ = self.sim.get_tcp_pose()

            # Move horizontally above the tray
            target_position = np.array([*self.scene.tray_center, tcp_position[2]])

            observation, success = self.move_to_tcp_position(
            observation,
                target_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=1.5
            )

            if success:
                self.transition_to(TaskState.TRANSFER)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Transfer did not reach its target.")
        elif self.state == TaskState.TRANSFER:

            tcp_position, _ = self.sim.get_tcp_pose()

            release_position = (
                tcp_position - np.array([0., 0., 0.015])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                release_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=0.5
            )

            if success:
                observation, success = self.open_gripper(observation)

            if success:
                self.transition_to(TaskState.RELEASE)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Could not lower and release the cube.")

        elif self.state == TaskState.RELEASE:

            self.transition_to(TaskState.RETURN_HOME)


        elif self.state == TaskState.RETURN_HOME:

            observation, reached_home = self.move_to_joint_configuration(
                observation,
                self.home_joints,
                duration=1.5
            )

            # Verify final joint configuration
            joint_error = np.max(
                np.abs(self.home_joints - observation["agent_pos"][0])
            )

            print("Maximum HOME joint error:", joint_error)

            if not reached_home or joint_error >= 0.5:
                self.transition_to(TaskState.FAILED, failure_reason="Could not return to the home pose.")
            elif not self.sim.cube_is_in_box(self.scene.target_index):
                self.transition_to(TaskState.FAILED, failure_reason="The target cube finished outside the box.")
            else:
                self.transition_to(TaskState.DONE)
        return observation


    def step_and_record(self, action):

        observation, reward, terminated, truncated, info = (
            self.sim.step(action)
        )

        if self.recorder.active:

            images = self.sim.get_camera_images()

            done = bool(
                terminated[0] or truncated[0]
            )

            self.recorder.record_transition(
                action=action,
                next_observation=observation,
                next_images=images,
                done=done
            )

        # Always return, whether recording is active or not
        return observation, reward, terminated, truncated, info

    def move_to_tcp_position(
    self,
    observation,
    target_position,
    gripper_target=None,
    *,
    trajectory_duration,
    gripper_tolerance=None,
    gripper_duration=0.0
    ):
        trajectory_steps = max(1, int(np.ceil(trajectory_duration * self.recorder.fps)))
        gripper_steps = int(np.ceil(gripper_duration * self.recorder.fps))
        start_position, start_orientation = self.sim.get_tcp_pose()
        start_position = start_position.copy()
        start_axis = Rotation.from_quat(start_orientation[[1, 2, 3, 0]]).apply([0., 1., 0.])
        axis_rotation, _ = Rotation.align_vectors(DESIRED_AXIS, start_axis)
        axis_rotation_vector = axis_rotation.as_rotvec()
        start_gripper = observation["agent_pos"][0][-1]

        for i in range(MAX_IK_ITERATIONS + 1):

            # Get current TCP pose
            tcp_position, tcp_orientation = self.sim.get_tcp_pose()

            rotation = Rotation.from_quat(
                tcp_orientation[[1, 2, 3, 0]]
            )

            current_axis = rotation.apply([0., 1., 0.])

            # Calculate errors
            blend = quintic_progress(min((i + 1) / trajectory_steps, 1.0))
            waypoint = start_position + blend * (target_position - start_position)
            desired_axis = Rotation.from_rotvec(blend * axis_rotation_vector).apply(start_axis)
            position_error = waypoint - tcp_position

            orientation_error = (
                self.controller.compute_orientation_error(
                    current_axis,
                    desired_axis
                )
            )

            distance = np.linalg.norm(position_error)

            alignment_angle = np.rad2deg(
                np.arccos(
                    np.clip(
                        np.dot(current_axis, DESIRED_AXIS),
                        -1., 1.
                    )
                )
            )

            # Check completion
            gripper_ready = (
                gripper_tolerance is None
                or abs(observation["agent_pos"][0][-1] - gripper_target)
                <= gripper_tolerance
            )
            if (
                i >= trajectory_steps
                and distance < POSITION_TOLERANCE
                and alignment_angle < ORIENTATION_TOLERANCE
                and gripper_ready
            ):
                return observation, True

            if i == MAX_IK_ITERATIONS:
                break

            # Calculate IK
            delta_q = self.controller.compute_pose_ik_delta(
                self.sim.get_tcp_jacobian(),
                position_error,
                orientation_error,
                current_axis,
                damping=IK_DAMPING,
                orientation_weight=ORIENTATION_WEIGHT
            )

            # Generate action
            gripper_command = gripper_target
            if i < gripper_steps:
                gripper_blend = quintic_progress((i + 1) / gripper_steps)
                gripper_command = start_gripper + gripper_blend * (gripper_target - start_gripper)
            action = self.controller.compute_action(
                observation["agent_pos"][0],
                delta_q,
                max_joint_step=MAX_JOINT_STEP,
                gripper_target=gripper_command
            )

            # Execute action
            observation, reward, terminated, truncated, info = (
                self.step_and_record(action)
            )

            if terminated[0] or truncated[0]:
                return observation, False

        print("IK timeout")
        print("Position error:", distance)
        print("Orientation error:", alignment_angle)

        return observation, False

    def move_gripper(
        self,
        observation,
        gripper_target,
        num_steps=20,
        ramp_steps=8
    ):
        current_joints = observation["agent_pos"][0].copy()
        start_gripper = current_joints[-1]

        for i in range(ramp_steps + num_steps):
            blend = quintic_progress(min((i + 1) / ramp_steps, 1.0))
            action = self.controller.compute_gripper_action(
                current_joints,
                start_gripper + blend * (gripper_target - start_gripper)
            )

            observation, reward, terminated, truncated, info = (
                self.step_and_record(action)
            )

            if terminated[0] or truncated[0]:
                return observation, False


        return observation, True

    def open_gripper(self, observation):
        return self.move_gripper(
            observation,
            GRIPPER_OPEN,
            num_steps=10
        )


    def close_gripper(self, observation):
        return self.move_gripper(
            observation,
            GRIPPER_CLOSED,
            num_steps=5
        )
