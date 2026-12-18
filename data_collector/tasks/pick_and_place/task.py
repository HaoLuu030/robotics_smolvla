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
    LIFT_CLEARANCE_TARGET,
    LIFT_RETRACTION_FULL_RADIUS,
    LIFT_RETRACTION_START_RADIUS,
    MAX_LIFT_RETRACTION,
    MIN_CUBE_TABLE_CLEARANCE,
    RELEASE_CUBE_CLEARANCE,
    TCP_SETTLE_STEPS,
    TCP_VELOCITY_TOLERANCE,
    TRAY_RIM_CLEARANCE,
    TRAY_TRANSFER_MARGIN,
)
from .scene import CubeScene


DEFAULT_TASK_NAME = "Pick up the selected cube and place it in the box."


class TaskState(Enum):

    HOME = auto()
    APPROACH = auto()
    DESCEND = auto()
    CLOSE = auto()
    LIFT = auto()
    PRE_TRAY = auto()
    TRANSFER = auto()
    RELEASE = auto()
    RETURN_READY = auto()
    RETURN_HOME = auto()
    DONE = auto()
    FAILED = auto()


class Collector:

    def __init__(
        self, simulator, scene=None, *, task_name=DEFAULT_TASK_NAME,
        recording_root="data/episodes", keep_failed=True, log_grasp_handoff=False,
    ):

        self.sim = simulator
        self.scene = CubeScene() if scene is None else scene
        self.task_name = task_name
        self.log_grasp_handoff = log_grasp_handoff
        self.controller = None
        self.ready_joints = None
        self.home_joints = HOME_JOINTS.copy()

        self.state = None
        self.recorder = EpisodeRecorder(
            root_dir=recording_root,
            fps=self.sim.env.envs[0].fps,
            keep_failed=keep_failed,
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

        observation, info = self.sim.reset_without_cubes(seed=simulator_seed)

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

        failure_reason = None
        if not reached_home or joint_error >= 0.5:
            failure_reason = "Could not reach the initial home pose before spawning cubes."
        else:
            for index, position in cube_positions.items():
                hit = self.sim.robot_overlap_at_spawn(position)
                if hit is not None:
                    x, y = position[:2]
                    failure_reason = (
                        f"Cannot spawn the {CUBE_NAMES[index]} cube at ({x:.3f}, {y:.3f}) m: "
                        f"it overlaps the robot at home ({hit})."
                    )
                    break

        settled_positions = {}
        if failure_reason is None:
            self.sim.spawn_cubes(cube_positions)
            observation = self.sim.settle(observation, hold_action=self.home_joints)
            positions, _ = self.sim.get_cube_poses()
            settled_positions = {
                CUBE_NAMES[index]: positions[index].tolist() for index in self.scene.active_indices
            }

        self.ready_joints = observation["agent_pos"][0].copy()

        # Capture images after reaching HOME
        initial_images = self.sim.get_camera_images()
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
                "initial_cube_positions_m": settled_positions,
            }
        )

        if failure_reason is not None:
            self.transition_to(TaskState.FAILED, failure_reason=failure_reason)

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

        return self.settle_tcp(observation, trajectory[-1])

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
            self.approach_cube_start = cube_positions[self.scene.target_index].copy()
            tcp_position, _ = self.sim.get_tcp_pose()
            target_position = tcp_position.copy()
            target_position[2] = max(
                tcp_position[2], self.approach_cube_start[2] + APPROACH_HEIGHT
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN,
                gripper_tolerance=2.0,
                trajectory_duration=1.0,
                gripper_duration=0.4,
            )

            if not success:
                self.transition_to(TaskState.FAILED, failure_reason="Could not raise and orient the open gripper.")
                return observation

            # Continue the approach horizontally after the gripper has settled at height.
            cube_positions, _ = self.sim.get_cube_poses()
            cube_position = cube_positions[self.scene.target_index]
            tcp_position, _ = self.sim.get_tcp_pose()
            target_position = np.array([*cube_position[:2], tcp_position[2]])

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN,
                gripper_tolerance=2.0,
                trajectory_duration=4.0,
                handoff_phase="approach" if self.log_grasp_handoff else None,
            )

            if success:
                self.transition_to(TaskState.APPROACH)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Approach did not reach its target.")


        elif self.state == TaskState.APPROACH:

            cube_positions, _ = self.sim.get_cube_poses()
            cube_position = cube_positions[self.scene.target_index]
            if self.log_grasp_handoff:
                displacement_mm = 1000 * (cube_position - self.approach_cube_start)
                print(f"[handoff] cube displacement during approach xyz_mm="
                      f"{np.array2string(displacement_mm, precision=3, floatmode='fixed')}")

            target_position = (
                cube_position
                + np.array([0., 0., GRASP_HEIGHT])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN,
                trajectory_duration=0.8,
                handoff_phase="descent" if self.log_grasp_handoff else None,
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

            tcp_position, _ = self.sim.get_tcp_pose()
            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            inward = self.sim.robot_base_xy - tcp_position[:2]
            distance_to_base = np.linalg.norm(inward)
            retraction_fraction = np.clip(
                (distance_to_base - LIFT_RETRACTION_START_RADIUS)
                / (LIFT_RETRACTION_FULL_RADIUS - LIFT_RETRACTION_START_RADIUS),
                0.0, 1.0,
            )
            retraction = MAX_LIFT_RETRACTION * retraction_fraction
            target_position = tcp_position.copy()
            if retraction > 0:
                target_position[:2] += inward * (retraction / distance_to_base)
            target_position[2] += max(0.0, LIFT_CLEARANCE_TARGET - clearance)
            print(f"Lift at base distance {distance_to_base:.4f} m, inward retraction {retraction:.4f} m")

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=0.8
            )

            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            print(f"Cube bottom clearance above table: {clearance:.4f} m")

            if success and clearance >= MIN_CUBE_TABLE_CLEARANCE:
                self.transition_to(TaskState.LIFT)
            else:
                reason = ("Lift did not reach its target." if not success
                          else "Cube bottom did not clear the table by the required height.")
                self.transition_to(TaskState.FAILED, failure_reason=reason)

        elif self.state == TaskState.LIFT:

            # Stop outside the tray, allowing for the cube footprint and TCP tracking error.
            cube_positions, _ = self.sim.get_cube_poses()
            cube_xy = cube_positions[self.scene.target_index][:2]
            tray_xy = np.asarray(self.scene.tray_center)
            outward = cube_xy - tray_xy
            safe_half_xy = (self.sim.tray_outer_half_xy + self.sim.cube_bounding_radius
                            + 2 * POSITION_TOLERANCE)
            distance = np.max(np.abs(outward) / safe_half_xy)
            if distance == 0:
                self.transition_to(TaskState.FAILED, failure_reason="Cannot approach the tray from outside.")
                return observation

            tcp_position, _ = self.sim.get_tcp_pose()
            target_position = tcp_position.copy()
            target_position[:2] += tray_xy + outward / distance - cube_xy
            # Gain transfer clearance during the move to the outside waypoint.
            required_clearance = self.sim.tray_rim_height - self.sim.table_height + TRAY_RIM_CLEARANCE
            transfer_clearance = required_clearance + TRAY_TRANSFER_MARGIN
            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            target_position[2] += max(0.0, transfer_clearance + POSITION_TOLERANCE - clearance)
            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=1.5,
            )
            if success:
                self.transition_to(TaskState.PRE_TRAY)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Could not reach the pre-tray waypoint.")

        elif self.state == TaskState.PRE_TRAY:

            required_clearance = self.sim.tray_rim_height - self.sim.table_height + TRAY_RIM_CLEARANCE
            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            rim_clearance = clearance - (self.sim.tray_rim_height - self.sim.table_height)
            print(f"Pre-crossing cube clearance above tray rim: {rim_clearance:.4f} m")
            if clearance < required_clearance:
                self.transition_to(TaskState.FAILED, failure_reason="Cube did not reach the required tray rim clearance.")
                return observation

            self.transition_to(TaskState.TRANSFER)

        elif self.state == TaskState.TRANSFER:

            tray_xy = np.asarray(self.scene.tray_center)
            required_clearance = self.sim.tray_rim_height - self.sim.table_height + TRAY_RIM_CLEARANCE
            tcp_position, _ = self.sim.get_tcp_pose()
            transfer_height = tcp_position[2]
            # Recheck the actual cube center after each horizontal correction.
            for _ in range(3):
                cube_positions, _ = self.sim.get_cube_poses()
                cube_xy = cube_positions[self.scene.target_index][:2]
                alignment_error = np.linalg.norm(tray_xy - cube_xy)
                print(f"Cube-to-tray XY error: {alignment_error * 1000:.2f} mm")
                if alignment_error < POSITION_TOLERANCE:
                    self.transition_to(TaskState.RELEASE)
                    return observation

                tcp_position, _ = self.sim.get_tcp_pose()
                target_position = tcp_position.copy()
                target_position[:2] += tray_xy - cube_xy
                target_position[2] = max(transfer_height, tcp_position[2])
                observation, success = self.move_to_tcp_position(
                    observation,
                    target_position,
                    gripper_target=GRIPPER_CLOSED,
                    trajectory_duration=2.5,
                    minimum_cube_clearance=required_clearance,
                )
                if not success:
                    self.transition_to(TaskState.FAILED, failure_reason="Horizontal transfer failed to reach its target or maintain tray rim clearance.")
                    return observation

            cube_positions, _ = self.sim.get_cube_poses()
            alignment_error = np.linalg.norm(tray_xy - cube_positions[self.scene.target_index][:2])
            if alignment_error < POSITION_TOLERANCE:
                self.transition_to(TaskState.RELEASE)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Cube did not align with the tray center.")

        elif self.state == TaskState.RELEASE:

            # Lower only after the actual cube center is above the tray center.
            tcp_position, _ = self.sim.get_tcp_pose()
            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            release_clearance = self.sim.tray_floor_height - self.sim.table_height + RELEASE_CUBE_CLEARANCE
            release_position = tcp_position.copy()
            release_position[2] -= max(0.0, clearance - release_clearance)

            observation, success = self.move_to_tcp_position(
                observation,
                release_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=1.0
            )

            if success:
                observation, success = self.open_gripper(observation)

            if success:
                self.transition_to(TaskState.RETURN_HOME)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Could not lower and release the cube.")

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

    def settle_tcp(self, observation, action):
        previous_tcp, _ = self.sim.get_tcp_pose()
        stable_steps = 0
        for _ in range(MAX_IK_ITERATIONS):
            observation, _, terminated, truncated, _ = self.step_and_record(action)
            if terminated[0] or truncated[0]:
                return observation, False
            tcp_position, _ = self.sim.get_tcp_pose()
            speed = np.linalg.norm(tcp_position - previous_tcp) * self.recorder.fps
            previous_tcp = tcp_position.copy()
            stable_steps = stable_steps + 1 if speed <= TCP_VELOCITY_TOLERANCE else 0
            if stable_steps >= TCP_SETTLE_STEPS:
                print(f"TCP settled: {speed * 1000:.2f} mm/s")
                return observation, True
        print("TCP settling timeout:", speed * 1000, "mm/s")
        return observation, False

    def move_to_tcp_position(
    self,
    observation,
    target_position,
    gripper_target=None,
    *,
    trajectory_duration,
    gripper_tolerance=None,
    gripper_duration=0.0,
    handoff_phase=None,
    minimum_cube_clearance=None,
    ):
        trajectory_steps = max(1, int(np.ceil(trajectory_duration * self.recorder.fps)))
        gripper_steps = int(np.ceil(gripper_duration * self.recorder.fps))
        start_position, start_orientation = self.sim.get_tcp_pose()
        start_position = start_position.copy()
        target_position = target_position.copy()
        start_axis = Rotation.from_quat(start_orientation[[1, 2, 3, 0]]).apply([0., 1., 0.])
        axis_rotation, _ = Rotation.align_vectors(DESIRED_AXIS, start_axis)
        axis_rotation_vector = axis_rotation.as_rotvec()
        start_gripper = observation["agent_pos"][0][-1]
        previous_tcp = None
        stable_steps = 0
        action = observation["agent_pos"][0].copy()
        lowest_clearance = float("inf")
        transfer_step = 0

        for i in range(MAX_IK_ITERATIONS + 1):

            if minimum_cube_clearance is not None:
                clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
                lowest_clearance = min(lowest_clearance, clearance)
                if clearance < minimum_cube_clearance:
                    print(f"Horizontal transfer stopped: cube clearance above table {clearance:.4f} m, "
                          f"required {minimum_cube_clearance:.4f} m.")
                    return observation, False

            # Get current TCP pose
            tcp_position, tcp_orientation = self.sim.get_tcp_pose()

            rotation = Rotation.from_quat(
                tcp_orientation[[1, 2, 3, 0]]
            )

            current_axis = rotation.apply([0., 1., 0.])

            # Calculate errors
            trajectory_step = i + 1
            if minimum_cube_clearance is not None:
                # Avoid advancing the horizontal trajectory faster than the arm can follow.
                previous_blend = quintic_progress(transfer_step / trajectory_steps)
                previous_xy = start_position[:2] + previous_blend * (target_position[:2] - start_position[:2])
                if (np.linalg.norm(previous_xy - tcp_position[:2]) < POSITION_TOLERANCE
                        and clearance >= minimum_cube_clearance + POSITION_TOLERANCE):
                    transfer_step = min(transfer_step + 1, trajectory_steps)
                trajectory_step = transfer_step
            blend = quintic_progress(min(trajectory_step / trajectory_steps, 1.0))
            waypoint = start_position + blend * (target_position - start_position)
            if minimum_cube_clearance is not None:
                # Maintain clearance using the measured cube, never lowering the
                # transfer height while moving horizontally toward the tray.
                clearance_deficit = minimum_cube_clearance + TRAY_TRANSFER_MARGIN - clearance
                if clearance_deficit > 0:
                    target_position[2] = max(target_position[2], tcp_position[2] + clearance_deficit)
                waypoint[2] = target_position[2]
                if clearance < minimum_cube_clearance + POSITION_TOLERANCE:
                    waypoint[:2] = tcp_position[:2]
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
            within_tolerance = (
                i >= trajectory_steps
                and trajectory_step >= trajectory_steps
                and distance < POSITION_TOLERANCE
                and np.linalg.norm(target_position - tcp_position) < POSITION_TOLERANCE
                and alignment_angle < ORIENTATION_TOLERANCE
                and gripper_ready
            )
            velocity = None if previous_tcp is None else self.recorder.fps * (tcp_position - previous_tcp)
            speed = float("inf") if velocity is None else np.linalg.norm(velocity)
            stable_steps = stable_steps + 1 if within_tolerance and speed <= TCP_VELOCITY_TOLERANCE else 0
            reached_target = stable_steps >= TCP_SETTLE_STEPS
            if handoff_phase is not None:
                if ((handoff_phase == "approach" and reached_target)
                        or (handoff_phase == "descent" and i <= 8)):
                    error_xy = 1000 * (target_position[:2] - tcp_position[:2])
                    velocity_text = ("n/a" if velocity is None else
                                     np.array2string(1000 * velocity, precision=2, floatmode="fixed"))
                    print(
                        f"[handoff] {handoff_phase} step={i} "
                        f"target_xy_mm={np.array2string(1000 * target_position[:2], precision=2)} "
                        f"error_xy_mm={np.array2string(error_xy, precision=2)} "
                        f"tcp_velocity_xyz_mm_s={velocity_text} axis_error_deg={alignment_angle:.2f}"
                    )
            previous_tcp = tcp_position.copy()
            if reached_target:
                print(f"TCP settled: {speed * 1000:.2f} mm/s")
                if minimum_cube_clearance is not None:
                    rim_clearance = lowest_clearance - (self.sim.tray_rim_height - self.sim.table_height)
                    print(f"Minimum clearance above tray rim during transfer: {rim_clearance:.4f} m")
                return observation, True

            if i == MAX_IK_ITERATIONS:
                break

            # Calculate IK
            if not within_tolerance:
                delta_q = self.controller.compute_pose_ik_delta(
                    self.sim.get_tcp_jacobian(),
                    position_error,
                    orientation_error,
                    current_axis,
                    damping=IK_DAMPING,
                    orientation_weight=ORIENTATION_WEIGHT
                )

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
        print("TCP speed:", speed * 1000, "mm/s")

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


        return self.settle_tcp(observation, action)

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
