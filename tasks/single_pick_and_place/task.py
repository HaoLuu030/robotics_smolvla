from enum import Enum, auto

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from core.config import (
    CUBE_SIZE,
    DEFAULT_TASK_NAME,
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
    TCP_SETTLE_STEPS,
    TCP_VELOCITY_TOLERANCE,
)
from core.episode import initialize_scene
from core.motion import move_to_joint_configuration, settle_tcp
from core.randomizer import DEFAULT_SPAWN_DISTRIBUTION
from core.recorder import EpisodeRecorder
from core.scene import CubeScene
from data_collector.controller import Controller, quintic_progress
from .config import (
    APPROACH_HEIGHT,
    APPROACH_HEIGHT_END_RADIUS,
    APPROACH_HEIGHT_REDUCTION_ACCELERATION,
    APPROACH_HEIGHT_REDUCTION_RATE,
    APPROACH_HEIGHT_START_RADIUS,
    APPROACH_POSITION_TOLERANCE,
    GRASP_HEIGHT,
    LIFT_CLEARANCE_TARGET,
    LIFT_RECOVERY_ATTEMPTS,
    LIFT_RECOVERY_MAX_RETRACTION,
    LIFT_RETRACTION_ACCELERATION,
    LIFT_RETRACTION_FULL_RADIUS,
    LIFT_RETRACTION_RATE,
    LIFT_RETRACTION_START_RADIUS,
    MAX_APPROACH_ORIENTATION_TOLERANCE,
    MAX_APPROACH_POSITION_TOLERANCE,
    MAX_LIFT_RETRACTION,
    MIN_APPROACH_HEIGHT,
    MIN_CUBE_TABLE_CLEARANCE,
    RELEASE_CUBE_CLEARANCE,
    RELEASE_GRIPPER_OPEN,
    RETREAT_LIFT_HEIGHT,
    TRAY_DESCENT_START_RADIUS,
    TRAY_RIM_CLEARANCE,
    TRAY_TRANSFER_MARGIN,
)


class TaskState(Enum):

    HOME = auto()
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


def lift_retraction(distance_to_base, maximum):
    fraction = np.clip(
        (distance_to_base - LIFT_RETRACTION_START_RADIUS)
        / (LIFT_RETRACTION_FULL_RADIUS - LIFT_RETRACTION_START_RADIUS),
        0.0, 1.0,
    )
    rate = LIFT_RETRACTION_RATE + LIFT_RETRACTION_ACCELERATION * fraction
    return maximum * np.clip(rate * fraction, 0.0, 1.0)


def approach_height(distance_to_base):
    fraction = np.clip(
        (distance_to_base - APPROACH_HEIGHT_START_RADIUS)
        / (APPROACH_HEIGHT_END_RADIUS - APPROACH_HEIGHT_START_RADIUS),
        0.0, 1.0,
    )
    rate = APPROACH_HEIGHT_REDUCTION_RATE + APPROACH_HEIGHT_REDUCTION_ACCELERATION * fraction
    return max(MIN_APPROACH_HEIGHT, APPROACH_HEIGHT - rate * fraction * (APPROACH_HEIGHT - MIN_APPROACH_HEIGHT))


def approach_tolerances(distance_to_base):
    fraction = np.clip(
        (distance_to_base - APPROACH_HEIGHT_START_RADIUS)
        / (APPROACH_HEIGHT_END_RADIUS - APPROACH_HEIGHT_START_RADIUS),
        0.0, 1.0,
    )
    position = APPROACH_POSITION_TOLERANCE + fraction * (
        MAX_APPROACH_POSITION_TOLERANCE - APPROACH_POSITION_TOLERANCE
    )
    orientation = ORIENTATION_TOLERANCE + fraction * (
        MAX_APPROACH_ORIENTATION_TOLERANCE - ORIENTATION_TOLERANCE
    )
    return position, orientation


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
        observation, info, metadata, failure_reason = initialize_scene(
            self.sim, self.scene, task_name=self.task_name, simulator_seed=simulator_seed,
            randomizer_seed=randomizer_seed, distribution=distribution,
        )
        self.controller = Controller(joint_limits=self.sim.get_joint_limits())
        self.ready_joints = observation["agent_pos"][0].copy()
        self.state = TaskState.HOME

        self.recorder.start_episode(
            initial_observation=observation,
            initial_images=self.sim.get_camera_images(),
            metadata=metadata,
        )
        if failure_reason is not None:
            self.transition_to(TaskState.FAILED, failure_reason=failure_reason)
        return observation, info

    def move_to_joint_configuration(self, observation, target_joints, duration=1.0):
        return move_to_joint_configuration(
            self.sim, self.step_and_record, observation, target_joints, duration,
            control_frequency=self.controller.control_frequency,
        )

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
            distance_to_base = np.linalg.norm(self.approach_cube_start[:2] - self.sim.robot_base_xy)
            height = approach_height(distance_to_base)
            position_tolerance, orientation_tolerance = approach_tolerances(distance_to_base)
            target_position = self.approach_cube_start + np.array([0.0, 0.0, height])
            print(f"Approach at base distance {distance_to_base:.4f} m, height {height:.4f} m, "
                  f"position tolerance {position_tolerance * 1000:.2f} mm, "
                  f"orientation tolerance {orientation_tolerance:.2f} deg")

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN,
                gripper_tolerance=2.0,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                trajectory_duration=4.0,
                gripper_duration=0.4,
                approach_profile_duration=1.2,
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
            retraction = lift_retraction(distance_to_base, MAX_LIFT_RETRACTION)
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

            # A tilted or shifted grasp can leave the cube below the intended
            # clearance even when the original TCP waypoint was reached.
            for attempt in range(LIFT_RECOVERY_ATTEMPTS):
                if not success or clearance >= MIN_CUBE_TABLE_CLEARANCE:
                    break
                tcp_position, _ = self.sim.get_tcp_pose()
                cube_positions, _ = self.sim.get_cube_poses()
                cube_position = cube_positions[self.scene.target_index]
                if clearance <= POSITION_TOLERANCE or np.linalg.norm(tcp_position - cube_position) > 1.5 * CUBE_SIZE:
                    break

                inward = self.sim.robot_base_xy - tcp_position[:2]
                distance_to_base = np.linalg.norm(inward)
                retraction = lift_retraction(distance_to_base, LIFT_RECOVERY_MAX_RETRACTION)
                target_position = tcp_position.copy()
                if retraction > 0:
                    target_position[:2] += inward * (retraction / distance_to_base)
                target_position[2] += LIFT_CLEARANCE_TARGET - clearance + POSITION_TOLERANCE
                print(f"Lift recovery {attempt + 1}: clearance {clearance:.4f} m, "
                      f"additional inward retraction {retraction:.4f} m")
                observation, success = self.move_to_tcp_position(
                    observation,
                    target_position,
                    gripper_target=GRIPPER_CLOSED,
                    trajectory_duration=0.8,
                )
                clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
                print(f"Cube bottom clearance after recovery: {clearance:.4f} m")

            if success and clearance >= MIN_CUBE_TABLE_CLEARANCE:
                self.transition_to(TaskState.LIFT)
            else:
                reason = ("Lift did not reach its target." if not success
                          else "Cube bottom did not clear the table by the required height.")
                self.transition_to(TaskState.FAILED, failure_reason=reason)

        elif self.state == TaskState.LIFT:

            self.transition_to(TaskState.TRANSFER)

        elif self.state == TaskState.TRANSFER:

            # Raise the cube while moving continuously toward the tray center.
            cube_positions, _ = self.sim.get_cube_poses()
            cube_xy = cube_positions[self.scene.target_index][:2]
            tray_xy = np.asarray(self.scene.tray_center)
            safe_half_xy = (self.sim.tray_outer_half_xy + self.sim.cube_bounding_radius
                            + 2 * POSITION_TOLERANCE)
            distance = np.max(np.abs(cube_xy - tray_xy) / safe_half_xy)
            tcp_position, _ = self.sim.get_tcp_pose()
            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            required_clearance = self.sim.tray_rim_height - self.sim.table_height + TRAY_RIM_CLEARANCE
            transfer_clearance = required_clearance + TRAY_TRANSFER_MARGIN
            release_clearance = self.sim.tray_floor_height - self.sim.table_height + RELEASE_CUBE_CLEARANCE
            above_tray_position = tcp_position.copy()
            above_tray_position[:2] += tray_xy - cube_xy
            above_tray_position[2] += max(
                0.0, transfer_clearance + POSITION_TOLERANCE - clearance
            )
            target_position = above_tray_position.copy()
            target_position[2] = tcp_position[2] - max(0.0, clearance - release_clearance)
            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_CLOSED,
                trajectory_duration=4.0,
                minimum_cube_clearance=required_clearance,
                above_tray_height=above_tray_position[2],
                crossing_gate_fraction=1.0 - 1.0 / max(1.0, distance),
            )
            if not success:
                self.transition_to(TaskState.FAILED, failure_reason="Diagonal transfer failed to reach its target or maintain tray rim clearance.")
                return observation

            cube_positions, _ = self.sim.get_cube_poses()
            alignment_error = np.linalg.norm(tray_xy - cube_positions[self.scene.target_index][:2])
            print(f"Cube-to-tray XY error: {alignment_error * 1000:.2f} mm")
            if alignment_error < POSITION_TOLERANCE:
                self.transition_to(TaskState.RELEASE)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Cube did not align with the tray center.")

        elif self.state == TaskState.RELEASE:

            observation, success = self.open_gripper(observation)

            if success:
                self.transition_to(TaskState.RETURN_HOME)
            else:
                self.transition_to(TaskState.FAILED, failure_reason="Could not release the cube.")

        elif self.state == TaskState.RETURN_HOME:

            # Lift the open jaws clear of the rim before folding the arm home.
            tcp_position, _ = self.sim.get_tcp_pose()
            gripper_bottom = self.sim.get_gripper_bottom_height()
            target_position = tcp_position.copy()
            target_position[2] += max(
                RETREAT_LIFT_HEIGHT,
                self.sim.tray_rim_height + TRAY_RIM_CLEARANCE + POSITION_TOLERANCE - gripper_bottom,
            )
            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=RELEASE_GRIPPER_OPEN,
                gripper_tolerance=2.0,
                trajectory_duration=0.8,
            )
            rim_clearance = self.sim.get_gripper_bottom_height() - self.sim.tray_rim_height
            print(f"Open gripper clearance above tray rim before retreat: {rim_clearance:.4f} m")
            if not success or rim_clearance < TRAY_RIM_CLEARANCE:
                self.transition_to(TaskState.FAILED, failure_reason="Could not lift the open gripper clear of the tray before retreat.")
                return observation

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
        return settle_tcp(self.sim, self.step_and_record, observation, action)

    def move_to_tcp_position(
    self,
    observation,
    target_position,
    gripper_target=None,
    *,
    trajectory_duration,
    gripper_tolerance=None,
    position_tolerance=POSITION_TOLERANCE,
    orientation_tolerance=ORIENTATION_TOLERANCE,
    gripper_duration=0.0,
    approach_profile_duration=None,
    handoff_phase=None,
    minimum_cube_clearance=None,
        adaptive_progress=False,
        above_tray_height=None,
        crossing_gate_fraction=None,
    ):
        trajectory_steps = max(1, int(np.ceil(trajectory_duration * self.recorder.fps)))
        gripper_steps = int(np.ceil(gripper_duration * self.recorder.fps))
        approach_profile_steps = None if approach_profile_duration is None else max(
            1, int(np.ceil(approach_profile_duration * self.recorder.fps))
        )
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
        adaptive_step = 0.0
        descent_step = 0.0
        rise_step = 0.0
        descent_started = False
        approach_step = 0.0
        approach_previous_waypoint = start_position
        previous_waypoint = start_position
        crossing_started = above_tray_height is None
        transfer_xy_correction = np.zeros(2)
        if minimum_cube_clearance is not None:
            descent_steps = int(np.ceil(1.5 * self.recorder.fps))
            tray_xy = np.asarray(self.scene.tray_center)
            inside_half = self.sim.tray_inner_half - self.sim.cube_bounding_radius - POSITION_TOLERANCE
            cube_positions, _ = self.sim.get_cube_poses()
            initial_offset = np.max(np.abs(cube_positions[self.scene.target_index][:2] - tray_xy))
            crossing_fraction = max(0.0, 1.0 - inside_half / max(initial_offset, inside_half))
            clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
            early_descent = max(0.0, clearance - minimum_cube_clearance - 2 * POSITION_TOLERANCE)
            crossing_height = max(target_position[2], start_position[2] - early_descent)
            if above_tray_height is not None:
                crossing_height = above_tray_height
                rim_half = self.sim.tray_outer_half_xy + self.sim.cube_bounding_radius
                crossing_gate_step = trajectory_steps * brentq(
                    lambda u: quintic_progress(u) - crossing_gate_fraction, 0.0, 1.0
                )
                rise_steps = max(0.8 * self.recorder.fps, crossing_gate_step)

        for i in range(MAX_IK_ITERATIONS + 1):

            if minimum_cube_clearance is not None:
                clearance = self.sim.get_cube_table_clearance(self.scene.target_index)
                cube_positions, _ = self.sim.get_cube_poses()
                cube_offset = np.max(np.abs(cube_positions[self.scene.target_index][:2] - tray_xy))
                cube_inside = cube_offset <= inside_half
                if not crossing_started:
                    offset_xy = np.abs(cube_positions[self.scene.target_index][:2] - tray_xy)
                    if not cube_inside and np.all(offset_xy <= rim_half) and clearance < minimum_cube_clearance:
                        print("Cube reached the tray rim before gaining clearance.")
                        return observation, False
                    if (clearance >= minimum_cube_clearance
                            and adaptive_step >= crossing_gate_step and rise_step >= rise_steps):
                        crossing_started = True
                        # Update the grasp offset after the lift without jumping the waypoint.
                        tcp_at_crossing, _ = self.sim.get_tcp_pose()
                        transfer_xy_correction = (tcp_at_crossing[:2] + tray_xy
                                                  - cube_positions[self.scene.target_index][:2]
                                                  - target_position[:2])
                        release_clearance = (self.sim.tray_floor_height - self.sim.table_height
                                             + RELEASE_CUBE_CLEARANCE)
                        target_position[2] = tcp_at_crossing[2] - max(0.0, clearance - release_clearance)
                        print(f"Pre-crossing cube clearance above tray rim: "
                              f"{clearance - (self.sim.tray_rim_height - self.sim.table_height):.4f} m")
                if crossing_started and not cube_inside:
                    lowest_clearance = min(lowest_clearance, clearance)
                    if descent_started:
                        print("Tray descent stopped: cube moved outside the safe interior.")
                        return observation, False
                    if clearance < minimum_cube_clearance:
                        print(f"Diagonal transfer stopped: cube clearance above table {clearance:.4f} m, "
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
            if approach_profile_steps is not None:
                tracking_error = np.linalg.norm(approach_previous_waypoint - tcp_position)
                progress_rate = 1 / (1 + (tracking_error / POSITION_TOLERANCE) ** 2)
                approach_step = min(approach_step + progress_rate, trajectory_steps)
                trajectory_step = approach_step
            if adaptive_progress or minimum_cube_clearance is not None:
                # Slow progression smoothly as tracking error grows, avoiding hard stop/start commands.
                previous_blend = quintic_progress(adaptive_step / trajectory_steps)
                if above_tray_height is not None:
                    tracking_error = np.linalg.norm(previous_waypoint - tcp_position)
                elif minimum_cube_clearance is not None:
                    previous_xy = start_position[:2] + previous_blend * (target_position[:2] - start_position[:2])
                    tracking_error = np.linalg.norm(previous_xy - tcp_position[:2])
                else:
                    previous_waypoint = start_position + previous_blend * (target_position - start_position)
                    tracking_error = np.linalg.norm(previous_waypoint - tcp_position)
                progress_rate = 1 / (1 + (tracking_error / POSITION_TOLERANCE) ** 2)
                adaptive_step = min(adaptive_step + progress_rate, trajectory_steps)
                if above_tray_height is not None:
                    rise_step = min(rise_step + progress_rate, rise_steps)
                    if not crossing_started:
                        adaptive_step = min(adaptive_step, crossing_gate_step)
                trajectory_step = adaptive_step
            blend = quintic_progress(min(trajectory_step / trajectory_steps, 1.0))
            waypoint = start_position + blend * (target_position - start_position)
            if approach_profile_steps is not None:
                # A single approach trajectory can gain clearance early while
                # advancing laterally. If already high, defer lowering instead.
                height_step = trajectory_step
                if target_position[2] < start_position[2]:
                    height_step -= trajectory_steps - approach_profile_steps
                height_blend = quintic_progress(np.clip(height_step / approach_profile_steps, 0.0, 1.0))
                waypoint[2] = start_position[2] + height_blend * (target_position[2] - start_position[2])
                approach_previous_waypoint = waypoint.copy()
            if minimum_cube_clearance is not None:
                if above_tray_height is not None:
                    height_blend = quintic_progress(rise_step / rise_steps)
                    if not crossing_started:
                        horizontal_blend = min(blend, crossing_gate_fraction)
                        waypoint[:2] = start_position[:2] + horizontal_blend * (target_position[:2] - start_position[:2])
                    else:
                        correction_blend = quintic_progress(np.clip(
                            (blend - crossing_gate_fraction) / (1.0 - crossing_gate_fraction), 0.0, 1.0
                        ))
                        waypoint[:2] += correction_blend * transfer_xy_correction
                    waypoint[2] = start_position[2] + height_blend * (crossing_height - start_position[2])
                else:
                    early_blend = quintic_progress(min(blend / max(crossing_fraction, 1e-6), 1.0))
                    waypoint[2] = start_position[2] + early_blend * (crossing_height - start_position[2])
                # Begin lowering near the above-tray waypoint, after the rise
                # is complete and the measured cube footprint is safely inside.
                cube_distance = np.linalg.norm(cube_positions[self.scene.target_index][:2] - tray_xy)
                if (not descent_started and crossing_started and cube_inside
                        and cube_distance <= TRAY_DESCENT_START_RADIUS
                        and abs(tcp_position[2] - crossing_height) < POSITION_TOLERANCE
                        and clearance >= minimum_cube_clearance
                        and (above_tray_height is None or rise_step >= rise_steps)):
                    descent_started = True
                    print(f"Starting tray descent at {cube_distance * 1000:.2f} mm from tray center.")
                if descent_started:
                    descent_step = min(descent_step + progress_rate, descent_steps)
                late_blend = quintic_progress(descent_step / descent_steps)
                waypoint[2] += late_blend * (target_position[2] - crossing_height)
                if crossing_started and not cube_inside and clearance < minimum_cube_clearance + POSITION_TOLERANCE:
                    waypoint[2] = max(waypoint[2], tcp_position[2] + minimum_cube_clearance
                                      + POSITION_TOLERANCE - clearance)
            previous_waypoint = waypoint.copy()
            orientation_blend = blend if approach_profile_steps is None else quintic_progress(
                min(trajectory_step / approach_profile_steps, 1.0)
            )
            desired_axis = Rotation.from_rotvec(orientation_blend * axis_rotation_vector).apply(start_axis)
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
                and (minimum_cube_clearance is None or descent_step >= descent_steps)
                and distance < position_tolerance
                and np.linalg.norm(target_position + np.r_[transfer_xy_correction, 0.0] - tcp_position) < position_tolerance
                and alignment_angle < orientation_tolerance
                and gripper_ready
            )
            velocity = None if previous_tcp is None else self.recorder.fps * (tcp_position - previous_tcp)
            speed = float("inf") if velocity is None else np.linalg.norm(velocity)
            stable_steps = stable_steps + 1 if within_tolerance and speed <= TCP_VELOCITY_TOLERANCE else 0
            reached_target = stable_steps >= TCP_SETTLE_STEPS
            approach_ready = (
                approach_profile_steps is not None
                and np.linalg.norm(target_position[:2] - tcp_position[:2]) < position_tolerance
                and tcp_position[2] >= target_position[2] - position_tolerance
                and alignment_angle < orientation_tolerance
                and gripper_ready
            )
            if handoff_phase is not None:
                if ((handoff_phase == "approach" and (reached_target or approach_ready))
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
            if approach_ready:
                print(f"Approach handoff: XY error "
                      f"{1000 * np.linalg.norm(target_position[:2] - tcp_position[:2]):.2f} mm, "
                      f"TCP speed {speed * 1000:.2f} mm/s")
                return observation, True
            if reached_target:
                print(f"TCP settled: {speed * 1000:.2f} mm/s")
                if minimum_cube_clearance is not None and np.isfinite(lowest_clearance):
                    rim_clearance = lowest_clearance - (self.sim.tray_rim_height - self.sim.table_height)
                    print(f"Minimum clearance above rim before cube was fully inside the tray: {rim_clearance:.4f} m")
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
            RELEASE_GRIPPER_OPEN,
            num_steps=10
        )


    def close_gripper(self, observation):
        return self.move_gripper(
            observation,
            GRIPPER_CLOSED,
            num_steps=5
        )
