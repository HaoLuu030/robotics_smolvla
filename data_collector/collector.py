from simulator import Simulator
from controller import Controller
from config import HOME_JOINTS
from enum import Enum, auto
from recorder import EpisodeRecorder


import numpy as np
from scipy.spatial.transform import Rotation

from config import (
    HOME_JOINTS,
    TARGET_CUBE_INDEX,
    APPROACH_HEIGHT,
    DESIRED_AXIS,
    POSITION_TOLERANCE,
    ORIENTATION_TOLERANCE,
    IK_DAMPING,
    ORIENTATION_WEIGHT,
    MAX_JOINT_STEP,
    MAX_IK_ITERATIONS,
    GRIPPER_OPEN,
    GRIPPER_CLOSED,
    GRASP_HEIGHT,
    LIFT_HEIGHT,
    MIN_CUBE_LIFT,
    BOX_CENTER,
    ACTIVE_CUBE_INDICES
)



class TaskState(Enum):

    HOME = auto()
    READY = auto()
    APPROACH = auto()
    OPEN = auto()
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

    def __init__(self, simulator):

        self.sim = simulator
        self.controller = None
        self.ready_joints = None
        self.home_joints = HOME_JOINTS.copy()

        self.state = None
        self.recorder = EpisodeRecorder(
            fps=self.sim.env.envs[0].fps
        )

    def initialize_episode(
    self,
    simulator_seed=42,
    randomizer_seed=42
):

        if TARGET_CUBE_INDEX not in ACTIVE_CUBE_INDICES:
            raise ValueError("Target cube must be active!")

        observation, info = self.sim.initialize_environment(
            simulator_seed=simulator_seed,
            randomizer_seed=randomizer_seed
        )

        self.sim.set_active_cubes(ACTIVE_CUBE_INDICES)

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
        observation = self.move_to_joint_configuration(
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

        if joint_error >= 0.5:
            raise RuntimeError("Robot failed to reach HOME position!")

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
                "task": "Pick up the selected cube and place it in the box.",
                "simulator_seed": simulator_seed,
                "randomizer_seed": randomizer_seed,
                "active_cube_indices": ACTIVE_CUBE_INDICES,
                "target_cube_index": TARGET_CUBE_INDEX
            }
        )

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
                raise RuntimeError("Episode ended during movement")

        return observation

    def transition_to(self, next_state):
        print(f"{self.state.name} -> {next_state.name}")

        self.state = next_state


    def execute_state(self, observation):
        # if self.state == TaskState.HOME:

        #     observation = self.move_to_joint_configuration(
        #         observation,
        #         self.ready_joints
        #     )

        #     self.transition_to(TaskState.READY)
        if self.state == TaskState.HOME:

            cube_positions, _ = self.sim.get_cube_poses()

            target_position = (
                cube_positions[TARGET_CUBE_INDEX]
                + np.array([0., 0., APPROACH_HEIGHT])
            )

            # Hold the gripper at its current position
            current_gripper = float(
                observation["agent_pos"][0][-1]
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=current_gripper
            )

            if success:
                self.transition_to(TaskState.APPROACH)
            else:
                self.transition_to(TaskState.FAILED)


        elif self.state == TaskState.APPROACH:

            observation, success = self.move_gripper(
                observation,
                GRIPPER_OPEN
            )

            if success:
                self.transition_to(TaskState.OPEN)
            else:
                self.transition_to(TaskState.FAILED)

        elif self.state == TaskState.OPEN:

            cube_positions, _ = self.sim.get_cube_poses()

            target_position = (
                cube_positions[TARGET_CUBE_INDEX]
                + np.array([0., 0., GRASP_HEIGHT])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_OPEN
            )

            if success:
                self.transition_to(TaskState.DESCEND)
            else:
                self.transition_to(TaskState.FAILED)
        elif self.state == TaskState.DESCEND:

            observation, success = self.close_gripper(observation)

            if success:
                self.transition_to(TaskState.CLOSE)
            else:
                self.transition_to(TaskState.FAILED)


        elif self.state == TaskState.CLOSE:

            cube_positions, _ = self.sim.get_cube_poses()
            initial_cube_z = cube_positions[TARGET_CUBE_INDEX][2]

            tcp_position, _ = self.sim.get_tcp_pose()

            target_position = (
                tcp_position + np.array([0., 0., LIFT_HEIGHT])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                target_position,
                gripper_target=GRIPPER_CLOSED
            )

            cube_positions, _ = self.sim.get_cube_poses()
            final_cube_z = cube_positions[TARGET_CUBE_INDEX][2]

            cube_lift = final_cube_z - initial_cube_z

            print("Cube lifted:", cube_lift)

            if success and cube_lift >= MIN_CUBE_LIFT:
                self.transition_to(TaskState.LIFT)
            else:
                self.transition_to(TaskState.FAILED)

        elif self.state == TaskState.LIFT:

            # Get current TCP position
            tcp_position, _ = self.sim.get_tcp_pose()

            # Move horizontally above the tray
            target_position = np.array([
            BOX_CENTER[0],
            BOX_CENTER[1],
            tcp_position[2]
        ])

            observation, success = self.move_to_tcp_position(
            observation,
                target_position,
            gripper_target=GRIPPER_CLOSED
            )

            if success:
                self.transition_to(TaskState.TRANSFER)
            else:
                self.transition_to(TaskState.FAILED)
        elif self.state == TaskState.TRANSFER:

            tcp_position, _ = self.sim.get_tcp_pose()

            release_position = (
                tcp_position - np.array([0., 0., 0.015])
            )

            observation, success = self.move_to_tcp_position(
                observation,
                release_position,
                gripper_target=GRIPPER_CLOSED
            )

            observation, success = self.open_gripper(observation)

            if success:
                self.transition_to(TaskState.RELEASE)
            else:
                self.transition_to(TaskState.FAILED)

        elif self.state == TaskState.RELEASE:

            self.transition_to(TaskState.RETURN_HOME)


        elif self.state == TaskState.RETURN_HOME:

            observation = self.move_to_joint_configuration(
                observation,
                self.home_joints,
                duration=1.5
            )

            # Verify final joint configuration
            joint_error = np.max(
                np.abs(self.home_joints - observation["agent_pos"][0])
            )

            print("Maximum HOME joint error:", joint_error)

            if joint_error < 0.5:
                self.transition_to(TaskState.DONE)
                self.recorder.finish_episode(
                success=self.state == TaskState.DONE
            )
            else:
                self.transition_to(TaskState.FAILED)

                self.recorder.finish_episode(
            success=self.state == TaskState.DONE
            )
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
    gripper_target=None
    ):

        for i in range(MAX_IK_ITERATIONS + 1):

            # Get current TCP pose
            tcp_position, tcp_orientation = self.sim.get_tcp_pose()

            rotation = Rotation.from_quat(
                tcp_orientation[[1, 2, 3, 0]]
            )

            current_axis = rotation.apply([0., 1., 0.])

            # Calculate errors
            position_error = target_position - tcp_position

            orientation_error = (
                self.controller.compute_orientation_error(
                    current_axis,
                    DESIRED_AXIS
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
            if (
                distance < POSITION_TOLERANCE
                and alignment_angle < ORIENTATION_TOLERANCE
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
            action = self.controller.compute_action(
                observation["agent_pos"][0],
                delta_q,
                max_joint_step=MAX_JOINT_STEP,
                gripper_target=gripper_target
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
        num_steps=20
    ):
        

        # Your existing gripper loop

        current_joints = observation["agent_pos"][0].copy()

        action = self.controller.compute_gripper_action(
            current_joints,
            gripper_target
        )

        for _ in range(num_steps):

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



sim = Simulator(capture_images=True)

try:

    collector = Collector(sim)
    # HOME -> READ
    obs, info = collector.initialize_episode()

        # HOME -> APPROACH
    obs = collector.execute_state(obs)

    # APPROACH -> OPEN
    obs = collector.execute_state(obs)

    # OPEN -> DESCEND
    obs = collector.execute_state(obs)


    # DESCEND -> CLOSE
    obs = collector.execute_state(obs)

    # CLOSE -> LIFT
    obs = collector.execute_state(obs)

    # LIFT -> TRANSFER
    obs = collector.execute_state(obs)


    # TRANSFER -> RELEASE
    obs = collector.execute_state(obs)


    # RELEASE -> RETURN_HOME
    obs = collector.execute_state(obs)

    # RETURN_HOME -> DONE
    obs = collector.execute_state(obs)



    print("Final state:", collector.state.name)
    print("Gripper target:", GRIPPER_CLOSED)
    print("Actual gripper:", obs["agent_pos"][0][5])
    print("Cube position:", sim.get_cube_poses()[0][0])

finally:
    sim.close()