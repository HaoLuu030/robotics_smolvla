from simulator import Simulator
from controller import Controller
from config import HOME_JOINTS
from enum import Enum, auto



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
    GRASP_HEIGHT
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

    def initialize_episode(
        self,
        simulator_seed=42,
        randomizer_seed=42
    ):

        observation, info = self.sim.initialize_environment(
            simulator_seed=simulator_seed,
            randomizer_seed=randomizer_seed
        )

        self.controller = Controller(
            joint_limits=self.sim.get_joint_limits()
        )

        self.ready_joints = observation["agent_pos"][0].copy()

        observation = self.move_to_joint_configuration(
            observation,
            self.home_joints
        )

        self.state = TaskState.HOME

        return observation, info

    def move_to_joint_configuration(
        self,
        observation,
        target_joints,
        duration=1.5
    ):

        current_joints = observation["agent_pos"][0].copy()

        trajectory = self.controller.generate_joint_trajectory(
            current_joints,
            target_joints,
            duration
        )

        for action in trajectory:

            observation, reward, terminated, truncated, info = (
                self.sim.step(action)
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

            observation, success = self.move_to_tcp_position(
                observation,
                target_position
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

        return observation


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
                self.sim.step(action)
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
        num_steps=30
    ):
        current_joints = observation["agent_pos"][0].copy()

        action = self.controller.compute_gripper_action(
            current_joints,
            gripper_target
        )

        for _ in range(num_steps):

            observation, reward, terminated, truncated, info = (
                self.sim.step(action)
            )

            if terminated[0] or truncated[0]:
                return observation, False

        return observation, True





sim = Simulator(capture_images=True)

try:

    collector = Collector(sim)

    obs, info = collector.initialize_episode()

        # HOME -> READY
    obs = collector.execute_state(obs)

        # READY -> APPROACH
    obs = collector.execute_state(obs)


    # APPROACH -> OPEN
    obs = collector.execute_state(obs)

    # OPEN -> DESCEND
    obs = collector.execute_state(obs)


    print("Final state:", collector.state.name)
    print("TCP position:", sim.get_tcp_pose()[0])
    print("Cube position:", sim.get_cube_poses()[0][0])

finally:
    sim.close()