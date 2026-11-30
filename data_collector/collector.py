from simulator import Simulator
from controller import Controller
from config import HOME_JOINTS
from enum import Enum, auto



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
        duration=3.0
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
        if self.state == TaskState.HOME:

            observation = self.move_to_joint_configuration(
                observation,
                self.ready_joints
            )

            self.transition_to(TaskState.READY)


            return observation





if __name__ == "__main__":

    sim = Simulator(capture_images=True)

    try:

        collector = Collector(sim)


    finally:
        sim.close()