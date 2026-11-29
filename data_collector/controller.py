import numpy as np


class Controller:
    def __init__(self, control_frequency=30):
        self.control_frequency = control_frequency

    def generate_joint_trajectory(self, initial, target, duration):
        # Specify trajectory duration in seconds instead of a fixed number
        # of steps so that movement duration remains consistent when the
        # control frequency changes.
        # The controller's frequency must match the simulator's frequency.
        num_steps = max(1, int(duration * self.control_frequency))

        trajectory = []

        for i in range(num_steps):
            alpha = (i + 1) / num_steps

            action = initial + alpha * (target - initial)

            trajectory.append(action)

        return np.array(trajectory)

    def compute_ik_delta(self, tcp_jacobian, position_error, damping=0.02):
        J = tcp_jacobian[:3, :]

        delta_q = J.T @ np.linalg.solve(
            J @ J.T + damping ** 2 * np.eye(3),
            position_error
        )

        return delta_q


# print("Hello")
if __name__ == '__main__':
    controller = Controller()

    initial = np.zeros(6)

    target = initial.copy()

    target[0] += 60


    trajectory = controller.generate_joint_trajectory(initial, target, duration=12)


    print(trajectory.shape)
    print(trajectory[0])
    print(trajectory[-1])