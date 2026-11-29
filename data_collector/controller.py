import numpy as np


class Controller:
    def __init__(self, joint_limits, control_frequency=30):
        self.control_frequency = control_frequency

        self.joint_lower_limits, self.joint_upper_limits = joint_limits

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

    # give the joint rotation that robot joints
    # must rotate to get to the target
    def compute_ik_delta(self, tcp_jacobian, position_error, damping=0.02):
        J = tcp_jacobian[:3, :]

        delta_q = J.T @ np.linalg.solve(
            J @ J.T + damping ** 2 * np.eye(3),
            position_error
        )

        delta_q_deg = np.rad2deg(delta_q)

        return delta_q

    def compute_ik_action(self, current_joints, tcp_jacobian,
                          position_error, max_joint_step=0.5):
        delta_q = self.compute_ik_delta(
            tcp_jacobian,
            position_error
        )

        delta_q_deg = np.rad2deg(
            delta_q
        )

        # limit joint movement per control step
        delta_q_deg = np.clip(
            delta_q_deg,
            -max_joint_step,
            max_joint_step
        )

        action = current_joints.copy()

        action[:5] = self.clip_joint_targets(
            current_joints[:5] + delta_q_deg
        )

        return action
    
    # make the controller respect
    # the physical limits of the robot
    def clip_joint_targets(self, joint_targets):
        return np.clip(
            joint_targets,
            self.joint_lower_limits,
            self.joint_upper_limits
        )

        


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