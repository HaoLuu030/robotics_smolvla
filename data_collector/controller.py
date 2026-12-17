import numpy as np


def quintic_progress(u):
    return u**3 * (10 + u * (-15 + 6 * u))


class Controller:
    def __init__(self, joint_limits, control_frequency=60):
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
            alpha = quintic_progress((i + 1) / num_steps)

            action = initial + alpha * (target - initial)

            trajectory.append(action)

        return np.array(trajectory)

    # give the joint rotation that robot joints
    # must rotate to get to the target
    def compute_ik_delta(self, tcp_jacobian, position_error, damping=0.02):
        J_linear = tcp_jacobian[:3, :]

        return self.solve_dls(
            J_linear,
            position_error,
            damping
        )

    def compute_action(self, current_joints, delta_q,
                          max_joint_step=0.5, gripper_target=None):
        delta_q_deg = np.rad2deg(delta_q)


        delta_q_deg = np.clip(
            delta_q_deg,
            -max_joint_step,
            max_joint_step
        )

        action = current_joints.copy()

        action[:5] = self.clip_joint_targets(
            current_joints[:5] + delta_q_deg
        )

        if gripper_target is not None:
            action = self.compute_gripper_action(
                action,
                gripper_target
            )

        return action



    def solve_dls(self, J, error, damping=0.02):
        return J.T @ np.linalg.solve(
                J @ J.T + damping ** 2 * np.eye(J.shape[0]),
                error
            )

    def compute_orientation_error(self, current_axis, desired_axis):
        return np.cross(current_axis, desired_axis)

    def compute_orientation_jacobian(self, tcp_jacobian, current_axis):
        J_angular = tcp_jacobian[3:, :]

        projection = np.eye(3) - np.outer(
            current_axis, current_axis
        )

        return projection @ J_angular

    def compute_pose_ik_delta(
            self,
            tcp_jacobian,
            position_error,
            orientation_error,
            current_axis,
            damping=0.02,
            orientation_weight=0.1
    ):
        J_linear = tcp_jacobian[:3, :]

        J_orientation = self.compute_orientation_jacobian(
            tcp_jacobian,
            current_axis
        )

        J = np.vstack((
            J_linear,
            orientation_weight * J_orientation
        ))

        error = np.concatenate(
            (
                position_error,
                orientation_weight * orientation_error
            )
        )

        return self.solve_dls(J, error, damping)

    # make the controller respect
    # the physical limits of the robot
    def clip_joint_targets(self, joint_targets):
        return np.clip(
            joint_targets,
            self.joint_lower_limits,
            self.joint_upper_limits
        )

    def compute_gripper_action(
            self,
            current_joints,
            gripper_target
    ):
        action = current_joints.copy()

        action[5] = np.clip(gripper_target, 0.0, 100.0)

        return action 

        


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
