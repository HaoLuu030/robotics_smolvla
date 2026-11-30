import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

# project path
PROJECT_ROOT= Path(__file__).resolve().parent.parent
# simulation path
SIM_ROOT= PROJECT_ROOT / 'so101-tabletop-isaac'
# insert the original simulation path
# to the system so it knows where to look for
# the make_env
sys.path.insert(0, str(SIM_ROOT))

from env import make_env, CUBES, ROBOT_PATH



# create an environment wrapper
# to avoid modifying the internal code
# of the original simulation

class Simulator:
    def __init__(self, capture_images=True):
        # create one environment 'shell'
        environments = make_env(
            n_envs=1,
            use_async_envs=False
        )
        # put things specifica from so101 env to the 'shell' 
        self.env=environments['so101_tabletop'][0]
        # instantiate the paths for cubes and gripper
        # to ge their positions later
        self.cube_paths = [f"/World/{key}" for key in CUBES]
        self.gripper_path = f"{ROBOT_PATH}/gripper"
        # for tcp (tool connecting point)
        self.gripper_frame_path = f"{self.gripper_path}/gripperframe"
        self.tcp_offset = np.array([0, 0.015, 0.02])
        # define capture_images attribute
        self.capture_images = capture_images

    
    def reset(self, seed=None):
        observation, info = self.env.reset(seed=seed)

        if not self.capture_images:
            observation = {"agent_pos": observation["agent_pos"]}

        return observation, info
    
    def step(self, action):
        action = np.asarray(
            action,
            dtype=np.float32
        ).reshape(1, 6)

        if self.capture_images:
            return self.env.step(action)

        world = self.env.envs[0]._world
        original_render = world._render

        def sync_only():
            world.physx.update_transformations(False, True, True, False)

        world._render = sync_only

        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        finally:
            world._render = original_render

        # Exclude stale camera images
        obs = {"agent_pos": obs["agent_pos"]}


        return obs, reward, terminated, truncated, info
    
    def get_cube_poses(self):
        from isaacsim.core.experimental.prims import RigidPrim
        cubes = RigidPrim(self.cube_paths)
        positions, orientations = cubes.get_world_poses()
        # return the positions and orientations of the 4 cubes
        return positions.numpy(), orientations.numpy()
    
    def get_gripper_pose(self):
        from isaacsim.core.experimental.prims import XformPrim
        gripper = XformPrim(self.gripper_path)
        positions, orientations = gripper.get_world_poses()
        print(positions[0].numpy())
        # return only one item because there is only one gripper
        return positions[0].numpy(), orientations[0].numpy()
    
    def get_tcp_pose(self):
        # the tcp was calculated in reference to
        # a frame that is in the fixed jaw of the robot
        from isaacsim.core.experimental.prims import XformPrim
        tcp_ref_frame = XformPrim(self.gripper_frame_path)
        tcp_ref_frame_positions, tcp_ref_frame_orientations = tcp_ref_frame.get_world_poses()
        tcp_ref_frame_position = tcp_ref_frame_positions.numpy()[0]
        tcp_ref_frame_orientation = tcp_ref_frame_orientations.numpy()[0]
        tcp_ref_frame_rotation = Rotation.from_quat(tcp_ref_frame_orientation[[1, 2, 3, 0]])
        # tcp_world = pframe + rframe * ptcp
        tcp_position = tcp_ref_frame_position + tcp_ref_frame_rotation.apply(self.tcp_offset)
        return tcp_position, tcp_ref_frame_orientation

    def get_tcp_jacobian(self):
        # get access to the world
        world = self.env.envs[0]._world
        # get the index of the gripper
        link_index = world.arm.link_names.index("gripper")
        # get the jacobian matrix of the gripper
        jacobian = world.arm.get_jacobian_matrices().numpy()[0, link_index - 1]

        # Retrieve local COM position

        positions, _ = world.arm.get_link_coms(
            link_indices=[link_index]
        )

        com_local = positions.numpy()[0, 0]

        # Calculate world COM position
        # transfom the COM from the local gripper frame to the world frame
        gripper_position, gripper_orientation = self.get_gripper_pose()

        gripper_rotation = Rotation.from_quat(gripper_orientation[[1, 2, 3,     0]])

        com_world = gripper_position + gripper_rotation.apply(com_local)

        # Calculate COM-to-TCP offset
        tcp_position, _ = self.get_tcp_pose()
        r = tcp_position - com_world

        # Transform Jacobian
        J_linear = jacobian[:3, :5]
        J_angular = jacobian[3:, :5]

        J_tcp_linear = J_linear + np.cross(J_angular.T, r).T

        return np.vstack((J_tcp_linear, J_angular))


    def get_joint_limits(self):

            
            world = self.env.envs[0]._world
    
            lower = np.rad2deg(world.lo[:5])
            upper = np.rad2deg(world.hi[:5])
    
            return lower, upper

    
    def close(self):
        self.env.close()


if __name__ == "__main__":
    sim = Simulator(capture_images=True)
    try:
        obs, info = sim.reset(seed=42)

        from isaacsim.core.utils.viewports import set_camera_view
        app = sim.env.envs[0]._world.app

        # Allow the viewport to initialize
        for _ in range(60):
            app.update()

        # Set our preferred camera position
        set_camera_view(
            eye=[0.568328, 0.493742, 0.605462],
            target=[0.074376, -0.000210, 0.111511],
           camera_prim_path="/OmniverseKit_Persp"
        )

        # Allow the viewport to update
        for _ in range(30):
            app.update()

        # -------------------initial check start-------------------------------
        print('Simulation initalized!')
        print("Observation key:", obs.keys())
        print("Action space:", sim.env.action_space)
        print("Joint position:", obs["agent_pos"])
        # -------------------initial check end----------------------------------------
        
        
        #  Control loop start
        from controller import Controller

        controller = Controller(
            joint_limits = sim.get_joint_limits()
        )
#         cube_positions, _ = sim.get_cube_poses()

#         approach_position = cube_positions[0] + np.array(
#             [0., 0., 0.05]
#         )
#         tolerance = 0.001
#         orientation_tolerance = 2.0
#         max_iterations = 300

#         grasp_position = cube_positions[0] + np.array(
#     [0., 0., 0.01]
# )

#         target_position = approach_position.copy()

#         stage = "approach"

#         desired_axis = np.array([0., 0., 1.])

#         for i in range(max_iterations):

#             tcp_position, tcp_orientation = sim.get_tcp_pose()

#             rotation = Rotation.from_quat(
#                 tcp_orientation[[1, 2, 3, 0]]
#             )

#             current_axis = rotation.apply([0., 1., 0.])

#             position_error = target_position - tcp_position

#             orientation_error = controller.compute_orientation_error(
#                 current_axis,
#                 desired_axis
#             )

#             distance = np.linalg.norm(position_error)

#             alignment_angle = np.rad2deg(
#                 np.arccos(
#                     np.clip(np.dot(current_axis, desired_axis), -1., 1.)
#                 )
#             )

#             if i % 10 == 0:
#                 print(
#                     f"Step {i}: "
#                     f"Position error={distance:.6f} m, "
#                     f"Orientation error={alignment_angle:.2f} deg"
#                 )

#             if (
#                 distance < tolerance
#                 and alignment_angle < orientation_tolerance
#             ):
#                 if stage == "approach":
#                     print("approach position reached!")
#                     target_position = grasp_position.copy()
#                     stage="desend"
#                     continue
#                 print("Target pose reached!")
#                 break

#             current_joints = obs["agent_pos"][0].copy()

#             J_tcp = sim.get_tcp_jacobian()

#             delta_q = controller.compute_pose_ik_delta(
#                 J_tcp,
#                 position_error,
#                 orientation_error,
#                 current_axis
#             )

#             action = controller.compute_action(
#                 current_joints,
#                 delta_q,
#                 gripper_target=100
#             )

#             if i == 150:
#                 print("Current joints:", current_joints[:5])
#                 print("Lower limits:", controller.joint_lower_limits)
#                 print("Upper limits:", controller.joint_upper_limits)
#                 print("Requested delta:", np.rad2deg(delta_q))
#                 print("Commanded joints:", action[:5])

#             obs, reward, terminated, truncated, info = sim.step(action)

#             if terminated[0] or truncated[0]:
#                 break
        # control loop end


        ready_joints = obs['agent_pos'][0].copy()

        home_joints = ready_joints.copy()

        home_joints[2] = 90
        home_joints[1] = -98
        home_joints[3] = 67

        trajectory = controller.generate_joint_trajectory(
            ready_joints,
            home_joints,
            duration=3.0
        )

        for action in trajectory:
            obs, reward, terminated, truncated, info = sim.step(action)

            if terminated[0] or truncated[0]:
                break

        print("Ready joints:", ready_joints)
        print("Target home joints:", home_joints)
        print("Actual joints:", obs["agent_pos"][0])

        # # Keep the Isaac Sim window open
        app = sim.env.envs[0]._world.app

        while app.is_running():
            app.update()

       

    finally:
        sim.close()