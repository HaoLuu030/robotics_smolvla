import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from config import HOME_JOINTS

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

    def initialize_environment(
            self,
            simulator_seed=42,
            randomizer_seed=42
    ):
        # reset environment
        observation, info = self.reset(seed=simulator_seed)
        # randomize cube position
        self.randomize_cube_poses(seed=randomizer_seed)
        # settle observation
        observation = self.settle(observation)

        return observation, info

    # robot methods
    def get_gripper_pose(self):
        from isaacsim.core.experimental.prims import XformPrim
        gripper = XformPrim(self.gripper_path)
        positions, orientations = gripper.get_world_poses()
        # print(positions[0].numpy())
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


    # Cube methods

    def get_cube_poses(self):
            from isaacsim.core.experimental.prims import RigidPrim
            cubes = RigidPrim(self.cube_paths)
            positions, orientations = cubes.get_world_poses()
            # return the positions and orientations of the 4 cubes
            return positions.numpy(), orientations.numpy()


    def set_cube_pose(self, cube_index, position, orientation=None):
        from isaacsim.core.experimental.prims import RigidPrim

        cubes = RigidPrim(self.cube_paths)

        cubes.set_world_poses(
            positions=position,
            orientations=orientation,
            indices=[cube_index]
        )


        cubes.set_velocities(
            linear_velocities=np.zeros((1, 3)),
            angular_velocities=np.zeros((1, 3)),
            indices=[cube_index]
        )

    def set_cube_poses(self, positions, orientations=None):
        from isaacsim.core.experimental.prims import RigidPrim

        cubes = RigidPrim(self.cube_paths)

        cubes.set_world_poses(
            positions=positions,
            orientations=orientations
        )

        cubes.set_velocities(
            linear_velocities=np.zeros((len(self.cube_paths), 3)),
            angular_velocities=np.zeros((len(self.cube_paths), 3))
        )

    def randomize_cube_poses(self, seed):
        from randomizer import sample_cube_positions

        positions = sample_cube_positions(
        seed=seed,
        num_cubes=len(self.cube_paths)
        )

        orientations = np.tile(
        [1., 0., 0., 0.],
        (len(self.cube_paths), 1)
        )

        self.set_cube_poses(positions, orientations)

        return positions

    def set_active_cubes(self, cube_indices: list[int]):

        from pxr import UsdGeom, UsdPhysics
        from isaacsim.core.experimental.utils.stage import get_current_stage

        # Validate indices
        if any(
            not isinstance(i, (int, np.integer))
            or i < 0
            or i >= len(self.cube_paths)
            for i in cube_indices
        ):
            raise IndexError("Invalid cube index")

        active_indices = set(cube_indices)

        stage = get_current_stage()
        world = self.env.envs[0]._world

        for i, path in enumerate(self.cube_paths):

            prim = stage.GetPrimAtPath(path)

            if not prim.IsValid():
                raise RuntimeError(f"Invalid cube: {path}")

            active = i in active_indices

            # Visibility
            UsdGeom.Imageable(prim).GetVisibilityAttr().Set(
                UsdGeom.Tokens.inherited
                if active else UsdGeom.Tokens.invisible
            )

            # Collision
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(
                active
            )

            # Freeze inactive cubes
            UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Set(
                not active
            )

        # Reset velocities of active cubes
        if active_indices:
            indices = sorted(active_indices)
            zeros = np.zeros((len(indices), 3))

            world.cubes.set_velocities(
                zeros,
                zeros,
                indices=indices
            )

        world.app.update()

        print(f"Active cubes: {sorted(active_indices)}")

    def settle (self, observation, num_steps=10):
        hold_action = observation['agent_pos'][0].copy()

        for _ in range(num_steps):

            observation, reward, terminated, truncated, info = self.step(
                hold_action
            )

            if terminated[0] or truncated[0]:
                raise RuntimeError("Episode ended during settling")

        return observation
    
    def close(self):
        self.env.close()


if __name__ == "__main__":

    sim = Simulator(capture_images=True)

    try:

        # ==================================================
        # 1. Initialize Simulator
        # ==================================================

        obs, info = sim.initialize_environment(
            simulator_seed=42,
            randomizer_seed=42
        )

        positions, orientations = sim.get_cube_poses()
        from config import TARGET_CUBE_INDEX

        sim.set_active_cube(TARGET_CUBE_INDEX)

        print("Cube positions:\n", positions)
        print("Cube orientations:\n", orientations)
        print("Joint positions:", obs["agent_pos"])


        # ==================================================
        # 2. Configure Viewport
        # ==================================================

        from isaacsim.core.utils.viewports import set_camera_view

        app = sim.env.envs[0]._world.app

        for _ in range(60):
            app.update()

        set_camera_view(
            eye=[0.568328, 0.493742, 0.605462],
            target=[0.074376, -0.000210, 0.111511],
            camera_prim_path="/OmniverseKit_Persp"
        )

        for _ in range(30):
            app.update()


        # ==================================================
        # 3. Randomize Environment
        # ==================================================

        randomizer_seed = 42

        expected_positions = sim.randomize_cube_poses(
            seed=randomizer_seed
        )

        print("\nRandomizer seed:", randomizer_seed)
        print("Expected cube positions:\n", expected_positions)


        # ==================================================
        # 4. Physics Settling
        # ==================================================

        obs = sim.settle(obs, num_steps=30)


        # ==================================================
        # 5. Verify Cube Stability
        # ==================================================

        actual_positions, orientations = sim.get_cube_poses()

        displacement = np.linalg.norm(
            actual_positions - expected_positions,
            axis=1
        )

        print("\nActual cube positions:\n", actual_positions)
        print("Cube orientations:\n", orientations)
        print("Cube displacement:", displacement)
        print("Stable:", np.all(displacement < 0.001))


        # ==================================================
        # 6. Keep Viewport Open (Optional)
        # ==================================================

        # while app.is_running():
        #     app.update()


    finally:
        sim.close()