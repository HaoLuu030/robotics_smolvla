import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .config import ARM_JOINT_DAMPING_SCALE, BOX_CENTER, HOME_JOINTS, TCP_OFFSET
else:
    from config import ARM_JOINT_DAMPING_SCALE, BOX_CENTER, HOME_JOINTS, TCP_OFFSET

# project path
PROJECT_ROOT= Path(__file__).resolve().parent.parent
# simulation path
SIM_ROOT= PROJECT_ROOT / 'so101-tabletop-isaac'
# insert the original simulation path
# to the system so it knows where to look for
# the make_env
sys.path.insert(0, str(SIM_ROOT))

import env
from env import (
    BOX_INNER_HALF, BOX_PARTS, CUBES, CUBE_SIZE, IN_BOX_MAX_HEIGHT,
    ROBOT_PATH, ROBOT_POSITION, TABLE_TOP,
)



# create an environment wrapper
# to avoid modifying the internal code
# of the original simulation

class _HomeResetEnv(env.SO101IsaacEnv):
    """Reset the tabletop without sampling temporary cube poses or joint noise."""

    def reset(self, **kwargs):
        gym.Env.reset(self)
        world = self._ensure_world()
        joints = world.to_ctrl(self.initial_joints)[None]
        world.arm.set_dof_positions(joints, dof_indices=world.dofs)
        world.arm.set_dof_position_targets(joints, dof_indices=world.dofs)
        world.arm.set_dof_velocities(np.zeros_like(joints), dof_indices=world.dofs)

        # The upstream sampler cannot place multiple cubes with zero position noise.
        # Reuse the world's separated startup poses until the scene spawns its active cubes.
        positions = np.asarray(world._cube_line())
        orientations = np.tile([1., 0., 0., 0.], (len(positions), 1))
        world.cubes.set_world_poses(positions, orientations)
        world.cubes.set_velocities(np.zeros_like(positions), np.zeros_like(positions))
        world.sim.step(steps=1, update_fabric=True)
        world._render()
        self._steps = 0
        return self._obs(world), {"is_success": False}


class Simulator:
    robot_base_xy = np.asarray(ROBOT_POSITION[:2])
    table_height = TABLE_TOP[0][2] + TABLE_TOP[1][2]
    tray_rim_height = max(center[2] + half[2] for center, half in BOX_PARTS)
    tray_floor_height = BOX_PARTS[0][0][2] + BOX_PARTS[0][1][2]
    tray_inner_half = BOX_INNER_HALF
    tray_outer_half_xy = np.max([
        np.abs(center[:2]) + half[:2] for center, half in BOX_PARTS
    ], axis=0)
    cube_bounding_radius = np.sqrt(3) * CUBE_SIZE / 2

    def __init__(self, capture_images=True, *, box_center=BOX_CENTER):
        # create one environment 'shell'
        self.box_center = tuple(box_center)
        env.BOX_CENTER = self.box_center
        self.env = gym.vector.SyncVectorEnv([
            lambda: _HomeResetEnv(initial_joints=HOME_JOINTS, randomize={})
        ])
        # instantiate the paths for cubes and gripper
        # to ge their positions later
        self.cube_paths = [f"/World/{key}" for key in CUBES]
        self.gripper_path = f"{ROBOT_PATH}/gripper"
        # for tcp (tool connecting point)
        self.gripper_frame_path = f"{self.gripper_path}/gripperframe"
        self.tcp_offset = np.array(TCP_OFFSET)
        # define capture_images attribute
        self.capture_images = capture_images
        world = self.env.envs[0]._ensure_world()
        arm_dofs = world.dofs[:5]
        _, dampings = world.arm.get_dof_gains(dof_indices=arm_dofs)
        world.arm.set_dof_gains(
            dampings=dampings.numpy() * ARM_JOINT_DAMPING_SCALE,
            dof_indices=arm_dofs,
        )

    
    def reset(self):
        observation, info = self.env.reset()

        if not self.capture_images:
            observation = {"agent_pos": observation["agent_pos"]}

        return observation, info

    def reset_without_cubes(self):
        self.env.envs[0]._ensure_world()
        # The upstream reset writes velocities to all cubes, so leave them dynamic.
        self.set_active_cubes([], freeze_inactive=False)
        return self.reset()

    def robot_overlap_at_spawn(self, position):
        from carb import Float3, Float4
        from omni.physx import get_physx_scene_query_interface

        robot_hit = None

        def report_hit(hit):
            nonlocal robot_hit
            for path in (hit.rigid_body, hit.collision):
                if path == ROBOT_PATH or path.startswith(f"{ROBOT_PATH}/"):
                    robot_hit = path
                    return False
            return True

        get_physx_scene_query_interface().overlap_box(
            Float3(*([CUBE_SIZE / 2] * 3)), Float3(*position),
            Float4(0.0, 0.0, 0.0, 1.0), report_hit,
        )
        return robot_hit

    def spawn_cubes(self, cube_positions):
        indices = list(cube_positions)
        self.set_cube_poses(
            np.asarray(list(cube_positions.values())),
            np.tile([1., 0., 0., 0.], (len(indices), 1)),
            cube_indices=indices,
        )
        self.set_active_cubes(indices)
    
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
            randomizer_seed=42,
            *,
            cube_positions=None
    ):
        # reset environment
        observation, info = self.reset()
        if cube_positions is None:
            self.randomize_cube_poses(seed=randomizer_seed)
        else:
            indices = list(cube_positions)
            self.set_active_cubes(indices)
            self.set_cube_poses(
                np.asarray(list(cube_positions.values())),
                np.tile([1., 0., 0., 0.], (len(indices), 1)),
                cube_indices=indices
            )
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

    def get_gripper_bottom_height(self):
        from pxr import Usd, UsdGeom
        from isaacsim.core.experimental.utils.stage import get_current_stage

        stage = get_current_stage()
        bounds = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        )
        return min(
            bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox().GetMin()[2]
            for path in (self.gripper_path, f"{ROBOT_PATH}/moving_jaw_so101_v1")
        )
    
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

    def cube_is_in_box(self, cube_index):
        positions, _ = self.get_cube_poses()
        cube = positions[cube_index]
        return bool(
            np.all(np.abs(cube[:2] - self.box_center) < BOX_INNER_HALF)
            and 0 <= cube[2] < IN_BOX_MAX_HEIGHT
        )

    def get_cube_poses(self):
            from isaacsim.core.experimental.prims import RigidPrim
            cubes = RigidPrim(self.cube_paths)
            positions, orientations = cubes.get_world_poses()
            # return the positions and orientations of the 4 cubes
            return positions.numpy(), orientations.numpy()

    def get_cube_table_clearance(self, cube_index):
        positions, orientations = self.get_cube_poses()
        rotation = Rotation.from_quat(orientations[cube_index], scalar_first=True)
        # The lowest corner depends on the cube's orientation during the grasp.
        vertical_half_extent = (CUBE_SIZE / 2) * np.abs(rotation.as_matrix()[2]).sum()
        return float(positions[cube_index, 2] - vertical_half_extent - self.table_height)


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

    def set_cube_poses(self, positions, orientations=None, *, cube_indices=None):
        from isaacsim.core.experimental.prims import RigidPrim

        cubes = RigidPrim(self.cube_paths)

        cubes.set_world_poses(
            positions=positions,
            orientations=orientations,
            indices=cube_indices
        )

        cubes.set_velocities(
            linear_velocities=np.zeros((len(positions), 3)),
            angular_velocities=np.zeros((len(positions), 3)),
            indices=cube_indices
        )

    def randomize_cube_poses(self, seed):
        if __package__:
            from .randomizer import sample_cube_positions
        else:
            from randomizer import sample_cube_positions

        positions = sample_cube_positions(
            seed=seed,
            num_cubes=len(self.cube_paths),
            box_center=self.box_center,
        )

        orientations = np.tile(
        [1., 0., 0., 0.],
        (len(self.cube_paths), 1)
        )

        self.set_cube_poses(positions, orientations)

        return positions

    def set_active_cubes(self, cube_indices: list[int], *, freeze_inactive=True):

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
                freeze_inactive and not active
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

    def settle(self, observation, num_steps=10, *, hold_action=None):
        if hold_action is None:
            hold_action = observation["agent_pos"][0].copy()

        for _ in range(num_steps):

            observation, reward, terminated, truncated, info = self.step(
                hold_action
            )

            if terminated[0] or truncated[0]:
                raise RuntimeError("Episode ended during settling")

        return observation

    # Camera method:

    def get_camera_images(self):

        world = self.env.envs[0]._world

        images = {}

        for name, sensor in world.cameras.items():

            rgb_data, metadata = sensor.get_data("rgb")

            if rgb_data is None:
                raise RuntimeError(f"No image received from {name} camera")

            images[name] = rgb_data.numpy()

        return images
    
    def close(self):
        self.env.close()


if __name__ == "__main__":

    sim = Simulator(capture_images=True)

    try:

        # ==================================================
        # 1. Initialize Simulator
        # ==================================================

        obs, info = sim.initialize_environment(
            randomizer_seed=42
        )

         # ==================================================
        # 2. Test camera
        # ==================================================

        images = sim.get_camera_images()

        for name, image in images.items():
            print(f"{name}:")
            print("Shape:", image.shape)
            print("Data type:", image.dtype)
        

    


        # ==================================================
        # 6. Keep Viewport Open (Optional)
        # ==================================================

        # while app.is_running():
        #     app.update()


    finally:
        sim.close()
