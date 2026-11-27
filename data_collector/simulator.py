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
    def __init__(self):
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
    
    def reset(self, seed=None):
        observation, info = self.env.reset(seed=seed)
        return observation, info
    
    def step(self, action):
        action = np.asarray(
            action,
            dtype=np.float32
        ).reshape(1, 6)

        return self.env.step(action)
    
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
        # return only one item because there is only one gripper
        return positions[0].numpy(), orientations[0].numpy()
    
    def get_tcp_pose(self):
        from isaacsim.core.experimental.prims import XformPrim
        frame = XformPrim(self.gripper_frame_path)
        positions, orientations = frame.get_world_poses()
        position = positions.numpy()[0]
        orientation = orientations.numpy()[0]
        rotation = Rotation.from_quat(orientation[[1, 2, 3, 0]])
        # tcp_world = pframe + rframe * ptcp
        tcp_position = position + rotation.apply(self.tcp_offset)
        return tcp_position, orientation
    
    def close(self):
        self.env.close()


if __name__ == "__main__":
    sim = Simulator()
    # print(type(CUBES))
    # print(CUBES)
    # print(ROBOT_PATH)
    try:
        obs, info = sim.reset(seed=42)
        # from isaacsim.core.experimental.utils.stage import get_current_stage
        # stage = get_current_stage()
        # -------------------initial check start-------------------------------
        # print('Simulation initalized!')
        # print("Observation key:", obs.keys())
        # print("Action space:", sim.env.action_space)
        # print("Joint position:", obs["agent_pos"])
        # -------------------initial check end----------------------------------------

        initial_joints = obs['agent_pos'][0].copy()

        target_joints = initial_joints.copy()
        target_joints[0] += 60
        num_steps = 360

        for i in range(360):
            alpha = (i + 1) / num_steps
            # LERP
            action = initial_joints + alpha * (target_joints - initial_joints)

            obs, rewards, terminated, truncated, info = sim.step(action)

            if i % 10 == 0 or i == num_steps - 1:
                print("Target:", action[0])
                print("Actual:", obs["agent_pos"][0][0])

            if terminated[0] or truncated[0]:
                break

        if not (terminated[0] or truncated[0]):
            for i in range(60):
                        obs, reward, terminated, truncated, info = sim.step(target_joints)
            
                        actual = obs["agent_pos"][0][0]
                        error = target_joints[0] - actual
            
                        if i % 10 == 0 or i == 59:
                            print(f"Step {i+1}: Position={actual:.3f}, Error={error:.3f}")
            
                        if terminated[0] or truncated[0]:
                            break

        app = sim.env.envs[0]._world.app
        while app.is_running():
            app.update()

    finally:
        sim.env.close()