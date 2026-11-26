import sys
from pathlib import Path
import numpy as np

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
    
    def close(self):
        self.env.close()


if __name__ == "__main__":
    sim = Simulator()
    # print(type(CUBES))
    # print(CUBES)
    # print(ROBOT_PATH)
    try:
        obs, info = sim.reset(seed=42)
        from isaacsim.core.experimental.utils.stage import get_current_stage
        stage = get_current_stage()
               # -------------------initial check start-------------------------------
        # print('Simulation initalized!')
        # print("Observation key:", obs.keys())
        # print("Action space:", sim.env.action_space)
        # print("Joint position:", obs["agent_pos"])
        # -------------------initial check end----------------------------------------

        # -------------------check cube position start--------------------------
        # positions, orientations = sim.get_cube_poses()

        # print("Cube position:")
        # print(type(positions))
        # print(positions)

        # print("Cube orientation:")
        # print(type(orientations))
        # print(orientations)
        # -------------------check cube position end----------------------------

        # -------------------check gripper position start----------------------------
        # positions, orientations = sim.get_gripper_poses()
        # print("griper positions:")
        # print(positions)
        # print("griper orientations")
        # print(orientaions)
        #-------------------check gripper position end---------------------------- 
        
        # -------------------check cube paths valid start-----------------------
        # from isaacsim.core.experimental.utils.stage import get_current_stage
        # stage = get_current_stage()

        # for path in sim.cube_paths:
        #     print(path, stage.GetPrimAtPath(path).IsValid())
        # -------------------check cube paths valid end-------------------------

        # check cube reference using RigidPrim start
        # from isaacsim.core.experimental.prims import RigidPrim

        # cubes = RigidPrim(sim.cube_paths)

        # print("Cube paths:")
        # print(cubes.paths)

        # check cube reference using RigidPrim end

        # check cube position retrieval start
        # positions = cubes.get_world_poses()[0].numpy()
        # print("Cube positions:", positions)
        # print("Shape:", positions.shape)

        # print(np.allclose(positions, sim.get_cube_positions()))

        # check cube position retrieval end

        #------------- check gripper grab point (tool center point aka tcp) ----------
        # arm = sim.env.envs[0]._world.arm

        # for name, path in zip(arm.link_names, arm.link_paths[0]):
        #     print(name, path)   
        #------------- check gripper grab point (tool center point aka tcp) ---------- 

        # check for exsting tcp start
        # from isaacsim.core.experimental.utils.stage import get_current_stage

        # stage = get_current_stage()

        # for prim in stage.Traverse():
        #     path = str(prim.GetPath())

        # if path.startswith("/World/so101"):
        #     if any(key in path.lower() for key in ["tcp", "grasp", "tool"]):
        #         print(path)
        # check for exsting tcp end

        # check fixed jaw moving jaw start
        # from isaacsim.core.experimental.utils.stage import get_current_stage

        # stage = get_current_stage()

        # for prim in stage.Traverse():
        #     path = str(prim.GetPath())

        #     if path.startswith((
        #         "/World/so101/gripper/",
        #         "/World/so101/moving_jaw_so101_v1/"
        #     )):
        #         print(prim.GetTypeName(), path)

        # from isaacsim.core.experimental.prims import XformPrim

        # frame = XformPrim("/World/so101/gripper/gripperframe")
        # positions, orientations = frame.get_world_poses()

        # print("Frame position:", positions.numpy())
        # print("Frame orientation:", orientations.numpy())

        # position, orientation = sim.get_gripper_pose()

        # print("Gripper position:", position)
        # print("Gripper orientation:", orientation)
        # check fixed jaw moving jaw end (observe that gripperframe might be the tcp)


        # visually verify the tcp
        from pxr import UsdGeom, Gf
        marker = UsdGeom.Sphere.Define(
            stage,
            "/World/so101/gripper/gripperframe/tcp_debug"
        )

        marker.CreateRadiusAttr(0.003)
        marker.CreateDisplayColorAttr([Gf.Vec3f(1, 0, 1)])

        app = sim.env.envs[0]._world.app
        while app.is_running():
            app.update()
    finally:
        sim.env.close()