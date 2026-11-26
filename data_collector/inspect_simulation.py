from simulator import Simulator

sim = Simulator()

try:
    obs, info = sim.reset(seed=42)

    # print("Action space:")
    # print(sim.env.action_space)

    # print("\nObservation space:")
    # print(sim.env.observation_space)

    # print("\nJoint positions:")
    # print(obs['agent_pos'])

    # print("\nJoint position shape:")
    # print(obs['agent_pos'].shape)

    # print('\nReset info:')
    # print(info)

    # --------------------------------------

    # get the cube and gripper position
    # inspect sim.env

    # env = sim.env.envs[0]
    # world = env._world
    # print('world type:')
    # print(type(world))

    # print("\world attributes")
    # print(vars(world).keys())

    # ------------------------------------
    # get gripper position
    world = sim.env.envs[0]._world
    # arm = world.arm
    
    # print("arm type:", type(arm))

    # print("\navailable link-related methods:")
    # for name in dir(arm):
    #     if "link" in name.lower():
    #         print(name)

    # print("Arm links:", arm.link_names)
    # print("Link paths:", arm.link_paths)

    from isaacsim.core.experimental.prims import XformPrim
    gripper = XformPrim("/World/so101/gripper")

    positions, orientations = gripper.get_world_poses()

    print("Gripper position:", positions.numpy())
    print("Gripper orientation:", orientations.numpy())

finally:
    sim.close()