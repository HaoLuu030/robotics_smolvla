import numpy as np

TARGET_CUBE_INDEX = 0
CUBE_NAMES = ("red", "green", "blue", "yellow")
ACTIVE_CUBE_INDICES = tuple(range(len(CUBE_NAMES)))
DEFAULT_TASK_NAME = "Pick up the selected cube and place it in the box."

HOME_JOINTS = np.array([
    1.10,    # Shoulder pan
    -98.0,   # Shoulder lift
    90.0,    # Elbow flex
    67.0,    # Wrist flex
    -1.62,   # Wrist roll
    0.0      # Gripper closed
], dtype=np.float32)

# Cube spawning boundaries (meters)
CUBE_X_RANGE = (0.17, 0.25)
CUBE_Y_RANGE = (-0.130, 0.130)

# Object geometry
CUBE_SIZE = 0.03
CUBE_CLEARANCE = 0.010
BOX_CENTER = (0.32, 0.125)
BOX_RADIUS = np.hypot(0.049, 0.049)

# Reserved robot clearance region
HOME_EXCLUSION_CENTER = (0.172, 0.0)
HOME_EXCLUSION_RADIUS = 0.05


# Gripper targets
GRIPPER_OPEN = 50.0
GRIPPER_CLOSED = 0.0

# IK parameters
TCP_OFFSET = (0.0, 0.015, 0.02)
DESIRED_AXIS = np.array([0., 0., 1.])

POSITION_TOLERANCE = 0.005
ORIENTATION_TOLERANCE = 10

IK_DAMPING = 0.02
ORIENTATION_WEIGHT = 0.1
MAX_JOINT_STEP = 0.75
MAX_IK_ITERATIONS = 300
TCP_VELOCITY_TOLERANCE = 0.01  # m/s
TCP_SETTLE_STEPS = 3

# Increase the arm's position-drive damping to reduce oscillation near waypoints.
ARM_JOINT_DAMPING_SCALE = 12.0
