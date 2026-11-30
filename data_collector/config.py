import numpy as np

HOME_JOINTS = np.array([
    1.10,    # Shoulder pan
    -98.0,   # Shoulder lift
    90.0,    # Elbow flex
    67.0,    # Wrist flex
    -1.62,   # Wrist roll
    0.0      # Gripper closed
], dtype=np.float32)

# Original spawning boundaries (meters)
CUBE_X_RANGE = (0.17, 0.29)
CUBE_Y_RANGE = (-0.14, 0.14)

# Object geometry
CUBE_SIZE = 0.03
BOX_CENTER = (0.22, 0.125)
BOX_RADIUS = np.hypot(0.049, 0.049)

# Reserved robot clearance region
HOME_EXCLUSION_CENTER = (0.172, 0.0)
HOME_EXCLUSION_RADIUS = 0.05


# Task parameters
TARGET_CUBE_INDEX = 0
ACTIVE_CUBE_INDICES = [0, 1, 2]

APPROACH_HEIGHT = 0.05
GRASP_HEIGHT = 0.01

# Gripper targets
GRIPPER_OPEN = 50.0
GRIPPER_CLOSED = 0.0

# IK parameters
DESIRED_AXIS = np.array([0., 0., 1.])

POSITION_TOLERANCE = 0.005
ORIENTATION_TOLERANCE = 10

IK_DAMPING = 0.01
ORIENTATION_WEIGHT = 0.1
MAX_JOINT_STEP = 0.5
MAX_IK_ITERATIONS = 300


LIFT_HEIGHT = 0.04
MIN_CUBE_LIFT = 0.03


