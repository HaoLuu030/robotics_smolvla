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