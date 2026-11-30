import numpy as np

HOME_JOINTS = np.array([
    1.10,    # Shoulder pan
    -98.0,   # Shoulder lift
    90.0,    # Elbow flex
    67.0,    # Wrist flex
    -1.62,   # Wrist roll
    0.0      # Gripper closed
], dtype=np.float32)