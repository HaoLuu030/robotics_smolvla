"""Settings for the pick-and-place task."""

TARGET_CUBE_INDEX = 0
CUBE_NAMES = ("red", "green", "blue", "yellow")
ACTIVE_CUBE_INDICES = tuple(range(len(CUBE_NAMES)))

APPROACH_HEIGHT = 0.07
GRASP_HEIGHT = 0.01

TCP_VELOCITY_TOLERANCE = 0.01  # m/s
TCP_SETTLE_STEPS = 3

# Horizontal distance from the robot base to the gripper at grasp time.
LIFT_RETRACTION_START_RADIUS = 0.18
LIFT_RETRACTION_FULL_RADIUS = 0.26
MAX_LIFT_RETRACTION = 0.04
LIFT_CLEARANCE_TARGET = 0.05
MIN_CUBE_TABLE_CLEARANCE = 0.04

TRAY_RIM_CLEARANCE = 0.006
TRAY_TRANSFER_MARGIN = 0.015  # Extra clearance to absorb tracking error during transfer.
RELEASE_CUBE_CLEARANCE = 0.005  # Gap above the tray floor before opening.
