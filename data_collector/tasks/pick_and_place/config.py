"""Settings for the pick-and-place task."""

TARGET_CUBE_INDEX = 0
CUBE_NAMES = ("red", "green", "blue", "yellow")
ACTIVE_CUBE_INDICES = tuple(range(len(CUBE_NAMES)))

APPROACH_HEIGHT = 0.06
GRASP_HEIGHT = 0.01

LIFT_HEIGHT = 0.06
MIN_CUBE_LIFT = 0.04
