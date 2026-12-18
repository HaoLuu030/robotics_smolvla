import numpy as np

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import (
    CUBE_X_RANGE,
    CUBE_Y_RANGE,
    CUBE_SIZE,
    CUBE_CLEARANCE,
    BOX_CENTER,
    BOX_RADIUS,
    HOME_EXCLUSION_CENTER,
    HOME_EXCLUSION_RADIUS
)


CUBE_RADIUS = CUBE_SIZE / np.sqrt(2)
CUBE_SPACING = 2 * CUBE_RADIUS + CUBE_CLEARANCE
SPAWN_DISTRIBUTIONS = ("normal", "uniform")
DEFAULT_SPAWN_DISTRIBUTION = "normal"


def has_cube_clearance(xy, placed_positions, *, box_center=BOX_CENTER):
    obstacles = (
        (np.asarray(box_center), BOX_RADIUS),
        #(np.asarray(HOME_EXCLUSION_CENTER), HOME_EXCLUSION_RADIUS),
    )
    return all(
        np.linalg.norm(xy - other) > CUBE_RADIUS + radius
        for other, radius in obstacles
    ) and all(
        np.linalg.norm(xy - other[:2]) > CUBE_SPACING
        for other in placed_positions
    )


def sample_cube_positions(seed, num_cubes=4, *, box_center=BOX_CENTER, x_range=CUBE_X_RANGE,
                          y_range=CUBE_Y_RANGE, distribution=DEFAULT_SPAWN_DISTRIBUTION,
                          reserved_positions=()):
    if distribution not in SPAWN_DISTRIBUTIONS:
        raise ValueError(f"Unknown spawn distribution: {distribution!r}")

    rng = np.random.default_rng(seed)
    lower = np.array([x_range[0], y_range[0]])
    upper = np.array([x_range[1], y_range[1]])
    center = (lower + upper) / 2
    sigma = (upper - lower) / 6

    # Retry the layout if an earlier cube leaves no room for a later one.
    for _ in range(10):
        positions = []
        for _ in range(num_cubes):
            for _ in range(100):
                if distribution == "normal":
                    xy = rng.normal(center, sigma)
                    if np.any((xy < lower) | (xy > upper)):
                        continue
                else:
                    xy = rng.uniform(lower, upper)
                if has_cube_clearance(xy, [*reserved_positions, *positions], box_center=box_center):
                    positions.append([xy[0], xy[1], CUBE_SIZE / 2])
                    break
            else:
                break
        else:
            return np.array(positions)

    raise ValueError(f"Could not place {num_cubes} cubes with the configured bounds and clearance.")



if __name__ == "__main__":

    positions_1 = sample_cube_positions(seed=42)
    positions_2 = sample_cube_positions(seed=42)
    positions_3 = sample_cube_positions(seed=43)

    print("Same seed:", np.array_equal(
        positions_1, positions_2
    ))

    print("Different seeds:", not np.array_equal(
        positions_1, positions_3
    ))
