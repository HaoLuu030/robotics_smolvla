import numpy as np

from config import (
    CUBE_X_RANGE,
    CUBE_Y_RANGE,
    CUBE_SIZE,
    BOX_CENTER,
    BOX_RADIUS,
    HOME_EXCLUSION_CENTER,
    HOME_EXCLUSION_RADIUS
)


def sample_cube_positions(seed, num_cubes=4):

    rng = np.random.default_rng(seed)

    cube_radius = CUBE_SIZE / np.sqrt(2)

    placed = [
        (np.asarray(BOX_CENTER), BOX_RADIUS),
        (np.asarray(HOME_EXCLUSION_CENTER), HOME_EXCLUSION_RADIUS)
    ]

    positions = []

    for i in range(num_cubes):

        for _ in range(100):

            xy = np.array([
                rng.uniform(*CUBE_X_RANGE),
                rng.uniform(*CUBE_Y_RANGE)
            ])

            if all(
                np.linalg.norm(xy - other) > cube_radius + radius
                for other, radius in placed
            ):
                break

        else:
            raise ValueError(f"Could not place cube {i}")

        placed.append((xy, cube_radius))

        positions.append([
            xy[0],
            xy[1],
            CUBE_SIZE / 2
        ])

    return np.array(positions)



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