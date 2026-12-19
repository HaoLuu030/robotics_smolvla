"""Load cube placements for the pick-and-place task."""

import json
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from .config import BOX_CENTER, CUBE_SIZE, CUBE_X_RANGE, CUBE_Y_RANGE, TCP_OFFSET
from .randomizer import DEFAULT_SPAWN_DISTRIBUTION, has_cube_clearance, sample_cube_positions
from .config import ACTIVE_CUBE_INDICES, CUBE_NAMES, TARGET_CUBE_INDEX


def parse_range(values, axis):
    if (not isinstance(values, list) or len(values) != 2
            or any(type(value) not in (int, float) or not isfinite(value) for value in values)
            or values[0] >= values[1]):
        raise ValueError(f"Spawn {axis} range needs two finite coordinates with min < max.")
    return tuple(values)


@dataclass(frozen=True)
class CubeScene:
    active_indices: tuple[int, ...] = ACTIVE_CUBE_INDICES
    target_index: int = TARGET_CUBE_INDEX
    seed: int = 42
    fixed_positions: tuple[tuple[float, float, float], ...] | None = None
    tray_center: tuple[float, float] = BOX_CENTER
    x_range: tuple[float, float] = CUBE_X_RANGE
    y_range: tuple[float, float] = CUBE_Y_RANGE
    target_position: tuple[float, float, float] | None = None
    tcp_offset: tuple[float, float, float] = TCP_OFFSET

    target_cell_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None

    def with_target_cell(self, grid_path, row, column):
        with grid_path.open(encoding="utf-8") as stream:
            grid = json.load(stream)
        cell = next((cell for cell in grid["cells"]
                     if cell["row"] == row and cell["column"] == column), None)
        if cell is None:
            raise ValueError(f"Grid has no cell at row {row}, column {column}.")
        x_range = parse_range(cell["x_range"], "X")
        y_range = parse_range(cell["y_range"], "Y")
        if not (self.x_range[0] <= x_range[0] < x_range[1] <= self.x_range[1]
                and self.y_range[0] <= y_range[0] < y_range[1] <= self.y_range[1]):
            raise ValueError("Selected cell is outside the scene spawn bounds.")
        return replace(self, target_cell_bounds=(x_range, y_range), target_position=None)

    def with_target_position(self, x, y):
        if not self.x_range[0] <= x <= self.x_range[1] or not self.y_range[0] <= y <= self.y_range[1]:
            raise ValueError("Target cube position is outside the spawn bounds.")
        position = (x, y, CUBE_SIZE / 2)
        others = []
        if self.fixed_positions is not None:
            others = [p for i, p in zip(self.active_indices, self.fixed_positions, strict=True)
                      if i != self.target_index]
        if not has_cube_clearance(np.asarray(position[:2]), others, box_center=self.tray_center):
            raise ValueError("Target cube overlaps another cube or a reserved clearance area.")
        if self.fixed_positions is not None:
            positions = tuple(position if i == self.target_index else p
                              for i, p in zip(self.active_indices, self.fixed_positions, strict=True))
            return replace(self, fixed_positions=positions, target_cell_bounds=None)
        return replace(self, target_position=position, target_cell_bounds=None)

    def positions(self, seed, *, distribution=DEFAULT_SPAWN_DISTRIBUTION):
        if self.target_cell_bounds is not None:
            x_range, y_range = self.target_cell_bounds
            reserved = [] if self.fixed_positions is None else [
                p for i, p in zip(self.active_indices, self.fixed_positions, strict=True)
                if i != self.target_index
            ]
            target = sample_cube_positions(
                seed, num_cubes=1, box_center=self.tray_center,
                x_range=x_range, y_range=y_range, distribution="uniform",
                reserved_positions=reserved,
            )[0]
            return self.with_target_position(*target[:2]).positions(seed, distribution=distribution)
        positions = self.fixed_positions
        if positions is None:
            if self.target_position is not None:
                indices = tuple(i for i in self.active_indices if i != self.target_index)
                sampled = sample_cube_positions(
                    seed, num_cubes=len(indices), box_center=self.tray_center,
                    x_range=self.x_range, y_range=self.y_range, distribution=distribution,
                    reserved_positions=(self.target_position,),
                )
                result = dict(zip(indices, sampled, strict=True))
                result[self.target_index] = self.target_position
                return {i: result[i] for i in self.active_indices}
            positions = sample_cube_positions(
                seed,
                num_cubes=len(self.active_indices),
                box_center=self.tray_center,
                x_range=self.x_range,
                y_range=self.y_range,
                distribution=distribution,
            )
        return dict(zip(self.active_indices, positions, strict=True))

    @classmethod
    def from_file(cls, path):
        with path.open(encoding="utf-8") as stream:
            return cls.from_data(json.load(stream))

    @classmethod
    def from_data(cls, data):
        if not isinstance(data, dict) or set(data) - {"target", "cubes", "seed", "tray", "spawn_bounds", "tcp_offset"}:
            raise ValueError("A scene needs target and cubes, with optional seed, tray, spawn_bounds, and tcp_offset.")

        # Older scenes may contain a legacy target-only limit. All cubes now share X and Y.
        bounds = data.get("spawn_bounds", {})
        if not isinstance(bounds, dict) or set(bounds) - {"x", "y", "target_x_max"}:
            raise ValueError("spawn_bounds accepts x and y.")
        x_range = parse_range(bounds.get("x", list(CUBE_X_RANGE)), "X")
        y_range = parse_range(bounds.get("y", list(CUBE_Y_RANGE)), "Y")

        tray = data.get("tray", list(BOX_CENTER))
        if (not isinstance(tray, list) or len(tray) != 2
                or any(type(value) not in (int, float) or not isfinite(value) for value in tray)):
            raise ValueError("Tray needs two finite numeric coordinates [x, y] in meters.")
        tray_center = (float(tray[0]), float(tray[1]))
        tcp_offset = data.get("tcp_offset", list(TCP_OFFSET))
        if (not isinstance(tcp_offset, list) or len(tcp_offset) != 3
                or any(type(value) not in (int, float) or not isfinite(value) for value in tcp_offset)):
            raise ValueError("TCP offset needs three finite coordinates [x, y, z] in meters in the gripper frame.")

        target = data.get("target")
        cubes = data.get("cubes")
        if not isinstance(cubes, (list, dict)) or not cubes:
            raise ValueError("Specify cubes as a list of names or a mapping from names to [x, y].")
        if any(name not in CUBE_NAMES for name in cubes):
            raise ValueError(f"Cube names must be one of {', '.join(CUBE_NAMES)}.")
        if len(set(cubes)) != len(cubes):
            raise ValueError("Each cube may only be listed once.")
        if not isinstance(target, str) or target not in cubes:
            raise ValueError("The target must be one of the active cubes.")

        target_index = CUBE_NAMES.index(target)
        active_indices = tuple(i for i, name in enumerate(CUBE_NAMES) if name in cubes)
        scene_options = dict(active_indices=active_indices, target_index=target_index,
                             tray_center=tray_center, x_range=x_range, y_range=y_range,
                             tcp_offset=tuple(tcp_offset))
        if isinstance(cubes, list):
            seed = data.get("seed", 42)
            if type(seed) is not int or seed < 0:
                raise ValueError("A random seed must be a nonnegative integer.")
            return cls(seed=seed, **scene_options)

        if "seed" in data:
            raise ValueError("A seed is only used for random placement.")
        positions = []
        for i in active_indices:
            name = CUBE_NAMES[i]
            xy = cubes[name]
            if not isinstance(xy, list) or len(xy) != 2 or any(type(v) not in (int, float) for v in xy):
                raise ValueError(f"Cube {name!r} needs two numeric coordinates [x, y] in meters.")
            x, y = xy
            if not x_range[0] <= x <= x_range[1] or not y_range[0] <= y <= y_range[1]:
                raise ValueError(f"Cube {name!r} is outside its spawn bounds.")
            if not has_cube_clearance(np.asarray(xy), positions, box_center=tray_center):
                raise ValueError(f"Cube {name!r} overlaps another cube or a reserved clearance area.")
            positions.append((float(x), float(y), CUBE_SIZE / 2))
        return cls(fixed_positions=tuple(positions), **scene_options)
