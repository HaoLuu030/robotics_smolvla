"""Preview and save evaluation grid cell bounds."""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import CUBE_NAMES
from core.scene import DEFAULT_SCENE_PATH
from tasks.registry import DEFAULT_TASK, TASKS
from scripts.scene import PROJECT_ROOT, save_scene, view_scene


def make_grid(scene, rows, columns):
    x_edges = np.linspace(*scene.x_range, columns + 1).tolist()
    y_edges = np.linspace(*scene.y_range, rows + 1).tolist()
    cells = []
    for row in range(rows):
        for column in range(columns):
            cells.append({
                "row": row + 1,
                "column": column + 1,
                "x_range": x_edges[column:column + 2],
                "y_range": y_edges[row:row + 2],
            })

    return {
        "target": CUBE_NAMES[scene.target_index],
        "tray": list(scene.tray_center),
        "x_edges": x_edges,
        "y_edges": y_edges,
        "rows": rows,
        "columns": columns,
        "cells": cells,
    }


def draw_grid(stage, grid):
    from pxr import Gf, UsdGeom

    root = "/World/SpawnGrid"
    UsdGeom.Xform.Define(stage, root)
    x_edges, y_edges = grid["x_edges"], grid["y_edges"]
    x_min, x_max = x_edges[0], x_edges[-1]
    y_min, y_max = y_edges[0], y_edges[-1]
    width = (x_max - x_min) / grid["columns"]
    depth = (y_max - y_min) / grid["rows"]
    line_width = min(0.001, width / 10, depth / 10)

    def bar(name, position, size, color):
        prim = UsdGeom.Cube.Define(stage, f"{root}/{name}")
        prim.CreateSizeAttr(1.0)
        prim.AddTranslateOp().Set(Gf.Vec3d(*position))
        prim.AddScaleOp().Set(Gf.Vec3f(*size))
        prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    line_color = (0.29, 0.55, 0.66)
    for index, x in enumerate(x_edges[1:-1], 1):
        bar(f"Column_{index}", (x, (y_min + y_max) / 2, 0.004),
            (line_width, y_max - y_min, 0.001), line_color)
    for index, y in enumerate(y_edges[1:-1], 1):
        bar(f"Row_{index}", ((x_min + x_max) / 2, y, 0.004),
            (x_max - x_min, line_width, 0.001), line_color)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (("view", "Show the grid in Isaac Sim"), ("save", "Write the grid to JSON")):
        command = modes.add_parser(mode, help=help_text)
        command.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
        command.add_argument("--scene", type=Path, help="Override the saved task scene.")
        command.add_argument("--rows", type=positive_int, default=5, help="Cells along Y (default: 5)")
        command.add_argument("--columns", type=positive_int, default=5, help="Cells along X (default: 5)")
        if mode == "save":
            command.add_argument("--output", type=Path, default=PROJECT_ROOT / "grid_spawns.json",
                                 help="Output JSON path (default: grid_spawns.json)")
    args = parser.parse_args(argv)

    try:
        task = TASKS[args.task]
        scene_path = args.scene or task.default_scene(DEFAULT_SCENE_PATH)
        scene = task.load_scene(scene_path)
        grid = make_grid(scene, args.rows, args.columns)
        if args.mode == "save":
            output = args.output.resolve()
            if output == scene_path.resolve():
                parser.error("--output must be separate from the scene file")
            save_scene(output, grid)
            print(f"Saved grid to {output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    summary = f"{args.rows} × {args.columns} grid: {len(grid['cells'])} cells"
    print(summary, flush=True)
    if args.mode == "view":
        view_scene(scene, None, show_spawn_bounds=True, draw_overlay=partial(draw_grid, grid=grid),
                   overlay_labels=(summary,))


if __name__ == "__main__":
    main()
