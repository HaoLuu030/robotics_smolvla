"""View or save the tabletop scene in Isaac Sim."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import ACTIVE_CUBE_INDICES, CUBE_NAMES
from core.scene import DEFAULT_SCENE_PATH, CubeScene, SceneTask
from tasks.registry import TASKS


def mark_bounds(stage, scene):
    from pxr import Gf, UsdGeom

    x_min, x_max = scene.x_range
    y_min, y_max = scene.y_range
    root = "/World/CubeSpawnBounds"
    UsdGeom.Xform.Define(stage, root)
    edges = (
        ("XMin", x_min, (y_min + y_max) / 2, 0.002, y_max - y_min),
        ("XMax", x_max, (y_min + y_max) / 2, 0.002, y_max - y_min),
        ("YMin", (x_min + x_max) / 2, y_min, x_max - x_min, 0.002),
        ("YMax", (x_min + x_max) / 2, y_max, x_max - x_min, 0.002),
    )
    for name, x, y, width, length in edges:
        bar = UsdGeom.Cube.Define(stage, f"{root}/{name}")
        bar.CreateSizeAttr(1.0)
        bar.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.002))
        bar.AddScaleOp().Set(Gf.Vec3f(width, length, 0.002))
        bar.CreateDisplayColorAttr([Gf.Vec3f(0.02, 0.75, 1.0)])


def mark_tcp(stage, simulator):
    from pxr import Gf, UsdGeom

    # The TCP offset is expressed in the gripper frame, so the marker follows
    # the gripper automatically as the robot moves.
    marker = UsdGeom.Sphere.Define(stage, f"{simulator.gripper_frame_path}/TcpMarker")
    marker.CreateRadiusAttr(0.004)
    marker.AddTranslateOp().Set(Gf.Vec3d(*map(float, simulator.tcp_offset)))
    marker.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.15, 0.75)])


def legend_labels(scene, *, show_spawn_bounds, show_tcp, show_tray=False):
    labels = []
    if scene.task is not None:
        objects = ", ".join(scene.task.objects)
        if scene.task.type == "stack":
            labels.extend(["Stack", f"Cube: {objects}", f"Base: {scene.task.base}"])
        elif len(scene.task.objects) == 1:
            labels.extend(["Single pick and place", f"Target cube: {objects}"])
        else:
            labels.extend(["Multi-cube pick and place", f"Target cubes: {objects}"])
    if show_spawn_bounds:
        labels.append(f"Blue rectangle: X {scene.x_range[0]:.3f} to {scene.x_range[1]:.3f} m")
        labels.append(f"Blue rectangle: Y {scene.y_range[0]:.3f} to {scene.y_range[1]:.3f} m")
    if show_tcp:
        labels.append("Pink sphere: gripper TCP (4 mm radius)")
        labels.append("TCP offset: " + ", ".join(f"{v:.4f}" for v in scene.tcp_offset))
    if show_tray:
        x, y = scene.tray_center
        labels.append(f"Tray center: X {x:.3f} m, Y {y:.3f} m")
    return labels


def view_scene(scene, positions, *, show_tcp=False, show_spawn_bounds=False, show_tray=False,
               draw_overlay=None, overlay_labels=()):
    tray = scene.tray_center
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})
    try:
        import omni.ui as ui
        from isaacsim.core.experimental.utils.stage import get_current_stage
        from isaacsim.core.utils.viewports import set_camera_view

        from core.simulator import Simulator
        import env

        # Reuse the GUI app when the tabletop environment asks for its app.
        env._APP = app
        simulator = Simulator(capture_images=False, box_center=tray)
        simulator.tcp_offset = simulator.tcp_offset.copy()
        simulator.tcp_offset[:] = scene.tcp_offset
        if positions is None:
            simulator.reset(seed=scene.seed)
            simulator.set_active_cubes([])
        else:
            simulator.initialize_environment(cube_positions=positions)
        stage = get_current_stage()
        if show_spawn_bounds:
            mark_bounds(stage, scene)
        if show_tcp:
            mark_tcp(stage, simulator)
        if draw_overlay is not None:
            draw_overlay(stage)
        set_camera_view(eye=[0.53, -0.35, 0.70], target=[0.20, 0.0, 0.0])

        labels = legend_labels(scene, show_spawn_bounds=show_spawn_bounds, show_tcp=show_tcp,
                               show_tray=show_tray)
        labels.extend(overlay_labels)
        if labels:
            legend = ui.Window("Scene", width=340, height=48 + 24 * len(labels))
            with legend.frame:
                with ui.VStack(spacing=4):
                    for index, label in enumerate(labels):
                        heading = index == 0 and scene.task is not None
                        ui.Label(label, height=20, style={"font_size": 16 if heading else 13})
        print(f"Scene ready. Tray center: {tray} m", flush=True)
        while app.is_running():
            app.update()
    finally:
        app.close()


def save_scene(path, data):
    # Replace the scene only after the complete JSON has been written.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            json.dump(data, stream, indent=2)
            stream.write("\n")
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in {
        "--tray", "--cube", "--cubes", "--task", "--task-file", "--target", "--tcp", "--scene", "--grid",
        "--cube-spawn-x", "--cube-spawn-y", "--x-range", "--y-range",
    }:
        argv = ["view", *argv]
    # Select the task before building help, regardless of flag order.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--task", choices=TASKS)
    selected, _ = selector.parse_known_args(argv)
    registered = TASKS.get(selected.task)
    if registered is not None:
        task_cli = registered.scene_cli()
        try:
            environment = registered.environment()
        except (OSError, ValueError) as error:
            selector.error(f"Invalid task environment: {error}")
    elif "--target" in argv or any(arg.startswith("--target=") for arg in argv):
        selector.error("--target requires --task single-pick-and-place.")

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (("view", "Open Isaac Sim without writing the scene"),
                            ("save", "Write the layout to a scene JSON file")):
        command = modes.add_parser(mode, help=help_text, allow_abbrev=False)
        command.add_argument("--scene", type=Path, default=DEFAULT_SCENE_PATH)
        command.add_argument("--tray", nargs=2, metavar=("X", "Y"), type=float,
                             help="Tray center in tabletop coordinates (meters)")
        if registered is None:
            placement = command.add_mutually_exclusive_group()
            placement.add_argument("--cubes", nargs="+", choices=CUBE_NAMES, metavar="COLOR",
                                   help=f"Randomize these active cubes ({', '.join(CUBE_NAMES)})")
            placement.add_argument("--cube", nargs=2, metavar=("X", "Y"), type=float,
                                   help="Fix the single-pick-and-place target at these coordinates (meters)")
        selection = command.add_mutually_exclusive_group()
        selection.add_argument("--task", choices=TASKS, help="Apply a registered task to the layout")
        selection.add_argument("--task-file", type=Path, metavar="PATH",
                               help="Load a task JSON object and embed it in the scene on save")
        if registered is not None:
            task_cli.add_arguments(command, environment)
        if mode == "view":
            command.add_argument("--grid", nargs="*", type=int, metavar="SIZE",
                                 help="Show the saved grid or preview ROWS COLUMNS (Y X)")
            command.add_argument("--tcp", nargs="*", metavar="VALUE", type=float,
                                 help="Show the saved TCP or preview an X Y Z offset (meters)")
            for axis in ("x", "y"):
                command.add_argument(f"--cube-spawn-{axis}", f"--{axis}-range",
                                     nargs="*", metavar="VALUE", type=float,
                                     help=f"Show both bounds or preview {axis.upper()} MIN MAX (meters)")
        else:
            grid_options = command.add_mutually_exclusive_group()
            grid_options.add_argument("--grid", nargs=2, type=int, metavar=("ROWS", "COLUMNS"),
                                      help="Save the grid dimensions along Y and X")
            grid_options.add_argument("--clear-grid", action="store_true", help="Remove the saved grid")
            command.add_argument("--tcp", nargs=3, metavar=("X", "Y", "Z"), type=float,
                                 help="TCP offset relative to the gripper frame (meters)")
            for axis in ("x", "y"):
                command.add_argument(f"--cube-spawn-{axis}", f"--{axis}-range",
                                     nargs=2, metavar=("MIN", "MAX"), type=float,
                                     help=f"Cube spawn bounds along {axis.upper()} (meters)")
            command.add_argument("--output", type=Path,
                                 help="Write to this path instead of the task scene or input scene")

    args = parser.parse_args(argv)
    if args.grid and (len(args.grid) != 2 or any(size < 1 for size in args.grid)):
        parser.error("--grid requires two positive integers (ROWS COLUMNS).")
    if args.tcp and len(args.tcp) != 3:
        parser.error("--tcp requires X Y Z or no coordinates in view mode.")
    overrides = {"x": args.cube_spawn_x, "y": args.cube_spawn_y}
    for axis, values in overrides.items():
        if values and len(values) != 2:
            parser.error(f"--cube-spawn-{axis} requires MIN MAX or no coordinates in view mode.")
    path = args.scene.resolve()
    try:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            default = CubeScene(active_indices=ACTIVE_CUBE_INDICES, task=None)
            data = {"cubes": [CUBE_NAMES[index] for index in default.active_indices],
                    "seed": default.seed}
        if not isinstance(data, dict):
            raise ValueError("Scene JSON must be an object.")
        if registered is not None:
            data["task"] = environment
            data.pop("target", None)
        elif args.task_file is not None:
            if args.task_file.resolve() == path:
                raise ValueError("--task-file must be separate from the scene file.")
            data["task"] = json.loads(args.task_file.read_text(encoding="utf-8"))
            data.pop("target", None)
        if registered is not None:
            task_cli.apply_options(args, environment, data)
        elif args.cubes is not None:
            data["cubes"] = args.cubes
        if args.tray is not None:
            data["tray"] = args.tray
        if args.tcp:
            data["tcp_offset"] = args.tcp
        for key, value in overrides.items():
            if value:
                bounds = data.setdefault("spawn_bounds", {})
                if not isinstance(bounds, dict):
                    raise ValueError("spawn_bounds must be an object.")
                bounds[key] = value
        if args.cube is not None:
            # Resolve the task before choosing the only cube in the fixed layout.
            task = SceneTask.from_scene(data, CUBE_NAMES)
            if task is None or task.type != "single-pick-and-place" or len(task.objects) != 1:
                raise ValueError("--cube requires a single-pick-and-place task with exactly one cube.")
            data["cubes"] = {task.objects[0]: args.cube}
            data.pop("seed", None)
        if args.grid:
            data["spawn_grid"] = dict(zip(("rows", "columns"), args.grid))
        elif args.mode == "save" and args.clear_grid:
            data.pop("spawn_grid", None)
        elif (args.mode == "save" and registered is not None and args.output is None
              and path == DEFAULT_SCENE_PATH and "spawn_grid" not in data and registered.scene_path.exists()):
            # A task save starts with the generic layout, but retains the task's grid.
            previous = json.loads(registered.scene_path.read_text(encoding="utf-8"))
            if "spawn_grid" in previous:
                data["spawn_grid"] = previous["spawn_grid"]
        scene = CubeScene.from_data(data)
        if args.grid == [] and scene.spawn_grid is None:
            parser.error("No saved grid. Use --grid ROWS COLUMNS to preview one.")
        positions = scene.positions(scene.seed)
        if args.mode == "save":
            output = args.output or (registered.scene_path if registered else path)
            output = output.resolve()
            if args.task_file and output == args.task_file.resolve():
                raise ValueError("The output must be separate from the task definition.")
            if registered and output == registered.directory / "task_environment.json":
                raise ValueError("The output must be separate from the task definition.")
            if "task" in data:
                data["task"]["type"] = scene.task.type
            if "spawn_bounds" in data:
                data["spawn_bounds"].pop("target_x_max", None)
            save_scene(output, data)
            print(f"Saved scene to {output}")
            return
    except (OSError, ValueError) as error:
        parser.error(f"Invalid scene: {error}")
    task_preview = scene.task is not None
    draw_overlay = None
    overlay_labels = ()
    if args.grid is not None:
        from scripts.grid_spawner import draw_grid

        grid = scene.load_grid()
        draw_overlay = partial(draw_grid, grid=grid)
        overlay_labels = (f"{grid['rows']} × {grid['columns']} grid: {len(grid['cells'])} cells",)
    view_scene(scene, positions, show_tcp=task_preview or args.tcp is not None,
               show_tray=task_preview or args.tray is not None,
               show_spawn_bounds=task_preview or args.grid is not None or any(v is not None for v in overrides.values()),
               draw_overlay=draw_overlay, overlay_labels=overlay_labels)


if __name__ == "__main__":
    main()
