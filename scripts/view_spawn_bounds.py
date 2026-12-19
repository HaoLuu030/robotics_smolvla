"""Preview or save the tabletop experiment layout."""

import argparse
import json
from math import cos, sin, tau
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import CUBE_NAMES, HOME_EXCLUSION_CENTER, HOME_EXCLUSION_RADIUS
from core.randomizer import CUBE_RADIUS
from core.scene import CubeScene


def mark_home_clearance(stage):
    from pxr import Gf, UsdGeom

    center_x, center_y = HOME_EXCLUSION_CENTER
    outer_radius = HOME_EXCLUSION_RADIUS + CUBE_RADIUS
    inner_radius = outer_radius - 0.002
    segments = 96
    points = []
    indices = []
    for segment in range(segments):
        angle = tau * segment / segments
        for radius in (outer_radius, inner_radius):
            points.append(Gf.Vec3f(center_x + radius * cos(angle),
                                   center_y + radius * sin(angle), 0.004))
        current = 2 * segment
        following = 2 * ((segment + 1) % segments)
        indices.extend((current, following, following + 1, current + 1))

    ring = UsdGeom.Mesh.Define(stage, "/World/CubeSpawnBounds/RobotHomeClearance")
    ring.CreatePointsAttr(points)
    ring.CreateFaceVertexCountsAttr([4] * segments)
    ring.CreateFaceVertexIndicesAttr(indices)
    ring.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    ring.CreateDisplayColorAttr([Gf.Vec3f(0.65, 0.28, 0.95)])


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
    return marker


def tcp_marker_offset(marker):
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    prim = marker.GetPrim()
    world_point = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
    parent_transform = cache.GetLocalToWorldTransform(prim.GetParent())
    return list(parent_transform.GetInverse().Transform(world_point))


def save_tcp_point(path, fallback_data, offset):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = dict(fallback_data)
    data["tcp_offset"] = offset
    CubeScene.from_data(data)
    save_scene(path, data)


def view_scene(scene, positions, *, show_home_clearance=False, show_tcp=False,
               draw_overlay=None, overlay_labels=(), scene_path=None, scene_data=None):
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
        mark_bounds(stage, scene)
        if show_home_clearance:
            mark_home_clearance(stage)
        if show_tcp:
            marker = mark_tcp(stage, simulator)
        if draw_overlay is not None:
            draw_overlay(stage)
        set_camera_view(eye=[0.53, -0.35, 0.70], target=[0.20, 0.0, 0.0])

        height = 135 + 20 * (show_home_clearance + show_tcp + len(overlay_labels))
        if show_tcp and scene_path is not None:
            height += 80
        legend = ui.Window("Cube Spawn Limits", width=340, height=height)
        with legend.frame:
            with ui.VStack(spacing=5):
                ui.Label(f"Blue rectangle: X {scene.x_range[0]:.3f} to {scene.x_range[1]:.3f} m")
                ui.Label(f"Blue rectangle: Y {scene.y_range[0]:.3f} to {scene.y_range[1]:.3f} m")
                if show_home_clearance:
                    ui.Label("Purple ring: robot home clearance for cube centers")
                if show_tcp:
                    ui.Label("Pink sphere: gripper TCP (4 mm radius)")
                    if scene_path is not None:
                        ui.Label("Select TcpMarker in the Stage and move it.")
                        status = ui.Label("TCP offset: " + ", ".join(f"{v:.4f}" for v in scene.tcp_offset))

                        def save_marker():
                            try:
                                offset = tcp_marker_offset(marker)
                                save_tcp_point(scene_path, scene_data, offset)
                                simulator.tcp_offset[:] = offset
                                status.text = "Saved TCP: " + ", ".join(f"{v:.4f}" for v in offset)
                            except (OSError, ValueError) as error:
                                status.text = f"Save failed: {error}"

                        ui.Button("Save TCP point", clicked_fn=save_marker)
                for label in overlay_labels:
                    ui.Label(label)
                ui.Label(f"Tray center: X {tray[0]:.3f} m, Y {tray[1]:.3f} m")
        print(f"Spawn bounds ready. Tray center: {tray} m", flush=True)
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
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (("view", "Open Isaac Sim without writing the scene"),
                            ("save", "Write the layout to a scene JSON file")):
        command = modes.add_parser(mode, help=help_text)
        command.add_argument("--scene", type=Path, default=PROJECT_ROOT / "my_scene.json")
        command.add_argument("--tray", nargs=2, metavar=("X", "Y"), type=float,
                             help="Tray center in tabletop coordinates (meters)")
        command.add_argument("--cube", nargs=2, metavar=("X", "Y"), type=float,
                             help="Use one fixed target cube at these tabletop coordinates (meters)")
        command.add_argument("--tcp", nargs=3, metavar=("X", "Y", "Z"), type=float,
                             help="TCP offset relative to the gripper frame (meters)")
        command.add_argument("--x-range", nargs=2, metavar=("MIN", "MAX"), type=float,
                             help="Cube spawn bounds along X (meters)")
        command.add_argument("--y-range", nargs=2, metavar=("MIN", "MAX"), type=float,
                             help="Cube spawn bounds along Y (meters)")
        if mode == "view":
            command.add_argument("--show-home-clearance", action="store_true",
                                 help="Draw the robot home clearance ring in the viewport")
            command.add_argument("--show-tcp", action="store_true",
                                 help="Show the gripper tool center point as a pink sphere")

    argv = sys.argv[1:]
    if not argv or argv[0] in {
        "--tray", "--cube", "--tcp", "--scene", "--x-range", "--y-range", "--show-home-clearance", "--show-tcp",
    }:
        argv = ["view", *argv]
    args = parser.parse_args(argv)
    path = args.scene.resolve()
    try:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            default = CubeScene()
            data = {"target": CUBE_NAMES[default.target_index],
                    "cubes": [CUBE_NAMES[index] for index in default.active_indices],
                    "seed": default.seed}
        CubeScene.from_data(data)
        if args.tray is not None:
            data["tray"] = args.tray
        if args.tcp is not None:
            data["tcp_offset"] = args.tcp
        if args.cube is not None:
            data["cubes"] = {data["target"]: args.cube}
            data.pop("seed", None)
        overrides = {"x": args.x_range, "y": args.y_range}
        for key, value in overrides.items():
            if value is not None:
                data.setdefault("spawn_bounds", {})[key] = value
        scene = CubeScene.from_data(data)
        positions = scene.positions(scene.seed)
        if args.mode == "save":
            if "spawn_bounds" in data:
                data["spawn_bounds"].pop("target_x_max", None)
            save_scene(path, data)
            print(f"Saved scene to {path}")
            return
    except (OSError, ValueError) as error:
        parser.error(f"Invalid scene: {error}")
    view_scene(scene, positions, show_home_clearance=args.show_home_clearance,
               show_tcp=args.show_tcp or args.tcp is not None, scene_path=path, scene_data=data)


if __name__ == "__main__":
    main()
