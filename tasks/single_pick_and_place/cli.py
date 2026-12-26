"""Scene options for single pick and place."""

from core.config import CUBE_NAMES


def add_arguments(parser, environment):
    default = environment["objects"][0]
    parser.add_argument("--target", choices=CUBE_NAMES,
                        help=f"Only cube to spawn and pick (saved target or {default} for a new scene).")
    parser.add_argument("--cube", nargs=2, metavar=("X", "Y"), type=float,
                        help="Fix the target at these coordinates (meters).")


def apply_options(args, environment, data):
    if args.target is not None:
        environment["objects"] = [args.target]
    target = environment["objects"][0]
    if args.cube is not None:
        return
    cubes = data.get("cubes")
    if isinstance(cubes, list):
        data["cubes"] = [target]
    elif isinstance(cubes, dict):
        if target not in cubes:
            raise ValueError(f"No fixed position for {target}. Supply --cube X Y.")
        data["cubes"] = {target: cubes[target]}
