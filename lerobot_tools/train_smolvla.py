"""Compatibility entry point for the LeRobot training launcher."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lerobot_tools.train import main


if __name__ == "__main__":
    sys.exit(main())
