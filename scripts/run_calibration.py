#!/usr/bin/env python3
"""Command-line entry point for the APS calibration pipeline."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.append(repo)

from calib._calibration_runtime import bootstrap_runtime_paths, ensure_ros_library_path

bootstrap_runtime_paths()
if __name__ == "__main__":
    ensure_ros_library_path()

from calib.pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
