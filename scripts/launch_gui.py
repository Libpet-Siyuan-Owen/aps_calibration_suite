#!/usr/bin/env python3
"""启动 APS 动态联合标定与静止靶标 V05 指标和 3D 复验桌面应用。"""
import argparse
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, help="预填 ROS 2 MCAP 录包目录")
    parser.add_argument("--report", type=Path, help="启动时加载 calibration_report.json")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        import tkinter as tk
    except ImportError:
        print("缺少 Tk。请在 WSL Ubuntu 中安装 python3-tk 后重试。", file=sys.stderr)
        return 1

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"无法启动 Tk 窗口。请使用 WSLg、X11 或 xvfb-run。({exc})", file=sys.stderr)
        return 1

    from gui.app import APSCalibrationApp

    APSCalibrationApp(root, **vars(args))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
