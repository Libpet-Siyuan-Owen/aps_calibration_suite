"""Runtime discovery and startup without a sourced ROS environment."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from calib import _calibration_runtime as runtime


class RuntimePathsTests(unittest.TestCase):
    def test_injects_deps_and_ros_paths_in_order_without_duplicates(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            repo = workspace / "tools" / "suite"
            configured = workspace / "custom-deps"
            local = repo / ".deps"
            neighbor = repo.parent / "Base2Sensorkit_cal" / ".deps"
            overlay = workspace / "install"
            ros = workspace / "humble"
            package = overlay / "autoware_vehicle_msgs/local/lib/python3.10/dist-packages"
            merged = overlay / "lib/python3.10/site-packages"
            ros_packages = ros / "lib/python3.10/site-packages"
            deps = [configured, configured / "refs/minimal", local, local / "refs/extra",
                    neighbor, neighbor / "refs/builddeps"]
            for path in [*deps, package, merged, ros_packages]:
                path.mkdir(parents=True)
            original = ["existing-first", str(local), "existing-last"]
            expected = [repo, deps[0], deps[1], *deps[3:], merged, package, ros_packages]
            with (patch.dict(os.environ, {"APS_PYTHON_DEPS": str(configured)}, clear=True),
                  patch.object(runtime, "_ROS_ROOT", ros),
                  patch.object(sys, "path", original.copy())):
                self.assertEqual(runtime.bootstrap_runtime_paths(repo), list(map(str, expected)))
                self.assertEqual(sys.path, original + list(map(str, expected)))
                self.assertEqual(runtime.bootstrap_runtime_paths(repo), [])
                self.assertEqual(sys.path, original + list(map(str, expected)))

    def test_explicit_overlay_accepts_install_dir_or_setup_script(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            repo = workspace / "tools/suite"
            repo.mkdir(parents=True)
            install = workspace / "custom_install"
            packages = install / "pkg/lib/python3.10/site-packages"
            packages.mkdir(parents=True)
            setup = install / "local_setup.bash"
            setup.touch()
            for overlay in (install, setup):
                with (self.subTest(overlay=overlay),
                      patch.dict(os.environ, {"APS_ROS_OVERLAY": str(overlay)}, clear=True),
                      patch.object(runtime, "_ROS_ROOT", workspace / "missing-ros"),
                      patch.object(sys, "path", [])):
                    self.assertEqual(runtime.bootstrap_runtime_paths(repo), [str(repo), str(packages)])

    def test_entry_points_and_real_ros_message_import_without_env_sh(self):
        repo = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH"):
            env.pop(key, None)
        commands = [
            ["scripts/launch_gui.py", "--help"],
            ["scripts/run_calibration.py", "--help"],
            ["-c", "import scripts.launch_gui; import mcap, autoware_vehicle_msgs.msg; print('OK')"],
            ["-c", """
from scripts.launch_gui import ensure_ros_library_path
ensure_ros_library_path()
from rclpy.serialization import deserialize_message, serialize_message
from autoware_vehicle_msgs.msg import VelocityReport
message = VelocityReport(longitudinal_velocity=1.25)
assert deserialize_message(serialize_message(message), VelocityReport) == message
"""],
        ]
        for argv in commands:
            with self.subTest(argv=argv):
                completed = subprocess.run([sys.executable, *argv], cwd=repo, env=env,
                                           text=True, capture_output=True, timeout=30)
                self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_resolve_artifact_root_redirects_read_only_bag_into_output_dir(self):
        tools = Path(__file__).resolve().parents[2]
        ro_bag = tools / "Base2Sensorkit_cal" / "data" / "aps023" / "sample_bag"
        with self.assertRaises(ValueError):
            runtime.resolve_artifact_root(ro_bag, "lidar_calib_artifacts", output_dir=None)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "aps023result"
            redirected = runtime.resolve_artifact_root(ro_bag, "lidar_calib_artifacts", output_dir=out)
            self.assertEqual(redirected, (out / "lidar_calib_artifacts").resolve())
            writable_bag = Path(tmp) / "normal_bag"
            self.assertEqual(
                runtime.resolve_artifact_root(writable_bag, "lidar_calib_artifacts", output_dir=out),
                (writable_bag / "lidar_calib_artifacts").resolve(),
            )

    def test_resolve_artifact_root_rejects_invalid_names_before_fallback(self):
        tools = Path(__file__).resolve().parents[2]
        ro_bag = tools / "Base2Sensorkit_cal/data/sample"
        with TemporaryDirectory() as tmp, patch.object(runtime, "writable_output") as writable:
            for name in ("", ".", "..", "../outside", "/absolute", r"..\outside", "C:outside", "bad\0name"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "single directory name"):
                    runtime.resolve_artifact_root(ro_bag, name, output_dir=tmp)
            writable.assert_not_called()

    def test_artifact_redirect_rejects_symlinks_escaping_output(self):
        tools = Path(__file__).resolve().parents[2]
        ro_bag = tools / "lidar_cube_viewer_V05/sample"
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            output.mkdir()
            (output / "escape").symlink_to(Path(tmp) / "outside", target_is_directory=True)
            (output / "self").symlink_to(output, target_is_directory=True)
            for name in ("escape", "self"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "under output_dir"):
                    runtime.resolve_artifact_root(ro_bag, name, output_dir=output)
