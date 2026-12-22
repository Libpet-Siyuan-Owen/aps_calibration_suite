"""Bad LiDAR scans must not bridge odometry windows or consume a selected timestamp."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml
from rclpy.serialization import serialize_message

from calib import calibrate_four_lidars_joint as joint
from calib import check_cross_lidar_map as cross
from calib import check_lidar_extrinsics as odom
from calib import extract_motion as motion
from calib.calibrate_flat_ground import FRAMES, TOPICS, mat_to_pose
from tests import test_extract_motion as fixtures


def cloud(i, *, bad=False, sensor="top"):
    msg = fixtures.UnpackTimedPc2Tests._make_cloud([0xFFFFFFFF if bad else 0])
    msg.header.frame_id = FRAMES[sensor]
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(i * 100_000_000, 1_000_000_000)
    topic = next(topic for topic, s in TOPICS.items() if s == sensor)
    return topic, serialize_message(msg)


class OdometryTests(unittest.TestCase):
    def run_track(self, messages):
        patches = np.ones((odom.MIN_MATCHES, 3))
        step = np.eye(4)
        step[0, 3] = .05
        log = StringIO()
        with (TemporaryDirectory() as tmp, redirect_stdout(log),
              patch.object(odom, "bag_messages", return_value=messages),
              patch.object(odom, "deskew_points", wraps=odom.deskew_points) as deskew,
              patch.object(odom, "extract_planar_patches", return_value=(patches, patches)),
              patch.object(odom, "native_ground", return_value=None),
              patch.object(odom, "registration",
                           return_value=(step, (300, .001, 1., 2, True), 0)) as register):
            path = Path(tmp) / "top.npz"
            odom.lidar_odometry(Path("sample"), "top", path, "key")
            return odom.load_cache(path, "key"), log.getvalue(), deskew, register

    def test_skips_restart_at_next_valid_frame(self):
        scans = [cloud(i) for i in range(1, 21)]
        scans[12:12] = [cloud(13, bad=True)]
        scans[8:8] = [cloud(8), cloud(7)]
        scans[4:4] = [cloud(0)]
        track, log, deskew, register = self.run_track([cloud(0)] + scans)
        self.assertIn("WARNING sample top: skipped=5/25 zero_stamp=2 non_increasing=2 bad_points=1", log)
        np.testing.assert_array_equal(track["times_ns"], np.arange(1, 21) * 100_000_000 + odom.MIDPOINT_NS)
        self.assertEqual(track["poses"].shape, (20, 4, 4))
        self.assertEqual(track["quality"].shape, (20, 7))
        flags = np.zeros(20, dtype=int)
        flags[0] = odom.BOOTSTRAP
        flags[[4, 8, 12]] = odom.GAP
        np.testing.assert_array_equal(track["flags"], flags)
        for i in (4, 8, 12):
            self.assertGreater(deskew.call_args_list[i-1].args[3][0], 0)
            np.testing.assert_array_equal(deskew.call_args_list[i].args[2:], np.zeros((2, 3)))
            ref = register.call_args_list[np.count_nonzero(flags[:i] == 0)].args[0]
            self.assertEqual(len(ref[0]), odom.MIN_MATCHES)
        _, valid, _ = odom.lidar_windows(track, track["times_ns"][1:9])
        self.assertFalse(valid.any())

    def test_limits_and_clean_track(self):
        scans = [cloud(i) for i in range(1, 55)]
        clean, log, _, _ = self.run_track(scans)
        self.assertNotIn("WARNING", log)
        np.testing.assert_array_equal(clean["flags"], [odom.BOOTSTRAP] + [0] * 53)
        boundary, log, _, _ = self.run_track([cloud(0)] * 6 + scans)
        self.assertIn("skipped=6/60", log)
        for key in clean:
            np.testing.assert_array_equal(boundary[key], clean[key])
        with self.assertRaisesRegex(ValueError, "sample top: too many.*skipped=6/59 zero_stamp=6"):
            self.run_track([cloud(0)] * 6 + scans[:-1])
        with self.assertRaisesRegex(ValueError, "sample top: insufficient.*non_increasing=0 bad_points=1"):
            self.run_track(scans[:14] + [cloud(15, bad=True)])


class SelectedScanTests(unittest.TestCase):
    def setUp(self):
        self.batch = [cloud(1, bad=True), cloud(1), cloud(1)]
        self.time = 100_000_000 + odom.MIDPOINT_NS
        self.velocity = (np.zeros(3), np.zeros(3))
        self.patches = (np.ones((1, 3)), np.zeros((1, 3)))
        self.tracks = {s: dict(times_ns=[self.time], poses=[np.eye(4)]) for s in odom.SENSORS}
        self.velocities = {s: {} for s in odom.SENSORS}
        self.velocities["top"][0] = self.velocity

    def test_batch_retries_bad_scan_then_ignores_duplicate(self):
        scans = {"top": {self.time: (0, self.velocity)}}
        with patch.object(joint, "extract_planar_patches", return_value=self.patches) as extract:
            result = joint.extract_patch_batch(self.batch, scans)
        extract.assert_called_once()
        self.assertEqual(result, [("top", 0, self.patches)])

    def test_merge_preserves_first_success_across_batches(self):
        batches = [[("top", 0, self.patches)], [("top", 0, self.patches[::-1])]]
        with (TemporaryDirectory() as tmp, patch.object(joint, "patch_cache_key", return_value="key"),
              patch.object(joint, "patch_batches", return_value=batches)):
            store = Mock(root=Path(tmp), bag=Path("sample"))
            clouds = joint.read_patches(store, self.tracks, self.velocities, rebuild=True)
        self.assertIs(clouds["top"][0], self.patches)

    def test_read_scans_consumes_only_after_unpack(self):
        with (patch.object(cross, "bag_messages", return_value=self.batch),
              patch.object(cross, "extract_planar_patches", return_value=self.patches) as extract):
            clouds = cross.read_scans(Path("sample"), self.tracks, self.velocities, self.velocities)
        extract.assert_called_once()
        self.assertEqual(list(clouds["top"]), [0])
        with (patch.object(cross, "bag_messages", return_value=self.batch[:1]),
              self.assertRaisesRegex(ValueError, "selected timestamps missing")):
            cross.read_scans(Path("sample"), self.tracks, self.velocities, self.velocities)


class MotionScanTests(unittest.TestCase):
    def extract(self, scans, pure):
        times = np.arange(100) * .05
        wheels = np.column_stack((times, np.zeros((len(times), 3))))
        gyro = np.column_stack((times, np.zeros((len(times), 6))))
        edges = {(motion.KIT, frame): np.eye(4) for frame in FRAMES.values()}
        edges["base_link", motion.KIT] = edges[motion.KIT, "imu"] = np.eye(4)
        data = motion.MotionData(wheels, gyro, edges, "imu", np.eye(4))
        points = np.ones((1, 3))
        log = StringIO()
        with (TemporaryDirectory() as tmp, redirect_stdout(log),
              patch.object(motion, "motion_data", return_value=data),
              patch.object(motion, "messages", return_value=scans),
              patch.object(motion, "fit_ground_plane", return_value=(0., 0., 1., .1, 500)),
              patch.object(motion, "extract_planar_patches", return_value=(points, points)),
              patch.object(motion, "register", return_value=(np.eye(4), 500, .001))):
            output = Path(tmp) / "motion.npz"
            relative = Path(tmp) / "relative.yaml"
            mounts = {frame: mat_to_pose(np.eye(4)) for frame in FRAMES.values()}
            relative.write_text(yaml.safe_dump({motion.KIT: mounts}))
            motion.extract(Path("sample"), output, relative, pure=pure)
            with np.load(output) as result:
                arrays = {k: result[k] for k in result if k != "source"}
            if pure:
                with np.load(output.with_suffix(".scans.npz")) as result:
                    arrays.update(dict(result))
            return arrays, log.getvalue()

    def test_both_modes_recover_without_changing_clean_outputs(self):
        good = [cloud(i) for i in range(2, 36, 2)]
        aux = cloud(2, sensor="left")
        noisy = [cloud(0), cloud(0, sensor="left"), cloud(2, bad=True, sensor="left"), aux,
                 good[0], good[0], cloud(1), cloud(4, bad=True), *good[1:]]
        for pure in (True, False):
            with self.subTest(pure=pure):
                clean, log = self.extract([aux, *good], pure)
                self.assertNotIn("WARNING", log)
                self.assertEqual(clean["track"].shape, (17, 17))
                self.assertEqual(clean["left"].shape, (1, 4))
                recovered, log = self.extract(noisy, pure)
                self.assertIn("skipped=4/21 zero_stamp=1 non_increasing=2 bad_points=1", log)
                self.assertEqual(clean.keys(), recovered.keys())
                for name in clean:
                    np.testing.assert_array_equal(clean[name], recovered[name], err_msg=name)

    def test_top_ratio_is_independent_of_auxiliary_scans(self):
        scans = [cloud(i) for i in range(2, 36, 2)]
        with self.assertRaisesRegex(ValueError, "sample top: too many.*skipped=6/23"):
            self.extract([cloud(0, sensor="left")] * 100 + scans + [scans[-1]] * 6, True)

    def test_skips_cannot_hide_top_gap(self):
        for pure in (True, False):
            with self.subTest(pure=pure), self.assertRaisesRegex(ValueError, "顶雷达帧间断 0.400 s"):
                self.extract([cloud(2), cloud(4, bad=True), cloud(6)], pure)
