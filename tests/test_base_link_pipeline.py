"""Synthetic motion tests for the single- and dual-bag base_link workflow."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline
import yaml

import calib
from calib import base_link, calibrate_imu
from calib.calibrate_base import wheel_poses
from calib.calibrate_flat_ground import SENSORS, mat_to_pose, pose_to_mat
from tests.test_calibrate_four_lidars_joint import make_bag


def motion_fixture():
    t = np.arange(0, 40.001, .01)
    speed = .44 + .08 * np.sin(.37 * t)
    rate = np.zeros_like(t)
    for start, sign in ((5, 1), (12, -1), (19, 1), (27, -1), (34, 1)):
        mask = (t >= start) & (t <= start + 4)
        rate[mask] = sign * .23 * np.sin(np.pi * (t[mask] - start) / 4)**2
    wheels = np.c_[t, speed, t * 0, rate]
    truth = pose_to_mat(dict(x=.21, y=-.08, z=1.6, roll=0., pitch=0., yaw=-.036))
    dense_poses = wheel_poses(wheels, t) @ truth
    acc = CubicSpline(t, dense_poses[:, :3, 3])(t, 2)
    force = np.einsum("nji,nj->ni", dense_poses[:, :3, :3], acc + [0., 0., 9.80665])
    gyro = np.c_[t, t * 0, t * 0, rate, force]
    poses = dense_poses[::10]
    planes = {s: np.c_[np.arange(5), np.zeros((5, 3))] for s in SENSORS}
    data = dict(mode="lo", old=truth, imu_prior=np.eye(4), wheels=wheels, gyro=gyro,
                mounts=np.tile(np.eye(4), (4, 1, 1)), start=0.,
                track=np.c_[t[::10], poses.reshape(len(poses), 16)],
                quality=np.tile([800, .001], (len(poses)-1, 1)), **planes)
    return data, truth


class BaseLinkTrackTests(unittest.TestCase):
    def test_analytic_straight_and_circle_with_tilted_world_and_wheel_lag(self):
        from calib.calibrate_base import load_run
        from gui.base_link_tracks import ground_plane, track_view

        times = np.arange(0., 4.001, .01)
        lag, speed = .04, .5
        ext = pose_to_mat(dict(x=.21, y=-.12, z=1.6, roll=.03, pitch=-.04, yaw=.05))
        world = pose_to_mat(dict(x=2., y=3., z=4., roll=1.45, pitch=.45, yaw=-.2))
        mount = pose_to_mat(dict(x=.01, y=.02, z=.3, roll=.1, pitch=.3, yaw=.7))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "corrected_lio.npz"
            for rate in (0., .2, -.2):
                with self.subTest(rate=rate):
                    truth = np.tile(np.eye(4), (len(times), 1, 1))
                    yaw = rate * times
                    truth[:, 0, 0] = truth[:, 1, 1] = np.cos(yaw)
                    truth[:, 1, 0] = np.sin(yaw)
                    truth[:, 0, 1] = -truth[:, 1, 0]
                    truth[:, 0, 3] = speed * times if not rate else speed * np.sin(yaw) / rate
                    if rate:
                        truth[:, 1, 3] = speed * (1 - np.cos(yaw)) / rate
                    model = dict(s_omega=1.16, b_v=.03, s_v=1.1, wheel_offset_s=lag)
                    raw_speed = speed / model["s_v"]
                    raw_rate = (rate - model["b_v"] * raw_speed) / model["s_omega"]
                    wheels = np.column_stack((times + lag, np.full(len(times), raw_speed),
                                              times * 0, np.full(len(times), raw_rate)))
                    top_track = world @ truth @ ext @ mount
                    planes = {key: np.column_stack((times[::10], np.zeros((len(times[::10]), 3))))
                              for key in SENSORS}
                    # Outliers in one LiDAR and a world Z axis unrelated to gravity.
                    planes["front"][:6, 1:] = [2., .4, .6]
                    mounts = np.tile(mount, (4, 1, 1))
                    np.savez(path, track=np.column_stack((times, top_track.reshape(len(times), 16))),
                             wheels=wheels, old=ext, mounts=mounts, **planes)
                    run = load_run(path)
                    plane = ground_plane(run)
                    segment = slice(20, 221)
                    view = track_view(run, ext, model, plane, [("straight", segment)])
                    leveled_truth = plane["world_to_ground"] @ world @ truth
                    np.testing.assert_allclose(view["blue"], leveled_truth, atol=1e-12)
                    np.testing.assert_allclose(view["paths"][0]["orange"], leveled_truth[segment], atol=2e-6)
                    self.assertAlmostEqual(view["metrics"]["z_median"], 0., places=8)
                    self.assertLess(view["metrics"]["endpoint_mean"], .0002)
                    self.assertAlmostEqual(view["metrics"]["yaw_mean"], 0., places=8)
                    self.assertLess(view["motion"]["all"]["translation_rms_cm"], .0002)
                    self.assertAlmostEqual(view["motion"]["all"]["lateral_residual_rms_mps"], 0., places=8)
                    self.assertAlmostEqual(view["motion"]["all"]["yaw_rms_deg"], 0., places=8)

    def test_each_wheel_window_starts_at_lidar_xyz_and_stays_level(self):
        from gui.base_link_tracks import track_view

        times = np.arange(6.)
        wheels = np.column_stack((times, np.ones(len(times)), np.zeros((len(times), 2))))
        poses = np.array([
            pose_to_mat(dict(x=t, y=0., z=z, roll=.03, pitch=-.02, yaw=0.))
            for t, z in zip(times, (0., .15, .17, .22, .23, .18))
        ])
        run = dict(track=times[:, None], poses=poses, wheels=wheels)
        model = dict(s_omega=1., b_v=0., s_v=1., wheel_offset_s=0.)
        segments = [("straight", slice(1, 3)), ("straight", slice(3, 6))]
        view = track_view(run, np.eye(4), model, dict(world_to_ground=np.eye(4)), segments)

        for path in view["paths"]:
            segment, orange = path["segment"], path["orange"]
            np.testing.assert_array_equal(orange[0, :3, 3], view["blue"][segment.start, :3, 3])
            np.testing.assert_array_equal(orange[:, 2, 3], poses[segment.start, 2, 3])
            np.testing.assert_array_equal(orange[:, 2, :3], np.tile([0., 0., 1.], (len(orange), 1)))
        metrics = view["metrics"]
        self.assertAlmostEqual(metrics["endpoint_mean"], 3.)
        self.assertAlmostEqual(metrics["endpoint_max"], 4.)
        self.assertAlmostEqual(metrics["window_dz_mean"], 3.)
        self.assertAlmostEqual(metrics["window_dz_max"], 4.)
        self.assertAlmostEqual(metrics["z_max"], 23.)


class BaseLinkPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bag = make_bag(self.root)
        self.holdout = self.root / "holdout"
        self.holdout.mkdir()
        other = make_bag(self.holdout)
        self.holdout = other
        self.data, self.truth = motion_fixture()
        self.relative = self.root / "lidars.yaml"
        self.relative.write_text("sensor_kit_base_link: {}\n")
        self.out = self.root / "base"
        self.out.mkdir()

    def fake_extract(self, bag, output, *, relative, pure, workers=1):
        self.assertTrue(pure)
        self.assertEqual(relative, self.relative)
        np.savez(output, bag=str(bag), **self.data)
        np.savez(output.with_suffix(".scans.npz"), points=np.zeros((1, 4)), sizes=[1])

    def fake_lio(self, train, output, *, calibration, bias_only=False, workers=1):
        imu = json.loads(calibration.read_text())
        self.assertEqual(imu["frozen"], ["rz", "x", "y"])
        with np.load(train) as arrays:
            np.savez(output, **dict(dict(arrays), mode="corrected", imu_params=imu["params"],
                                    kit_imu=pose_to_mat(imu["candidate"])))

    def extractor(self):
        module = ModuleType("calib.extract_motion")
        module.extract = self.fake_extract
        return patch.object(calib, "extract_motion", module, create=True)

    def test_single_bag_imu_and_dual_holdout_preserve_training(self):
        train, holdout = self.out / "train.npz", self.out / "holdout.npz"
        self.fake_extract(self.bag, train, relative=self.relative, pure=True)
        self.fake_extract(self.holdout, holdout, relative=self.relative, pure=True)
        frozen = ("rz", "x", "y")
        single = calibrate_imu.calibrate(train, frozen=frozen)
        dual = calibrate_imu.calibrate(train, holdout, frozen)
        self.assertEqual(single["train_scores"], dual["train_scores"])
        self.assertEqual(single["candidate"], dual["candidate"])
        self.assertIsNone(single["holdout"])
        self.assertIsNone(single["holdout_scores"])
        self.assertEqual(dual["holdout"], str(self.holdout))
        self.assertEqual(dual["train_scores"], dual["holdout_scores"])
        self.assertLess(single["train_scores"]["candidate"]["gyro_rms_rad_s"][2], .002)
        with self.assertRaisesRegex(ValueError, "distinct bags"):
            calibrate_imu.calibrate(train, train)
        np.savez(holdout, **dict(self.data, bag=str(self.holdout), imu_prior=np.eye(4) * 2))
        with self.assertRaisesRegex(ValueError, "matching priors"):
            calibrate_imu.calibrate(train, holdout)

    def test_imu_cli_accepts_legacy_and_optional_holdout(self):
        out = self.out / "imu.json"
        for args, test in ((["train", "test", str(out)], Path("test")),
                           (["train", str(out), "--holdout", "test"], Path("test")),
                           (["train", str(out)], None)):
            with self.subTest(args=args), patch.object(calibrate_imu, "calibrate",
                    return_value={"candidate": {}, "imu_offset_s": 0}) as run, patch("builtins.print"):
                calibrate_imu.main(args)
                run.assert_called_once_with(Path("train"), test, [])
                self.assertTrue(out.is_file())

    def test_lo_cache_reuses_only_matching_extrinsics_and_complete_scans(self):
        from hashlib import sha256

        motion = self.out / "train_lo.npz"

        def cached(rebuild=False):
            digest = sha256(self.relative.read_bytes()).hexdigest()
            return base_link._pure_lo(self.bag, self.relative, digest, motion, rebuild, lambda: None)

        with self.extractor():
            self.assertFalse(cached())
            self.assertTrue(cached())
            self.relative.write_text("sensor_kit_base_link: {updated: {x: 0.1}}\n")
            self.assertFalse(cached())
            self.assertTrue(cached())
            self.assertFalse(cached(rebuild=True))
            motion.with_suffix(".scans.npz").unlink()
            self.assertFalse(cached())

    def test_base_link_runs_real_imu_and_adaptive_keyframes(self):
        progress = []
        with self.extractor(), patch.object(base_link.iterated_lio, "run", side_effect=self.fake_lio) as lio:
            result = base_link.run_base_link_calibration(
                self.bag, self.relative, output_dir=self.out, workers=8, progress_cb=lambda *event: progress.append(event))
        lio.assert_called_once()
        self.assertEqual(lio.call_args.kwargs["workers"], 4)
        self.assertEqual(result["method"], "lio_keyframes")
        self.assertEqual(result["motion_cache_hits"], {"train": False})
        self.assertEqual(result["cache_hits"], {"train": False, "lio": False})
        with self.extractor(), patch.object(base_link.iterated_lio, "run") as lio:
            hot = base_link.run_base_link_calibration(self.bag, self.relative, output_dir=self.out)
            lio.assert_not_called()
        self.assertEqual(hot["cache_hits"], {"train": True, "lio": True})
        self.assertEqual(hot["candidate"], result["candidate"])
        self.assertEqual(hot["wheel_intrinsics"], result["wheel_intrinsics"])
        self.assertIsNone(result["imu_calibration"]["holdout_scores"])
        self.assertIsNone(result["holdout_scores"])
        self.assertEqual(result["imu_calibration"]["frozen"], ["rz", "x", "y"])
        counts = result["keyframes"]
        for key in ("total", "straight", "left_turn", "right_turn"):
            self.assertGreater(counts[key], 0)
        self.assertEqual(result["wheel_intrinsics"]["wheel_offset_s"], 0.)
        self.assertAlmostEqual(result["wheel_intrinsics"]["s_omega"], 1., places=5)
        self.assertAlmostEqual(result["wheel_intrinsics"]["b_v"], 0., places=5)
        self.assertAlmostEqual(result["wheel_intrinsics"]["s_v"], 1., places=5)
        data = yaml.safe_load(Path(result["base_link_extrinsics_yaml"]).read_text())
        self.assertEqual(data["base_link"]["sensor_kit_base_link"], result["candidate"])
        np.testing.assert_allclose(pose_to_mat(result["candidate"]), self.truth, atol=1e-5)
        self.assertLess(result["self_check"]["motion"]["adapted"]["all"]["translation_rms_cm"], .001)
        self.assertEqual(result["factory_pose"], mat_to_pose(self.truth))
        self.assertEqual(result["factory_self_check"]["ground"]["top"]["median_z_cm"], 0.)
        self.assertLess(result["factory_self_check"]["motion"]["raw"]["all"]["translation_rms_cm"], .001)
        self.assertIsNone(result["factory_holdout_scores"])
        self.assertEqual(json.loads((self.out / "base_link_report.json").read_text()), hot)
        self.assertEqual(progress[-1][1], 1.0)

    def test_lio_cache_invalidates_on_input_changes_and_corrupt_output(self):
        train, holdout = self.out / "train.npz", self.out / "holdout.npz"
        for bag, path in ((self.bag, train), (self.holdout, holdout)):
            self.fake_extract(bag, path, relative=self.relative, pure=True)
        imu = self.out / "imu.json"
        data = calibrate_imu.calibrate(train, holdout, frozen=("rz", "x", "y"))
        imu.write_text(json.dumps(data))
        output = self.out / "corrected_lio.npz"

        def hit(*, rebuild=False, bias_only=False):
            return base_link._corrected_lio(train, holdout, imu, output, rebuild, lambda: None,
                                            bias_only=bias_only)[1]

        with patch.object(base_link.iterated_lio, "run", side_effect=self.fake_lio) as run:
            self.assertFalse(hit())
            self.assertTrue(hit())
            imu.write_text(json.dumps(data, sort_keys=True, indent=4))
            self.assertTrue(hit())
            data["params"][0] += .01
            imu.write_text(json.dumps(data))
            self.assertFalse(hit())
            for path in (train, holdout):
                original = path.stat()
                with np.load(path) as source:
                    fields = dict(source)
                fields["gyro"][0, 1] += .1
                np.savez(path, **fields)
                os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
                self.assertEqual(path.stat().st_size, original.st_size)
                self.assertFalse(hit())
            scans = train.with_suffix(".scans.npz")
            original = scans.stat()
            np.savez(scans, points=np.ones((1, 4)), sizes=[1])
            os.utime(scans, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertFalse(hit())
            self.assertTrue(hit())
            self.assertFalse(hit(rebuild=True))
            self.assertFalse(hit(bias_only=True))
            self.assertTrue(hit(bias_only=True))
            output.write_bytes(b"broken npz")
            self.assertFalse(hit(bias_only=True))
            self.assertTrue(hit(bias_only=True))
            self.assertEqual(run.call_count, 8)

    def test_base_link_holdout_scores_both_imu_and_frozen_wheel_model(self):
        with self.extractor(), patch.object(base_link.iterated_lio, "run", side_effect=self.fake_lio):
            result = base_link.run_base_link_calibration(
                self.bag, self.relative, output_dir=self.out, holdout_bag=self.holdout)
        self.assertEqual(result["imu_calibration"]["holdout"], str(self.holdout))
        self.assertIsNotNone(result["imu_calibration"]["holdout_scores"])
        self.assertIn("holdout_lo", result["artifacts"])
        self.assertEqual(result["self_check"], result["holdout_scores"])
        self.assertEqual(result["factory_pose"], mat_to_pose(self.truth))
        self.assertEqual(result["factory_self_check"], result["factory_holdout_scores"])

    def test_rotated_imu_projects_gyro_onto_leveled_yaw(self):
        # 90 deg rotation around Y maps sensor-kit +Z onto IMU -X (similar to Airy built-in IMU).
        prior = np.eye(4)
        prior[:3, :3] = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        gyro = np.array([[0.0, -0.5, 0.0, 0.0], [0.1, -0.8, 0.1, 0.0]])
        projected = base_link._project_gyro_yaw({"gyro": gyro, "imu_prior": prior}, np.eye(4))
        np.testing.assert_allclose(projected["gyro"][:, 3], [0.5, 0.8])
        np.testing.assert_allclose(gyro[:, 3], [0.0, 0.0])
