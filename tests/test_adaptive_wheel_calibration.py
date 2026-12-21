"""Synthetic regressions for the offline wheel calibration and holdout scoring."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from calib.adaptive_wheel_calibration import (PRIMARY, SECONDARY, affine_wheel_motion,
                                        fit_heading, fit_joint, main,
                                        score_both, select_with_straight_quota,
                                        sliding_pairs, wheel_deltas, window_data)
from calib.calibrate_base import groups, wheel_poses, windows


class AdaptiveWheelTests(unittest.TestCase):
    def test_cli_output_isolated_and_defaults_preserved(self):
        def fake_train(train_id, previous, lio_dir):
            return {"train": train_id, "modes": {"lo": {}, "lio": {}}}

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "dual"
            default_out = root / "adaptive_wheel"
            default_out.mkdir(parents=True)
            (root / "calibration_report.json").write_text("{}")
            names = ["report.json", f"candidate_{PRIMARY}_lo.yaml", f"candidate_{PRIMARY}_lio.yaml"]
            for name in names:
                (default_out / name).write_text("original")
            lio_dir = root / "experiment"
            out = lio_dir / "adaptive_wheel"
            with patch("calib.adaptive_wheel_calibration.ROOT", root), \
                 patch("calib.adaptive_wheel_calibration.train_fold", side_effect=fake_train) as train, \
                 patch("calib.adaptive_wheel_calibration.validate_fold"), \
                 patch("calib.adaptive_wheel_calibration.compare_folds", return_value={}), \
                 patch("calib.adaptive_wheel_calibration.write_candidate") as candidate, \
                 patch("builtins.print"):
                main(["--lio-dir", str(lio_dir), "--out", str(out)])
                self.assertEqual([call.args for call in train.call_args_list],
                                 [(PRIMARY, {}, lio_dir), (SECONDARY, {}, lio_dir)])
                self.assertEqual(json.loads((out / "report.json").read_text())["primary_train"], PRIMARY)
                self.assertEqual([call.args[:2] for call in candidate.call_args_list],
                                 [(out, "lo"), (out, "lio")])
                for name in names:
                    self.assertEqual((default_out / name).read_text(), "original")

                train.reset_mock()
                candidate.reset_mock()
                main([])
                self.assertEqual([call.args for call in train.call_args_list],
                                 [(PRIMARY, {}, root), (SECONDARY, {}, root)])
                self.assertEqual(json.loads((default_out / "report.json").read_text())["primary_train"],
                                 PRIMARY)
                self.assertEqual([call.args[:2] for call in candidate.call_args_list],
                                 [(default_out, "lo"), (default_out, "lio")])

    def test_recovers_heading_speed_and_tilted_hand_eye(self):
        t = np.arange(0., 30.01, .02)
        raw = np.c_[t, .45 + .19 * np.cos(.37 * t), .03 * np.sin(.51 * t),
                    .32 * np.sin(.71 * t) + .1 * np.cos(.22 * t)]
        s_omega, b_v, s_v = 1.08, -.026, 1.037
        corrected = raw.copy()
        corrected[:, 3] = s_omega * raw[:, 3] + b_v * raw[:, 1]
        corrected[:, 1] *= s_v
        stamps = t[::5] + .013
        stamps = stamps[stamps <= t[-1]]
        vehicle = wheel_poses(corrected, stamps)

        level = np.eye(4)
        level[:3, :3] = Rotation.from_euler("xyz", [.031, -.024, .4]).as_matrix()
        level[:3, 3] = [.15, .04, 1.65]
        truth = level.copy()
        truth[:3, :3] = Rotation.from_euler("z", -.16).as_matrix() @ level[:3, :3]
        truth[:2, 3] = [.27, -.09]
        run = dict(track=stamps[:, None], poses=vehicle @ truth, wheels=raw)
        pairs = sliding_pairs(run, 0.)
        intervals, k, dt = window_data(run, pairs, 0.)
        mask = groups((wheel_deltas(raw, intervals), k, dt))["all"]
        models = fit_heading(raw, intervals, k, dt, level, mask)["models"]
        affine = models["affine"]
        np.testing.assert_allclose([affine["s_omega"], affine["b_v"]], [s_omega, b_v],
                                   rtol=0., atol=1e-12)
        self.assertLess(affine["training_yaw_rate_rms_deg_s"], 1e-10)
        self.assertGreater(models["proportional"]["training_yaw_rate_rms_deg_s"], .1)
        d, longitudinal = affine_wheel_motion(raw, intervals, affine)
        fit, scale, diagnostics = fit_joint(d, k, dt, longitudinal, level)
        np.testing.assert_allclose(fit, truth, rtol=0., atol=1e-10)
        self.assertAlmostEqual(scale, s_v, places=10)
        self.assertEqual(diagnostics["4"]["rank"], 4)

    def test_straight_quota_keeps_four_or_all_available(self):
        # High-information turns alone would exhaust this budget.
        blocks = np.array([100. * np.eye(4)] * 6 + [.01 * np.eye(4)] * 6)
        for straight_count in (0, 2, 6):
            with self.subTest(straight_count=straight_count):
                straight = np.arange(len(blocks)) >= len(blocks) - straight_count
                chosen = select_with_straight_quota(blocks, straight, budget=6)
                self.assertEqual(len(set(chosen)), 6)
                self.assertEqual(int(straight[chosen].sum()), min(straight_count, 4))

    def test_both_scores_use_one_pose_and_fixed_raw_masks(self):
        t = np.arange(0., 8.001, .01)
        raw_wheels = np.c_[t, np.full(len(t), .4), np.zeros(len(t)), np.full(len(t), .024)]
        corrected = raw_wheels.copy()
        corrected[:, 3] = 2. * raw_wheels[:, 3] + .06 * raw_wheels[:, 1]
        corrected[:, 1] *= 1.2
        stamps = t[::10]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", -.2).as_matrix()
        pose[:2, 3] = [.25, -.1]
        run = dict(track=stamps[:, None], poses=wheel_poses(corrected, stamps) @ pose,
                   wheels=raw_wheels)
        pairs = sliding_pairs(run, 0.)
        intervals, k, dt = window_data(run, pairs, 0.)
        raw = wheel_deltas(raw_wheels, intervals), k, dt
        for actual, expected in zip(raw, windows(run, 0.)):
            np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)
        masks = groups(raw)
        identity = score_both(raw_wheels, intervals, raw, masks, pose, dict(s_omega=1., b_v=0.), 1.)
        self.assertEqual(identity["adapted"], identity["raw"])
        score = score_both(raw_wheels, intervals, raw, masks, pose, dict(s_omega=2., b_v=.06), 1.2)
        self.assertEqual(score["raw"], identity["raw"])
        self.assertEqual(score["adapted"]["straight"]["n"], len(dt))
        self.assertEqual(score["adapted"]["left"]["n"], 0)
        for metric in ("translation_rms_cm", "lateral_rms_mps", "yaw_rms_deg", "yaw_rate_rms_deg_s"):
            self.assertLess(score["adapted"]["all"][metric], 1e-10)
        self.assertGreater(score["raw"]["all"]["translation_rms_cm"], 5.)
        self.assertAlmostEqual(score["raw"]["all"]["yaw_rate_rms_deg_s"], np.degrees(.048))


if __name__ == "__main__":
    unittest.main()
