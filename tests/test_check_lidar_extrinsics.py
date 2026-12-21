import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from calib.check_lidar_extrinsics import (
    DEGENERATE,
    SENSORS,
    WINDOW_NS,
    conjugate,
    diagnose,
    ground_metrics,
    interpolate_poses,
    inverse,
    lidar_windows,
    motion_metrics,
    pair_windows,
    transform,
)


def planar_motion(yaw, x, y):
    return transform(Rotation.from_euler("z", yaw).as_matrix(),
                     np.stack((x, y, np.zeros_like(yaw)), axis=-1))


class LidarExtrinsicsTest(unittest.TestCase):
    def test_se3_interpolation_removes_13_ms_phase(self):
        time = np.arange(40, dtype=np.int64) * 100_000_000
        phase = 13_200_000

        def trajectory(t):
            # Accelerate around a screw with an offset rotation center.
            s = t * 1e-9
            angle = 0.15 * s + 0.12 * s**2
            return planar_motion(angle, 3 * np.sin(angle), 3 * (1 - np.cos(angle)))

        # Constant screw motion within each interval must interpolate exactly.
        angle = 0.4 * (time + phase) * 1e-9
        poses = planar_motion(angle, 3 * np.sin(angle), 3 * (1 - np.cos(angle)))
        aligned, _, _ = interpolate_poses(time + phase, poses, time[1:])
        target_angle = 0.4 * time[1:] * 1e-9
        np.testing.assert_allclose(
            aligned, planar_motion(target_angle, 3 * np.sin(target_angle),
                                   3 * (1 - np.cos(target_angle))), atol=1e-12)

        target = trajectory(time[1:])
        late = trajectory(time[1:] + phase)
        aligned, _, _ = interpolate_poses(time + phase, trajectory(time + phase), time[1:])

        def increments(p):
            return inverse(p[:-10]) @ p[10:]

        raw = motion_metrics(increments(target), increments(late))["rms"]
        corrected = motion_metrics(increments(target), increments(aligned))["rms"]
        self.assertGreater(raw["angle_deg"], 0.15)
        self.assertGreater(raw["translation_3d_cm"], 0.8)
        self.assertLess(corrected["angle_deg"], 1e-10)
        self.assertLess(corrected["translation_3d_cm"], 1e-10)

    def setUp(self):
        phase = np.linspace(0, 2 * np.pi, 120)
        self.motion = planar_motion(0.4 * np.sin(phase), 0.55 + 0.25 * np.cos(phase),
                                    0.1 * np.sin(phase * 2))
        self.mount = transform(Rotation.from_euler("xyz", [0.3, -1.52, 0.5]).as_matrix(),
                               np.array([0.76, -0.1, -1.02]))

    def test_all_six_pairs_match_with_true_extrinsics(self):
        mounts = [np.eye(4), self.mount, inverse(self.mount), self.mount @ self.mount]
        raw = [conjugate(self.motion, inverse(mount)) for mount in mounts]
        for i in range(len(mounts)):
            for j in range(i + 1, len(mounts)):
                result = motion_metrics(conjugate(raw[i], mounts[i]), conjugate(raw[j], mounts[j]))
                self.assertEqual(result["count"], len(self.motion))
                for value in result["rms"].values():
                    self.assertLess(value, 1e-10)

    def test_residual_detects_and_recovers_one_degree_and_two_centimeters(self):
        for axis in range(3):
            with self.subTest(axis=axis):
                degrees = np.zeros(3)
                degrees[axis] = 1.0
                shift = np.array([0.012, -0.016, 0.0])
                rotation = Rotation.from_euler("xyz", degrees, degrees=True).as_matrix()
                true = transform(rotation @ self.mount[:3, :3], self.mount[:3, 3] + shift)
                raw = conjugate(self.motion, inverse(true))
                result = motion_metrics(self.motion, conjugate(raw, self.mount))["rms"]
                self.assertGreater(result["translation_3d_cm"], 0.3)
                if axis < 2:
                    self.assertGreater(result["angle_deg"], 0.2)
                fit = diagnose(self.motion, raw, self.mount)
                self.assertEqual(fit["status"], "ok")
                self.assertEqual(fit["rank"], 5)
                self.assertGreater(fit["condition_number"], 1)
                self.assertIsNone(fit["delta_z_cm"])
                np.testing.assert_allclose(list(fit["corrections"].values()),
                                           np.r_[degrees, shift[:2] * 100], atol=1e-6)

    def test_straight_motion_is_rank_deficient_for_diagnosis(self):
        raw = conjugate(planar_motion(np.zeros(10), np.ones(10), np.zeros(10)), inverse(self.mount))
        reference = conjugate(raw, self.mount)
        fit = diagnose(reference, raw, self.mount)
        self.assertEqual(fit["status"], "rank_deficient")
        self.assertIsNone(fit["condition_number"])
        self.assertIsNone(fit["corrections"])

    def test_ground_planes_use_one_kit_frame_and_common_time_span(self):
        mounts = dict(zip(SENSORS, (np.eye(4), self.mount, inverse(self.mount), self.mount @ self.mount)))
        plane = np.array([0.02, -0.01, 1, 1.8])
        tracks = {
            s: dict(planes=np.tile(plane @ mount, (2, 1)),
                    ground_times_ns=np.array([100_000_000, 200_000_000]))
            for s, mount in mounts.items()
        }
        tracks["right"]["ground_times_ns"][1] += 45_000_000
        result = ground_metrics(tracks, mounts)
        self.assertEqual(result["all_four_common"]["count"], 1)
        self.assertLess(result["all_four_common"]["height_span_rms_cm"], 1e-10)
        self.assertLess(result["all_four_common"]["max_normal_angle_rms_deg"], 1e-10)
        for sensor in SENSORS:
            self.assertAlmostEqual(result["sensors"][sensor]["height_cm"]["p50"], -180)

    def test_common_gate_rejects_bad_interior_and_interpolation_brackets(self):
        times = np.arange(45, dtype=np.int64) * 100_000_000
        phase = 13_200_000
        poses = planar_motion(np.zeros(len(times)), times * 1e-9, np.zeros(len(times)))
        flags = np.zeros(len(times), dtype=int)
        top = dict(times_ns=times, poses=poses, flags=flags.copy())
        other = dict(times_ns=times + phase, poses=poses, flags=flags.copy())
        other["flags"][[5, 15]] = DEGENERATE
        starts = np.array([times[1], times[16], times[30], times[32]])
        self.assertEqual(starts[-1] + WINDOW_NS, times[42])
        top_window = lidar_windows(top, starts)
        other_window = lidar_windows(other, starts)
        np.testing.assert_array_equal(other_window[1], [False, False, True, True])
        # The last window is stationary for the second scanner only.
        other["poses"][32:] = other["poses"][32]
        other_window = lidar_windows(other, starts)
        a, b, counts = pair_windows(top_window, other_window)
        self.assertEqual(counts, dict(total=4, failed_quality=2,
                                      failed_motion_after_quality=1, accepted=1))
        self.assertEqual(len(a), len(b))


if __name__ == "__main__":
    unittest.main()
