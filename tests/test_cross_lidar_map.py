import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from calib.check_cross_lidar_map import (
    MAP_RADIUS_NS,
    LocalFrame,
    corrections,
    refine,
    residual_stats,
    scan_velocities,
    window_indices,
)
from calib.check_lidar_extrinsics import inverse, transform


class CrossLidarMapTest(unittest.TestCase):
    def test_recovers_all_six_mount_corrections_with_ground_and_orthogonal_walls(self):
        a, b = np.meshgrid(np.linspace(-1.5, 1.5, 13), np.linspace(-1.2, 1.2, 11))
        grid = np.column_stack((a.ravel(), b.ravel(), np.zeros(a.size)))
        axes = np.eye(3)
        origin = np.array([3.0, 3.0, -1.5])
        reference = np.concatenate([grid @ np.roll(axes, axis, axis=1) + origin
                                    for axis in range(3)])
        normals = np.repeat(np.roll(axes, 1, axis=0), len(grid), axis=0)
        prior_rotation = Rotation.from_euler("xyz", [10, -15, 25], degrees=True).as_matrix()
        prior = transform(prior_rotation, np.array([0.8, -0.2, 0.4]))
        angles_deg = np.array([0.67, -0.43, 0.35])
        translation_m = np.array([0.022, -0.018, 0.031])
        truth = transform(Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
                          @ prior_rotation, prior[:3, 3] + translation_m)
        to_sensor = inverse(truth)
        frames = []
        for shift in (np.zeros(3), np.array([0.7, -0.2, 0.3])):
            points = reference + shift
            frames.append(LocalFrame(points @ to_sensor[:3, :3].T + to_sensor[:3, 3],
                                     normals @ to_sensor[:3, :3].T, points, normals))

        fitted, fit = refine(frames, prior)
        np.testing.assert_allclose(fitted, truth, atol=1e-8, rtol=0)
        np.testing.assert_allclose(list(corrections(fitted, prior).values()),
                                   np.r_[angles_deg, 100 * translation_m], atol=1e-6)
        self.assertTrue(fit["converged"])
        self.assertEqual(fit["information"]["rank"], 6)
        self.assertTrue(fit["information"]["all_six_well_conditioned"])
        self.assertGreater(fit["information"]["delta_z_conditional_information"], 0)

        ground_only = [LocalFrame(reference[:len(grid)], normals[:len(grid)],
                                  reference[:len(grid)], normals[:len(grid)])] * 2
        with self.assertRaisesRegex(ValueError, "underconstrained"):
            refine(ground_only, np.eye(4))

    def test_time_window_is_inclusive_to_the_nanosecond_and_filters_bad_frames(self):
        center = 1_797_233_445_123_456_789
        offsets = np.array([-MAP_RADIUS_NS - 1, -MAP_RADIUS_NS, -MAP_RADIUS_NS + 1, 0,
                            MAP_RADIUS_NS - 1, MAP_RADIUS_NS, MAP_RADIUS_NS + 1])
        flags = np.array([0, 0, 8, 0, 2, 0, 0])
        np.testing.assert_array_equal(window_indices(center + offsets, flags, center), [1, 3, 5])
        self.assertEqual(len(window_indices(center + offsets, flags, center + 3 * MAP_RADIUS_NS)), 0)

    def test_residual_statistics_split_ground_and_structure_at_strict_threshold(self):
        stats = residual_stats(np.array([-0.003, 0.004, -0.012, 0.005]),
                               np.array([0.86, -0.99, 0.85, -0.85]))
        self.assertEqual(stats["overall"]["count"], 4)
        self.assertAlmostEqual(stats["overall"]["median_abs_mm"], 4.5)
        self.assertAlmostEqual(stats["overall"]["rms_mm"], np.sqrt(194 / 4))
        for group, median, rms in (("ground", 3.5, np.sqrt(25 / 2)),
                                   ("structure", 8.5, np.sqrt(169 / 2))):
            self.assertEqual(stats[group]["count"], 2)
            self.assertAlmostEqual(stats[group]["median_abs_mm"], median)
            self.assertAlmostEqual(stats[group]["rms_mm"], rms)
        self.assertIsNone(residual_stats(np.array([0.0]), np.ones(1))["structure"]["rms_mm"])

    def test_velocity_uses_only_native_qualified_adjacent_intervals(self):
        times = np.arange(5, dtype=np.int64) * 100_000_000
        positions = np.column_stack(([0.0, 0.1, 20.0, 0.4, 0.7], np.zeros((2, 5)).T))
        poses = transform(np.repeat(np.eye(3)[None], 5, axis=0), positions)
        velocities = scan_velocities(dict(times_ns=times, poses=poses, flags=np.array([0, 0, 8, 0, 0])))
        self.assertEqual(set(velocities), {0, 1, 3, 4})
        for index, speed in ((0, 1), (1, 1), (3, 3), (4, 3)):
            np.testing.assert_allclose(velocities[index][0], np.zeros(3))
            np.testing.assert_allclose(velocities[index][1], [speed, 0, 0])
