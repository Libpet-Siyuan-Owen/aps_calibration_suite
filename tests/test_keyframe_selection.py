"""Synthetic coverage for the steady-window gates and planar information model."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from calib.keyframe_selection import (LAG, LIMITS, MAX_S, MIN_S, gate_windows, greedy_select,
                                information_blocks, nonoverlapping_pairs, observability,
                                planar_jacobians)


def arc_jacobians(turn, dt):
    # Constant forward speed, no lateral speed, and a common sensor lever and yaw.
    angle = turn * dt
    distance = .5 * dt * np.sinc(angle / (2 * np.pi))
    forward = distance[:, None] * np.column_stack((np.cos(angle / 2), np.sin(angle / 2)))
    d = np.tile(np.eye(4), (len(dt), 1, 1))
    d[:, :3, :3] = Rotation.from_euler("z", angle).as_matrix()
    d[:, :2, 3] = forward
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("z", .12).as_matrix()
    truth[:3, 3] = [.18, -.06, 1.8]
    return planar_jacobians(np.linalg.inv(truth) @ d @ truth, forward, dt, .12)


class KeyframeTests(unittest.TestCase):
    def test_bounded_nonoverlapping_windows_skip_gap(self):
        times = np.r_[np.arange(31) / 10, 6. + np.arange(29) / 10]
        pairs = nonoverlapping_pairs(times)
        start, end = times[pairs].T
        np.testing.assert_allclose(start, [0., 1., 2., 6., 7., 8.])
        np.testing.assert_allclose(end, [1., 2., 3., 7., 8., 8.8])
        self.assertTrue(np.all(start[1:] >= end[:-1]))
        self.assertTrue(np.all((end - start >= MIN_S) & (end - start <= MAX_S)))

    def test_each_gate_rejects_its_own_failure(self):
        times = np.linspace(.2, 1.2, 11)
        wt = np.linspace(0., 1.5, 151)
        base = np.column_stack((wt, np.full(len(wt), .4), np.zeros((len(wt), 2))))
        pairs = np.array([[0, 10]])
        for failed in (None, *LIMITS):
            with self.subTest(failed=failed):
                wheel = base.copy()
                icp = np.full(10, .004)
                laser = np.zeros(10)
                imu = np.zeros(10)
                if failed == "min_forward_speed_mps":
                    wheel[:, 1] = .08
                elif failed == "max_linear_accel_mps2":
                    wheel[:, 1] += .3 * (wt - LAG)
                elif failed == "max_angular_accel_rad_s2":
                    wheel[:, 3] = .45 * wt
                elif failed == "max_icp_residual_m":
                    icp[-1] = .009
                elif failed == "max_imu_yaw_rate_rms_deg_s":
                    imu[:] = np.deg2rad(.4)
                passed, _ = gate_windows(pairs, times, wheel, icp, laser, imu)
                np.testing.assert_array_equal(passed[0], [key != failed for key in LIMITS])

    def test_analytic_jacobian_matches_finite_difference(self):
        k = np.eye(4)
        k[:3, :3] = Rotation.from_euler("z", -.27).as_matrix()
        k[:2, 3] = [.31, -.15]
        dp = np.array([.28, -.04])
        duration = .91
        nominal = np.array([.18, -.06, .12, 1.])

        def residual(params):
            yaw = Rotation.from_euler("z", params[2]).as_matrix()[:2, :2]
            return ((np.eye(2) - k[:2, :2]) @ params[:2] + yaw @ k[:2, 3]
                    - params[3] * dp) / duration

        steps = 1e-6 * np.eye(4)
        expected = np.column_stack([(residual(nominal + step) - residual(nominal - step))
                                    / 2e-6 for step in steps])
        actual = planar_jacobians(k[None], dp[None], np.array([duration]), nominal[2])[0]
        np.testing.assert_allclose(actual, expected, atol=1e-9)
        info = observability(arc_jacobians(np.array([-.25, .25]), np.ones(2)))
        np.testing.assert_allclose(np.array(info["4"]["information_matrix"])[:3, :3],
                                   info["3"]["information_matrix"])

    def test_symmetric_turns_improve_four_dimensional_observability(self):
        dt = np.tile(np.linspace(.6, 1.2, 9), 2)
        right = observability(arc_jacobians(np.full(len(dt), -.25), dt))["4"]
        both = observability(arc_jacobians(np.repeat([-.25, .25], len(dt) // 2), dt))["4"]
        self.assertGreater(both["sigma_min"], .2)
        self.assertLess(right["sigma_min"], .01 * both["sigma_min"])
        self.assertEqual(right["rank"], 2)
        self.assertIsNone(right["condition_number"])
        self.assertEqual(both["rank"], 4)

    def test_greedy_prioritizes_missing_turn_with_imbalanced_pool(self):
        turns = np.r_[np.full(20, -.25), .25]
        jac = arc_jacobians(turns, np.ones(len(turns)))
        order = greedy_select(information_blocks(jac), 4)
        self.assertEqual(set(turns[order[:2]]), {-.25, .25})
        self.assertEqual(len(set(order)), 4)
        self.assertEqual(observability(jac[order[:2]])["4"]["rank"], 4)


if __name__ == "__main__":
    unittest.main()
