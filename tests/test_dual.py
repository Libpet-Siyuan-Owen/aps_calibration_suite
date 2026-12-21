"""Synthetic invariants for the independent odometry and calibration stages."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from calib.calibrate_imu import optimize, extrinsic, predict
from calib.iterated_lio import Filter
from calib.calibrate_base import increments, fit, wheel_poses, residuals


class DualTests(unittest.TestCase):
    def test_planar_specific_force(self):
        t = np.arange(0., 42., .1)
        prior = np.eye(4)
        prior[2, 3] = .37
        truth = np.array([.01, -.02, .11, .15, -.08, .041,
                          .001, -.002, .003, .03, -.04, .01, .04, -.03])
        def motion(q):
            R = Rotation.from_euler("z", .7*np.sin(q) + .3*q)
            zero = np.zeros_like(q)
            w = np.c_[zero, zero, .7*np.cos(q)+.3]
            alpha = np.c_[zero, zero, -.7*np.sin(q)]
            acc = np.c_[np.sin(q*.7), np.cos(q*1.7), zero]
            return R.inv(), w, alpha, acc

        def raw(q):
            u = q - truth[5]
            inv, w, alpha, a = motion(u)
            r = np.array([.15, -.08, .37])
            up = [.04, -.03, np.sqrt(9.80665**2-.05**2)]
            centripetal = -(w[:, 2]**2)[:, None]*[.15, -.08, 0.]
            f = inv.apply(a+up) + np.cross(alpha, r) + centripetal
            rot = Rotation.from_euler("xyz", truth[:3]).inv()
            return np.c_[rot.apply(w)+truth[6:9], rot.apply(f)+truth[9:12]]

        ref = (t, *motion(t), raw)
        result, _ = optimize(ref, prior, np.ones(len(t), dtype=bool))
        np.testing.assert_allclose(result, truth, atol=1e-6)
        self.assertEqual(extrinsic(prior, result)[2, 3], .37)
        other = prior.copy()
        other[2, 3] += 2.
        np.testing.assert_allclose(predict(ref, other, result), predict(ref, prior, result))
        locked, _ = optimize(ref, prior, np.ones(len(t), dtype=bool), ("x", "y", "rz"))
        np.testing.assert_array_equal(locked[2:5], 0.)

    def test_static_filter_and_update(self):
        raw = np.tile([0., 0., 0., 0., 0., 9.80665], (101, 1))
        f = Filter(raw, np.zeros(6))
        f.propagate(np.c_[np.linspace(0, .5, len(raw)), raw], 0., .5)
        np.testing.assert_allclose(f.pose(), np.eye(4), atol=1e-12)
        rng = np.random.default_rng(3)
        points = rng.uniform(-4, 4, (900, 3))
        normals = np.tile(np.eye(3), (300, 1))
        f.p += [.012, .006, -.007]
        f.update([(points, normals)], points, normals)
        self.assertLess(np.linalg.norm(f.p), .001)
        self.assertGreater(np.linalg.eigvalsh(f.cov).min(), 0)

    def test_squared_kernel_limits_one_sided_outlier_pull(self):
        raw = np.tile([0., 0., 0., 0., 0., 9.80665], (101, 1))
        filt = Filter(raw, np.zeros(6))
        filt.cov[3, 3] = .05**2
        grid = np.indices((20, 20)).reshape(2, -1).T
        reference = np.c_[np.zeros(len(grid)), (grid - 9.5) * .4]
        normals = np.tile([1., 0., 0.], (len(grid), 1))
        scan = reference.copy()
        scan[grid.sum(axis=1) % 2 == 0, 0] = .04

        def stationarity(x, exponent):
            # With this symmetric grid only x translation is excited.
            residual = scan[:, 0] + x
            return x + np.sum(residual / (1. + (residual / .025)**2)**exponent)

        count, _ = filt.update([(reference, normals)], scan, normals)
        self.assertEqual(count, len(scan))
        self.assertTrue(filt.last_update_converged)
        self.assertLessEqual(filt.last_update_iterations, 20)
        self.assertGreater(filt.last_update_iterations, 7)
        squared = brentq(stationarity, -.01, 0., args=(2,))
        linear = brentq(stationarity, -.04, 0., args=(1,))
        self.assertAlmostEqual(filt.p[0], squared, delta=1e-4)
        self.assertLess(abs(filt.p[0]), abs(linear) / 4.)

    def test_update_reports_exhausted_iteration_limit(self):
        raw = np.tile([0., 0., 0., 0., 0., 9.80665], (101, 1))
        filt = Filter(raw, np.zeros(6))
        points = np.c_[np.zeros(120), np.arange(120) * .4, np.zeros(120)]
        normals = np.tile([1., 0., 0.], (len(points), 1))
        step = np.zeros(15)
        step[3] = .0002
        with patch("calib.iterated_lio.np.linalg.solve", return_value=step) as solve:
            count, residual = filt.update([(points, normals)], points, normals)
        self.assertEqual((count, solve.call_count, filt.last_update_iterations), (120, 20, 20))
        self.assertAlmostEqual(residual, 19 * step[3])
        self.assertFalse(filt.last_update_converged)

    def test_hand_eye_direction(self):
        t = np.arange(0, 30, .1)
        wheels = np.c_[t, .4+.25*np.cos(t), t*0., .3*np.sin(t)]
        d = wheel_poses(wheels, t)
        x = np.eye(4)
        x[:3, 3] = [-.15, .05, 1.8]
        x[:3, :3] = Rotation.from_euler("z", -.02).as_matrix()
        k = d @ x
        win = increments(d, 10), increments(k, 10), t[10:] - t[:-10]
        level = np.eye(4)
        level[2, 3] = 1.8
        result, _, _ = fit(win, level, np.ones(len(t)-10, dtype=bool), False)
        np.testing.assert_allclose(result, x, atol=1e-6)
        np.testing.assert_allclose(residuals(win, result)[0], 0., atol=1e-6)


if __name__ == "__main__":
    unittest.main()
