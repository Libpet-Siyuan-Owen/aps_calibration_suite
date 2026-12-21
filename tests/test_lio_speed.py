"""Numerical and process boundaries for the shared point cloud kernels."""
from hashlib import sha256
import multiprocessing
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from calib import _covariance as cov, align_relative_3d as align, extract_motion, iterated_lio as lio


def _cloud():
    rng = np.random.default_rng(76)
    return rng.normal(size=(5003, 3)) * [2., 2., .003]


def _fork_patches(workers):
    # The four-LiDAR path must not start any threads, even after threaded LIO.
    if workers == 1:
        with patch.object(align, "ThreadPoolExecutor", side_effect=AssertionError("nested pool")):
            patches = align.extract_planar_patches(_cloud())
    else:
        patches = align.extract_planar_patches(_cloud(), workers)
    return sha256(b"".join(x.tobytes() for x in patches)).digest()


def _load_in_child(_):
    return cov.covariance_function() is not cov.numpy_covariance


class CovarianceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        env = patch.dict(os.environ, XDG_CACHE_HOME=temp.name, APS_DISABLE_COVARIANCE_KERNEL="0")
        env.start()
        self.addCleanup(env.stop)
        cov._kernel.cache_clear()
        self.addCleanup(cov._kernel.cache_clear)
        rng = np.random.default_rng(904)
        self.points = rng.normal(size=(2049, 3))
        self.ids = rng.integers(len(self.points), size=(1003, 18), dtype=np.intp)

    def test_kernel_exact_and_cached(self):
        fn = cov.covariance_function()
        self.assertIsNot(fn, cov.numpy_covariance)
        for p in (self.points, self.points + 1e6, np.zeros_like(self.points)):
            near = p[self.ids]
            centered = near - near.mean(axis=1)[:, None, :]
            original = centered.transpose(0, 2, 1) @ centered / 18
            self.assertEqual(fn(p, self.ids).tobytes(), original.tobytes())
        library, = self.cache.rglob("*.so")
        self.assertIn(sha256(Path(cov.__file__).with_suffix(".c").read_bytes()).hexdigest(), library.name)
        cov._kernel.cache_clear()
        with patch.object(subprocess, "run", side_effect=AssertionError("redundant compilation")):
            self.assertIsNot(cov.covariance_function(), cov.numpy_covariance)

    def test_concurrent_first_use_publishes_one_library(self):
        with multiprocessing.get_context("fork").Pool(4) as pool:
            loaded = pool.map_async(_load_in_child, range(4), chunksize=1).get(timeout=30)
        self.assertEqual(loaded, [True] * 4)
        files = list((self.cache / "aps_calibration_suite").iterdir())
        self.assertEqual([p.suffix for p in files], [".so"])
        self.assertIsNot(cov.covariance_function(), cov.numpy_covariance)

    def test_disabled_missing_compiler_failed_build_unwritable_cache_and_failed_load(self):
        expected = cov.numpy_covariance(self.points, self.ids)
        blocked = self.cache / "file"
        blocked.touch()
        for fault in (patch.dict(os.environ, APS_DISABLE_COVARIANCE_KERNEL="1"),
                      patch.object(cov.shutil, "which", return_value=None),
                      patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cc")),
                      patch.dict(os.environ, XDG_CACHE_HOME=str(blocked)),
                      patch.object(cov.ctypes, "CDLL", side_effect=OSError("load failed"))):
            with self.subTest(fault=fault), fault:
                cov._kernel.cache_clear()
                fn = cov.covariance_function()
                self.assertIs(fn, cov.numpy_covariance)
                np.testing.assert_array_equal(fn(self.points, self.ids), expected)


class SpeedTests(unittest.TestCase):
    def test_patches_match_numpy_in_order(self):
        p = _cloud()
        with patch.dict(os.environ, APS_DISABLE_COVARIANCE_KERNEL="1"):
            expected = align.extract_planar_patches(p)
        self.assertGreater(len(expected[0]), 1000)
        with align.point_pool(4) as pool:
            for actual in (align.extract_planar_patches(p), align.extract_planar_patches(p, 3),
                           align.extract_planar_patches(p, 4, pool=pool)):
                for x, y in zip(actual, expected):
                    self.assertEqual(x.tobytes(), y.tobytes())

    def test_lo_registration_reuses_query_pool(self):
        rng = np.random.default_rng(26)
        p = rng.normal(size=(2301, 3))
        normals = rng.normal(size=p.shape)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        previous = (p, normals)
        current = (p + [.004, -.003, .007], normals)
        pose, count, residual = align.register(previous, current, np.eye(4))
        with align.point_pool(3) as pool, patch.object(pool, "map", wraps=pool.map) as tasks:
            actual, n, error = align.register(previous, current, np.eye(4), workers=3, pool=pool)
            self.assertGreater(tasks.call_count, 1)
        self.assertEqual((n, error), (count, residual))
        np.testing.assert_array_equal(actual, pose)

    def test_fork_after_threaded_use(self):
        expected = _fork_patches(4)
        with multiprocessing.get_context("fork").Pool(8) as pool:
            result = pool.map_async(_fork_patches, [1] * 8, chunksize=1).get(timeout=15)
            self.assertEqual(result, [expected] * 8)
            self.assertEqual(pool.apply_async(_fork_patches, (2,)).get(timeout=15), expected)

    def test_pool_budget_and_shutdown_on_exception(self):
        def fail(*args):
            pool = args[-1]
            if pool is not None:
                pool.submit(int, 1).result()
            raise ValueError("stopped")

        with (patch.object(lio, "_run", side_effect=fail) as run,
              patch.object(extract_motion, "_extract", side_effect=fail) as extract):
            for available, workers, expected in ((8, None, 4), (2, None, 2), (8, 1, 1)):
                with patch.object(lio, "default_workers", return_value=available), self.assertRaisesRegex(
                        ValueError, "stopped"):
                    if workers is None:
                        lio.run(None, None, calibration=None, bias_only=False)
                    else:
                        lio.run(None, None, workers=workers)
                self.assertEqual(run.call_args.args[-2], expected)
                self.assertEqual(run.call_args.args[-1] is None, expected == 1)
            with self.assertRaisesRegex(ValueError, "stopped"):
                extract_motion.extract(None, None, None, pure=True, workers=3)
            self.assertEqual(extract.call_args.args[-2], 3)
        self.assertFalse(any(t.name.startswith("aps-points") for t in threading.enumerate()))

    def test_filter_exact_ties_match_original_tree_and_parallel_state(self):
        # Equal distances, opposite offsets. The two tree layouts visit different
        # leaves first. A different choice changes both the gradient and pose.
        grid = np.indices((17, 19)).reshape(2, -1).T
        points = np.c_[grid, np.zeros(len(grid))]
        normals = np.tile([0., 0., 1.], (len(points), 1))
        ref = np.vstack([points + normals / 64, points - normals / 64])
        local = [(ref, np.vstack([normals, normals]))]
        original = cKDTree(ref).query(points)[1]
        fast = cKDTree(ref, balanced_tree=False, compact_nodes=False).query(points, k=2)[1][:, 0]
        self.assertTrue(np.any(original != fast))

        def update(workers):
            f = lio.Filter(np.tile([0., 0., 0., 0., 0., 9.80665], (80, 1)), np.zeros(6))
            return f.update(local, points, normals, workers=workers), vars(f)

        # Independent oracle uses the original one-neighbour search each iteration.
        def legacy(query, world, workers, pool):
            d, idx = cKDTree(ref).query(world)
            return np.c_[d, np.full_like(d, np.inf)], np.c_[idx, idx]

        with patch.object(lio, "ordered_blocks", side_effect=legacy):
            quality, state = update(1)
        for workers in (1, 4):
            result, actual = update(workers)
            self.assertEqual(result, quality)
            for name, value in state.items():
                np.testing.assert_array_equal(actual[name], value, err_msg=name)


if __name__ == "__main__":
    unittest.main()
