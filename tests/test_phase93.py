"""Cold dual-recording cache, process-pool and cancellation regressions."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

from calib import base_link
from calib import calibrate_four_lidars_joint as joint
from calib._calibration_runtime import CalibrationCancelled
from test_calibrate_four_lidars_joint import fixture_mounts, fixture_tracks, make_bag


def _await_file(path):
    deadline = monotonic() + 15
    while not path.exists():
        if monotonic() > deadline:
            raise TimeoutError(f"Worker rendezvous timed out: {path}")
        sleep(.02)


def _track_worker(bag, sensor, path, key):
    if sensor == "front":
        peer = "holdout" if bag.name == "train" else "train"
        (bag.parent / f"{bag.name}.pid").write_text(str(os.getpid()))
        _await_file(bag.parent / f"{peer}.pid")
    joint.save_cache(path, key=key, **fixture_tracks()[sensor])


def _tf_worker(bag, path, key):
    joint.save_cache(path, key=key, **fixture_mounts())


def _failing_track_worker(bag, sensor, path, key):
    path.write_bytes(b"incomplete")
    if sensor == "front":
        raise ValueError("track worker failed")
    _await_file(bag / "never")


def _block_worker(bag, path):
    path.write_bytes(b"incomplete")
    (bag.parent / "started").touch()
    try:
        _await_file(bag / "never")
    finally:
        (bag.parent / "worker-finished").touch()


def _blocking_track_worker(bag, sensor, path, key):
    _block_worker(bag, path)


def _lo_worker(bag, relative, digest, path, rebuild, *, workers):
    (bag.parent / f"{bag.name}.workers").write_text(str(workers))
    peer = "holdout" if bag.name == "train" else "train"
    (bag.parent / f"{bag.name}.pid").write_text(str(os.getpid()))
    _await_file(bag.parent / f"{peer}.pid")
    path.write_bytes(bag.name.encode())
    path.with_suffix(".scans.npz").write_bytes(b"scans")
    base_link.write_json(path.with_suffix(".cache.json"), dict(
        key=base_link._pure_lo_key(bag, digest), lo=base_link._signature(path),
        scans=base_link._signature(path.with_suffix(".scans.npz"))))
    return False


def _failing_lo_worker(bag, relative, digest, path, rebuild, *, workers):
    path.write_bytes(b"incomplete")
    if bag.name == "holdout":
        raise ValueError("LO worker failed")
    _await_file(bag / "never")


def _blocking_lo_worker(bag, relative, digest, path, rebuild, *, workers):
    _block_worker(bag, path)


class DualRecordingTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.train = make_bag(self.root).rename(self.root / "train")
        self.holdout = make_bag(self.root).rename(self.root / "holdout")
        self.out = self.root / "output"
        self.out.mkdir()
        self.relative = self.root / "lidars.yaml"
        self.relative.write_text("{}")
        self.digest = sha256(self.relative.read_bytes()).hexdigest()
        self.lo_paths = [self.out / "train_lo.npz", self.out / "holdout_lo.npz"]

    def stores(self, locks):
        stores = [joint.ArtifactStore(self.train, root=self.out / "tracks_train"),
                  joint.ArtifactStore(self.holdout, root=self.out / "tracks_holdout")]
        for store in stores:
            locks.enter_context(store.run())
        return stores

    def prepare_lo(self, *, workers=2, rebuild=False, check=lambda: None):
        return base_link._prepare_pure_lo(self.train, self.holdout, self.relative, self.digest,
                                         *self.lo_paths, rebuild, workers, lambda *_: None, check)

    def cancel_after_worker_starts(self):
        if (self.root / "started").exists():
            raise CalibrationCancelled("test cancellation")

    def assert_separate_workers(self):
        self.assertNotEqual((self.root / "train.pid").read_text(), (self.root / "holdout.pid").read_text())

    def test_combined_track_pool_publishes_valid_caches_and_skips_hits(self):
        with ExitStack() as locks:
            stores = self.stores(locks)
            for store in stores:
                for sensor in ("left", "right", "top"):
                    store.write_npz(f"tracks/{sensor}.npz", key=store.fingerprint, **fixture_tracks()[sensor])
            with (patch.object(joint, "ProcessPoolExecutor", wraps=ProcessPoolExecutor) as pool,
                  patch.object(joint, "lidar_odometry", _track_worker),
                  patch.object(joint, "static_mounts", _tf_worker)):
                results = joint.load_tracks_batch(stores, workers=8)
                cached_results = joint.load_tracks_batch(stores, workers=8)
            self.assertEqual(pool.call_count, 1)
            self.assertEqual(pool.call_args.kwargs["max_workers"], 4)
            self.assert_separate_workers()
            for store, (_, mounts, sources), (_, _, cached_sources) in zip(stores, results, cached_results):
                np.testing.assert_array_equal(mounts["front"], fixture_mounts()["front"])
                self.assertEqual(sources, dict(front="generated", left="bag", right="bag", top="bag",
                                               tf_static="generated"))
                self.assertEqual(set(cached_sources.values()), {"bag"})
                self.assertEqual(sorted(p.name for p in store.root.iterdir()), ["tracks"])
                for sensor in joint.TRACK_FILES:
                    self.assertIsNotNone(joint.load_track_cache(
                        store.root / f"tracks/{sensor}.npz", store.fingerprint, sensor))

    def test_track_failure_stops_workers_and_cleans_staging(self):
        with ExitStack() as locks:
            stores = self.stores(locks)
            with (patch.object(joint, "lidar_odometry", _failing_track_worker),
                  self.assertRaisesRegex(ValueError, "track worker failed")):
                joint.load_tracks_batch(stores, workers=2)
            for store in stores:
                self.assertEqual(list(store.root.iterdir()), [])

    def test_track_cancellation_during_work_preserves_published_cache(self):
        with ExitStack() as locks:
            stores = self.stores(locks)
            old = stores[0].root / "tracks/front.npz"
            stores[0].write_npz("tracks/front.npz", key=stores[0].fingerprint, **fixture_tracks()["front"])
            original = old.read_bytes()
            with (patch.object(joint, "lidar_odometry", _blocking_track_worker),
                  self.assertRaisesRegex(CalibrationCancelled, "test cancellation")):
                joint.load_tracks_batch(stores, workers=2, rebuild=True, check=self.cancel_after_worker_starts)
            self.assertFalse((self.root / "worker-finished").exists())
            self.assertEqual(old.read_bytes(), original)
            self.assertEqual(list(stores[0].root.iterdir()), [old.parent])
            self.assertEqual(list(old.parent.iterdir()), [old])
            self.assertEqual(list(stores[1].root.iterdir()), [])

    def test_cold_lo_uses_two_processes_and_publishes_both_caches(self):
        with (patch.object(joint, "ProcessPoolExecutor", wraps=ProcessPoolExecutor) as pool,
              patch.object(base_link, "_pure_lo", _lo_worker)):
            self.assertEqual(self.prepare_lo(), dict(train=False, holdout=False))
        pool.assert_called_once()
        self.assertEqual(pool.call_args.kwargs["max_workers"], 2)
        self.assert_separate_workers()
        for bag, path in zip((self.train, self.holdout), self.lo_paths):
            self.assertEqual(path.read_bytes(), bag.name.encode())
            self.assertEqual(path.with_suffix(".scans.npz").read_bytes(), b"scans")
            self.assertTrue(base_link._pure_lo_cache_matches(path, base_link._pure_lo_key(bag, self.digest)))
        self.assertEqual(len(list(self.out.iterdir())), 6)
        with patch.object(joint, "ProcessPoolExecutor", side_effect=AssertionError("unexpected pool")):
            self.assertEqual(self.prepare_lo(), dict(train=True, holdout=True))
        for bag in (self.train, self.holdout):
            (self.root / f"{bag.name}.pid").unlink()
        with patch.object(base_link, "_pure_lo", _lo_worker):
            for budget, expected in ((2, 1), (7, 3), (8, 4), (16, 4)):
                self.assertEqual(self.prepare_lo(rebuild=True, workers=budget), dict(train=False, holdout=False))
                for bag in (self.train, self.holdout):
                    self.assertEqual((self.root / f"{bag.name}.workers").read_text(), str(expected))
                self.assert_separate_workers()
                for bag in (self.train, self.holdout):
                    (self.root / f"{bag.name}.pid").unlink()

    def test_one_lo_hit_or_one_worker_uses_serial_path(self):
        def make_lo(bag, path, *, relative, pure, workers=1):
            path.write_bytes(bag.name.encode())
            path.with_suffix(".scans.npz").write_bytes(b"scans")

        for hit, workers in ((None, 1), (0, 8), (1, 8)):
            with (self.subTest(hit=hit, workers=workers),
                  patch("calib.extract_motion.extract", side_effect=make_lo) as extract,
                  patch.object(joint, "ProcessPoolExecutor", side_effect=AssertionError("unexpected pool"))):
                for file in self.out.iterdir():
                    file.unlink()
                bags = self.train, self.holdout
                if hit is not None:
                    base_link._pure_lo(bags[hit], self.relative, self.digest, self.lo_paths[hit], False)
                    extract.reset_mock()
                self.assertEqual(self.prepare_lo(workers=workers), dict(train=hit == 0, holdout=hit == 1))
                for call in extract.call_args_list:
                    self.assertEqual(call.kwargs["workers"], min(workers, 4))
                self.assertEqual([call.args[0] for call in extract.call_args_list],
                                 [bag for index, bag in enumerate(bags) if index != hit])

    def test_lo_worker_failure_does_not_publish_partial_caches(self):
        with (patch.object(base_link, "_pure_lo", _failing_lo_worker),
              self.assertRaisesRegex(ValueError, "LO worker failed")):
            self.prepare_lo()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_lo_cancellation_during_work_cleans_staging(self):
        with (patch.object(base_link, "_pure_lo", _blocking_lo_worker),
              self.assertRaisesRegex(CalibrationCancelled, "test cancellation")):
            self.prepare_lo(check=self.cancel_after_worker_starts)
        self.assertFalse((self.root / "worker-finished").exists())
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
