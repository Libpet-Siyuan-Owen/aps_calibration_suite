"""Exact data and algorithm regressions for calibration performance changes."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

import numpy as np

from calib import calibrate_four_lidars_joint as joint
from calib import four_lidars, segmentation, target_eval
from tests.test_calibrate_four_lidars_joint import make_bag
from tests.test_segmentation import EPOCH_NS
from tests.test_target_eval import fixture
from v05.v02_scene import Scene


class SceneCompressionTests(unittest.TestCase):
    def test_level_one_preserves_every_array_and_scene_metadata(self):
        clouds = {
            "top": np.asfortranarray(np.arange(12000, dtype=">f4").reshape(-1, 3)),
            "raw_channels/top": np.arange(4000, dtype=np.int64) % 4,
            "raw_native/left": np.empty((0, 3)),
            "locked_native/top": np.array([[np.nan, -0., np.inf]]),
        }
        metadata = {"frames": {"top": "top"}, "name": "靶标"}
        with TemporaryDirectory() as temp:
            old, new = Path(temp) / "old.npz", Path(temp) / "clouds.npz"
            np.savez_compressed(old, metadata=json.dumps(metadata), **clouds)
            Scene(clouds, metadata).save(new)
            with ZipFile(old) as legacy, ZipFile(new) as optimized:
                self.assertEqual(legacy.namelist(), optimized.namelist())
                for member in optimized.infolist():
                    payload = legacy.read(member.filename)
                    level_one = zlib.compressobj(level=1, wbits=-15)
                    self.assertEqual(member.compress_type, ZIP_DEFLATED)
                    self.assertEqual(member.compress_size,
                                     len(level_one.compress(payload) + level_one.flush()))
                    self.assertEqual(optimized.read(member), payload)
            with np.load(old) as before, np.load(new) as after:
                self.assertEqual(before.files, after.files)
                for key in before.files:
                    self.assertEqual(before[key].dtype, after[key].dtype)
                    np.testing.assert_array_equal(before[key], after[key])
            restored = Scene.read(new)
            self.assertEqual(restored.metadata, metadata)
            np.testing.assert_array_equal(restored.points["top"], clouds["top"])
            published = new.read_bytes()
            with (patch.object(np.lib.format, "write_array", side_effect=OSError("write failed")),
                  self.assertRaisesRegex(OSError, "write failed")):
                Scene(clouds, metadata).save(new)
            self.assertEqual(new.read_bytes(), published)
            self.assertCountEqual(Path(temp).iterdir(), [old, new])


class WheelSignalCacheTests(unittest.TestCase):
    def test_cache_hit_recording_change_and_corrupt_archives(self):
        from autoware_vehicle_msgs.msg import VelocityReport
        from rclpy.serialization import serialize_message

        epoch = EPOCH_NS
        samples = [(epoch + 1, 2.), (epoch, 1.), (epoch + 1, -.75),
                   (epoch + 300_000_001, -0.)]
        records = []
        for stamp, speed in samples:
            message = VelocityReport()
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, segmentation.NS_PER_S)
            message.longitudinal_velocity = speed
            records.append((four_lidars.VEL_TOPIC, serialize_message(message)))
        tracks = {"top": {"times_ns": np.array([epoch, epoch + 300_000_001], dtype=np.int64)}}
        with TemporaryDirectory() as temp:
            bag = make_bag(Path(temp))
            root = Path(temp) / "redirected" / "artifacts"
            cache = root / "wheel_signal_cache.npz"
            with patch.object(joint, "bag_messages", return_value=records) as read:
                def signal(current_tracks=tracks):
                    store = joint.ArtifactStore(bag, root=root)
                    with store.run():
                        result = four_lidars._wheel_signal(store, current_tracks, lambda: None)
                        self.assertIn(cache.name, store.files)
                        return result

                expected = signal()
                np.testing.assert_array_equal(expected["wheel_times_ns"],
                                              [epoch, epoch + 1, epoch + 300_000_001])
                np.testing.assert_array_equal(expected["wheel_speeds"], [1., -.75, -0.])
                self.assertTrue(np.signbit(expected["wheel_speeds"][-1]))
                self.assertEqual(expected["wheel_max_gap_s"], .3)
                warm = signal()
                read.assert_called_once_with(bag, [four_lidars.VEL_TOPIC])
                self.assertEqual(signal({"top": {"times_ns": [epoch - 1, epoch]}}), {})
                self.assertEqual(read.call_count, 1)

                (bag / "scan.mcap").write_bytes(b"changed source size")
                invalidated = signal()
                self.assertEqual(read.call_count, 2)
                cache.write_bytes(b"PK\x03\x04broken")
                repaired = signal()
                self.assertEqual(read.call_count, 3)

                with np.load(cache) as archive:
                    key = archive["key"]
                np.savez(cache, key=key, times_ns=expected["wheel_times_ns"].astype(float),
                         speeds=expected["wheel_speeds"])
                repaired_dtype = signal()
                self.assertEqual(read.call_count, 4)
                # One nanosecond beyond the original gap threshold must still reject the signal.
                records.pop(2)
                records.pop(0)
                cache.unlink()
                self.assertEqual(signal(), {})
                self.assertEqual(signal(), {})
                self.assertEqual(read.call_count, 5)

            for actual in (warm, invalidated, repaired, repaired_dtype):
                for key in ("wheel_times_ns", "wheel_speeds"):
                    self.assertEqual(actual[key].dtype, expected[key].dtype)
                    self.assertEqual(actual[key].tobytes(), expected[key].tobytes())
            self.assertFalse((bag / cache.name).exists())


class GroundAndReferenceTests(unittest.TestCase):
    @staticmethod
    def original_labels(cells):
        return np.unique(cells, axis=0, return_inverse=True)[1]

    def test_packed_cells_and_ground_match_original_sort_and_samples(self):
        rng = np.random.default_rng(41)
        xy = rng.uniform(-7.4, 7.4, size=(18000, 2))
        z = np.round(xy @ np.array([.02, -.015]), 2) + rng.integers(0, 5, len(xy)) * .03
        points = np.column_stack((xy, z))
        # Include a large offset and equal Z returns with different XY in the same cell.
        points[:, :2] -= [1000., 5000.]
        cells = np.floor(points[:, :2] / .5).astype(np.int64)
        old_labels = self.original_labels(cells)
        np.testing.assert_array_equal(target_eval._ground_cell_labels(cells), old_labels)
        actual_low = target_eval._ground_low_returns(points)
        actual_plane = target_eval._ground_plane(points)
        with patch.object(target_eval, "_ground_cell_labels", side_effect=self.original_labels):
            np.testing.assert_array_equal(target_eval._ground_low_returns(points), actual_low)
            normal, offset = target_eval._ground_plane(points)
            np.testing.assert_array_equal(actual_plane[0], normal)
            self.assertEqual(actual_plane[1], offset)
        extreme = np.array([[0, 0], [-(2**63), 1], [2**63 - 1, 0], [0, 0], [0, -4]])
        np.testing.assert_array_equal(target_eval._ground_cell_labels(extreme), self.original_labels(extreme))

    def test_only_reference_candidate_reuses_auto_transforms(self):
        native, extrinsics = fixture()
        extrinsics["tf_static"] = {s: mount.copy() for s, mount in extrinsics["tf_static"].items()}
        with patch.object(target_eval, "apply_tf", wraps=target_eval.apply_tf) as apply:
            optimized = target_eval.evaluate_segment_target(native, extrinsics)
        for sensor, mount in extrinsics["calibrated"].items():
            self.assertEqual(sum(args[1] is mount and len(args[0]) == len(native[sensor])
                                 for args, _ in apply.call_args_list), 1)

        snapshot = target_eval._snapshot

        def redo_reference(*args, **kwargs):
            kwargs.pop("reference_kit")
            return snapshot(*args, **kwargs)

        with patch.object(target_eval, "_snapshot", side_effect=redo_reference):
            self.assertEqual(target_eval.evaluate_segment_target(native, extrinsics), optimized)
