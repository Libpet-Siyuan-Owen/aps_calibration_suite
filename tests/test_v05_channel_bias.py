import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from v05 import v04_weights
from v05.lidar_cube_core import Transform
from v05.v05_channel_bias import _cache_digest


class ChannelBiasIntegrationTests(unittest.TestCase):
    def test_mounts_change_cache_digest(self):
        bag = "/tmp/source_bag"
        bounds = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
        topics = {"front": "/front"}
        bias = {"front": {3: 2.0}}
        first = {"front": Transform(Rotation.identity(), np.zeros(3))}
        second = {"front": Transform(Rotation.identity(), np.array([0.001, 0.0, 0.0]))}
        self.assertNotEqual(
            _cache_digest(bag, bounds, first, topics, bias),
            _cache_digest(bag, bounds, second, topics, bias),
        )

    def test_measure_confirmed_fetches_corrected_bag(self):
        points = np.arange(12, dtype=np.float32).reshape(4, 3)
        view = SimpleNamespace(
            bag="/raw/bag",
            slot="FLT_F3d",
            bounds=np.array([[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]]),
        )
        clouds = SimpleNamespace(
            clouds={"left": points},
            provenance={"corrected_bag": "/corrected/bag"},
        )
        old = {"front": Transform.identity(), "left": Transform.identity()}
        sensor = {
            "axis_ids": [0],
            "face_votes": [{
                "confirmed": False,
                "reasons": ["test"],
                "original_support_weight": 1.0,
            }],
        }
        calls = []

        def fetch_stub(path, side, tf, bounds):
            calls.append(path)
            return (
                points.copy(),
                np.zeros(len(points), dtype=np.int64),
                np.arange(len(points), dtype=np.int64),
                np.zeros(1, dtype=np.int64),
            )

        with patch.object(v04_weights, "fetch", fetch_stub), \
             patch.object(v04_weights, "analyze", lambda *args: []):
            result = v04_weights.measure_confirmed(
                view, "left", [], sensor, old, clouds)

        self.assertEqual(calls, ["/corrected/bag"])
        self.assertEqual(result[0], [0.0])
        self.assertEqual(result[3], [["FLT_F3d/left/0", ["test"]]])


if __name__ == "__main__":
    unittest.main()
