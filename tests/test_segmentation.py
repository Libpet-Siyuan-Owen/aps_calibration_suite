"""Regression tests for four-LiDAR stationary intervals and training isolation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from calib.calibrate_four_lidars_joint import SENSORS, pick_queries, static_groups
from calib.check_cross_lidar_map import window_indices
from calib.segmentation import (
    apply_zero_leakage_flags,
    detect_segments,
    load_segments_json,
    segmentation_to_dict,
    segments_artifact_path,
    to_static_groups,
    training_exclusion_mask,
    verify_zero_leakage,
    write_segments_json,
)


EPOCH_NS = 1_797_314_117_975_876_856
STEP_NS = 100_000_000
FOUR_STOPS = [(0, 2), (8, 10), (18, 20), (28, 30)]


def recording(stops, *, offsets_ns=(0, 0, 0, 0)):
    base_times = EPOCH_NS + np.arange(301, dtype=np.int64) * STEP_NS
    tracks = {}
    velocities = {}
    for sensor, offset in zip(SENSORS, offsets_ns):
        tracks[sensor] = dict(times_ns=base_times + offset,
                              poses=np.repeat(np.eye(4)[None], len(base_times), axis=0),
                              flags=np.zeros(len(base_times), dtype=np.uint8))
        still = np.zeros(len(base_times), dtype=bool)
        for start, end in stops:
            still[start * 10:end * 10 + 1] = True
        velocities[sensor] = {i: (np.zeros(3), np.array([0 if stopped else 1, 0, 0]))
                              for i, stopped in enumerate(still)}
    return tracks, velocities


class SegmentationTest(unittest.TestCase):
    def test_four_stops_and_baseline_sampling(self):
        tracks, velocities = recording(FOUR_STOPS)
        result = detect_segments(tracks, velocities)
        self.assertEqual(result["origin_ns"], EPOCH_NS)
        self.assertEqual(result["finish_ns"], EPOCH_NS + 300 * STEP_NS)
        self.assertEqual(result["duration_total_s"], 30.0)
        segments = [result["start_static"], *result["target_static"], result["end_static"]]
        self.assertEqual([s["id"] for s in segments], [1, 2, 3, 4])
        self.assertEqual([s["role"] for s in segments],
                         ["start_static", "target_static", "target_static", "end_static"])
        for segment, (start, end) in zip(segments, FOUR_STOPS):
            self.assertEqual((segment["start_offset_s"], segment["end_offset_s"], segment["duration_s"]),
                             (start, end, end - start))
            for sensor in SENSORS:
                np.testing.assert_array_equal(segment["all_indices"][sensor], np.arange(start * 10, end * 10 + 1))
        self.assertEqual([(d["start_ns"], d["end_ns"]) for d in result["dynamic"]],
                         [(a["end_ns"] + 1, b["start_ns"] - 1) for a, b in zip(segments, segments[1:])])
        self.assertEqual(len(to_static_groups(result["start_static"])), 1)
        self.assertEqual(len(to_static_groups(result["end_static"])), 1)
        expected = static_groups(tracks, velocities)
        actual = to_static_groups(result)
        self.assertEqual(len(actual), len(expected))
        for actual_group, expected_group in zip(actual, expected):
            for sensor in SENSORS:
                np.testing.assert_array_equal(actual_group[sensor], expected_group[sensor])

    def test_classification_edge_cases(self):
        cases = [
            ([], None, [], None),
            ([(0, 30)], 0, [], None),
            ([(8, 10)], None, [8], None),
            ([(28, 30)], None, [], 28),
            ([(0, 2), (28, 30)], 0, [], 28),
            ([(0, 2), (8, 10), (28, 30)], 0, [8], 28),
            ([(0, 2), (6, 8), (12, 14), (20, 22), (28, 30)], 0, [6, 12, 20], 28),
        ]
        for stops, start, targets, end in cases:
            with self.subTest(stops=stops):
                result = detect_segments(*recording(stops))
                for field, offset in (("start_static", start), ("end_static", end)):
                    segment = result[field]
                    self.assertEqual(segment["start_offset_s"] if segment else None, offset)
                self.assertEqual([s["start_offset_s"] for s in result["target_static"]], targets)
                static = [s for s in (result["start_static"], *result["target_static"],
                                      result["end_static"]) if s is not None]
                timeline = sorted(static + result["dynamic"], key=lambda s: s["start_ns"])
                self.assertEqual(timeline[0]["start_ns"], result["origin_ns"])
                self.assertEqual(timeline[-1]["end_ns"], result["finish_ns"])
                for a, b in zip(timeline, timeline[1:]):
                    self.assertEqual(a["end_ns"] + 1, b["start_ns"])

    def test_common_span_and_sync_tolerance(self):
        offsets = (0, 10_000_000, 20_000_000, 45_000_000)
        tracks, velocities = recording(FOUR_STOPS, offsets_ns=offsets)
        strict = detect_segments(tracks, velocities, ground_match_ns=40_000_000)
        self.assertEqual(to_static_groups(strict), [])
        result = detect_segments(tracks, velocities)
        self.assertEqual(result["origin_ns"], EPOCH_NS + offsets[-1])
        self.assertEqual(result["finish_ns"], EPOCH_NS + 300 * STEP_NS)
        segments = [result["start_static"], *result["target_static"], result["end_static"]]
        self.assertTrue(all(segments))
        for segment in segments:
            for sensor in SENSORS:
                times = tracks[sensor]["times_ns"]
                expected = np.flatnonzero((times >= segment["start_ns"]) & (times <= segment["end_ns"]))
                np.testing.assert_array_equal(segment["all_indices"][sensor], expected)
                self.assertTrue(set(segment["sample_indices"][sensor]).issubset(expected))
        self.assertEqual(segments[1]["start_ns"], EPOCH_NS + 80 * STEP_NS)
        self.assertEqual(segments[1]["end_ns"], EPOCH_NS + 100 * STEP_NS + offsets[-1])

    def test_missing_overlap_and_timestamp_gap(self):
        tracks, velocities = recording([(8, 10)])
        keep = np.r_[np.arange(87), np.arange(94, 301)]
        for track in tracks.values():
            track["times_ns"] = track["times_ns"][keep]
        velocities = {s: {i: velocities[s][old] for i, old in enumerate(keep)} for s in SENSORS}
        # Each side spans only 0.6 s, even though all surviving rows are static.
        self.assertEqual(to_static_groups(detect_segments(tracks, velocities)), [])
        relaxed = detect_segments(tracks, velocities, static_min_run_s=0.6)
        self.assertEqual(len(relaxed["target_static"]), 2)

        tracks["top"]["times_ns"] += 1_000 * STEP_NS
        self.assertIsNone(detect_segments(tracks, velocities)["origin_ns"])
        tracks["top"]["times_ns"] = np.empty(0, dtype=np.int64)
        self.assertEqual(detect_segments(tracks, velocities)["dynamic"], [])

    def test_wheel_motion_radar_motion_and_interpolation(self):
        tracks, velocities = recording(FOUR_STOPS)
        # A single LiDAR exceeds the angular threshold at the second target.
        for index in range(180, 201):
            velocities["left"][index] = (np.array([0, 0.021, 0]), np.zeros(3))
        self.assertEqual(len(detect_segments(tracks, velocities)["target_static"]), 1)
        # Signed wheel motion vetoes a stop where all LiDAR estimates pass.
        seconds = np.arange(31)
        speeds = np.where((seconds >= 7) & (seconds <= 11), -0.08, 0.0)
        result = detect_segments(tracks, velocities, wheel_times_ns=EPOCH_NS + seconds * 10 * STEP_NS,
                                 wheel_speeds=speeds)
        self.assertEqual(result["target_static"], [])
        self.assertEqual(result["start_static"]["end_offset_s"], 2)
        self.assertEqual(result["end_static"]["start_offset_s"], 28)

    def test_wheel_coverage_and_large_gap(self):
        tracks, velocities = recording([(0, 30)])
        wheel_times = EPOCH_NS + np.r_[10:21, 200:211] * STEP_NS
        result = detect_segments(tracks, velocities, wheel_times_ns=wheel_times,
                                 wheel_speeds=np.zeros(len(wheel_times)), wheel_max_gap_s=0.3)
        self.assertEqual(result["start_static"]["start_offset_s"], 1)
        self.assertEqual(result["start_static"]["end_offset_s"], 2)
        self.assertEqual([(s["start_offset_s"], s["end_offset_s"]) for s in result["target_static"]],
                         [(20, 21)])
        self.assertIsNone(result["end_static"])
        empty = detect_segments(tracks, velocities, wheel_times_ns=[], wheel_speeds=[])
        self.assertFalse(to_static_groups(empty))
        with self.assertRaises(ValueError):
            detect_segments(tracks, velocities, wheel_times_ns=wheel_times)

    def test_queries_and_window_neighbors_exclude_every_reserved_scan(self):
        tracks, velocities = recording(FOUR_STOPS)
        tracks["front"]["flags"][82] = 7
        tracks["front"]["flags"][150] = 2
        result = detect_segments(tracks, velocities)
        buffer_s = 0.2
        masks = training_exclusion_mask(tracks, result, buffer_s=buffer_s)
        flags = apply_zero_leakage_flags(tracks, result, buffer_s=buffer_s)
        unbuffered = training_exclusion_mask(tracks, result)
        for sensor in SENSORS:
            expected = np.zeros(301, dtype=bool)
            for start, end in FOUR_STOPS:
                expected[max(0, start * 10 - 2):end * 10 + 3] = True
            np.testing.assert_array_equal(masks[sensor], expected)
            np.testing.assert_array_equal(flags[sensor] != 0, expected | (tracks[sensor]["flags"] != 0))
            self.assertFalse(np.shares_memory(flags[sensor], tracks[sensor]["flags"]))
        self.assertEqual(flags["front"][82], 7)
        self.assertEqual(tracks["front"]["flags"][81], 0)
        queries = pick_queries(tracks, flags, velocities)
        neighbors = {s: set() for s in SENSORS}
        for source, indices in queries.items():
            self.assertTrue(indices)
            for reference in SENSORS:
                if reference == source:
                    continue
                for time in tracks[source]["times_ns"][indices]:
                    window = window_indices(tracks[reference]["times_ns"], flags[reference], time)
                    self.assertGreater(len(window), 0)
                    neighbors[reference].update(window)
        self.assertTrue(all(neighbors.values()))
        self.assertTrue(verify_zero_leakage(tracks, result, queries, neighbors,
                                            buffer_s=buffer_s)["zero_leakage"])

        unsampled = 80
        self.assertIn(unsampled, result["target_static"][0]["all_indices"]["front"])
        self.assertNotIn(unsampled, result["target_static"][0]["sample_indices"]["front"])
        buffer_edge = 102
        self.assertFalse(unbuffered["right"][buffer_edge])
        self.assertTrue(masks["right"][buffer_edge])
        self.assertIn(buffer_edge, window_indices(tracks["right"]["times_ns"],
                                                  tracks["right"]["flags"], EPOCH_NS + 110 * STEP_NS))
        queries["front"].append(unsampled)
        neighbors["right"].add(buffer_edge)
        report = verify_zero_leakage(tracks, result, queries, neighbors, buffer_s=buffer_s)
        self.assertFalse(report["zero_leakage"])
        self.assertEqual((report["leak_count"], report["query_leak_count"], report["map_neighbor_leak_count"]),
                         (2, 1, 1))
        self.assertEqual(report["leaks"], {
            "query": [dict(sensor="front", index=unsampled, time_ns=EPOCH_NS + unsampled * STEP_NS)],
            "map_neighbor": [dict(sensor="right", index=buffer_edge, time_ns=EPOCH_NS + buffer_edge * STEP_NS)],
        })
        self.assertEqual(verify_zero_leakage(tracks, result, queries, neighbors)["leak_count"], 1)

    def test_json_round_trip(self):
        result = detect_segments(*recording(FOUR_STOPS))
        normalized = segmentation_to_dict(result)
        with TemporaryDirectory() as directory:
            bag = Path(directory) / "mcap_bag"
            path = segments_artifact_path(bag)
            self.assertEqual(path, bag / "lidar_calib_artifacts" / "segments.json")
            self.assertEqual(segments_artifact_path(bag, "override"), bag / "override" / "segments.json")
            write_segments_json(path, result)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), normalized)
            restored = load_segments_json(path)
            self.assertEqual(segmentation_to_dict(restored), normalized)
            np.testing.assert_array_equal(restored["start_static"]["all_indices"]["top"], np.arange(21))
            self.assertIsInstance(restored["target_static"][0]["sample_indices"]["top"], np.ndarray)


if __name__ == "__main__":
    unittest.main()
