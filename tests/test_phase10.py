"""Phase 10 gates, independent of the LiDAR solver and of any real recording."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from calib import pipeline, sensor_health as health, target_eval
from gui import state


class SensorHealthTests(unittest.TestCase):
    def test_eliminate_range_offset_and_ignore_missing_channels(self):
        channels = np.repeat(np.arange(96), 24)
        r = np.tile(np.linspace(.6, 8, 24), 96)
        theta = np.radians(channels * .9 + .7 / r)
        xyz = np.column_stack((r * np.cos(theta), np.zeros_like(r), r * np.sin(theta)))
        table = health._pitch_table(xyz, channels)
        np.testing.assert_allclose(table, .9 * np.arange(96), atol=1e-10)
        table[20:22] = np.nan
        result = health.assess_health(dict.fromkeys(health.AIRY_SENSORS, table),
                                      dict.fromkeys(health.AIRY_SENSORS))
        self.assertEqual(result["common_channels"], 94)
        self.assertAlmostEqual(result["sensors"]["front"]["spacing_std_deg"], 0)
        json.dumps(result, allow_nan=False)

    def test_bend_with_clutter_and_insufficient_azimuth(self):
        def ring(radius, tilt, arc=np.pi):
            angle = np.linspace(-arc, arc, 500)
            x, y = radius * np.cos(angle), radius * np.sin(angle)
            return np.column_stack((x, y, -.6 + x * np.tan(np.radians(tilt))))

        near = ring(1, 0)
        clutter = near[:60] + [0, 0, 1]
        self.assertAlmostEqual(health._ground_bend(np.vstack((near, ring(3, 1), clutter))), 1.)
        self.assertIsNone(health._ground_bend(near))
        self.assertIsNone(health._ground_bend(np.vstack((near, ring(3, 1, .3)))))

    def test_strict_thresholds_and_single_outlier(self):
        for delta, bend, issues in ((.40, .70, []), (-.401, .70, ["pitch"]),
                                    (.40, .701, ["ground_bend"]), (.81, 1., ["pitch", "ground_bend"])):
            tables = dict.fromkeys(health.AIRY_SENSORS, np.zeros(96))
            tables["right"] = np.full(96, delta)
            gate = health.assess_health(tables, dict(front=0., left=None, right=bend))
            self.assertEqual(gate["status"], "WARN" if issues else "PASS")
            self.assertEqual(gate["sensors"]["right"]["issues"], issues)
            self.assertEqual(gate["sensors"]["left"]["issues"], [])

    def test_no_scans_no_start_and_sparse_channels(self):
        with TemporaryDirectory() as path:
            for start in (None, dict(start_ns=0, end_ns=10)):
                self.assertEqual(health.sensor_health(path, start, {})["status"], "SKIPPED")
        tables = dict.fromkeys(health.AIRY_SENSORS, np.full(96, np.nan))
        gate = health.assess_health(tables, dict.fromkeys(health.AIRY_SENSORS))
        self.assertEqual(gate["status"], "SKIPPED")
        json.dumps(gate, allow_nan=False)

    def test_mcap_midpoint_isolation_and_native_channel_fit(self):
        from mcap.writer import Writer
        from rclpy.serialization import serialize_message
        from sensor_msgs.msg import PointCloud2, PointField

        msg = PointCloud2(height=1, width=96 * 24, point_step=16, row_step=96 * 24 * 16)
        msg.fields = [PointField(name=name, offset=i * 4, datatype=kind, count=1)
                      for i, (name, kind) in enumerate(zip(("x", "y", "z", "ring"), (7, 7, 7, 6)))]
        data = np.zeros(msg.width, dtype="f4,f4,f4,u4")
        data["f3"] = np.repeat(np.arange(96), 24)
        r = np.tile(np.linspace(1., 6., 24), 96)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.mcap"
            with path.open("wb") as handle:
                writer = Writer(handle)
                writer.start()
                for topic, sensor in health.AIRY_TOPICS.items():
                    channel = writer.register_channel(topic, "cdr", 0)
                    for ns in (0, 100_000_000, 200_000_000):
                        msg.header.stamp.nanosec = ns
                        delta = .8 if sensor == "left" and ns == 100_000_000 else 0.
                        angle = np.radians(.9 * data["f3"] + delta + .3 / r)
                        data["f0"], data["f2"] = r * np.cos(angle), r * np.sin(angle)
                        msg.data = data.tobytes()
                        writer.add_message(channel, ns, serialize_message(msg), ns)
                writer.finish()
            before = path.read_bytes()
            gate = health.sensor_health(directory, dict(start_ns=150_000_000, end_ns=150_000_000),
                                        dict.fromkeys(health.AIRY_SENSORS, np.eye(4)))
            self.assertEqual(gate["status"], "WARN")
            self.assertEqual(gate["frames"], dict.fromkeys(health.AIRY_SENSORS, 1))
            self.assertEqual(gate["common_channels"], 96)
            self.assertAlmostEqual(gate["sensors"]["left"]["pitch_delta_deg"], .8, places=5)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_holdout_health_cannot_be_masked(self):
        lidars = dict(sensor_health=dict(status="PASS"), holdout=dict(sensor_health=dict(status="WARN")))
        self.assertEqual(pipeline._health_gate(lidars)["status"], "WARN")


def stats(value):
    return dict(overall=dict(count=3, rms_mm=value, median_abs_mm=value))


class ResidualGateTests(unittest.TestCase):
    def setUp(self):
        self.static = dict(endpoint_roles=["start_static", "end_static"])
        for scope in ("start_end", "all"):
            pairs = {f"{a}-{b}": dict(tf_static=stats(40), calibrated=stats(20)) for a, b in pipeline.PAIRS}
            self.static[scope] = dict(point_to_plane=dict(pairs=pairs), z_span_rms_cm=dict(
                tf_static=1.2, calibrated=.8))
        self.lidars = dict(training={}, static_self_check=self.static)

    def test_ratio_strict_boundaries_and_source_priority(self):
        for value, status, high in ((30., "PASS", False), (36., "WARN", False), (36.1, "WARN", True)):
            pairs = {f"{a}-{b}": dict(held_out=stats(value if "left" in (a, b) else 20))
                     for a, b in pipeline.PAIRS}
            gate = pipeline._consistency(self.lidars, dict(pairs=pairs))
            self.assertEqual(gate["source"], "holdout")
            self.assertEqual(gate["status"], status)
            self.assertEqual(gate["sensors"]["left"]["high_risk"], high)
            self.assertEqual(gate["alerts"], ["left"] if status == "WARN" else [])

    def test_training_static_and_unsupported_fallback(self):
        train = self.lidars["training"]["training_point_to_plane"] = {
            f"{a}<-{b}": stats(40 if "top" in (a, b) else 20)
            for a in pipeline.SENSORS for b in pipeline.SENSORS if a != b}
        gate = pipeline._consistency(self.lidars, {})
        self.assertEqual((gate["source"], gate["alerts"]), ("training", ["top"]))
        train.clear()
        del self.static["all"]["point_to_plane"]["pairs"]["left-right"]
        self.assertEqual(pipeline._consistency(self.lidars, {})["source"], "all")
        for scope in ("all", "start_end"):
            for row in self.static[scope]["point_to_plane"]["pairs"].values():
                row["calibrated"] = stats(0)
        self.assertEqual(pipeline._consistency(self.lidars, {})["status"], "SKIPPED")

    def test_all_directions_surfaces_and_both_regression_thresholds(self):
        self.assertEqual(pipeline._holdout_regression({})["status"], "SKIPPED")
        def scores(a, b):
            return {surface: dict(count=5, rms_mm=b if surface == "ground" else a)
                    for surface in ("overall", "structure", "ground")}

        directions = {f"{a}<-{b}": dict(residuals=dict(tf_static=scores(60, 30), held_out=scores(66, 35)))
                      for a in pipeline.SENSORS for b in pipeline.SENSORS if a != b}
        gate = pipeline._holdout_regression(dict(directions=directions))
        self.assertEqual((gate["status"], gate["checked"]), ("PASS", 36))
        directions["top<-left"]["residuals"]["held_out"] = scores(66.1, 35.1)
        gate = pipeline._holdout_regression(dict(directions=directions))
        self.assertEqual(gate["status"], "WARN")
        self.assertEqual([a["direction"] for a in gate["alerts"]], ["top<-left"] * 3)
        self.assertEqual([a["surface"] for a in gate["alerts"]], ["overall", "structure", "ground"])

    def test_static_single_pair_hidden_by_global_average(self):
        for scope in ("all", "start_end"):
            pair = self.static[scope]["point_to_plane"]["pairs"]["left-top"]
            pair["calibrated"]["overall"]["rms_mm"] = 65
            self.assertEqual(pipeline._static_gate(self.static)["status"], "PASS")
            for metric, value in (("rms_mm", 65.01), ("median_abs_mm", 46.)):
                pair["calibrated"] = stats(20)
                pair["calibrated"]["overall"][metric] = value
                gate = pipeline._static_gate(self.static)
                self.assertEqual(gate["issues"], [])
                self.assertEqual(gate["status"], "WARN")
                self.assertEqual(gate["pair_alerts"][0]["scope"], scope)
            pair["calibrated"] = stats(20)

    def test_skipped_optional_checks_do_not_demote_legacy_pass(self):
        gates = {k: dict(status="SKIPPED" if k in state.OPTIONAL_GATES else "PASS") for k in state.GATES}
        self.assertEqual(state.summarize_delivery_status(dict(gates=gates))["dynamic_status"], "PASS")


class TargetGateTests(unittest.TestCase):
    def test_strict_limits_both_directions_and_preserved_failure(self):
        for corner, rms, expected in ((.05, .05, "PASS"), (.051, .01, "WARN"), (.08, .05, "WARN"),
                                      (.081, .06, "FAIL"), (.03, .050001, "WARN")):
            for direction in ("source_to_reference", "reference_to_source"):
                row = dict(status="PASS", quality="PASS", corner_distance_m=corner)
                row[f"{direction}_point_to_plane_rms_m"] = rms
                target_eval._check_pair(row)
                self.assertEqual(row["status"], expected)
                self.assertEqual(row["quality"], "PASS")
        row = dict(status="FAIL", corner_distance_m=.01)
        target_eval._check_pair(row)
        self.assertEqual(row["status"], "FAIL")

    def test_duplicate_observations_and_missing_pairs(self):
        segments = []
        for side in ("left", "right"):
            pairs = {name: dict(status="PASS") for name in ("front-top", f"front-{side}", f"{side}-top")}
            modes = {mode: dict(pairs=pairs) for mode in target_eval.MODES}
            segments.append(dict(candidates=dict(calibrated=modes)))
        summary = target_eval.target_coverage(segments)
        self.assertEqual((summary["passed_observations"], summary["total_observations"]), (6, 6))
        self.assertEqual(summary["unique_pairs"], 5)
        self.assertEqual(summary["missing_pairs"], ["left-right"])
        pairs["left-right"] = dict(status="FAIL", matched_planes=0)
        self.assertEqual(target_eval.target_coverage(segments)["unique_pairs"], 5)
