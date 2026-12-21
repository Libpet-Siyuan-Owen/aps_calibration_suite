"""Integration tests for four-LiDAR reservation and calibration delivery."""
import copy
from contextlib import redirect_stderr
from io import StringIO
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

import calib
from calib import base_link
from calib import calibrate_four_lidars_joint as joint
from calib import four_lidars, pipeline, segmentation
from calib._calibration_runtime import check_cancel
from calib.calibrate_flat_ground import FRAMES, mat_to_pose, pose_to_mat
from calib.check_lidar_extrinsics import KIT, fingerprint, save_cache
from scripts import run_calibration
from tests.test_base_link_pipeline import motion_fixture
from tests.test_calibrate_four_lidars_joint import fixture_frames, make_bag
from tests.test_extract_motion import AIRY_IMU, FRONT, pose, stamped_tf
from tests.test_segmentation import FOUR_STOPS, recording


class FourLidarsPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bag = make_bag(self.root)
        self.mounts = {s: np.eye(4) for s in joint.SENSORS}
        self.frames, self.seed = fixture_frames(self.mounts, size=5, amount=.3)
        self.legacy = self.root / "fixture"
        self.artifacts = self.bag / "custom"
        self.buffer = .2

    def cache_recording(self, bag, stops, legacy):
        tracks, velocities = recording(stops, offsets_ns=(0, 15_000_000, 30_000_000, 45_000_000))
        key = fingerprint(bag)
        for s, track in tracks.items():
            times = track["times_ns"]
            track.update(quality=np.zeros((len(times), 7)), ground_times_ns=times,
                         planes=np.tile([0., 0., 1., 1.], (len(times), 1)))
            save_cache(legacy / f"{s}.npz", key=key, **track)
        save_cache(legacy / "tf_static.npz", key=key, **self.seed)
        clouds = {}
        for s in joint.SENSORS:
            frame = next(frames[0] for (a, b), frames in self.frames.items() if b == s)
            clouds[s] = {i: (frame.source, frame.source_normals) for i in velocities[s]}
        joint.save_patch_cache(legacy / "patches.npz", joint.patch_cache_key(bag, tracks, velocities), clouds)
        return tracks, velocities

    def test_four_stops_reserve_actual_map_neighbors_and_publish_artifacts(self):
        tracks, velocities = self.cache_recording(self.bag, FOUR_STOPS, self.legacy)
        progress = []
        with (patch.object(joint, "OUT", self.root),
              patch.object(joint, "bag_messages", return_value=iter(())),
              patch.object(joint, "scan_velocities", side_effect=velocities.values()),
              patch.object(segmentation, "verify_zero_leakage", wraps=segmentation.verify_zero_leakage) as verify,
              patch.object(joint, "extract_flat_ground_constraints", wraps=joint.extract_flat_ground_constraints) as extract):
            summary = four_lidars.run_four_lidars_calibration(
                self.bag, artifacts_name="custom", buffer_s=self.buffer,
                progress_cb=lambda *event: progress.append(event))
        plan = segmentation.load_segments_json(Path(summary["segments_path"]))
        self.assertEqual(len(segmentation.to_static_groups(plan)), 4)
        extract.assert_called_once()
        actual_groups = extract.call_args.args[1]
        expected_groups = segmentation.to_static_groups([plan["start_static"], plan["end_static"]])
        self.assertEqual(len(actual_groups), 2)
        for actual, expected in zip(actual_groups, expected_groups):
            for sensor in joint.SENSORS:
                np.testing.assert_array_equal(actual[sensor], expected[sensor])
        diagnostic = summary["training"]["flat_ground_constraint"]
        self.assertEqual(diagnostic["requested_weight"], .6)
        self.assertTrue(diagnostic["applied"])
        self.assertEqual(diagnostic["interval_count"], 2)
        self.assertFalse(summary["wheel_used_for_segmentation"])
        self.assertTrue(summary["zero_leakage"]["zero_leakage"])
        self.assertEqual(summary["zero_leakage"]["leak_count"], 0)
        self.assertGreater(summary["zero_leakage"]["map_window_count"], 0)
        _, _, queries, neighbors = verify.call_args.args
        excluded = segmentation.training_exclusion_mask(tracks, plan, buffer_s=self.buffer)
        for s in joint.SENSORS:
            self.assertTrue(neighbors[s])
            self.assertFalse(excluded[s][neighbors[s]].any())
            self.assertFalse(excluded[s][queries[s]].any())
        self.assertTrue(summary["training"]["converged"])
        self.assertEqual(summary["training"]["information"]["rank"], 18)
        static = summary["static_self_check"]
        self.assertEqual(static["endpoint_roles"], ["start_static", "end_static"])
        self.assertEqual(len(static["start_end"]["ground_by_interval"]), 2)
        self.assertEqual(len(static["all"]["ground_by_interval"]), 4)
        self.assertLess(static["start_end"]["z_span_rms_cm"]["calibrated"], 1e-6)
        for pair in static["start_end"]["point_to_plane"]["pairs"].values():
            self.assertLess(pair["calibrated"]["overall"]["rms_mm"], .001)
        mounts = yaml.safe_load(Path(summary["calibrated_extrinsics_yaml"]).read_text())[KIT]
        for sensor, frame in FRAMES.items():
            np.testing.assert_allclose(pose_to_mat(mounts[frame]), self.mounts[sensor], atol=1e-8)
        manifest = json.loads((self.artifacts / "manifest.json").read_text())
        self.assertEqual(len(manifest["files"]), 17)
        self.assertIn("wheel_signal_cache.npz", manifest["files"])
        self.assertEqual(set(manifest["files"]), set(summary["artifacts"]))
        self.assertTrue(all(Path(path).is_file() for path in summary["artifacts"].values()))
        self.assertEqual(progress[-1][1], 1.0)

    def test_single_bag_full_pipeline_uses_the_new_lidar_yaml(self):
        _, velocities = self.cache_recording(self.bag, FOUR_STOPS, self.legacy)
        motion, expected_base = motion_fixture()
        expected_lidars = self.artifacts / "results/calibrated_extrinsics.yaml"

        def extract(bag, output, *, relative, pure, workers=1):
            self.assertEqual(workers, 1)
            self.assertEqual((bag, relative, pure), (self.bag, expected_lidars, True))
            mounts = yaml.safe_load(relative.read_text())[KIT]
            for s in joint.SENSORS:
                np.testing.assert_allclose(pose_to_mat(mounts[FRAMES[s]]), self.mounts[s], atol=1e-8)
            np.savez(output, bag=str(bag), **motion)
            np.savez(output.with_suffix(".scans.npz"), points=np.zeros((1, 4)), sizes=[1])

        def lio(train, output, *, calibration, bias_only=False, workers=1):
            self.assertEqual(workers, 1)
            imu = json.loads(calibration.read_text())
            with np.load(train) as arrays:
                np.savez(output, **dict(dict(arrays), mode="corrected", imu_params=imu["params"],
                                        kit_imu=pose_to_mat(imu["candidate"])))

        with (patch.object(joint, "OUT", self.root),
              patch.object(joint, "bag_messages", return_value=()),
              patch.object(joint, "scan_velocities", side_effect=velocities.values()),
              patch.object(calib, "extract_motion", SimpleNamespace(extract=extract), create=True),
              patch.object(pipeline, "_read_factory_tf", return_value={}),
              patch.object(base_link.iterated_lio, "run", side_effect=lio)):
            summary = pipeline.run_calibration_pipeline(
                self.bag, artifacts_name="custom", buffer_s=self.buffer, skip_target_eval=True)
        self.assertEqual(summary["overall_status"], "PASS")
        self.assertEqual(summary["four_lidars"]["lidar_extrinsics_sha256"],
                         summary["base_link"]["lidar_extrinsics_sha256"])
        geometry = yaml.safe_load(Path(summary["artifacts"]["sensor_kit_calibration"]).read_text())
        np.testing.assert_allclose(pose_to_mat(geometry["base_link"][KIT]), expected_base, atol=1e-5)

    def test_partial_static_and_blind_holdout_only_fit_training(self):
        second_parent = self.root / "validation"
        second_parent.mkdir()
        holdout = make_bag(second_parent).rename(second_parent / "recording_hold")
        _, train_velocities = self.cache_recording(self.bag, [(0, 2)], self.legacy)
        _, hold_velocities = self.cache_recording(holdout, FOUR_STOPS, self.root / "hold")
        suggested = self.root / "suggested.yaml"
        joint.write_mounts(suggested, self.mounts, "Comparison")
        velocity_calls = [*train_velocities.values(), *hold_velocities.values(), *hold_velocities.values()]
        original_holdout = sorted(holdout.iterdir())
        with (patch.object(joint, "OUT", self.root),
              patch.object(joint, "bag_messages", return_value=()),
              patch.object(joint, "scan_velocities", side_effect=velocity_calls),
              patch.object(joint, "_refine", wraps=joint._refine) as refine):
            result = four_lidars.run_four_lidars_calibration(
                self.bag, artifacts_name="custom", holdout_bag=holdout, suggested=suggested)
        self.assertEqual(sorted(holdout.iterdir()), original_holdout)
        refine.assert_called_once()
        self.assertEqual(result["static_self_check"]["endpoint_roles"], ["start_static"])
        self.assertIn("suggested", result["static_self_check"]["start_end"]["z_span_rms_cm"])
        self.assertTrue(result["holdout"]["zero_leakage"]["zero_leakage"])
        self.assertIn("held_out", result["holdout"]["scores"]["ground"])
        self.assertTrue(all(Path(path).is_file() for path in result["holdout"]["artifacts"].values()))

    def test_no_sampled_endpoints_has_empty_scores(self):
        _, velocities = self.cache_recording(self.bag, [(8, 10)], self.legacy)
        with (patch.object(joint, "OUT", self.root), patch.object(joint, "bag_messages", return_value=()),
              patch.object(joint, "scan_velocities", side_effect=velocities.values())):
            summary = four_lidars.run_four_lidars_calibration(self.bag, artifacts_name="custom")
        static = summary["static_self_check"]
        self.assertEqual(static["endpoint_roles"], [])
        self.assertIsNone(static["start_end"]["z_span_rms_cm"]["calibrated"])
        self.assertEqual(len(static["all"]["ground_by_interval"]), 1)
        diagnostic = summary["training"]["flat_ground_constraint"]
        self.assertTrue(diagnostic["enabled"])
        self.assertFalse(diagnostic["applied"])
        self.assertEqual(diagnostic["synced_group_counts"], [])

    def test_four_lidars_rejects_invalid_flat_ground_weight(self):
        for weight in (-.1, float("inf"), float("nan")):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "flat_ground_weight"):
                four_lidars.run_four_lidars_calibration(self.bag, flat_ground_weight=weight)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bag = make_bag(self.root)
        self.out = self.root / "out"
        self.relative = self.root / "lidars.yaml"
        self.segments = self.root / "segments.json"
        self.segments.write_text("{}")
        self.geometry = {frame: mat_to_pose(np.eye(4)) for frame in FRAMES.values()}
        self.relative.write_text(yaml.safe_dump({KIT: self.geometry}))
        self.imu = dict(mat_to_pose(np.eye(4)), z=.43)
        self.base = dict(mat_to_pose(np.eye(4)), z=1.6)
        count = dict(overall=dict(count=30, rms_mm=2.0))
        metrics = {key: copy.deepcopy(count) for key in ("calibrated", "tf_static")}
        pair_metrics = {f"{a}-{b}": metrics for a, b in joint.PAIRS}
        static = dict(point_to_plane={"pairs": pair_metrics}, z_span_rms_cm=dict(calibrated=.8, tf_static=1.5))
        digest = sha256(self.relative.read_bytes()).hexdigest()
        self.lidars = dict(calibrated_extrinsics_yaml=str(self.relative), segments_path=str(self.segments),
                           lidar_extrinsics_sha256=digest, training=dict(
                               converged=True, iterations=6, information=dict(rank=18, condition_number=681.)),
                           zero_leakage=dict(zero_leakage=True, leak_count=0), holdout=None,
                           static_self_check=dict(endpoint_roles=["start_static", "end_static"],
                                                  start_end=static, all=static),
                           artifacts={"segments.json": str(self.segments)})
        self.base_result = dict(imu_extrinsic=self.imu, candidate=self.base, lidar_extrinsics_sha256=digest,
                                wheel_intrinsics=dict(s_omega=1.02, b_v=-.01, s_v=.99, wheel_offset_s=.03),
                                keyframes=dict(total=20, straight=4, left_turn=8, right_turn=8),
                                artifacts={"base_link_report": str(self.root / "base_link_report.json")})

        self.write_tf_static({})

    def write_tf_static(self, edges):
        from mcap.writer import Writer
        from rclpy.serialization import serialize_message
        from tf2_msgs.msg import TFMessage

        transforms = [stamped_tf(*edge, matrix) for edge, matrix in edges.items()]
        with (self.bag / "scan.mcap").open("wb") as stream:
            writer = Writer(stream)
            writer.start()
            channel = writer.register_channel("/tf_static", "cdr", 0)
            writer.add_message(channel, 0, serialize_message(TFMessage(transforms=transforms)), 0)
            writer.finish()

    def fake_four_lidars(self, bag, *, progress_cb, **options):
        self.assertEqual(bag, self.bag)
        progress_cb("segmentation", .15, "Detected 4 stops")
        progress_cb("four_lidars", 1.0, "LiDAR calibration complete")
        return self.lidars

    def fake_base_link(self, bag, relative, *, progress_cb, **options):
        self.assertEqual((bag, relative), (self.bag, self.relative))
        progress_cb("base_link", .4, "Base link calibration")
        return self.base_result

    def test_merge_report_progress_and_target_hook(self):
        events = []
        self.write_tf_static({(KIT, "imu_link"): np.eye(4)})

        def target(bag, *, segments_path, lidar_extrinsics_yaml, output_dir, suggested, progress_cb, cancel_check):
            self.assertEqual((bag, segments_path, lidar_extrinsics_yaml), (self.bag, self.segments, self.relative))
            self.assertEqual(suggested, self.relative)
            output = output_dir / "target.json"
            output.write_text("{}")
            progress_cb("target_roi", .5, "Completed target measurement")
            return dict(status="PASS", artifacts={"score": str(output)})

        holdout = self.root / "holdout"
        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars) as lidar,
              patch.object(pipeline, "run_base_link_calibration", side_effect=self.fake_base_link) as base):
            result = pipeline.run_calibration_pipeline(
                self.bag, output_dir=self.out, holdout_bag=holdout, suggested=self.relative,
                target_eval_fn=target, progress_cb=lambda *event: events.append(event), rebuild_motion=True,
                vehicle_id="aps-override", workers=8)
        self.assertEqual(lidar.call_args.kwargs["holdout_bag"], holdout)
        self.assertEqual(lidar.call_args.kwargs["flat_ground_weight"], .6)
        self.assertEqual(result["parameters"]["flat_ground_weight"], .6)
        self.assertEqual(base.call_args.kwargs["holdout_bag"], holdout)
        self.assertTrue(base.call_args.kwargs["rebuild_motion"])
        self.assertEqual(base.call_args.kwargs["workers"], 8)
        self.assertEqual(result["overall_status"], "PASS")
        self.assertEqual(json.loads((self.out / "calibration_report.json").read_text()), result)
        yaml_doc = yaml.safe_load((self.out / "sensor_kit_calibration.yaml").read_text())
        self.assertEqual(yaml_doc, {KIT: dict(self.geometry, imu_link=self.imu), "base_link": {KIT: self.base}})
        self.assertEqual(result["imu_parent"], KIT)
        self.assertIn("score", result["artifacts"]["target_eval"])
        self.assertEqual(result["parameters"]["vehicle_id"], "aps-override")
        name = "aps-override_calibrated_tf_static.yaml"
        out_yaml = self.out / name
        self.assertEqual(result["artifacts"]["calibrated_tf_static"], str(out_yaml))
        self.assertEqual(result["artifacts"]["bag_calibrated_tf_static"], str(self.bag / name))
        self.assertEqual(out_yaml.read_bytes(), (self.bag / name).read_bytes())
        self.assertEqual(yaml.safe_load(out_yaml.read_text()), yaml_doc)
        for note in (f"# Cross-validated against: {holdout}",
                     "s_omega=1.02, b_v=-0.01, s_v=0.99, lag=0.03 s",
                     "IMU roll/pitch calibrated"):
            self.assertIn(note, out_yaml.read_text())
        steps = [value for _, value, _ in events]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual((steps[0], steps[-1]), (0., 1.))

    def test_independent_stages_overlap_and_serialize_progress(self):
        overlap = Barrier(2, timeout=3)
        target_done = Event()
        callback_lock = Lock()
        events = []
        tokens = {}

        def progress(*event):
            self.assertTrue(callback_lock.acquire(blocking=False))
            try:
                events.append(event)
            finally:
                callback_lock.release()

        def base(*args, output_dir, progress_cb, cancel_check, **kwargs):
            self.assertEqual(output_dir, self.out / "base_link")
            tokens["base"] = cancel_check
            overlap.wait()
            progress_cb("base", .1, "base progress")
            self.assertTrue(target_done.wait(3))
            progress_cb("base", 1., "base complete")
            return self.base_result

        def target(*args, output_dir, progress_cb, cancel_check, **kwargs):
            self.assertEqual(output_dir, self.out / "target_eval")
            tokens["target"] = cancel_check
            overlap.wait()
            progress_cb("target", 1., "target complete")
            target_done.set()
            return {"status": "PASS"}

        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration", side_effect=base)):
            report = pipeline.run_calibration_pipeline(
                self.bag, output_dir=self.out, target_eval_fn=target, progress_cb=progress)
        self.assertIs(tokens["base"], tokens["target"])
        self.assertEqual(list(report["timings"]), ["four_lidars", "base_link", "target_eval", "total"])
        self.assertEqual(report["base_link"], self.base_result)
        self.assertEqual(report["target_eval"], {"status": "PASS"})
        values = [fraction for _, fraction, _ in events]
        self.assertEqual(values, sorted(values))

    def test_parallel_stage_exception_cancels_and_joins_peer(self):
        overlap = Barrier(2, timeout=3)
        peer_finished = Event()
        failure = ValueError("target failed")

        def base(*args, cancel_check, **kwargs):
            overlap.wait()
            try:
                until = Event()
                for _ in range(300):
                    check_cancel(cancel_check)
                    until.wait(.01)
                self.fail("Peer never received cancellation")
            finally:
                peer_finished.set()

        def target(*args, **kwargs):
            overlap.wait()
            raise failure

        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration", side_effect=base)):
            with self.assertRaises(ValueError) as raised:
                pipeline.run_calibration_pipeline(self.bag, output_dir=self.out, target_eval_fn=target)
        self.assertIs(raised.exception, failure)
        self.assertTrue(peer_finished.is_set())
        self.assertFalse((self.out / "calibration_report.json").exists())

    def test_parallel_external_cancellation_reaches_both_stages(self):
        overlap = Barrier(2, timeout=3)
        requested = Event()
        stopped = []

        def work(stage, cancel_check):
            overlap.wait()
            if stage == "target":
                requested.set()
            self.assertTrue(requested.wait(3))
            try:
                check_cancel(cancel_check)
            finally:
                stopped.append(stage)
            self.fail("Stage did not stop")

        def base(*args, cancel_check, **kwargs):
            work("base", cancel_check)

        def target(*args, cancel_check, **kwargs):
            work("target", cancel_check)

        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration", side_effect=base)):
            with self.assertRaises(pipeline.CalibrationCancelled):
                pipeline.run_calibration_pipeline(self.bag, output_dir=self.out, target_eval_fn=target,
                                                  cancel_check=requested.is_set)
        self.assertCountEqual(stopped, ["base", "target"])
        self.assertFalse((self.out / "calibration_report.json").exists())

    def test_airy_imu_uses_calibrated_mount_and_preserves_factory_parent(self):
        factory_front = pose([.4, .2, -.3], [.1, 0., .2])
        calibrated_front = pose([.5, .1, -.2], [.03, .04, .12])
        front_from_bracket = pose([.1, .03, .2], [0., .3, 0.])
        kit_from_imu = pose([.55, .14, -.12], [.1, .2, .4])
        self.geometry[FRONT] = mat_to_pose(calibrated_front)
        self.relative.write_text(yaml.safe_dump({KIT: self.geometry}))
        digest = sha256(self.relative.read_bytes()).hexdigest()
        self.lidars["lidar_extrinsics_sha256"] = digest
        self.base_result.update(imu_frame=AIRY_IMU, imu_extrinsic=mat_to_pose(kit_from_imu),
                                lidar_extrinsics_sha256=digest)

        for parent in (FRONT, "front_imu_bracket"):
            with self.subTest(parent=parent):
                edges = {(KIT, FRONT): factory_front, (parent, AIRY_IMU): np.eye(4)}
                kit_from_parent = calibrated_front
                if parent != FRONT:
                    edges[FRONT, parent] = front_from_bracket
                    kit_from_parent = calibrated_front @ front_from_bracket
                self.write_tf_static(edges)
                with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
                      patch.object(pipeline, "run_base_link_calibration", side_effect=self.fake_base_link)):
                    report = pipeline.run_calibration_pipeline(
                        self.bag, output_dir=self.out, skip_target_eval=True)
                delivery = yaml.safe_load((self.out / "sensor_kit_calibration.yaml").read_text())
                self.assertNotIn(AIRY_IMU, delivery[KIT])
                self.assertEqual(report["imu_parent"], parent)
                exported = pose_to_mat(delivery[parent][AIRY_IMU])
                np.testing.assert_allclose(kit_from_parent @ exported, kit_from_imu, atol=1e-12)

    def test_duplicate_child_in_delivery_raises_before_publication(self):
        duplicate = FRAMES["left"]
        self.base_result["imu_frame"] = duplicate
        self.write_tf_static({(KIT, FRONT): np.eye(4), (FRONT, duplicate): np.eye(4)})
        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration", side_effect=self.fake_base_link)):
            with self.assertRaisesRegex(ValueError, f"{duplicate} has multiple parents"):
                pipeline.run_calibration_pipeline(self.bag, output_dir=self.out, skip_target_eval=True)
        self.assertFalse((self.out / "sensor_kit_calibration.yaml").exists())
        self.assertFalse((self.out / "calibration_report.json").exists())

    def test_skip_modes_use_factory_tf_and_do_not_call_target(self):
        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "_factory_geometry", return_value=("imu_link", self.imu, self.base)),
              patch.object(pipeline, "run_base_link_calibration") as base,
              patch.object(pipeline, "import_module") as imported):
            result = pipeline.run_calibration_pipeline(self.bag, skip_base_link=True, skip_target_eval=True)
        base.assert_not_called()
        imported.assert_not_called()
        self.assertEqual(result["imu_parent"], KIT)
        self.assertEqual(result["base_link"]["status"], "skipped")
        self.assertEqual(result["target_eval"]["status"], "skipped")
        self.assertEqual(result["transform_sources"]["imu_and_base"], "tf_static")
        self.assertEqual(result["gates"]["base_link_keyframes"]["status"], "SKIPPED")
        self.assertTrue(Path(result["artifacts"]["calibration_report"]).is_file())
        summary = Path(result["artifacts"]["calibrated_tf_static"]).read_text()
        self.assertEqual(summary.count("using factory TF (skip_base_link)"), 2)

    def test_tf_static_retains_factory_edges_and_replaces_old_lidar_parent(self):
        camera, optical = "front_camera_link", "front_camera_optical_frame"
        left, right, top = (FRAMES[key] for key in ("left", "right", "top"))
        identity = np.eye(4)
        factory = {
            (camera, optical): pose([.01, -.04, .03], [-1.5, 0., -1.5]),
            (KIT, camera): pose([.4, .2, -.3], [.1, 0., .2]),
            (KIT, "imu_link"): identity, (FRONT, AIRY_IMU): identity,
            (KIT, FRONT): identity, (KIT, left): identity, ("previous_parent", left): identity,
            ("base_link", KIT): identity, ("map", "viewer"): identity,
        }
        self.write_tf_static(factory)
        left_pose = dict(self.geometry[left], x=.14)
        kit = dict(self.geometry, **{left: left_pose})
        tree, preserved = pipeline.build_calibrated_tf_static(self.bag, {KIT: kit, "base_link": {KIT: self.base}})
        self.assertEqual(list(tree), ["base_link", KIT, FRONT, camera, "map"])
        self.assertEqual(list(tree[KIT]), [FRONT, left, right, top, camera, "imu_link"])
        self.assertEqual(preserved, {KIT: [FRONT, camera, "imu_link"], FRONT: [AIRY_IMU],
                                     camera: [optical], "map": ["viewer"]})
        for parent, children in preserved.items():
            for child in children:
                np.testing.assert_allclose(pose_to_mat(tree[parent][child]), factory[parent, child], atol=1e-12)
        self.assertEqual(tree[KIT][left], left_pose)
        self.assertEqual(tree["base_link"][KIT], self.base)

    def test_tf_static_validates_final_graph(self):
        identity = np.eye(4)
        for transforms, factory, error in (
            ({}, {("a", "c"): identity, ("b", "c"): identity}, "multiple parents"),
            ({"a": {"c": self.imu}, "b": {"c": self.imu}}, {}, "multiple parents"),
            ({}, {("a", "b"): identity, ("b", "a"): identity}, "cycle"),
            ({}, {("a", "b"): identity * np.nan}, "Invalid factory TF"),
            ({"a": {"b": dict(self.imu, roll=float("inf"))}}, {}, "Non-finite calibration transform"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                pipeline.build_calibrated_tf_static(self.bag, transforms, factory_edges=factory)

    def test_infer_vehicle_id(self):
        folder = self.root / "data" / "aps_005test" / "base2sensorkit_20261216_145823"
        self.assertEqual(pipeline.infer_vehicle_id(folder), "aps_005test")
        self.assertEqual(pipeline.infer_vehicle_id(self.root / "bags" / "recording"), "recording")
        self.assertEqual(pipeline.infer_vehicle_id(folder, ""), "aps_005test")
        self.assertEqual(pipeline.infer_vehicle_id(folder, "aps-custom.1"), "aps-custom.1")
        for invalid in ("../outside", "a/b", r"a\b", "aps..test", ".", "C:aps", "aps\n"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "single filename fragment"):
                pipeline.infer_vehicle_id(folder, invalid)
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            pipeline.parse_args(["bag", "--vehicle-id", "../outside"])
        self.assertIn("vehicle_id must be a single filename fragment", stderr.getvalue())

    def test_read_only_bag_writes_delivery_only(self):
        tools = Path(pipeline.__file__).resolve().parents[2]
        for source in ("Base2Sensorkit_cal", "lidar_cube_viewer_V05"):
            bag = tools / source / "data" / self.root.name
            out = self.out / source
            with (self.subTest(source=source),
                  patch.object(pipeline, "_read_factory_tf", return_value={}),
                  patch.object(pipeline, "run_four_lidars_calibration", return_value=self.lidars),
                  patch.object(pipeline, "run_base_link_calibration", return_value=self.base_result)):
                report = pipeline.run_calibration_pipeline(bag, output_dir=out, skip_target_eval=True,
                                                           vehicle_id="readonly")
                self.assertNotIn("bag_calibrated_tf_static", report["artifacts"])
                name = "readonly_calibrated_tf_static.yaml"
                self.assertTrue((out / name).is_file())
                self.assertFalse((bag / name).exists())
                exported = pipeline.export_calibrated_tf_static_from_report(out / "calibration_report.json")
                self.assertEqual(exported, {"calibrated_tf_static": str(out / name)})
                self.assertFalse((bag / name).exists())

    def test_backfill_legacy_report_and_optional_bag_write(self):
        self.out.mkdir()
        report_path = self.out / "calibration_report.json"
        report = dict(parameters=dict(bag=str(self.bag)), base_link={"status": "skipped"},
                      artifacts=dict(sensor_kit_calibration="/old/sensor_kit_calibration.yaml"))
        report_path.write_text(json.dumps(report))
        self.write_tf_static({(KIT, "front_camera_link"): np.eye(4)})
        delivery = {KIT: dict(self.geometry, imu_link=self.imu), "base_link": {KIT: self.base}}
        (self.out / "sensor_kit_calibration.yaml").write_text(yaml.safe_dump(delivery))

        exported = pipeline.export_calibrated_tf_static_from_report(report_path)
        name = f"{pipeline.infer_vehicle_id(self.bag)}_calibrated_tf_static.yaml"
        self.assertEqual(Path(exported["calibrated_tf_static"]), self.out / name)
        self.assertEqual(Path(exported["bag_calibrated_tf_static"]), self.bag / name)
        tree = yaml.safe_load((self.out / name).read_text())
        self.assertEqual(tree[KIT]["front_camera_link"], mat_to_pose(np.eye(4)))
        self.assertEqual(tree[KIT]["imu_link"], self.imu)
        self.assertEqual(json.loads(report_path.read_text()), report)

        custom = self.root / "custom"
        override = pipeline.export_calibrated_tf_static_from_report(
            report_path, output_dir=custom, vehicle_id="custom-id", write_to_bag=False)
        name = "custom-id_calibrated_tf_static.yaml"
        self.assertEqual(override, {"calibrated_tf_static": str(custom / name)})
        self.assertEqual(yaml.safe_load((custom / name).read_text()), tree)
        self.assertFalse((self.bag / name).exists())

    def test_static_gate_allows_five_connected_pairs(self):
        static = self.lidars["static_self_check"]
        pairs = static["all"]["point_to_plane"]["pairs"]
        pairs["left-right"] = dict(tf_static=pairs["left-right"]["tf_static"],
                                   calibrated=dict(overall=dict(count=0, rms_mm=None)))
        gate = pipeline._static_gate(static)
        self.assertEqual(gate["status"], "PASS")
        self.assertEqual(gate["metrics"]["start_end"]["calibrated"]["supported_pairs"], 5)
        self.assertNotIn("left-right", gate["metrics"]["all"]["calibrated"]["supported_pair_names"])

        del pairs["right-top"]
        gate = pipeline._static_gate(static)
        self.assertEqual(gate["status"], "WARN")
        self.assertTrue(any("fewer than five" in issue for issue in gate["issues"]))

        del pairs["front-right"]
        gate = pipeline._static_gate(static)
        self.assertTrue(any("connect all four" in issue for issue in gate["issues"]))

    def test_pending_target_and_warn_or_fail_gates(self):
        self.lidars["static_self_check"]["endpoint_roles"] = ["start_static"]
        self.base_result["keyframes"]["right_turn"] = 0
        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration", side_effect=self.fake_base_link),
              patch.object(pipeline, "import_module",
                           side_effect=ModuleNotFoundError(name="calib.target_eval"))):
            warn = pipeline.run_calibration_pipeline(self.bag, output_dir=self.out)
            self.lidars["training"]["information"] = dict(rank=17, condition_number=None)
            failed = pipeline.run_calibration_pipeline(self.bag, output_dir=self.out)
        self.assertEqual(warn["overall_status"], "WARN")
        self.assertEqual(warn["target_eval"]["status"], "pending")
        self.assertEqual(warn["gates"]["static_self_check"]["status"], "WARN")
        self.assertEqual(warn["gates"]["base_link_keyframes"]["status"], "WARN")
        self.assertEqual(failed["overall_status"], "FAIL")
        self.assertEqual(failed["gates"]["four_lidars_condition"]["status"], "FAIL")

    def test_discovers_phase_23_hook(self):
        def target(*args, **kwargs):
            return {"status": "WARN"}

        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration", side_effect=self.fake_base_link),
              patch.object(pipeline, "import_module", return_value=SimpleNamespace(evaluate_targets=target)) as find):
            report = pipeline.run_calibration_pipeline(self.bag, output_dir=self.out)
        find.assert_called_once_with(".target_eval", "calib")
        self.assertEqual(report["gates"]["target_eval"]["status"], "WARN")

    def test_cancel_from_progress_before_base_link_and_publication(self):
        cancelled = False

        def progress(stage, fraction, message):
            nonlocal cancelled
            if stage == "segmentation":
                cancelled = True

        with (patch.object(pipeline, "run_four_lidars_calibration", side_effect=self.fake_four_lidars),
              patch.object(pipeline, "run_base_link_calibration") as base):
            with self.assertRaises(pipeline.CalibrationCancelled):
                pipeline.run_calibration_pipeline(
                    self.bag, output_dir=self.out, progress_cb=progress, cancel_check=lambda: cancelled)
        base.assert_not_called()
        self.assertFalse((self.out / "sensor_kit_calibration.yaml").exists())
        self.assertFalse((self.out / "calibration_report.json").exists())

    def test_cli_defaults_to_detected_worker_count(self):
        with patch("calib._calibration_runtime.os.cpu_count", return_value=32):
            self.assertEqual(pipeline.parse_args(["bag"]).workers, 8)
            self.assertEqual(pipeline.parse_args(["bag", "--workers", "1"]).workers, 1)
        with patch("calib._calibration_runtime.os.cpu_count", return_value=None):
            self.assertEqual(pipeline.parse_args(["bag"]).workers, 1)

    def test_cli_flat_ground_weight(self):
        self.write_tf_static({(KIT, "imu_link"): pose_to_mat(self.imu), ("base_link", KIT): pose_to_mat(self.base)})
        self.assertEqual(pipeline.parse_args(["bag"]).flat_ground_weight, .6)
        for flags, weight in ((["--flat-ground-weight", ".9"], .9),
                              (["--no-flat-ground-constraint"], 0.),
                              (["--no-flat-ground-constraint", "--flat-ground-weight", ".9"], 0.)):
            with self.subTest(flags=flags), patch.object(pipeline, "run_four_lidars_calibration",
                                                        side_effect=self.fake_four_lidars) as lidar:
                options = vars(pipeline.parse_args(["bag", *flags, "--skip-base-link", "--skip-target-eval"]))
                options.update(bag=self.bag, output_dir=self.out)
                report = pipeline.run_calibration_pipeline(**options)
                self.assertEqual(lidar.call_args.kwargs["flat_ground_weight"], weight)
                self.assertEqual(report["parameters"]["flat_ground_weight"], weight)
        for weight in ("-.1", "inf", "nan"):
            with self.subTest(weight=weight), redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                pipeline.parse_args(["bag", "--flat-ground-weight", weight])
            self.assertIn("--flat-ground-weight must be finite and nonnegative", stderr.getvalue())

    def test_cli_parses_and_forwards_all_options(self):
        args = ["bag", "--output-dir", "out", "--holdout-bag", "second", "--suggested", "ref.yaml",
                "--artifacts-name", "custom", "--workers", "3", "--rebuild-tracks", "--rebuild-patches",
                "--rebuild-motion", "--buffer-s", ".2", "--skip-base-link", "--skip-target-eval",
                "--vehicle-id", "aps-custom"]
        with (patch.object(pipeline, "run_calibration_pipeline",
                           return_value=dict(overall_status="PASS", artifacts={"calibration_report": "out/report"})) as run,
              patch("builtins.print")):
            self.assertEqual(run_calibration.main(args), 0)
        options = run.call_args.kwargs
        self.assertTrue(callable(options.pop("progress_cb")))
        self.assertEqual(options, dict(bag=Path("bag"), output_dir=Path("out"), holdout_bag=Path("second"),
                                      suggested=Path("ref.yaml"), artifacts_name="custom", workers=3,
                                      rebuild_tracks=True, rebuild_patches=True, rebuild_motion=True,
                                      buffer_s=.2, skip_base_link=True, skip_target_eval=True,
                                      enable_mod4_desawtooth=True, flat_ground_weight=.6, vehicle_id="aps-custom"))
