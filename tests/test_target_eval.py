"""Synthetic raised trihedra and an MCAP-backed pipeline hook test."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from calib import _calibration_runtime, pipeline, target_eval
from calib._calibration_runtime import CalibrationCancelled, ReadOnlySourceError
from calib.align_relative_3d import apply_tf
from calib.calibrate_flat_ground import FRAMES, mat_to_pose
from calib.check_lidar_extrinsics import KIT, MIDPOINT_NS, inverse, transform
from v05.lidar_cube_core import read_xyz, stamp_ns
from v05.v02_scene import Scene


CORNER = np.array([3., 2.5, 1.15])
GROUND_Z = -.35
SHIFT = np.array([.08, -.02, .01])


def trihedron(corner, *, step=.035, start=.035):
    samples = np.arange(start, .40, step)
    u, v = np.meshgrid(samples, samples)
    return np.concatenate([corner + np.column_stack((np.zeros(u.size), u.ravel(), v.ravel()))[:, order]
                           for order in ([0, 1, 2], [1, 0, 2], [1, 2, 0])])


def scene_clouds(corner=CORNER):
    ground_x, ground_y = np.meshgrid(np.arange(-4, 5, .16), np.arange(-4, 5, .16))
    ground = np.column_stack((ground_x.ravel(), ground_y.ravel(), np.full(ground_x.size, GROUND_Z)))
    z = np.arange(GROUND_Z, GROUND_Z + 2.6, .04)
    pole = np.column_stack((np.full(z.size, 2.1), np.full(z.size, 2.5), z))
    leg = pole[z < min(GROUND_Z + .85, corner[2] - .20)] + [.9, 0., 0.]
    y, w = np.meshgrid(np.arange(-2, 2, .08), np.arange(.2, 2., .08))
    wall = np.column_stack((np.full(y.size, 6.2), y.ravel(), w.ravel()))
    target = trihedron(corner)
    return {"left": np.vstack((target, ground, pole, leg)),
            "top": np.vstack((target, ground[::2], wall)),
            "front": ground[1::2], "right": np.vstack((pole, wall))}


def fixture(corner=CORNER, *, clutter=True):
    kit = scene_clouds(corner) if clutter else {s: trihedron(corner) for s in ("left", "top")}
    fitted = {s: transform(Rotation.from_euler("z", i * .17).as_matrix(),
                           np.array([.3 * i, -.1 * i, .2 * i])) for i, s in enumerate(FRAMES)}
    factory = dict(fitted)
    rotation = Rotation.from_euler("z", 3, degrees=True).as_matrix()
    factory["top"] = transform(rotation, corner + SHIFT - rotation @ corner) @ fitted["top"]
    return {s: apply_tf(points, inverse(fitted[s])) for s, points in kit.items()}, {
        "calibrated": fitted, "tf_static": factory}


def manual(corner=CORNER):
    return np.column_stack((corner - .12, corner + .55))


def write_recording(root, samples, mounts, **writer_options):
    from mcap.writer import Writer
    from geometry_msgs.msg import TransformStamped
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import PointCloud2, PointField
    from tf2_msgs.msg import TFMessage

    root.mkdir()
    (root / "metadata.yaml").write_text(yaml.safe_dump({
        "rosbag2_bagfile_information": {"relative_file_paths": ["recording.mcap"]}}))
    with (root / "recording.mcap").open("wb") as stream:
        writer = Writer(stream, **writer_options)
        writer.start()
        tf = writer.register_channel("/tf_static", "cdr", 0)
        edges = []
        for s, mount in mounts.items():
            edge = TransformStamped()
            edge.header.frame_id, edge.child_frame_id = KIT, FRAMES[s]
            q = Rotation.from_matrix(mount[:3, :3]).as_quat().tolist()
            edge.transform.rotation.x, edge.transform.rotation.y, edge.transform.rotation.z, edge.transform.rotation.w = q
            edge.transform.translation.x, edge.transform.translation.y, edge.transform.translation.z = mount[:3, 3].tolist()
            edges.append(edge)
        writer.add_message(tf, 0, serialize_message(TFMessage(transforms=edges)), 0)

        channels = {s: writer.register_channel(f"/sensing/lidar/{s}/pointcloud_raw_ex", "cdr", 0)
                    for s in FRAMES}
        for stamp, clouds, *log_times in samples:
            log_time = log_times[0] if log_times else stamp
            for s, points in clouds.items():
                scan = PointCloud2(height=1, width=len(points), point_step=12, row_step=12 * len(points),
                                   fields=[PointField(name=axis, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                                           for i, axis in enumerate("xyz")],
                                   data=points.astype("<f4").tobytes(), is_dense=True)
                scan.header.frame_id = FRAMES[s]
                scan.header.stamp.sec, scan.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                writer.add_message(channels[s], log_time, serialize_message(scan), stamp)
        writer.finish()


class ROIOverrideTests(unittest.TestCase):
    def test_save_load_update_and_clear_independent_segments(self):
        with TemporaryDirectory() as dirname:
            directory = Path(dirname) / "target_eval"
            filename = directory / target_eval.ROI_OVERRIDES_FILENAME
            bounds = manual()
            expected = dict(zip(target_eval.ROI_KEYS, bounds.ravel().tolist()))
            self.assertEqual(target_eval.load_roi_overrides(directory), {})
            self.assertFalse(target_eval.clear_roi_override(directory, 2))
            self.assertFalse(directory.exists())
            self.assertEqual(target_eval.save_roi_override(directory, 2, bounds), filename)
            target_eval.save_roi_override(directory, "3", expected)
            updated = dict(expected, z_min=expected["z_min"] + .06)
            target_eval.save_roi_override(directory, "2", updated)
            self.assertEqual(target_eval.load_roi_overrides(directory), {"2": updated, "3": expected})
            before = filename.read_bytes()
            for invalid in (dict(updated, z_min=float("nan")), dict(updated, z_min=updated["z_max"])):
                with self.assertRaises(ValueError):
                    target_eval.save_roi_override(directory, 2, invalid)
                self.assertEqual(filename.read_bytes(), before)
            self.assertTrue(target_eval.clear_roi_override(directory, "2"))
            self.assertFalse(target_eval.clear_roi_override(directory, 2))
            self.assertEqual(target_eval.load_roi_overrides(directory), {"3": expected})
            self.assertTrue(target_eval.clear_roi_override(directory, 3))
            self.assertEqual(target_eval.load_roi_overrides(directory), {})

    def test_save_and_clear_reject_read_only_source_directories(self):
        with TemporaryDirectory() as dirname:
            tools = Path(dirname)
            with patch.object(_calibration_runtime, "__file__", tools / "suite/calib/_calibration_runtime.py"):
                for name in ("Base2Sensorkit_cal", "lidar_cube_viewer_V05"):
                    with self.subTest(name=name):
                        directory = tools / name / "target_eval"
                        with self.assertRaises(ReadOnlySourceError):
                            target_eval.save_roi_override(directory, 2, manual())
                        self.assertFalse(directory.exists())

                        directory.mkdir(parents=True)
                        bounds = dict(zip(target_eval.ROI_KEYS, manual().ravel().tolist()))
                        path = directory / target_eval.ROI_OVERRIDES_FILENAME
                        original = json.dumps({"2": bounds})
                        path.write_text(original, encoding="utf-8")
                        self.assertFalse(target_eval.clear_roi_override(directory, 3))
                        with self.assertRaises(ReadOnlySourceError):
                            target_eval.clear_roi_override(directory, 2)
                        self.assertEqual(path.read_text(encoding="utf-8"), original)


class TargetROITests(unittest.TestCase):
    def assert_target(self, roi, corner):
        self.assertEqual(roi["source"], "auto")
        expected = corner + .21
        np.testing.assert_allclose(roi["center"], expected, atol=.05)
        self.assertLess(max(roi[f"{axis}_max"] - roi[f"{axis}_min"] for axis in "xyz"), .85)

    def test_raised_roi_rejects_ground_support_pole_and_wall(self):
        roi = target_eval.locate_target_roi(scene_clouds())
        self.assert_target(roi, CORNER)
        self.assertFalse(roi["used_fallback_height_band"])
        self.assertGreater(roi["z_min"], .85)

    def test_auto_roi_adds_ten_centimeters_on_each_side(self):
        self.assertEqual(target_eval.ROI_PADDING_M, .10)
        target = trihedron(CORNER)
        roi = target_eval.locate_target_roi({"left": target, "top": target}, ([0, 0, 1], -GROUND_Z))
        lower = np.array([roi[f"{axis}_min"] for axis in "xyz"])
        upper = np.array([roi[f"{axis}_max"] for axis in "xyz"])
        np.testing.assert_allclose(lower, target.min(axis=0) - .10, atol=1e-6)
        np.testing.assert_allclose(upper, target.max(axis=0) + .10, atol=1e-6)
        np.testing.assert_allclose(upper - lower, np.ptp(target, axis=0) + .20, atol=1e-6)

    def test_roi_voxel_counts_follow_v05_first_points_in_input_order(self):
        points = np.array([[.12, 0, 0], [-.02, 0, 0], [.11, 0, 0], [.02, 0, 0],
                           [-.04, 0, 0], [-.01, 0, 0]])
        sampled, counts = target_eval._roi_voxels(points)
        np.testing.assert_array_equal(sampled, target_eval.v05.voxel_downsample(points, .05))
        np.testing.assert_array_equal(counts, [2, 3, 1])

    def test_roi_recovers_static_target_from_trail_despite_distant_decoy(self):
        ground = ([0, 0, 1], -GROUND_Z)
        target = trihedron(CORNER, step=.05, start=.025)
        decoy_corner = CORNER + [-1., -5., 0.]
        decoy = trihedron(decoy_corner)
        trail = CORNER + np.array(np.meshgrid(np.arange(.475, 3., .055),
                                              np.arange(.025, .36, .055),
                                              np.arange(.025, .31, .055))).reshape(3, -1).T
        # The first density cut leaves a six-hit bridge spanning the entire trail.
        bridge = trail[(trail[:, 1] < CORNER[1] + .05) & (trail[:, 2] < CORNER[2] + .05)]
        trail = np.vstack((trail, np.tile(bridge, (5, 1))))
        static = np.tile(target, (30, 1))
        isolated = target_eval.locate_target_roi({"left": target, "top": target}, ground)
        self.assert_target(isolated, CORNER)
        self.assertFalse(isolated["used_fallback_height_band"])
        self.assertEqual(target_eval.locate_target_roi({"left": static, "top": static}, ground), isolated)
        self.assert_target(target_eval.locate_target_roi({"front": decoy}, ground), decoy_corner)
        clouds = {"front": decoy, "left": np.vstack((static, trail)), "top": static}
        self.assertEqual(target_eval.locate_target_roi(clouds, ground), isolated)

    def test_oversized_sparse_and_uniform_dense_walls_have_no_target(self):
        x, z = np.meshgrid(np.arange(1.5, 5., .08), np.arange(.8, 1.6, .08))
        wall = np.column_stack((x.ravel(), 1.5 + .1 * x.ravel(), z.ravel()))
        for repeats in (1, 45):
            with self.subTest(repeats=repeats):
                clouds = {"left": np.tile(wall, (repeats, 1))}
                self.assertIsNone(target_eval.locate_target_roi(clouds, ([0, 0, 1], -GROUND_Z)))

    def test_roi_prefers_shared_trihedron_to_dense_single_sensor_candidate(self):
        clouds = scene_clouds()
        decoy = trihedron(CORNER + [-.5, -1.6, 0.], step=.015)
        clouds["front"] = np.vstack((clouds["front"], decoy))
        self.assert_target(target_eval.locate_target_roi(clouds), CORNER)

    def test_roi_prefers_independent_three_face_support_over_fused_decoy(self):
        for corner, uses_fallback in ((CORNER, False), (CORNER - [0, 0, .94], True)):
            with self.subTest(uses_fallback=uses_fallback):
                decoy_corner = CORNER + [-.5, -1.6, 0.]
                decoy = trihedron(decoy_corner, step=.025)
                faces = np.split(decoy, 3)
                self.assertEqual(len(target_eval._planes(decoy)), 3)
                self.assertTrue(all(not target_eval._planes(face) for face in faces))
                target = trihedron(corner)
                clouds = {"front": faces[0], "left": np.vstack((faces[1], target)),
                          "right": faces[2], "top": target}
                roi = target_eval.locate_target_roi(clouds, ([0, 0, 1], -GROUND_Z))
                self.assert_target(roi, corner)
                self.assertEqual(roi["used_fallback_height_band"], uses_fallback)

    def test_sparse_faces_do_not_require_returns_at_the_corner(self):
        sparse = trihedron(CORNER, step=.02, start=.20)
        strict = target_eval.make_extractor(0, target_eval.FILTER.voxel_size, [], target_eval.ANGLES)
        self.assertFalse(strict(sparse)[0])
        planes = target_eval._planes(sparse)
        self.assertEqual(len(planes), 3)
        np.testing.assert_allclose(target_eval.v05.trihedral_corner(planes), CORNER, atol=1e-6)

    def test_fallback_can_be_disabled_and_manual_bypasses_search(self):
        corner = CORNER - [0, 0, .94]
        clouds = scene_clouds(corner)
        ground = ([0., 0., -2.], 2 * GROUND_Z)
        result = target_eval.locate_target_roi(clouds, ground)
        self.assert_target(result, corner)
        self.assertTrue(result["used_fallback_height_band"])
        direct = target_eval.locate_target_roi(clouds, ground, height_band_m=(.4, 1.5))
        self.assertFalse(direct["used_fallback_height_band"])
        self.assertIsNone(target_eval.locate_target_roi(clouds, ground, allow_height_fallback=False))
        roi = target_eval.locate_target_roi({}, roi_override=manual())
        self.assertEqual(roi["source"], "manual")
        self.assertFalse(roi["used_fallback_height_band"])
        self.assertEqual(target_eval.locate_target_roi({}, roi_override=roi), roi)


class TargetMetricsTests(unittest.TestCase):
    def test_independent_fit_is_diagnostic_only_and_backfills_legacy_scene(self):
        native, mounts = fixture(clutter=False)
        with TemporaryDirectory() as tmp:
            scene = Path(tmp)
            with patch.object(target_eval, "_add_comparisons"):
                original = target_eval.evaluate_segment_target(
                    native, mounts, segment_id=3, roi_override=manual(), output_dir=scene)
            before = (scene / "clouds.npz").read_bytes()
            enriched = target_eval.evaluate_segment_target(native, mounts, segment_id=3, roi_override=manual())
            for options in ({}, {"roi_override": manual()}):
                loaded = target_eval.reload_and_reevaluate_scene(scene, **options)
                self.assertEqual(loaded["candidates"], enriched["candidates"])
                self.assertEqual(loaded["status"], original["status"])
            self.assertEqual((scene / "clouds.npz").read_bytes(), before)
            for scheme, candidate in enriched["candidates"].items():
                for mode in target_eval.MODES:
                    pair = candidate[mode]["pairs"]["left-top"]
                    rms = pair.pop("unconstrained_rms_m")
                    angle = pair.pop("unconstrained_mean_normal_error_deg")
                    self.assertTrue(np.isfinite([rms, angle]).all())
                    if scheme == "calibrated":
                        self.assertLess(rms, 1e-5)
                    else:
                        self.assertGreater(rms, .01)
            self.assertEqual(enriched["candidates"], original["candidates"])

    def test_vote10_ortho3_report_and_native_locked_faces_are_orthogonal(self):
        def check_faces(faces):
            normals = np.asarray([face["normal"] for face in faces])
            self.assertEqual(normals.shape, (3, 3))
            cosines = (normals @ normals.T)[np.triu_indices(3, k=1)]
            self.assertLess(np.max(np.abs(np.degrees(np.arccos(cosines)) - 90)), .01)

        native, mounts = fixture(clutter=False)
        with TemporaryDirectory() as path:
            result = target_eval.evaluate_segment_target(native, mounts, roi_override=manual(), output_dir=path)
            meta = json.loads((Path(path) / "scene_meta.json").read_text())
            for sensor in ("left", "top"):
                check_faces(meta["locked_native_planes"][sensor]["faces"])
                for scheme, candidate in result["candidates"].items():
                    for mode in target_eval.MODES:
                        with self.subTest(sensor=sensor, scheme=scheme, mode=mode):
                            stats = candidate[mode]["sensors"][sensor]
                            self.assertEqual(stats["plane_fit_method"], "vote10+ortho3")
                            self.assertEqual(stats["vote_seeds"], 10)
                            self.assertEqual(stats["face_votes"], [10, 10, 10])
                            self.assertGreaterEqual(stats["pre_ortho_right_angle_deviation_deg"], 0)
                            check_faces(meta["views"][scheme][mode]["faces"][sensor])

    def test_ortho3_reduces_normal_error_and_corner_drift_on_sparse_noisy_face(self):
        face_x, face_y, _ = np.split(trihedron(CORNER, step=.025), 3)
        x, y = np.meshgrid(np.linspace(.23, .39, 12), np.linspace(.05, .38, 13))
        # The sparse third face has a sloped measurement bias and 3 mm jitter.
        z = (x - .31) * .16 + np.random.default_rng(3).normal(0, .003, x.shape)
        face_z = CORNER + np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        roi_raw_points = np.vstack((face_x, face_y, face_z, face_z))
        raw = np.vstack((roi_raw_points, CORNER + 2))
        _, initial = target_eval._fit_roi_planes(roi_raw_points)
        self.assertEqual(len(initial), 3)
        with patch.object(target_eval, "extract_fine_face_points",
                          wraps=target_eval.extract_fine_face_points) as extract_fine:
            filtered, planes, stats = target_eval._fit_clouds({"top": raw}, {"top": np.eye(4)}, manual(), None)
        extract_fine.assert_called_once()
        np.testing.assert_array_equal(extract_fine.call_args.args[0], roi_raw_points)
        self.assertEqual(extract_fine.call_args.kwargs, dict(fine_voxel=.01, edge_margin=.025))
        self.assertGreater(len(roi_raw_points), len(filtered["top"]))
        self.assertEqual(stats["top"]["plane_fit_method"], "vote10+ortho3")
        self.assertGreater(stats["top"]["pre_ortho_right_angle_deviation_deg"], 8)

        def errors(faces):
            normals = np.asarray([face.normal for face in faces])
            normal_error = np.max(np.degrees(np.arccos(np.clip(np.abs(normals).max(axis=1), 0, 1))))
            corner_error = np.linalg.norm(target_eval.v05.trihedral_corner(faces) - CORNER)
            return np.array([normal_error, corner_error])

        before = errors(initial)
        after = errors(planes["top"])
        self.assertGreater(before[1], .04)
        np.testing.assert_array_less(after, .3 * before)

    def test_vote10_stays_stable_with_noise_and_outliers(self):
        rng = np.random.default_rng(24)
        target = trihedron(CORNER)
        raw = np.vstack((target + rng.normal(0, .003, target.shape),
                         CORNER + rng.uniform(-.10, .50, (100, 3))))
        _, planes, stats = target_eval._fit_clouds({"top": raw}, {"top": np.eye(4)}, manual(), None)
        self.assertEqual(stats["top"]["plane_fit_method"], "vote10+ortho3")
        self.assertEqual(stats["top"]["vote_seeds"], 10)
        votes = stats["top"]["face_votes"]
        self.assertEqual(len(votes), 3)
        self.assertTrue(all(8 <= count <= 10 for count in votes), votes)
        np.testing.assert_allclose(target_eval.v05.trihedral_corner(planes["top"]), CORNER, atol=.005)
        normals = np.array([face.normal for face in planes["top"]])
        np.testing.assert_allclose(normals @ normals.T, np.eye(3), atol=np.sin(np.deg2rad(.01)))

    def test_vote10_aligns_face_order_and_rejects_a_shifted_minority(self):
        raw = trihedron(CORNER)
        initial = target_eval._planes(raw)
        first = initial[0]
        shifted = replace(first, offset=first.offset - .06, points=first.points + .06 * first.normal)

        def proposals(points, *, seed):
            faces = initial if seed < 7 else [shifted, *initial[1:]]
            shift = seed % 3
            return faces[shift:] + faces[:shift]

        with patch.object(target_eval, "_planes", side_effect=proposals):
            faces, votes = target_eval._vote_planes(raw, None)
        self.assertEqual(votes, [7, 10, 10])
        np.testing.assert_allclose(target_eval.v05.trihedral_corner(faces), CORNER, atol=1e-6)

    def test_vote10_falls_back_to_seed_zero_when_other_seeds_lack_planes(self):
        raw = trihedron(CORNER, step=.02, start=.20)
        planes = target_eval._planes(target_eval.v05.filter_points(raw, target_eval.FILTER))
        self.assertEqual(len(planes), 3)
        with patch.object(target_eval, "_planes", side_effect=lambda pts, *, seed: planes if seed == 0 else []):
            _, fitted, stats = target_eval._fit_clouds({"top": raw}, {"top": np.eye(4)}, manual(), None)
        self.assertEqual(stats["top"]["plane_fit_method"], "ortho3")
        self.assertNotIn("face_votes", stats["top"])
        np.testing.assert_allclose(target_eval.v05.trihedral_corner(fitted["top"]), CORNER, atol=1e-6)

    def test_mode_metrics_flags_weak_faces_without_altering_pair_quality(self):
        points = trihedron(CORNER)
        fitted = target_eval._planes(target_eval.v05.filter_points(points, target_eval.FILTER))
        self.assertEqual(len(fitted), 3)

        def counted(counts):
            return [replace(plane, inlier_mask=np.ones(count, dtype=bool))
                    for plane, count in zip(fitted, counts)]

        shift = transform(np.eye(3), np.array([.36, 0., 0.]))
        planes = {
            "left": target_eval._transform_planes(counted([404, 198, 69]), shift),
            "top": counted([125, 110, 100]),
            "front": counted([130, 125, 110]),
            "right": [],
        }
        clouds = {sensor: points for sensor in planes}
        fits = dict(left=dict(plane_fit_method="ortho3"), top=dict(plane_fit_method="vote10+ortho3"),
                    front=dict(plane_fit_method="ortho3"), right={})
        mode = target_eval._mode_metrics(clouds, planes, fits, None)
        left = mode["sensors"]["left"]
        self.assertEqual(left["min_plane_inliers"], 69)
        self.assertTrue(left["weak_face"])
        self.assertTrue(left["vote_fallback"])
        self.assertIn("69 点", left["weak_face_warning"])
        self.assertEqual(mode["weak_sensors"], [
            dict(sensor="left", plane_inliers=[404, 198, 69], min_plane_inliers=69, vote_fallback=True),
        ])
        self.assertEqual(mode["sensors"]["top"]["min_plane_inliers"], 100)
        self.assertFalse(mode["sensors"]["top"]["weak_face"])
        self.assertFalse(mode["sensors"]["top"]["vote_fallback"])
        self.assertTrue(mode["sensors"]["front"]["vote_fallback"])
        self.assertFalse(mode["sensors"]["front"]["weak_face"])
        self.assertIsNone(mode["sensors"]["right"]["min_plane_inliers"])
        self.assertFalse(mode["sensors"]["right"]["vote_fallback"])
        self.assertIsNone(mode["sensors"]["right"]["weak_face_warning"])
        pair = mode["pairs"]["left-top"].copy()
        self.assertTrue(pair.pop("weak_face_involved"))
        self.assertFalse(mode["pairs"]["front-top"]["weak_face_involved"])
        self.assertEqual(pair, target_eval._pair_metrics(planes["left"], planes["top"]))
        self.assertAlmostEqual(pair["corner_distance_cm"], 36.)
        self.assertEqual(mode["status"], "FAIL")

    def test_vote10_checks_cancellation_between_seeds(self):
        with patch.object(target_eval, "make_extractor", wraps=target_eval.make_extractor) as extract, \
                patch.object(target_eval, "refine_ortho_trihedral") as refine:
            with self.assertRaises(CalibrationCancelled):
                target_eval._fit_clouds(
                    {"top": trihedron(CORNER)}, {"top": np.eye(4)}, manual(),
                    cancel_check=lambda: extract.call_count >= 3,
                )
        self.assertEqual([call.args[0] for call in extract.call_args_list], [0, 1, 2])
        refine.assert_not_called()

    def test_dual_metrics_follow_v05_and_locked_delta_matches_injection(self):
        native, mounts = fixture(clutter=False)
        mounts["suggested"] = mounts["calibrated"]
        result = target_eval.evaluate_segment_target(native, mounts, roi_override=manual())
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["point_counts"]["right"], 0)
        for mode in target_eval.MODES:
            good = result["candidates"]["calibrated"][mode]
            bad = result["candidates"]["tf_static"][mode]
            self.assertEqual(good["valid_pairs"], ["left-top"])
            self.assertEqual(good["pairs"]["left-top"]["quality"], "PASS")
            self.assertEqual(bad["status"], "FAIL")  # SHIFT has norm > 8 cm
            pair = bad["pairs"]["left-top"]
            self.assertEqual(pair["quality"], "WARNING")
            self.assertAlmostEqual(pair["corner_distance_cm"], 100 * np.linalg.norm(SHIFT), places=3)
            self.assertAlmostEqual(pair["mean_normal_error_deg"], 2., places=3)
            self.assertGreater(pair["chamfer_distance_m"], good["pairs"]["left-top"]["chamfer_distance_m"])
            self.assertGreater(pair["reference_to_source_point_to_plane_rms_m"], .05)
            self.assertGreater(pair["source_to_reference_point_to_plane_rms_m"], .05)
        locked = result["candidates"]["tf_static"]["locked_native_planes"]["pairs"]["left-top"]
        np.testing.assert_allclose([locked[axis] for axis in ("dx", "dy", "dz")], SHIFT, atol=1e-6)
        self.assertEqual(result["candidates"]["calibrated"], result["candidates"]["suggested"])
        self.assertEqual(result["candidates"]["calibrated"]["locked_native_planes"]["sensors"],
                         result["candidates"]["tf_static"]["locked_native_planes"]["sensors"])

    def test_locked_face_correspondence_does_not_permute_with_candidate_rotation(self):
        native, mounts = fixture(clutter=False)
        rotation = Rotation.from_rotvec(np.full(3, 2 * np.pi / (3 * np.sqrt(3)))).as_matrix()
        mounts["tf_static"]["top"] = transform(rotation, CORNER - rotation @ CORNER) @ mounts["calibrated"]["top"]
        result = target_eval.evaluate_segment_target(native, mounts, roi_override=manual())
        factory = result["candidates"]["tf_static"]
        self.assertEqual(factory["free_reextract"]["pairs"]["left-top"]["status"], "PASS")
        locked = factory["locked_native_planes"]["pairs"]["left-top"]
        self.assertEqual(locked["status"], "FAIL")
        self.assertAlmostEqual(locked["mean_normal_error_deg"], 90., places=5)

    def test_scene_v05_reader_switch_and_roi_expansion(self):
        native, mounts = fixture(clutter=False)
        initial = manual()
        initial[0, 1] = CORNER[0] + .27
        with TemporaryDirectory() as dirname:
            path = Path(dirname)
            measured = target_eval.evaluate_segment_target(native, mounts, segment_id=2,
                                                           roi_override=initial, output_dir=path)
            scene = Scene.read(path / "clouds.npz")
            self.assertEqual(scene.metadata["frame"], KIT)
            np.testing.assert_allclose(scene.metadata["mounts"]["top"]["translation"],
                                       mounts["calibrated"]["top"][:3, 3])
            self.assertEqual(len(scene.metadata["faces"]["left"]), 3)
            meta = json.loads((path / "scene_meta.json").read_text())
            self.assertEqual(meta["result"], measured)
            self.assertEqual(len(meta["locked_native_planes"]["top"]["faces"]), 3)
            self.assertEqual(set(meta["extrinsics"]), set(mounts))
            with patch.object(target_eval, "make_extractor", side_effect=AssertionError("unexpected refit")):
                switched = target_eval.reload_and_reevaluate_scene(path, extrinsics_key="tf_static")
            self.assertEqual(switched["candidates"], {"tf_static": measured["candidates"]["tf_static"]})
            self.assertEqual(switched["status"], "FAIL")
            updated = target_eval.reload_and_reevaluate_scene(path, roi_override=manual(),
                                                              extrinsics_key="calibrated")
            self.assertEqual(updated["status"], "PASS")
            self.assertEqual(updated["roi"]["x_max"], manual()[0, 1])
            self.assertGreater(len(updated["views"]["calibrated"]["free_reextract"].points["left"]),
                               len(scene.points["left"]))
            self.assertEqual(json.loads((path / "scene_meta.json").read_text())["result"], measured)

    def test_reload_can_persist_and_opt_in_to_saved_roi(self):
        native, mounts = fixture()
        with TemporaryDirectory() as dirname:
            root = Path(dirname)
            for directory, scene_dir in (
                    (root / "target_eval", root / "target_eval/scenes/2"),
                    (root / "standalone", root / "standalone")):
                with self.subTest(scene_dir=scene_dir):
                    target_eval.evaluate_segment_target(native, mounts, segment_id=2, output_dir=scene_dir)
                    original = (scene_dir / "scene_meta.json").read_bytes()
                    bounds = manual()
                    bounds[2, 0] += .10
                    expected = dict(zip(target_eval.ROI_KEYS, bounds.ravel().tolist()))
                    target_eval.reload_and_reevaluate_scene(scene_dir, roi_override=bounds)
                    self.assertEqual(target_eval.load_roi_overrides(directory), {})
                    saved = target_eval.reload_and_reevaluate_scene(scene_dir, roi_override=bounds, persist_roi=True)
                    self.assertEqual(target_eval.load_roi_overrides(directory), {"2": expected})
                    self.assertEqual(saved["roi"]["source"], "manual")
                    self.assertEqual(saved["roi"]["override_store"], "target_eval")
                    reloaded = target_eval.reload_and_reevaluate_scene(scene_dir, use_saved_roi=True)
                    self.assertEqual(reloaded["roi"], saved["roi"])
                    np.testing.assert_array_equal(
                        reloaded["views"]["calibrated"]["free_reextract"].metadata["bounds"], bounds)
                    explicit = target_eval.reload_and_reevaluate_scene(
                        scene_dir, use_saved_roi=True, roi_override=manual())
                    self.assertEqual(explicit["roi"]["z_min"], manual()[2, 0])
                    self.assertEqual(target_eval.reload_and_reevaluate_scene(scene_dir)["roi"]["source"], "auto")
                    self.assertEqual((scene_dir / "scene_meta.json").read_bytes(), original)

    def test_no_automatic_roi_scene_still_supports_manual_recovery(self):
        native, mounts = fixture(clutter=False)
        with TemporaryDirectory() as path:
            skipped = target_eval.evaluate_segment_target(
                native, mounts, output_dir=path, ground_plane=([0, 0, 1], -GROUND_Z),
                height_band_m=(2.1, 2.5), allow_height_fallback=False)
            self.assertEqual(skipped["reason"], "target_roi_not_found")
            self.assertEqual(target_eval.reload_and_reevaluate_scene(path)["status"], "SKIPPED")
            recovered = target_eval.reload_and_reevaluate_scene(path, roi_override=manual())
            self.assertEqual(recovered["status"], "PASS")
            self.assertEqual(recovered["roi"]["source"], "manual")


class TargetHookTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bag = self.root / "bag"
        self.path = self.root / "segments.json"
        self.out = self.root / "out"
        self.yaml = self.root / "extrinsics.yaml"

    def test_empty_report_skips_without_reading_bag_or_extrinsics(self):
        self.path.write_text('{"target_static": []}')
        report = pipeline._evaluate_targets(None, self.bag, skip=False, segments_path=self.path,
                                            lidar_extrinsics_yaml=self.yaml, output_dir=self.out,
                                            suggested=None, progress_cb=None, cancel_check=None)
        self.assertEqual(report["status"], "skipped")
        self.assertEqual(report["reason"], "no_target_static_segments")
        self.assertEqual(json.loads((self.out / "target_eval_report.json").read_text()), report)

    def test_indexed_ranges_match_full_scan_across_split_recording(self):
        from mcap.reader import make_reader
        from mcap.writer import IndexType
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import PointCloud2

        stops = [dict(start_ns=2_000_000_000, end_ns=2_200_000_000),
                 dict(start_ns=2_150_000_000, end_ns=2_400_000_000),
                 dict(start_ns=6_000_000_000, end_ns=6_200_000_000)]

        def sample(midpoint, log_time, value):
            return midpoint - MIDPOINT_NS, {"front": np.array([[value, 0, 0]])}, log_time

        self.bag.mkdir()
        indexed, no_summary, no_chunks = (self.bag / name for name in ("a", "b", "c"))
        write_recording(indexed, [
            sample(6_200_000_000, 7_200_000_000, 1),  # Inclusive upper log and midpoint bounds.
            sample(2_200_000_000, 2_900_000_000, 2),  # Overlapping stops.
            sample(2_000_000_000, 1_000_000_000, 3),  # Inclusive lower bounds.
            sample(2_160_000_000, 1_150_000_000, 4),
            sample(2_160_000_000, 1_150_000_000, 5),  # Log time tie.
            sample(8_900_000_000, 9_000_000_000, 6),  # Index must skip this chunk.
            sample(2_410_000_000, 2_200_000_000, 7),  # In padded window, outside both stops.
        ], {}, chunk_size=1)
        write_recording(no_summary, [sample(2_200_000_000, 9_000_000_000, 8)], {},
                        index_types=IndexType.NONE, repeat_channels=False, repeat_schemas=False,
                        use_statistics=False, use_summary_offsets=False)
        write_recording(no_chunks, [sample(6_000_000_000, 1_000_000_000, 9)], {}, use_chunking=False)
        (self.bag / "metadata.yaml").write_text(yaml.safe_dump({
            "rosbag2_bagfile_information": {"relative_file_paths":
                ["c/recording.mcap", "a/recording.mcap", "b/recording.mcap"]}}))
        with (no_summary / "recording.mcap").open("rb") as stream:
            self.assertIsNone(make_reader(stream).get_summary())
        with (no_chunks / "recording.mcap").open("rb") as stream:
            self.assertFalse(make_reader(stream).get_summary().chunk_indexes)

        full = [[], [], []]
        for _, raw in target_eval.bag_messages(self.bag, target_eval.TOPICS):
            scan = deserialize_message(raw, PointCloud2)
            mid = stamp_ns(scan.header.stamp) + MIDPOINT_NS
            for stop, frames in zip(stops, full):
                if stop["start_ns"] <= mid <= stop["end_ns"]:
                    frames.append(read_xyz(scan))
        with patch("rclpy.serialization.deserialize_message", wraps=deserialize_message) as decode:
            actual = list(target_eval._read_segment_clouds(self.bag, stops, None))
        for received, expected in zip(actual, full):
            self.assertEqual(set(received), {"front"})
            np.testing.assert_array_equal(received["front"], np.concatenate(expected))
        skipped = sample(8_900_000_000, 9_000_000_000, 6)[0]
        self.assertNotIn(skipped, [stamp_ns(deserialize_message(raw, msg).header.stamp)
                                   for raw, msg in (call.args for call in decode.call_args_list)])
        with self.assertRaises(CalibrationCancelled):
            list(target_eval._read_segment_clouds(self.bag, stops, lambda: True))

    def test_two_segments_from_mcap_through_pipeline_hook(self):
        native, mounts = fixture()
        second_corner = CORNER + [.7, -.35, 0.]
        native2, _ = fixture(second_corner)
        self.yaml.write_text(yaml.safe_dump({KIT: {FRAMES[s]: mat_to_pose(m)
                                                   for s, m in mounts["calibrated"].items()}}))
        write_recording(self.bag, [(950_000_000, native), (3_950_000_000, native2),
                                   (7_000_000_000, native)], mounts["tf_static"])
        stops = [dict(id=2, start_ns=1_000_000_000, end_ns=1_100_000_000),
                 dict(id=3, start_ns=4_000_000_000, end_ns=4_100_000_000)]
        self.path.write_text(json.dumps(dict(target_static=stops)))
        progress = []
        report = pipeline._evaluate_targets(None, self.bag, skip=False, segments_path=self.path,
                                            lidar_extrinsics_yaml=self.yaml, output_dir=self.out,
                                            suggested=self.yaml, progress_cb=lambda *args: progress.append(args),
                                            cancel_check=None)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["summary"]["status_counts"]["PASS"], 2)
        self.assertEqual(report["summary"]["passed_observations"], 2)
        self.assertEqual(report["summary"]["unique_pairs"], 1)
        timings = report["timings"]
        self.assertGreater(timings["read_clouds_s"], 0.)
        self.assertGreater(timings["evaluate_s"], 0.)
        self.assertGreaterEqual(timings["total_s"], timings["read_clouds_s"] + timings["evaluate_s"])
        self.assertEqual(json.loads((self.out / "target_eval_report.json").read_text()), report)
        for row, corner in zip(report["segments"], (CORNER, second_corner)):
            self.assertEqual(set(row["candidates"]), {"tf_static", "calibrated", "suggested"})
            self.assertEqual(row["point_counts"]["left"], len(native["left"]))
            self.assertEqual(row["candidates"]["calibrated"]["locked_native_planes"]["valid_pairs"], ["left-top"])
            self.assertTrue(Path(row["artifacts"]["clouds"]).is_file())
            np.testing.assert_allclose(row["roi"]["center"], corner + .21, atol=.06)
        self.assertEqual([p[1] for p in progress], sorted(p[1] for p in progress))
        self.assertEqual(progress[-1][1], 1.)

    def test_saved_roi_precedence_and_reset_of_a_measured_manual_scene(self):
        native, mounts = fixture()
        stops = [dict(id=seg, start_ns=seg * 10, end_ns=seg * 10 + 1) for seg in range(2, 5)]
        self.path.write_text(json.dumps(dict(target_static=stops)), encoding="utf-8")
        artifact = manual()
        saved = artifact.copy()
        saved[2, 0] += .06
        explicit = saved.copy()
        explicit[2, 0] += .03
        for stop in stops:
            seg = stop["id"]
            target_eval.save_roi_override(self.path.parent, seg, artifact)
            if seg < 4:
                target_eval.save_roi_override(self.out, seg, saved)

        with (patch.object(target_eval, "_read_factory_mounts", return_value=mounts["tf_static"]),
              patch.object(target_eval, "_yaml_mounts", return_value=mounts["calibrated"]),
              patch.object(target_eval, "estimate_mod4_bias_mcap", return_value={}),
              patch.object(target_eval, "_read_segment_clouds", return_value=iter([(native, None)] * len(stops)))):
            report = target_eval.evaluate_targets(
                self.bag, segments_path=self.path, lidar_extrinsics_yaml=self.yaml,
                output_dir=self.out, roi_overrides={2: explicit})
        self.assertEqual(json.loads((self.out / "target_eval_report.json").read_text()), report)
        for row, bounds, store in zip(report["segments"], (explicit, saved, artifact),
                                      (None, "target_eval", "artifact_root")):
            self.assertEqual(row["roi"]["source"], "manual")
            self.assertEqual(row["roi"].get("override_store"), store)
            np.testing.assert_array_equal([row["roi"][k] for k in target_eval.ROI_KEYS], bounds.ravel())

        scene = self.out / "scenes/3"
        self.assertEqual(target_eval.reload_and_reevaluate_scene(scene)["roi"]["source"], "manual")
        self.assertTrue(target_eval.clear_roi_override(self.out, 3))
        restored = target_eval.reload_and_reevaluate_scene(scene, use_saved_roi=True)
        self.assertEqual(restored["roi"]["source"], "auto")
        self.assertAlmostEqual(restored["roi"]["center"][2], CORNER[2] + .21, delta=.06)

    def test_cancellation_at_publication_stops_report(self):
        self.path.write_text('{"target_static": []}')
        cancelled = False

        def progress(stage, fraction, message):
            nonlocal cancelled
            cancelled = fraction >= .98

        with self.assertRaises(CalibrationCancelled):
            target_eval.evaluate_targets(self.bag, segments_path=self.path, lidar_extrinsics_yaml=self.yaml,
                                         output_dir=self.out, progress_cb=progress, cancel_check=lambda: cancelled)
        self.assertFalse((self.out / "target_eval_report.json").exists())


if __name__ == "__main__":
    unittest.main()
