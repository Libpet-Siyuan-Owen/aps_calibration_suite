from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from calib import calibrate_four_lidars_joint as joint
from calib.align_relative_3d import apply_tf
from calib.calibrate_four_lidars_joint import (
    BLOCKS, DIRECTIONS, SCALES_M, SENSORS, LocalFrame, left_step, linearize,
    load_patch_cache, normal_equations, patch_cache_key, point_plane, read_patches, refine,
)
from calib.check_lidar_extrinsics import fingerprint, inverse, save_cache, transform


def fixture_mounts():
    angles = [[0.21, -0.29, 0.47], [-0.57, 0.12, 0.04], [0.23, 0.12, -0.44],
              [-0.09, 0.05, -0.17]]
    translations = [[0.75, 0.04, -1.03], [-0.14, 0.26, -1.46], [-0.11, -0.25, -1.49],
                    [-0.04, -0.02, -0.03]]
    poses = transform(Rotation.from_rotvec(angles).as_matrix(), np.asarray(translations))
    return dict(zip(SENSORS, poses))


def fixture_frames(mounts, size=11, amount=1):
    # Sample three spatially separated orthogonal planes at known kit coordinates.
    grid = np.linspace(-2, 2, size)
    u, v = (column.ravel() for column in np.meshgrid(grid, grid))
    plane = np.column_stack((u, v, np.full_like(u, 4)))
    points = np.concatenate([np.roll(plane, axis, axis=1) for axis in range(3)])
    normals = np.repeat(np.eye(3)[[2, 0, 1]], len(plane), axis=0)
    patches = {s: (apply_tf(points, inverse(m)), normals @ m[:3, :3])
               for s, m in mounts.items()}
    frames = {(a, b): [LocalFrame(*patches[b], *patches[a])] for a, b in DIRECTIONS}
    initial = dict(mounts)
    injected = [[0.018, -0.013, 0.009, -0.030, 0.018, 0.024],
                [-0.016, 0.012, 0.019, 0.023, -0.031, 0.016],
                [0.012, 0.015, -0.021, 0.014, 0.034, -0.023]]
    for sensor, step in zip(BLOCKS, injected):
        initial[sensor] = left_step(initial[sensor], amount * np.asarray(step))
    return frames, initial


class JointCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.mounts = fixture_mounts()
        rng = np.random.default_rng(27)
        self.points = rng.normal(size=(17, 3))
        self.targets = rng.normal(size=(17, 3))
        self.normals = rng.normal(size=(17, 3))
        self.normals /= np.linalg.norm(self.normals, axis=1)[:, None]

    def test_analytic_18d_jacobian(self):
        # Nonzero residuals exercise the target-normal derivative as well as the target point.
        eps = 1e-5
        worst = 0
        for a, b in DIRECTIONS:
            _, jacobian = linearize(a, b, self.points, self.targets, self.normals, self.mounts)
            numeric = np.zeros_like(jacobian)
            for i, perturbation in enumerate(eps * np.eye(18)):
                values = []
                for sign in (1, -1):
                    moved = dict(self.mounts)
                    for s, block in BLOCKS.items():
                        moved[s] = left_step(moved[s], sign * perturbation[block])
                    values.append(point_plane(self.points, self.targets, self.normals, moved[a], moved[b])[0])
                numeric[:, i] = (values[0] - values[1]) / (2 * eps)
            worst = max(worst, np.max(np.abs(jacobian - numeric)))
        self.assertLess(worst, 1e-8, f"maximum absolute Jacobian error {worst:.3e}")

    def test_flat_ground_analytic_jacobian_and_equations(self):
        normal = np.array([.15, -.18, 1.])
        normal /= np.linalg.norm(normal)
        rows = np.array([
            [np.r_[normal, 1.1 + .03 * i] @ self.mounts[s] for i, s in enumerate(SENSORS)],
            [np.r_[normal, 1.4 - .07 * i] @ self.mounts[s] for i, s in enumerate(SENSORS)],
        ])
        rows[:, 1] *= -1  # Verify that orientation stays consistent under perturbations.
        normal_scale = joint.FLAT_GROUND_NORMAL_SCALE_M

        def residuals(mounts):
            values = []
            for i, sensor in enumerate(SENSORS):
                planes = rows[:, i] @ inverse(mounts[sensor])
                normal_up = planes[:, :3] * np.sign(planes[:, 2:3])
                values.append(np.column_stack((-planes[:, 3] / planes[:, 2], normal_scale * normal_up)))
            return np.stack([value - values[-1] for value in values[:-1]], axis=1)

        analytic = np.zeros((len(rows), 3, 4, 18))
        _, top_block = joint._flat_ground_plane_terms(self.mounts["top"], rows[:, -1], normal_scale)
        analytic[:, :, :, BLOCKS["top"]] = -top_block[:, None]
        for i, sensor in enumerate(("left", "right"), 1):
            _, block = joint._flat_ground_plane_terms(self.mounts[sensor], rows[:, i], normal_scale)
            analytic[:, i, :, BLOCKS[sensor]] = block
        eps = 1e-5
        numeric = np.empty_like(analytic)
        for i, delta in enumerate(eps * np.eye(18)):
            plus, minus = (dict(self.mounts, **{s: left_step(self.mounts[s], sign * delta[block])
                                               for s, block in BLOCKS.items()}) for sign in (1, -1))
            numeric[..., i] = (residuals(plus) - residuals(minus)) / (2 * eps)
        error = np.max(np.abs(analytic - numeric))
        self.assertLess(error, 1e-8, f"maximum absolute Jacobian error {error:.3e}")

        weight = joint.DEFAULT_FLAT_GROUND_WEIGHT
        # Three repeats of the first interval must weigh the same as a single repeat.
        matrix, gradient = joint.flat_ground_equations(self.mounts, [rows[:1].repeat(3, axis=0), rows[1:]], weight)
        jacobian = analytic.reshape(-1, 18)
        np.testing.assert_allclose(matrix, weight / 2 * jacobian.T @ jacobian, atol=1e-13)
        np.testing.assert_allclose(gradient, weight / 2 * jacobian.T @ residuals(self.mounts).ravel(), atol=1e-13)

    def test_flat_ground_extraction_skips_intervals_with_too_few_synchronized_planes(self):
        top_times = np.arange(10, dtype=np.int64) * 100_000_000
        tracks = {}
        for sensor, offset_ms in zip(SENSORS, (-20, 5, 20, 0)):
            times = top_times + offset_ms * 1_000_000
            planes = np.column_stack((np.zeros((len(times), 2)), np.full(len(times), 2), 2 * np.arange(len(times))))
            valid = np.arange(len(times)) != (3 if sensor == "front" else 7)
            tracks[sensor] = dict(times_ns=times, ground_times_ns=times[valid], planes=planes[valid])
        start = {s: np.arange(4) for s in SENSORS}
        end = {s: np.arange(6, 9) for s in SENSORS}
        intervals = joint.extract_flat_ground_constraints(tracks, [start, end])
        self.assertEqual([len(rows) for rows in intervals], [3])
        np.testing.assert_array_equal(intervals[0][..., 2], 1)
        np.testing.assert_array_equal(intervals[0][..., 3], np.repeat(np.arange(3)[:, None], 4, axis=1))
        self.assertEqual(joint.extract_flat_ground_constraints(tracks, [end]), [])
        self.assertEqual(joint.extract_flat_ground_constraints(tracks, [start], match_ns=39_999_999), [])

    def test_flat_ground_trace_cap_bounds_each_update_and_final_information(self):
        frames, initial = fixture_frames(self.mounts)
        rows = np.tile([np.array([0., 0., 1., 1.]) @ self.mounts[s] for s in SENSORS], (3, 1, 1))
        intervals = [rows]
        weight = 1e308
        with patch.object(joint, "solve_update", wraps=joint.solve_update) as solver:
            fitted, report = refine(frames, initial, ground_constraints=intervals, flat_ground_weight=weight)
        self.assertTrue(report["converged"])
        dynamic, gradient, _ = normal_equations(frames, initial, SCALES_M[0])
        ground, correction = joint.flat_ground_equations(initial, intervals, 1.0)
        ratio = joint.FLAT_GROUND_MAX_TRACE_RATIO
        effective_weight = ratio * np.trace(dynamic) / np.trace(ground)
        matrix_arg, gradient_arg = solver.call_args_list[0].args
        np.testing.assert_allclose(matrix_arg, dynamic + effective_weight * ground, atol=1e-13)
        np.testing.assert_allclose(gradient_arg, gradient + effective_weight * correction, atol=1e-13)

        dynamic, _, _ = normal_equations(frames, fitted, SCALES_M[-1])
        total = np.asarray(report["information"]["matrix"])
        self.assertAlmostEqual(np.trace(total - dynamic) / np.trace(dynamic), ratio, places=14)
        diagnostic = report["flat_ground_constraint"]
        self.assertEqual(diagnostic["synced_group_counts"], [3])
        ground, _ = joint.flat_ground_equations(fitted, intervals, 1.0)
        self.assertAlmostEqual(diagnostic["final_trace_scale"] * weight,
                               ratio * np.trace(dynamic) / np.trace(ground), places=14)

    def test_top_reference_reduces_synthetic_ground_span_and_converges(self):
        biased = dict(self.mounts)
        for sensor, offset in zip(BLOCKS, (.032, -.028, .018)):
            biased[sensor] = left_step(self.mounts[sensor], np.array([0., 0., 0., 0., 0., offset]))
        frames, initial = fixture_frames(biased)
        # Give horizontal patches fewer correspondences than the two vertical planes.
        keep = np.r_[np.arange(0, 121, 8), np.arange(121, 363)]
        frames = {(a, b): [LocalFrame(frame.source[keep], frame.source_normals[keep],
                                      frame.reference[keep], frame.reference_normals[keep])]
                  for (a, b), (frame,) in frames.items()}
        native = np.array([np.array([0., 0., 1., 1.]) @ self.mounts[s] for s in SENSORS])
        tracks = {s: dict(planes=np.tile(plane, (3, 1)), ground_times_ns=np.arange(3))
                  for s, plane in zip(SENSORS, native)}
        unconstrained, baseline = refine(frames, initial, ground_constraints=[], flat_ground_weight=.6)
        fitted, report = refine(frames, initial, ground_constraints=[np.tile(native, (3, 1, 1))],
                                flat_ground_weight=joint.DEFAULT_FLAT_GROUND_WEIGHT)

        def span(mounts):
            return joint.ground_metrics(tracks, mounts)["all_four_common"]["height_span_rms_cm"]

        self.assertTrue(baseline["converged"])
        self.assertFalse(baseline["flat_ground_constraint"]["applied"])
        self.assertTrue(report["converged"])
        self.assertTrue(report["flat_ground_constraint"]["applied"])
        np.testing.assert_array_equal(fitted["front"], initial["front"])
        self.assertLess(span(fitted), .75 * span(unconstrained))

    def test_common_rigid_left_step_does_not_change_residual(self):
        step = np.array([0.45, -0.23, 0.18, 0.31, -0.46, 0.24])
        moved = {s: left_step(mount, step) for s, mount in self.mounts.items()}
        for a, b in DIRECTIONS:
            original, jacobian = linearize(a, b, self.points, self.targets, self.normals, self.mounts)
            shifted, _ = linearize(a, b, self.points, self.targets, self.normals, moved)
            np.testing.assert_allclose(shifted, original, rtol=0, atol=3e-15)
            if "front" not in (a, b):
                np.testing.assert_allclose(jacobian @ np.tile(step, 3), 0, rtol=0, atol=1e-15)

    def test_full_loop_recovers_all_18_dofs(self):
        frames, initial = fixture_frames(self.mounts)
        # Repeating one direction's entire sample cannot increase that edge's weight.
        matrix, gradient, _ = normal_equations(frames, initial, SCALES_M[0])
        repeated = {**frames, ("left", "right"): frames["left", "right"] * 3}
        other, other_gradient, _ = normal_equations(repeated, initial, SCALES_M[0])
        np.testing.assert_allclose(other, matrix, atol=1e-14)
        np.testing.assert_allclose(other_gradient, gradient, atol=1e-14)

        fitted, report = refine(frames, initial)
        self.assertTrue(report["converged"])
        self.assertEqual(report["information"]["rank"], 18)
        self.assertEqual(np.shape(report["information"]["matrix"]), (18, 18))
        self.assertEqual(len(report["training_point_to_plane"]), 12)
        np.testing.assert_array_equal(fitted["front"], self.mounts["front"])
        for sensor, mount in fitted.items():
            np.testing.assert_allclose(mount, self.mounts[sensor], rtol=0, atol=2e-9)


    @unittest.skipUnless("fork" in joint.multiprocessing.get_all_start_methods(), "requires fork")
    def test_parallel_equations_and_fixed_matches_are_bitwise_identical(self):
        frames, initial = fixture_frames(self.mounts, size=27, amount=7)
        serial = normal_equations(frames, initial, SCALES_M[0], workers=1)
        parallel = normal_equations(frames, initial, SCALES_M[0], workers=3)
        for a, b in zip(serial[:2], parallel[:2]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(serial[2], parallel[2])
        expected, expected_report = refine(frames, initial, workers=1)
        with TemporaryDirectory() as directory:
            bag = make_bag(Path(directory))
            store = joint.ArtifactStore(bag)
            with store.run():
                actual, actual_report = refine(frames, initial, workers=3, artifacts=store)
        for sensor in SENSORS:
            np.testing.assert_array_equal(actual[sensor], expected[sensor])
        self.assertEqual(actual_report, expected_report)

    def test_inner_steps_reduce_rematching_and_recover_same_fixed_point(self):
        frames, initial = fixture_frames(self.mounts, size=27, amount=7)
        original = LocalFrame.correspondences
        queries = []

        def count_queries(frame, relative):
            queries.append(frame)
            return original(frame, relative)

        with patch.object(LocalFrame, "correspondences", count_queries):
            single, single_report = refine(frames, initial, inner_steps=1)
            single_queries = len(queries)
            queries.clear()
            nested, nested_report = refine(frames, initial)
        self.assertTrue(single_report["converged"])
        self.assertTrue(nested_report["converged"])
        self.assertGreater(nested_report["updates"], nested_report["iterations"])
        self.assertLess(len(queries), single_queries)
        self.assertEqual(len(queries), (nested_report["iterations"] + 1) * len(DIRECTIONS))
        for sensor in SENSORS:
            np.testing.assert_allclose(nested[sensor], single[sensor], rtol=0, atol=1e-9)

    def test_patch_cache_round_trip_and_invalidation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bag = root / "sample_152645"
            bag.mkdir()
            raw = bag / "bag.mcap"
            raw.write_bytes(b"initial bag")
            metadata = dict(rosbag2_bagfile_information=dict(relative_file_paths=[raw.name]))
            (bag / "metadata.yaml").write_text(yaml.safe_dump(metadata))
            tracks = {s: dict(times_ns=np.array([10, 20, 30])) for s in SENSORS}
            velocities = {s: {2: (np.zeros(3), np.ones(3)), 0: (np.ones(3), np.zeros(3))}
                          for s in SENSORS}
            clouds = {s: {2: (self.points, self.normals), 0: (self.points[:0], self.normals[:0])}
                      for s in SENSORS}
            batch = [(s, index, scan) for s, scans in clouds.items() for index, scan in scans.items()]
            key = patch_cache_key(bag, tracks, velocities)
            legacy = root / "152645" / "patches.npz"
            cache = bag / joint.DEFAULT_ARTIFACTS_NAME / "patches/planar_patches.npz"
            with patch.object(joint, "OUT", root), patch.object(joint, "patch_batches", return_value=[batch]) as extract:
                joint.save_patch_cache(legacy, key, clouds)
                store = joint.ArtifactStore(bag)
                for rebuild, source in ((False, "legacy"), (False, "bag"), (True, "generated")):
                    timings = {}
                    loaded = read_patches(store, tracks, velocities, workers=2, rebuild=rebuild, timings=timings)
                    for sensor in SENSORS:
                        self.assertEqual(list(loaded[sensor]), list(clouds[sensor]))
                        for index, scan in clouds[sensor].items():
                            for expected, actual in zip(scan, loaded[sensor][index]):
                                np.testing.assert_array_equal(expected, actual)
                    self.assertEqual(timings["patch_cache_hit"], source != "generated")
                    self.assertEqual(timings["patch_cache_source"], source)
                self.assertEqual(extract.call_count, 1)
                cache.write_bytes(b"invalid archive")
                read_patches(store, tracks, velocities, workers=2, timings=timings)
                self.assertEqual(timings["patch_cache_source"], "legacy")
                self.assertEqual(extract.call_count, 1)
                legacy.write_bytes(b"invalid archive")
                cache.write_bytes(b"invalid archive")
                read_patches(store, tracks, velocities, workers=2, timings=timings)
                self.assertEqual(timings["patch_cache_source"], "generated")
                self.assertEqual(extract.call_count, 2)

            with patch.object(joint, "PATCH_CACHE_VERSION", joint.PATCH_CACHE_VERSION + 1):
                self.assertIsNone(load_patch_cache(cache, patch_cache_key(bag, tracks, velocities), velocities))
            velocities["front"][2][0][0] += 1
            self.assertIsNone(load_patch_cache(cache, patch_cache_key(bag, tracks, velocities), velocities))
            velocities["front"][2][0][0] -= 1
            raw.write_bytes(b"updated bag payload")
            self.assertIsNone(load_patch_cache(cache, patch_cache_key(bag, tracks, velocities), velocities))
            cache.write_bytes(b"invalid archive")
            self.assertIsNone(load_patch_cache(cache, key, velocities))


def make_bag(root):
    bag = root / "recording_fixture"
    bag.mkdir()
    (bag / "scan.mcap").write_bytes(b"synthetic cache input")
    (bag / "metadata.yaml").write_text(yaml.safe_dump(
        {"rosbag2_bagfile_information": {"relative_file_paths": ["scan.mcap"]}}))
    return bag


def fixture_tracks():
    times = 1_700_000_000_000_000_000 + np.arange(25, dtype=np.int64) * 100_000_000
    return {s: dict(times_ns=times, poses=np.repeat(np.eye(4)[None], len(times), axis=0),
                    quality=np.zeros((len(times), 7)), flags=np.zeros(len(times), dtype=int),
                    ground_times_ns=np.empty(0, dtype=np.int64), planes=np.empty((0, 4)))
            for s in SENSORS}


class BagArtifactsTest(unittest.TestCase):
    def test_tracks_import_generate_and_force_rebuild(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bag = make_bag(root)
            key = fingerprint(bag)
            tracks, mounts = fixture_tracks(), fixture_mounts()
            legacy = root / "fixture"
            for sensor in ("front", "left", "top"):
                save_cache(legacy / f"{sensor}.npz", key=key, **tracks[sensor])
            save_cache(legacy / "right.npz", key="stale", **tracks["right"])

            def lidar(bag, sensor, cache, key):
                save_cache(cache, key=key, **tracks[sensor])

            def tf(bag, cache, key):
                save_cache(cache, key=key, **mounts)

            with (patch.object(joint, "OUT", root),
                  patch.object(joint, "ProcessPoolExecutor", wraps=ThreadPoolExecutor) as pool,
                  patch.object(joint, "lidar_odometry", side_effect=lidar) as odometry,
                  patch.object(joint, "static_mounts", side_effect=tf) as static):
                store = joint.ArtifactStore(bag)
                with store.run():
                    _, actual, sources = joint.load_tracks(store, workers=3)
                    self.assertEqual(sources, dict(front="legacy", left="legacy", top="legacy",
                                                   right="generated", tf_static="generated"))
                    self.assertEqual(odometry.call_args.args[1], "right")
                    static.assert_called_once()
                    pool.assert_called_once_with(max_workers=2)
                    np.testing.assert_array_equal(actual["front"], mounts["front"])
                    _, _, cached = joint.load_tracks(store, workers=3)
                    self.assertEqual(set(cached.values()), {"bag"})
                    self.assertEqual(odometry.call_count, 1)
                    _, _, rebuilt = joint.load_tracks(store, workers=3, rebuild=True)
                    self.assertEqual(set(rebuilt.values()), {"generated"})
                    self.assertEqual(odometry.call_count, 5)
                    self.assertEqual(static.call_count, 2)
                    self.assertEqual(pool.call_args.kwargs, {"max_workers": 3})

    def test_cli_defaults_and_v05_mode(self):
        args = joint.parse_args([])
        self.assertEqual([joint.bag_id(bag) for bag in args.bag], list(joint.BAGS))
        self.assertEqual(args.workers, 8)
        self.assertEqual(args.output_dir, joint.OUTPUT)
        self.assertEqual(args.artifacts_name, "lidar_calib_artifacts")
        self.assertIsNone(args.suggested)
        self.assertFalse(args.skip_v05)
        self.assertTrue(joint.parse_args(["--bag", "one"]).skip_v05)
        self.assertFalse(joint.parse_args(["--bag", "one", "--v05"]).skip_v05)
        args = joint.parse_args(["--bag", "one", "--bag", "two", "--skip-v05"])
        self.assertEqual([bag.name for bag in args.bag], ["one", "two"])
        self.assertTrue(args.skip_v05)

    def test_single_bag_cli_writes_complete_manifest_and_optimization_diagnostics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bag = make_bag(root)
            tracks, mounts = fixture_tracks(), fixture_mounts()
            legacy, output = root / "fixture", root / "output"
            key = fingerprint(bag)
            for sensor, track in tracks.items():
                save_cache(legacy / f"{sensor}.npz", key=key, **track)
            save_cache(legacy / "tf_static.npz", key=key, **mounts)
            frames, _ = fixture_frames(mounts)
            velocities = {s: joint.scan_velocities(track) for s, track in tracks.items()}
            clouds = {}
            for s in SENSORS:
                frame = next(frames[a, b][0] for a, b in DIRECTIONS if b == s)
                clouds[s] = {i: (frame.source, frame.source_normals) for i in velocities[s]}
            joint.save_patch_cache(legacy / "patches.npz", joint.patch_cache_key(bag, tracks, velocities), clouds)

            with (patch.object(joint, "OUT", root),
                  patch.object(joint, "patch_batches") as extract,
                  patch.object(joint, "evaluate_aps") as v05,
                  patch.object(joint, "evaluate") as holdout):
                joint.main(["--bag", str(bag), "--artifacts-name", "custom", "--output-dir", str(output),
                            "--suggested", str(root / "missing.yaml"), "--workers", "1"])
            extract.assert_not_called()
            v05.assert_not_called()
            holdout.assert_not_called()
            artifacts = bag / "custom"

            def read_json(relative):
                return json.loads((artifacts / relative).read_text())

            manifest = read_json("manifest.json")
            expected = {"manifest.json", "tracks/track_summary.json", "patches/planar_patches.npz",
                        "patches/velocities.npz", "patches/query_selection.json",
                        "optimization/history_from_tf.json", "optimization/information_18x18_from_tf.npz",
                        "optimization/residuals_from_tf.npz", "results/calibrated_extrinsics.yaml",
                        "results/calibration_summary.json", *(f"tracks/{s}.npz" for s in joint.TRACK_FILES)}
            self.assertEqual(set(manifest["files"]), expected)
            self.assertEqual({p.relative_to(artifacts).as_posix() for p in artifacts.rglob("*") if p.is_file()},
                             expected)
            self.assertEqual(manifest["bag_path"], str(bag))
            self.assertEqual(manifest["bag_fingerprint"], key)
            self.assertLessEqual(manifest["started_at"], manifest["finished_at"])
            self.assertTrue(manifest["parameters"]["skip_v05"])
            self.assertFalse(manifest["parameters"]["suggested_loaded"])
            self.assertEqual(manifest["cache_sources"]["patches"], "legacy")
            self.assertEqual(set(manifest["cache_sources"]["tracks"].values()), {"legacy"})
            self.assertGreater(manifest["timings"]["static_self_check"], 0)
            self.assertEqual(read_json("tracks/track_summary.json")["sensors"]["top"]["scan_period_ms"]["p50"], 100)
            selection = read_json("patches/query_selection.json")
            self.assertTrue(selection["static_groups"])
            self.assertEqual(len(selection["directions"]), 12)
            for sensor, query in selection["queries"].items():
                reserved = {i for group in selection["static_groups"] for i in group[sensor]["indices"]}
                self.assertTrue(reserved.isdisjoint(query["indices"]))
                self.assertEqual(query["times_ns"], tracks[sensor]["times_ns"][query["indices"]].tolist())
            with np.load(artifacts / "patches/velocities.npz", allow_pickle=False) as velocity:
                self.assertEqual(velocity["top_omega_rad_s"].shape, (25, 3))
                np.testing.assert_array_equal(velocity["top_velocity_m_s"], np.zeros((25, 3)))

            history = read_json("optimization/history_from_tf.json")
            convergence = manifest["convergence"]["tf"]
            self.assertTrue(convergence["converged"])
            self.assertEqual(len(history["iterations"]), convergence["iterations"])
            self.assertEqual(sum(row["inner_steps"] for row in history["iterations"]), convergence["updates"])
            for row in history["iterations"]:
                self.assertEqual(row["inner_steps"], len(row["steps"]))
                for step in row["steps"]:
                    self.assertEqual(len(step["update"]), 18)
                    self.assertEqual(len(step["directions"]), 12)
                    self.assertGreater(step["condition_number"], 1)
            with np.load(artifacts / "optimization/information_18x18_from_tf.npz", allow_pickle=False) as info:
                m, u, eigenvalues = (info[key] for key in ("matrix", "eigenvectors", "eigenvalues"))
                self.assertEqual((m.shape, u.shape, eigenvalues.shape), ((18, 18), (18, 18), (18,)))
                np.testing.assert_allclose(m @ u, u * eigenvalues, atol=1e-12)
                np.testing.assert_allclose(m @ info["covariance"], np.eye(18), atol=1e-12)
                self.assertEqual(info["condition_number"].item(), convergence["condition_number"])
            with np.load(artifacts / "optimization/residuals_from_tf.npz", allow_pickle=False) as matches:
                self.assertEqual(len(matches.files), 24)
                for a, b in DIRECTIONS:
                    prefix = f"{a}_from_{b}"
                    residual, normal = matches[prefix + "_residual_m"], matches[prefix + "_normal_z"]
                    count = history["final"]["directions"][joint.direction_name(a, b)]["overall"]["count"]
                    self.assertEqual(residual.shape, (count,))
                    self.assertEqual(normal.shape, residual.shape)
                    self.assertGreaterEqual(count, joint.MIN_MATCHES)
                    self.assertLess(np.max(np.abs(residual)), 1e-8)
                    self.assertLessEqual(np.max(np.abs(normal)), 1 + 1e-12)
            summary = read_json("results/calibration_summary.json")
            self.assertIn("same_bag", summary["pure_static"]["ground_all"]["metrics"])
            self.assertEqual((artifacts / "results/calibrated_extrinsics.yaml").read_bytes(),
                             (output / "joint_from_tf_fixture.yaml").read_bytes())
            report = json.loads((output / "report.json").read_text())
            self.assertNotIn("dynamic_holdout", report["bags"]["fixture"])
            self.assertIsNone(report["cross_bag_absolute_difference"])


if __name__ == "__main__":
    unittest.main()
