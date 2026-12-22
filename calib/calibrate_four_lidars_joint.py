"""Fit a front-anchored four-LiDAR rig and evaluate frozen mounts on held-out data."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations, islice, permutations
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .align_relative_3d import apply_tf, deskew_points, extract_planar_patches, unpack_timed_pc2
from .calibrate_flat_ground import mat_to_pose, pose_to_mat
from .check_cross_lidar_map import (
    GROUND_NORMAL_Z, MAP_RADIUS_NS, MAP_VOXEL_M, MATCH_DISTANCE_M, MATCH_NORMAL_COSINE,
    corrections, residual_stats, scan_velocities, weighted_system, window_indices,
)
from .check_lidar_extrinsics import (
    BAGS, FRAMES, GROUND_MATCH_NS, KIT, MAX_GAP_NS, MIDPOINT_NS, MIN_MATCHES, MIN_SPEED,
    OUT, ROOT, TOPICS, bag_messages, evaluate, fingerprint, ground_metrics,
    interpolate_poses, inverse, lidar_odometry, load_cache, nearest_indices, percentiles, save_cache,
    static_mounts, track_metrics, transform,
)


SENSORS = ("front", "left", "right", "top")
VARIABLES = SENSORS[1:]
BLOCKS = {sensor: slice(i * 6, (i + 1) * 6) for i, sensor in enumerate(VARIABLES)}
DEFAULT_FLAT_GROUND_WEIGHT = 0.6
FLAT_GROUND_NORMAL_SCALE_M = 2.0
FLAT_GROUND_MIN_SYNCED_GROUPS = 3
FLAT_GROUND_MAX_TRACE_RATIO = 0.15
PAIRS = tuple(combinations(SENSORS, 2))
DIRECTIONS = tuple(permutations(SENSORS, 2))
OUTPUT = OUT / "joint_loop"
DEFAULT_ARTIFACTS_NAME = "lidar_calib_artifacts"
TRACK_FILES = (*SENSORS, "tf_static")
V05_REPORT = (ROOT.parents[1] / "data/aps_test/aps_003/v05_final_20261214"
              / "FLRT_V05_result_report_20261214_153045_197018")
SAMPLE_NS = 1_700_000_000
STATIC_SPEED_M_S = 0.035
STATIC_OMEGA_RAD_S = 0.02
STATIC_MIN_RUN_NS = 700_000_000
STATIC_SAMPLE_NS = 400_000_000
SCALES_M = (0.055, 0.025)
COARSE_ITERATIONS = 5
MAX_ITERATIONS = 100
INNER_STEPS = 5
DEFAULT_WORKERS = 8
PATCH_BATCH_SIZE = 4
PATCH_CACHE_VERSION = 1  # Bump when the deskew/extraction kernel or cache layout changes.
PATCH_MIN_RANGE_M = 0.25
PATCH_MAX_RANGE_M = {s: 22 if s == "top" else 18 for s in SENSORS}
DAMPING = 1e-5
ROTATION_CAP_RAD = 0.03
TRANSLATION_CAP_M = 0.06
ROTATION_TOLERANCE_RAD = 5e-6
TRANSLATION_TOLERANCE_M = 2e-5


class ArtifactStore:
    """Own one bag's artifact paths and publish the manifest after a successful run."""

    def __init__(self, bag, name=DEFAULT_ARTIFACTS_NAME, *, root=None):
        self.bag = bag.resolve()
        self.root = Path(root).resolve() if root is not None else self.bag / name
        self.legacy = OUT / bag_id(self.bag)
        self.fingerprint = fingerprint(self.bag)
        self.files = set()

    @contextmanager
    def run(self):
        self.root.mkdir(parents=True, exist_ok=True)
        # Lock the directory itself so the index contains only calibration files.
        with ExitStack() as stack:
            if os.name == "posix":
                import fcntl

                fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
                stack.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX)
            self.files.clear()
            (self.root / "manifest.json").unlink(missing_ok=True)
            yield

    def record(self, relative):
        self.files.add(relative)

    def write_json(self, relative, value):
        write_json(self.root / relative, value)
        self.record(relative)

    def write_npz(self, relative, **fields):
        save_cache(self.root / relative, **fields)
        self.record(relative)

    def copy(self, relative, source):
        with atomic_path(self.root / relative) as temporary:
            shutil.copyfile(source, temporary)
        self.record(relative)

    def finish(self, **manifest):
        # Remove optional diagnostics from the previous run when the seed was omitted.
        for filename in ("history_from_sug.json", "information_18x18_from_sug.npz", "residuals_from_sug.npz"):
            relative = f"optimization/{filename}"
            if relative not in self.files:
                (self.root / relative).unlink(missing_ok=True)
        self.record("manifest.json")
        self.write_json("manifest.json", dict(schema_version=1, bag_path=str(self.bag),
                                            bag_fingerprint=self.fingerprint, files=sorted(self.files), **manifest))


def bag_id(bag):
    return bag.name.rsplit("_", 1)[-1]


def write_json(path, value):
    write_output(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_track_cache(path, key, sensor):
    try:
        data = load_cache(path, key)
        if data is None:
            return None
        if sensor == "tf_static":
            return data if set(data) == set(SENSORS) and all(p.shape == (4, 4) for p in data.values()) else None
        times = data["times_ns"]
        if (times.ndim != 1 or not len(times) or data["poses"].shape != (len(times), 4, 4)
                or data["flags"].shape != times.shape or data["quality"].shape != (len(times), 7)
                or data["ground_times_ns"].ndim != 1
                or data["planes"].shape != (len(data["ground_times_ns"]), 4)):
            return None
        return data
    except (KeyError, TypeError, EOFError, BadZipFile):
        return None


@contextmanager
def _cancellable_process_pool(max_workers, *, spawn=True):
    # Spawn avoids inheriting output locks or forking a live calibration thread.
    options = {"mp_context": multiprocessing.get_context("spawn")} if spawn else {}
    pool = ProcessPoolExecutor(max_workers=max_workers, **options)
    try:
        yield pool
    except BaseException:
        if hasattr(pool, "terminate_workers"):
            pool.terminate_workers()
        else:
            # Python 3.10 has no public API for stopping running pool tasks.
            for process in tuple(pool._processes.values()):
                process.terminate()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _wait_for_jobs(jobs, check):
    while jobs:
        check()
        done, jobs = wait(jobs, timeout=0.1, return_when=FIRST_COMPLETED)
        for future in done:
            future.result()
    check()


def load_tracks(store, workers, *, rebuild=False):
    return load_tracks_batch((store,), workers, rebuild=rebuild)[0]


def load_tracks_batch(stores, workers, *, rebuild=False, check=None):
    """Load tracks for locked stores, sharing one pool for their cache misses."""
    stores = tuple(stores)
    if len({store.root for store in stores}) != len(stores):
        raise ValueError("Track stores must have distinct roots")
    if check is None:
        def check():
            pass

    results = []
    missing = []
    for store in stores:
        tracks, sources = {}, {}
        results.append((tracks, sources))
        for sensor in TRACK_FILES:
            check()
            relative = f"tracks/{sensor}.npz"
            cached = None if rebuild else load_track_cache(store.root / relative, store.fingerprint, sensor)
            if cached is not None:
                tracks[sensor], sources[sensor] = cached, "bag"
                store.record(relative)
                continue
            cached = None if rebuild else load_track_cache(
                store.legacy / f"{sensor}.npz", store.fingerprint, sensor)
            if cached is not None:
                tracks[sensor], sources[sensor] = cached, "legacy"
                store.write_npz(relative, key=store.fingerprint, **cached)
            else:
                missing.append((store, sensor, tracks, sources))

    if missing:
        with ExitStack() as stack:
            staging = {store: Path(stack.enter_context(TemporaryDirectory(dir=store.root)))
                       for store in dict.fromkeys(task[0] for task in missing)}
            with _cancellable_process_pool(min(workers, len(missing)), spawn=len(stores) > 1) as pool:
                jobs = set()
                # Fill all the LiDAR slots before scheduling the short TF reads.
                for store, sensor, _, _ in sorted(missing, key=lambda task: task[1] == "tf_static"):
                    check()
                    path = staging[store] / f"{sensor}.npz"
                    args = (path, store.fingerprint)
                    if sensor == "tf_static":
                        jobs.add(pool.submit(static_mounts, store.bag, *args))
                    else:
                        jobs.add(pool.submit(lidar_odometry, store.bag, sensor, *args))
                _wait_for_jobs(jobs, check)
            for store, sensor, tracks, sources in missing:
                path = staging[store] / f"{sensor}.npz"
                tracks[sensor] = load_track_cache(path, store.fingerprint, sensor)
                if tracks[sensor] is None:
                    raise ValueError(f"{store.bag}: invalid generated cache for {sensor}")
                sources[sensor] = "generated"
            check()
            for store, sensor, _, _ in missing:
                relative = f"tracks/{sensor}.npz"
                destination = store.root / relative
                destination.parent.mkdir(exist_ok=True)
                (staging[store] / f"{sensor}.npz").replace(destination)
                store.record(relative)

    output = []
    for store, (tracks, sources) in zip(stores, results):
        mounts = tracks["tf_static"]
        tracks = {s: tracks[s] for s in SENSORS}
        summary = {s: dict(track_metrics(track),
                           scan_period_ms=percentiles(np.diff(track["times_ns"]) * 1e-6))
                   for s, track in tracks.items()}
        store.write_json("tracks/track_summary.json", dict(sensors=summary, cache_sources=sources))
        output.append((tracks, mounts, sources))
    return output


def left_step(mount, step):
    """Apply a kit-axis rotation about the kit origin and a kit translation."""
    return transform(Rotation.from_rotvec(step[:3]).as_matrix(), step[3:]) @ mount


def point_plane(points, targets, normals, reference_mount, source_mount):
    """Return the common kit residual, normal and positive six-column block."""
    p = apply_tf(points, source_mount)
    q = apply_tf(targets, reference_mount)
    n = normals @ reference_mount[:3, :3].T
    residual = np.einsum("ij,ij->i", n, p - q)
    return residual, n, np.column_stack((np.cross(p, n), n))


def active_blocks(a, b):
    return [(BLOCKS[sensor], sign) for sensor, sign in ((a, -1), (b, 1)) if sensor in BLOCKS]


def linearize(a, b, points, targets, normals, mounts):
    """Both ends of an edge receive equal and opposite six-column Jacobians."""
    residual, _, positive = point_plane(points, targets, normals, mounts[a], mounts[b])
    jacobian = np.zeros((len(residual), 18))
    for block, sign in active_blocks(a, b):
        jacobian[:, block] = sign * positive
    return residual, jacobian


@dataclass
class LocalFrame:
    """Source patches and local map in their respective scanner midpoint frames."""
    source: np.ndarray
    source_normals: np.ndarray
    reference: np.ndarray
    reference_normals: np.ndarray
    moving: bool = True

    def __post_init__(self):
        self.tree = cKDTree(self.reference)

    def correspondences(self, relative):
        points = apply_tf(self.source, relative)
        distance, nearest = self.tree.query(points, distance_upper_bound=MATCH_DISTANCE_M)
        ids = np.flatnonzero(np.isfinite(distance))
        target_normals = self.reference_normals[nearest[ids]]
        source_normals = self.source_normals[ids] @ relative[:3, :3].T
        aligned = np.abs(np.einsum("ij,ij->i", source_normals, target_normals)) > MATCH_NORMAL_COSINE
        ids = ids[aligned]
        targets = nearest[ids]
        return ids, points[ids], targets

    def match(self, reference_mount, source_mount, *, jacobian=True):
        ids, points, targets = self.correspondences(inverse(reference_mount) @ source_mount)
        residual, normal_z, positive = matched_plane(
            points, self.reference[targets], self.reference_normals[targets], reference_mount, jacobian=jacobian)
        return ids, residual, normal_z, positive


def matched_plane(points, targets, normals, reference_mount, *, jacobian=True):
    """Compute residuals in the reference frame and the Jacobian in kit axes."""
    residual = np.einsum("ij,ij->i", normals, points - targets)
    if not jacobian:
        return residual, np.einsum("ij,j->i", normals, reference_mount[2, :3]), None
    p = apply_tf(points, reference_mount)
    n = normals @ reference_mount[:3, :3].T
    return residual, n[:, 2], np.column_stack((np.cross(p, n), n))


class DirectionEquations:
    """Keep each direction's fixed correspondences local to its worker."""
    def __init__(self, frames, directions):
        self.frames = frames
        self.directions = directions
        self.fixed = {}

    def assemble(self, mounts, scale, mode, statistics):
        results = {}
        for a, b in self.directions:
            reference_mount = mounts[a]
            relative = inverse(reference_mount) @ mounts[b]
            hessian = np.zeros((6, 6))
            rhs = np.zeros(6)
            count, squared_error = 0, 0.0
            residuals, normals = [], []
            saved = []
            for i, frame in enumerate(self.frames[a, b]):
                if mode == "reuse":
                    source, targets, target_normals = self.fixed[a, b][i]
                    points = apply_tf(source, relative)
                else:
                    ids, points, target_ids = frame.correspondences(relative)
                    targets, target_normals = frame.reference[target_ids], frame.reference_normals[target_ids]
                    if mode == "save":
                        saved.append((frame.source[ids], targets, target_normals))
                residual, normal_z, positive = matched_plane(points, targets, target_normals, reference_mount)
                h, g = weighted_system(residual, positive, scale)
                hessian += h
                rhs += g
                count += len(residual)
                if statistics == "history":
                    squared_error += np.dot(residual, residual)
                elif statistics:
                    residuals.append(residual)
                    normals.append(normal_z)
            if count < MIN_MATCHES:
                raise ValueError(f"{a}<-{b}: only {count} matches (minimum {MIN_MATCHES})")
            if mode == "save":
                self.fixed[a, b] = saved
            details = None
            if statistics == "history":
                details = dict(match_count=count, rms_mm=float(np.sqrt(squared_error / count) * 1000))
            elif statistics:
                residual, normal_z = np.concatenate(residuals), np.concatenate(normals)
                details = residual_stats(residual, normal_z)
                if statistics == "residuals":
                    details = details, residual, normal_z
            results[a, b] = hessian / count, rhs / count, details
        return results


def equations_worker(connection, frames, directions):
    with connection:
        equations = DirectionEquations(frames, directions)
        while (request := connection.recv()) is not None:
            try:
                connection.send((equations.assemble(*request), None))
            except Exception as error:
                connection.send((None, error))
                return


@contextmanager
def equation_solver(frames, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1 or "fork" not in multiprocessing.get_all_start_methods():
        yield DirectionEquations(frames, DIRECTIONS).assemble
        return

    # Each fork inherits the trees and arrays. Only poses, 6x6 blocks and optional
    # statistics pass through the pipes. Fixed matches stay with their direction.
    context = multiprocessing.get_context("fork")
    groups = [[] for _ in range(min(workers, len(DIRECTIONS)))]
    costs = [0] * len(groups)
    sizes = {d: sum(len(f.source) for f in frames[d]) for d in DIRECTIONS}
    for direction in sorted(DIRECTIONS, key=sizes.get, reverse=True):
        index = min(range(len(groups)), key=costs.__getitem__)
        groups[index].append(direction)
        costs[index] += sizes[direction]

    connections, processes = [], []
    with ExitStack() as stack:
        try:
            for directions in groups:
                parent, child = context.Pipe()
                stack.enter_context(parent)
                with child:
                    process = context.Process(target=equations_worker, args=(child, frames, directions))
                    process.start()
                connections.append(parent)
                processes.append(process)

            def assemble(*request):
                for connection in connections:
                    connection.send(request)
                results = {}
                for connection in connections:
                    blocks, error = connection.recv()
                    if error is not None:
                        raise error
                    results.update(blocks)
                return results

            yield assemble
        except BaseException:
            for process in processes:
                process.terminate()
            raise
        else:
            for connection in connections:
                connection.send(None)
        finally:
            for process in processes:
                process.join()
                process.close()


def combine_equations(results):
    """Accumulate signed blocks in the same order regardless of worker assignment."""
    information = np.zeros((18, 18))
    gradient = np.zeros(18)
    details = {}
    for a, b in DIRECTIONS:
        hessian, rhs, stats = results[a, b]
        blocks = active_blocks(a, b)
        for rows, sign in blocks:
            gradient[rows] += sign * rhs
            for cols, other_sign in blocks:
                information[rows, cols] += sign * other_sign * hessian
        if stats is not None:
            details[direction_name(a, b)] = stats
    return information, gradient, details


def normal_equations(frames, mounts, scale, statistics=True, *, workers=1):
    """Accumulate signed blocks and normalize each direction by its own match count."""
    with equation_solver(frames, workers) as assemble:
        return combine_equations(assemble(mounts, scale, "query", statistics))


def extract_flat_ground_constraints(tracks, groups, *, match_ns=GROUND_MATCH_NS,
                                    min_groups=FLAT_GROUND_MIN_SYNCED_GROUPS):
    """Return one array of synchronized native planes per eligible endpoint group.

    Each row contains the four normalized planes in SENSORS order.
    """
    intervals = []
    for group in groups:
        observations = {}
        for sensor in SENSORS:
            track = tracks[sensor]
            times = track["ground_times_ns"]
            selected = np.isin(times, track["times_ns"][group[sensor]])
            planes = track["planes"][selected]
            norms = np.linalg.norm(planes[:, :3], axis=1)
            valid = np.isfinite(planes).all(axis=1) & np.isfinite(norms) & (norms > 0)
            observations[sensor] = times[selected][valid], planes[valid] / norms[valid, None]
        if any(not len(times) for times, _ in observations.values()):
            continue
        top_times = observations["top"][0]
        indices = {s: nearest_indices(times, top_times) for s, (times, _) in observations.items()}
        stamps = np.column_stack([observations[s][0][indices[s]] for s in SENSORS])
        synced = np.ptp(stamps, axis=1) <= match_ns
        if np.count_nonzero(synced) >= min_groups:
            intervals.append(np.stack([observations[s][1][indices[s][synced]] for s in SENSORS], axis=1))
    return intervals


def _flat_ground_plane_terms(mount, planes, normal_scale_m):
    """Return kit-frame height and scaled normal with their left-step Jacobians."""
    kit_planes = planes @ inverse(mount)
    normal = kit_planes[:, :3]
    normal = normal * np.where(normal[:, 2:3] < 0, -1, 1)
    nx, ny, nz = normal.T
    height = -kit_planes[:, 3] / kit_planes[:, 2]
    values = np.column_stack((height, normal_scale_m * normal))
    jacobian = np.zeros((len(planes), 4, 6))
    jacobian[:, 0, 0] = -height * ny / nz
    jacobian[:, 0, 1] = height * nx / nz
    jacobian[:, 0, 3] = nx / nz
    jacobian[:, 0, 4] = ny / nz
    jacobian[:, 0, 5] = 1
    jacobian[:, 1:, :3] = normal_scale_m * np.cross(np.eye(3), normal[:, None, :]).transpose(0, 2, 1)
    return values, jacobian


def flat_ground_equations(mounts, intervals, weight, *, normal_scale_m=FLAT_GROUND_NORMAL_SCALE_M):
    """Accumulate top-relative ground equations with equal weight per interval."""
    matrix = np.zeros((18, 18))
    gradient = np.zeros(18)
    for rows in intervals:
        terms = {s: _flat_ground_plane_terms(mounts[s], rows[:, i], normal_scale_m)
                 for i, s in enumerate(SENSORS)}
        row_weight = weight / (len(intervals) * len(rows))
        for sensor in ("front", "left", "right"):
            residual = (terms[sensor][0] - terms["top"][0]).ravel()
            jacobian = np.zeros((len(rows), 4, 18))
            for name, sign in (("top", -1), (sensor, 1)):
                if name in BLOCKS:
                    jacobian[:, :, BLOCKS[name]] = sign * terms[name][1]
            jacobian = jacobian.reshape(-1, 18)
            matrix += row_weight * (jacobian.T @ jacobian)
            gradient += row_weight * (jacobian.T @ residual)
    return matrix, gradient


def _bounded_flat_ground_equations(mounts, intervals, weight, matrix):
    ground_matrix, ground_gradient = flat_ground_equations(mounts, intervals, 1.0)
    ground_trace = np.trace(ground_matrix)
    dynamic_trace = np.trace(matrix)
    effective_weight = weight
    if ground_trace > 0 and dynamic_trace > 0:
        # Cap the equivalent scalar weight before multiplying to avoid overflow.
        effective_weight = min(weight, FLAT_GROUND_MAX_TRACE_RATIO * dynamic_trace / ground_trace)
    return ground_matrix * effective_weight, ground_gradient * effective_weight, float(effective_weight / weight)


def information_metrics(matrix):
    eigenvalues = np.linalg.eigvalsh(matrix)
    rank = int(np.count_nonzero(eigenvalues > eigenvalues[-1] * 1e-10))
    return dict(rank=rank, condition_number=float(eigenvalues[-1] / eigenvalues[0]) if rank == 18 else None,
                eigenvalues=eigenvalues.tolist(), matrix=matrix.tolist())


def solve_update(matrix, gradient):
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] <= eigenvalues[-1] * 1e-10:
        raise ValueError("Front-anchored joint information matrix is rank deficient")
    damping = DAMPING * np.diag(matrix)
    update = -np.linalg.solve(matrix + np.diag(damping), gradient)
    rotation = np.linalg.norm(update.reshape(3, 6)[:, :3], axis=1).max()
    translation = np.linalg.norm(update.reshape(3, 6)[:, 3:], axis=1).max()
    divisor = max(1.0, rotation / ROTATION_CAP_RAD, translation / TRANSLATION_CAP_M)
    return update / divisor, rotation, translation, divisor, float(eigenvalues[-1] / eigenvalues[0])


def refine(frames, initial, *, workers=1, inner_steps=INNER_STEPS, artifacts=None, seed="tf",
           ground_constraints=None, flat_ground_weight=0.0):
    return _refine(frames, initial, workers=workers, inner_steps=inner_steps, artifacts=artifacts, seed=seed,
                   ground_constraints=ground_constraints, flat_ground_weight=flat_ground_weight)


def _refine(frames, initial, *, workers=1, inner_steps=INNER_STEPS, artifacts=None, seed="tf", check=None,
            ground_constraints=None, flat_ground_weight=0.0):
    if inner_steps < 1:
        raise ValueError("inner_steps must be positive")
    mounts = {s: pose.copy() for s, pose in initial.items()}
    intervals = ground_constraints if ground_constraints is not None else []
    enabled = flat_ground_weight > 0
    applied = enabled and bool(intervals)
    final_trace_scale = 1.0
    converged = False
    updates = 0
    history = []
    with equation_solver(frames, workers) as assemble:
        for iteration in range(1, MAX_ITERATIONS + 1):
            if check is not None:
                check()
            fine = iteration > COARSE_ITERATIONS
            scale = SCALES_M[1] if fine else SCALES_M[0]
            steps = inner_steps if fine else 1
            mode = "save" if steps > 1 else "query"
            inner = []
            for step in range(steps):
                matrix, gradient, details = combine_equations(
                    assemble(mounts, scale, mode, "history" if artifacts else False))
                if applied:
                    ground_matrix, ground_gradient, _ = _bounded_flat_ground_equations(
                        mounts, intervals, flat_ground_weight, matrix)
                    matrix += ground_matrix
                    gradient += ground_gradient
                update, rotation, translation, divisor, condition = solve_update(matrix, gradient)
                if artifacts:
                    inner.append(dict(step=step + 1, correspondences=mode, update=update.tolist(),
                                      rotation_rad=float(rotation / divisor),
                                      translation_m=float(translation / divisor), step_scale=1 / float(divisor),
                                      condition_number=condition, directions=details))
                for sensor, block in BLOCKS.items():
                    mounts[sensor] = left_step(mounts[sensor], update[block])
                updates += 1
                if fine and rotation < ROTATION_TOLERANCE_RAD and translation < TRANSLATION_TOLERANCE_M:
                    converged = step == 0
                    break
                mode = "reuse"
            if artifacts:
                history.append(dict(iteration=iteration, scale_m=scale, inner_steps=len(inner), steps=inner))
            if converged:
                break
        matrix, _, details = combine_equations(
            assemble(mounts, SCALES_M[-1], "query", "residuals" if artifacts else True))
    if applied:
        ground_matrix, _, final_trace_scale = _bounded_flat_ground_equations(
            mounts, intervals, flat_ground_weight, matrix)
        matrix += ground_matrix
    if artifacts:
        write_optimization(artifacts, seed, matrix, history, converged, details)
        details = {label: summary for label, (summary, _, _) in details.items()}
    return mounts, dict(iterations=iteration, updates=updates, kd_tree_passes=iteration + 1,
                        converged=converged,
                        information=information_metrics(matrix),
                        flat_ground_constraint=dict(
                            enabled=enabled, applied=applied, reference="top", requested_weight=flat_ground_weight,
                            normal_scale_m=FLAT_GROUND_NORMAL_SCALE_M, max_trace_ratio=FLAT_GROUND_MAX_TRACE_RATIO,
                            final_trace_scale=final_trace_scale, interval_count=len(intervals),
                            synced_group_counts=[len(rows) for rows in intervals]),
                        last_rotation_step_rad=float(rotation / divisor),
                        last_translation_step_m=float(translation / divisor),
                        training_point_to_plane=details)


def write_optimization(store, seed, matrix, history, converged, matches):
    metrics = information_metrics(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # Inverse normalized curvature, using the optimizer's rank tolerance.
    keep = eigenvalues > eigenvalues[-1] * 1e-10
    covariance = (eigenvectors[:, keep] / eigenvalues[keep]) @ eigenvectors[:, keep].T
    store.write_npz(f"optimization/information_18x18_from_{seed}.npz",
                    matrix=matrix, eigenvalues=eigenvalues, eigenvectors=eigenvectors, covariance=covariance,
                    rank=metrics["rank"], condition_number=metrics["condition_number"]
                    if metrics["condition_number"] is not None else np.nan,
                    parameter_order=[f"{sensor}_{axis}" for sensor in VARIABLES
                                     for axis in ("rx_rad", "ry_rad", "rz_rad", "x_m", "y_m", "z_m")],
                    covariance_definition="Pseudoinverse of the final information matrix, including any ground constraint")
    fields = {}
    for a, b in DIRECTIONS:
        _, residual, normal_z = matches[direction_name(a, b)]
        fields[f"{a}_from_{b}_residual_m"] = residual
        fields[f"{a}_from_{b}_normal_z"] = normal_z
    store.write_npz(f"optimization/residuals_from_{seed}.npz", **fields)
    store.write_json(f"optimization/history_from_{seed}.json",
                     dict(converged=converged, iterations=history,
                          step_statistics="Residual RMS and condition number before applying each step",
                          final=dict(condition_number=metrics["condition_number"],
                                     directions={label: match[0] for label, match in matches.items()})))


def direction_name(a, b):
    return f"{a}<-{b}"


def static_groups(tracks, velocities):
    """Identify synchronized scans in sustained four-sensor stationary intervals."""
    times = tracks["top"]["times_ns"]
    indices = {s: nearest_indices(tracks[s]["times_ns"], times) for s in SENSORS}
    stamps = np.column_stack([tracks[s]["times_ns"][indices[s]] for s in SENSORS])
    use = np.ptp(stamps, axis=1) <= GROUND_MATCH_NS
    for sensor, track in tracks.items():
        still = np.zeros(len(track["times_ns"]), dtype=bool)
        for index, (omega, speed) in velocities[sensor].items():
            still[index] = np.linalg.norm(omega) < STATIC_OMEGA_RAD_S and np.linalg.norm(speed) < STATIC_SPEED_M_S
        use &= still[indices[sensor]]
    rows = np.flatnonzero(use)
    runs = np.split(rows, np.flatnonzero((np.diff(rows) != 1) | (np.diff(times[rows]) > MAX_GAP_NS)) + 1)
    groups = []
    for run in runs:
        if not len(run) or times[run[-1]] - times[run[0]] < STATIC_MIN_RUN_NS:
            continue
        inner = run[1:-1]
        _, first = np.unique((times[inner] - times[inner[0]]) // STATIC_SAMPLE_NS, return_index=True)
        groups.append({s: indices[s][inner[first]] for s in SENSORS})
    return groups


def pick_queries(tracks, flags, velocities):
    first = max(t["times_ns"][0] for t in tracks.values())
    last = min(t["times_ns"][-1] for t in tracks.values())
    queries = {}
    for b, track in tracks.items():
        times = track["times_ns"]
        ids = np.array([i for i in velocities[b] if flags[b][i] == 0 and first <= times[i] <= last],
                       dtype=int)
        for a in SENSORS:
            if a == b or not len(ids):
                continue
            ref = tracks[a]
            ref_times = ref["times_ns"]
            _, lo, hi = interpolate_poses(ref_times, ref["poses"], times[ids])
            valid = ((ref["flags"][lo] == 0) & (ref["flags"][hi] == 0)
                     & (ref_times[hi] - ref_times[lo] <= MAX_GAP_NS))
            ids = ids[valid]
        selected = []
        next_time = first
        for index in ids:
            if times[index] >= next_time:
                selected.append(index)
                next_time = times[index] + SAMPLE_NS
        if not selected:
            raise ValueError(f"{b}: no usable joint queries")
        queries[b] = selected
    return queries


def patch_cache_key(bag, tracks, velocities):
    digest = sha256()
    for sensor in SENSORS:
        ids = list(velocities[sensor])
        digest.update(np.asarray(ids, dtype="<i8").tobytes())
        digest.update(np.asarray(tracks[sensor]["times_ns"][ids], dtype="<i8").tobytes())
        digest.update(np.asarray(list(velocities[sensor].values()), dtype="<f8").tobytes())
    return json.dumps([PATCH_CACHE_VERSION, fingerprint(bag), MIDPOINT_NS, FRAMES, TOPICS,
                       PATCH_MIN_RANGE_M, PATCH_MAX_RANGE_M, digest.hexdigest()], sort_keys=True)


def save_patch_cache(path, key, clouds):
    fields = {}
    for sensor, scans in clouds.items():
        fields[f"{sensor}_indices"] = np.asarray(list(scans), dtype=np.int64)
        fields[f"{sensor}_offsets"] = np.r_[0, np.cumsum([len(p) for p, _ in scans.values()], dtype=np.int64)]
        for i, name in enumerate(("points", "normals")):
            fields[f"{sensor}_{name}"] = (np.concatenate([scan[i] for scan in scans.values()])
                                          if scans else np.empty((0, 3)))
    save_cache(path, key=key, **fields)


def load_patch_cache(path, key, velocities):
    try:
        fields = load_cache(path, key)
        if fields is None:
            return None
        clouds = {}
        for sensor in SENSORS:
            ids, offsets, points, normals = (fields[f"{sensor}_{name}"]
                                             for name in ("indices", "offsets", "points", "normals"))
            if (ids.ndim != 1 or ids.dtype.kind != "i" or len(ids) != len(velocities[sensor])
                    or set(ids) != velocities[sensor].keys()
                    or offsets.shape != (len(ids) + 1,) or offsets.dtype.kind != "i"
                    or offsets[0] != 0 or offsets[-1] != len(points) or np.any(np.diff(offsets) < 0)
                    or points.shape != (len(points), 3) or normals.shape != points.shape
                    or points.dtype != np.float64 or normals.dtype != np.float64):
                return None
            clouds[sensor] = {i: (points[lo:hi], normals[lo:hi])
                              for i, lo, hi in zip(ids, offsets[:-1], offsets[1:])}
        return clouds
    except (KeyError, ValueError, TypeError, EOFError, BadZipFile):
        return None


_patch_scans = None


def init_patch_worker(scans):
    global _patch_scans
    _patch_scans = scans


def extract_patch_batch(batch, scans=None):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    if scans is None:
        scans = _patch_scans
    result = []
    seen = set()
    for topic, raw in batch:
        sensor = TOPICS[topic]
        scan = deserialize_message(raw, PointCloud2)
        stamp = scan.header.stamp
        midpoint = stamp.sec * 1_000_000_000 + stamp.nanosec + MIDPOINT_NS
        entry = scans[sensor].get(midpoint)
        if entry is None:
            continue
        index, velocity = entry
        if (sensor, index) in seen:
            continue
        if scan.header.frame_id != FRAMES[sensor]:
            raise ValueError(f"{sensor}: unexpected frame {scan.header.frame_id}")
        try:
            points, offsets = unpack_timed_pc2(scan, PATCH_MAX_RANGE_M[sensor])
        except ValueError:
            continue
        seen.add((sensor, index))
        keep = np.einsum("ij,ij->i", points, points) >= PATCH_MIN_RANGE_M**2
        points = deskew_points(points[keep], offsets[keep], *velocity)
        result.append((sensor, index, extract_planar_patches(points)))
    return result


def patch_batches(bag, scans, workers):
    messages = iter(bag_messages(bag, list(TOPICS)))
    batches = iter(lambda: list(islice(messages, PATCH_BATCH_SIZE)), [])
    if workers == 1:
        for batch in batches:
            yield extract_patch_batch(batch, scans)
        return

    context = multiprocessing.get_context("fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=init_patch_worker, initargs=(scans,)) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(extract_patch_batch, batch))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def read_patches(store, tracks, velocities, *, workers=1, rebuild=False, timings=None):
    """Prefer the matching bag cache, then import a validated historical cache."""
    bag = store.bag
    relative = "patches/planar_patches.npz"
    cache = store.root / relative
    key = patch_cache_key(bag, tracks, velocities)
    source, clouds = "generated", None
    if not rebuild:
        clouds = load_patch_cache(cache, key, velocities)
        if clouds is not None:
            source = "bag"
        else:
            legacy = store.legacy / "patches.npz"
            clouds = load_patch_cache(legacy, key, velocities)
            if clouds is not None:
                store.copy(relative, legacy)
                source = "legacy"
    if timings is not None:
        timings.update(patch_cache_hit=clouds is not None, patch_cache_source=source)
    if clouds is not None:
        store.record(relative)
        print(bag.name, f"using {source} patch cache", flush=True)
        return clouds

    print(bag.name, "reading MCAP and independently deskewing", flush=True)
    scans = {s: {int(tracks[s]["times_ns"][i]): (i, velocity)
                 for i, velocity in velocities[s].items()} for s in SENSORS}
    clouds = {s: {} for s in SENSORS}
    for batch in patch_batches(bag, scans, workers):
        for sensor, index, patches in batch:
            # Batches arrive in MCAP order. Keep the first valid scan across workers.
            clouds[sensor].setdefault(index, patches)
    if any(clouds[s].keys() != velocities[s].keys() for s in SENSORS):
        raise ValueError(f"{bag.name}: qualified timestamps missing in MCAP")
    save_patch_cache(cache, key, clouds)
    store.record(relative)
    return clouds


def local_map(world_clouds, neighbors, query_pose):
    """Voxelize in the target scanner frame with neighbors ordered by time distance."""
    clouds, normals = zip(*(world_clouds[i] for i in neighbors))
    local = inverse(query_pose)
    points = apply_tf(np.concatenate(clouds), local)
    cells = np.floor(points / MAP_VOXEL_M).astype(np.int64)
    cells -= cells.min(axis=0)
    keys = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
    _, keep = np.unique(keys, return_index=True)
    return points[keep], np.concatenate(normals)[keep] @ local[:3, :3].T


def _build_local_maps(bag, tracks, velocities, clouds, flags, queries, workers,
                      *, neighbors_by_sensor=None, check=None):
    def tasks():
        for a in SENSORS:
            ref = tracks[a]
            times = ref["times_ns"]
            world = {}
            for index, (points, normals) in clouds[a].items():
                if flags[a][index] == 0:
                    pose = ref["poses"][index]
                    world[index] = apply_tf(points, pose), normals @ pose[:3, :3].T
            for b in SENSORS:
                if a == b:
                    continue
                query_times = tracks[b]["times_ns"][queries[b]]
                poses, _, _ = interpolate_poses(times, ref["poses"], query_times)
                for index, time, pose in zip(queries[b], query_times, poses):
                    if check is not None:
                        check()
                    neighbors = sorted((i for i in window_indices(times, flags[a], time) if i in world),
                                       key=lambda i: abs(times[i] - time))
                    if not neighbors:
                        raise ValueError(f"{bag.name} {a}<-{b}: empty local map at {time}")
                    if neighbors_by_sensor is not None:
                        neighbors_by_sensor[a].update(neighbors)
                    moving = bool(np.linalg.norm(velocities[b][index][1]) >= MIN_SPEED)
                    yield (a, b), clouds[b][index], world, neighbors, pose, moving

    def build(task):
        direction, source, world, neighbors, pose, moving = task
        return direction, LocalFrame(*source, *local_map(world, neighbors, pose), moving=moving), len(neighbors)

    frames = {direction: [] for direction in DIRECTIONS}
    counts = {direction: [] for direction in DIRECTIONS}
    with ExitStack() as stack:
        mapper = map if workers == 1 else stack.enter_context(ThreadPoolExecutor(workers)).map
        for direction, frame, count in mapper(build, tasks()):
            if check is not None:
                check()
            frames[direction].append(frame)
            counts[direction].append(count)
    # All build threads have been joined before refine can fork.
    sampling = {}
    for (a, b), scans in frames.items():
        query_times = tracks[b]["times_ns"][queries[b]]
        origin = tracks[b]["times_ns"][0]
        sampling[direction_name(a, b)] = dict(
            query_frames=len(scans), moving_frames=sum(frame.moving for frame in scans),
            first_offset_s=float((query_times[0] - origin) * 1e-9),
            last_offset_s=float((query_times[-1] - origin) * 1e-9),
            max_gap_s=float(np.diff(query_times).max(initial=0) * 1e-9),
            track_duration_s=float((tracks[b]["times_ns"][-1] - origin) * 1e-9),
            map_scans_min=min(counts[a, b]), map_scans_max=max(counts[a, b]))
    return frames, sampling, counts


def _build_static_frames(clouds, groups, workers):
    with ExitStack() as stack:
        mapper = map if workers == 1 else stack.enter_context(ThreadPoolExecutor(workers)).map
        return {
            (a, b): list(mapper(lambda indices: LocalFrame(*clouds[b][indices[1]], *clouds[a][indices[0]],
                                                          moving=False),
                                [(i, j) for group in groups for i, j in zip(group[a], group[b])]))
            for a, b in DIRECTIONS
        }


def prepare(store, tracks, *, workers=1, rebuild_patches=False, timings=None):
    bag = store.bag
    if timings is None:
        timings = {}
    start = perf_counter()
    velocities = {s: scan_velocities(track) for s, track in tracks.items()}
    groups = static_groups(tracks, velocities)
    # Withhold the stationary validation scans from both sides of training matches.
    flags = {s: track["flags"].copy() for s, track in tracks.items()}
    for sensor in SENSORS:
        for group in groups:
            flags[sensor][group[sensor]] = 1
    queries = pick_queries(tracks, flags, velocities)
    timings["select_scans"] = perf_counter() - start
    start = perf_counter()
    clouds = read_patches(store, tracks, velocities, workers=workers, rebuild=rebuild_patches, timings=timings)
    timings["read_patches"] = perf_counter() - start
    start = perf_counter()

    frames, sampling, counts = _build_local_maps(bag, tracks, velocities, clouds, flags, queries, workers)
    static_frames = _build_static_frames(clouds, groups, workers)
    timings["build_localmaps"] = perf_counter() - start
    start = perf_counter()
    write_selection(store, tracks, velocities, queries, groups, frames, sampling, counts)
    timings["write_scan_diagnostics"] = perf_counter() - start
    print(bag.name, "local maps built", flush=True)
    return frames, sampling, static_frames, groups


def write_selection(store, tracks, velocities, queries, groups, frames, sampling, counts):
    def selection(sensor, indices):
        ids = np.asarray(indices, dtype=np.int64)
        return dict(indices=ids.tolist(), times_ns=tracks[sensor]["times_ns"][ids].tolist())

    fields = {}
    for s, scans in velocities.items():
        ids = np.asarray(list(scans), dtype=np.int64)
        vectors = np.asarray(list(scans.values())).reshape(-1, 2, 3)
        fields.update({f"{s}_indices": ids, f"{s}_times_ns": tracks[s]["times_ns"][ids],
                       f"{s}_omega_rad_s": vectors[:, 0], f"{s}_velocity_m_s": vectors[:, 1]})
    store.write_npz("patches/velocities.npz", **fields)
    neighbors = {direction_name(*d): dict(sampling[direction_name(*d)],
                                          map_scans_per_query=counts[d],
                                          map_patches_per_query=[len(frame.reference) for frame in scans])
                 for d, scans in frames.items()}
    store.write_json("patches/query_selection.json",
                     dict(queries={s: selection(s, ids) for s, ids in queries.items()},
                          static_groups=[{s: selection(s, ids) for s, ids in group.items()} for group in groups],
                          directions=neighbors))


def summarize_matches(batch):
    return {label: residual_stats(np.concatenate(values) if values else np.empty(0),
                                  np.concatenate(normals) if normals else np.empty(0))
            for label, (values, normals) in batch.items()}


def score_clouds(frames, candidates, moving_only=False, *, workers=1):
    """Use common source patches and classify by the selected baseline normal."""
    reference = "suggested" if "suggested" in candidates else "tf_static"

    def score_direction(direction):
        a, b = direction
        batch = {key: ([], []) for key in candidates}
        counts = dict.fromkeys(candidates, 0)
        source_count = 0
        for frame in frames[a, b]:
            if moving_only and not frame.moving:
                continue
            matches = {key: frame.match(poses[a], poses[b], jacobian=False)
                       for key, poses in candidates.items()}
            shared = np.ones(len(frame.source), dtype=bool)
            source_count += len(shared)
            for key, (ids, *_) in matches.items():
                valid = np.zeros_like(shared)
                valid[ids] = True
                shared &= valid
                counts[key] += len(ids)
            ids, _, normal_z, _ = matches[reference]
            normal_z = normal_z[shared[ids]]
            for key, (ids, residual, _, _) in matches.items():
                batch[key][0].append(residual[shared[ids]])
                batch[key][1].append(normal_z)
        scores = summarize_matches(batch)
        if moving_only and not scores[reference]["overall"]["count"]:
            raise ValueError(f"{a}<-{b}: no shared evaluation matches")
        return dict(source_patches=source_count, matched_before_intersection=counts, residuals=scores), batch

    by_direction, by_pair = {}, {}
    with ExitStack() as stack:
        mapper = map if workers == 1 else stack.enter_context(ThreadPoolExecutor(workers)).map
        for (a, b), (details, batch) in zip(DIRECTIONS, mapper(score_direction, DIRECTIONS)):
            by_direction[direction_name(a, b)] = details
            pair = tuple(sorted((a, b), key=SENSORS.index))
            sides = by_pair.setdefault(pair, {key: ([], []) for key in candidates})
            for key, (residuals, normals) in batch.items():
                sides[key][0].extend(residuals)
                sides[key][1].extend(normals)
    return dict(directions=by_direction,
                pairs={f"{a}-{b}": summarize_matches(batch) for (a, b), batch in by_pair.items()})


def score_moving_ground(tracks, candidates):
    subset = {}
    for sensor, track in tracks.items():
        moving = [index for index, (_, speed) in scan_velocities(track).items()
                  if np.linalg.norm(speed) >= MIN_SPEED]
        selected = np.isin(track["ground_times_ns"], track["times_ns"][moving])
        subset[sensor] = dict(ground_times_ns=track["ground_times_ns"][selected],
                              planes=track["planes"][selected])
    return {label: ground_metrics(subset, poses) for label, poses in candidates.items()}


def score_static(tracks, frames, groups, candidates, *, workers=1):
    return _score_static(tracks, frames, groups, candidates, workers=workers)


def _score_static(tracks, frames, groups, candidates, *, workers, ground_match_ns=GROUND_MATCH_NS):
    ground = []
    combined = [{s: np.concatenate([g[s] for g in groups]) for s in SENSORS}] if groups else []
    for group in [*groups, *combined]:
        subset = {}
        for s, indices in group.items():
            track = tracks[s]
            selected = np.isin(track["ground_times_ns"], track["times_ns"][indices])
            subset[s] = dict(ground_times_ns=track["ground_times_ns"][selected], planes=track["planes"][selected])
        times = tracks["top"]["times_ns"]
        ground.append(dict(scans_per_sensor=len(group["top"]),
                           first_offset_s=float((times[group["top"][0]] - times[0]) * 1e-9),
                           last_offset_s=float((times[group["top"][-1]] - times[0]) * 1e-9),
                           metrics={label: ground_metrics(subset, poses, match_ns=ground_match_ns)
                                    for label, poses in candidates.items()}))
    return dict(point_to_plane=score_clouds(frames, candidates, workers=workers),
                ground_by_interval=ground[:-1], ground_all=ground[-1] if ground else None)


def compare_mounts(first, second):
    def abs_difference(a, b):
        return {axis: abs(value) for axis, value in corrections(a, b).items()}

    return dict(kit_mounts={s: abs_difference(first[s], second[s]) for s in SENSORS},
                relative_mounts={f"{a}<-{b}": abs_difference(inverse(first[a]) @ first[b],
                                                           inverse(second[a]) @ second[b])
                                 for a, b in PAIRS})


def anchor(mounts, front):
    adjustment = front @ inverse(mounts["front"])
    return {**{s: adjustment @ mounts[s] for s in VARIABLES}, "front": front.copy()}


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_output(path, content):
    # Keep the timestamp of unchanged YAMLs so V05 can reuse a previous identical evaluation.
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    with atomic_path(path) as temporary:
        temporary.write_text(content, encoding="utf-8")


def write_mounts(path, mounts, description):
    tree = {KIT: {FRAMES[s]: mat_to_pose(mounts[s]) for s in SENSORS}}
    write_output(path, f"# {description} Angles in radians.\n" + yaml.safe_dump(tree, sort_keys=False))



def v05_metrics(rows, initial):
    """Preserve per-slot ratings and reproduce the V05 front-only selection."""
    from v05.v04_front_metrics import CAPACITY, summarize

    details = {row["slot"]: row["pairs"] for row in rows}
    pairs = [(name, pair) for row in rows for name, pair in row["pairs"].items()]

    def stats(metrics, front_only=False):
        complete = [
            m for m in metrics if m["matched_planes"] == 3 and m["corner_distance_m"] is not None
            and (not front_only or (m.get("expected_faces", 3) == 3 and m["normal_error_deg"] is not None
                                    and m.get("solve_weighted", {}).get("available", True)))
        ]
        corners = [100 * m["corner_distance_m"] for m in complete]
        angles = [m["normal_error_deg"] for m in metrics
                  if m["matched_planes"] > 0 and m["normal_error_deg"] is not None]
        mean = float(np.mean(corners)) if corners else None
        return dict(groups=len(metrics), corner_count=len(corners), mean_corner_cm=mean,
                    median_corner_cm=float(np.median(corners)) if corners else None,
                    normal_count=len(angles), mean_normal_deg=float(np.mean(angles)) if angles else None,
                    mean_corner_grade=(None if mean is None else "ideal" if mean <= 2
                                       else "relaxed" if mean <= 3 else "above_relaxed"),
                    v05_quality_counts=dict(Counter(m["quality"] for m in metrics)))

    front = [pair for name, pair in pairs if name in {f"front-{s}" for s in CAPACITY}]
    by_pair = {name: stats([p for key, p in pairs if key == name])
               for name in sorted({key for key, _ in pairs})}
    return dict(all_18=stats([pair for _, pair in pairs]), front_12=stats(front, front_only=True),
                by_pair=by_pair, by_slot=details, official_front_summary=summarize(rows, initial))


def evaluate_aps(paths, output_dir, include_suggested):
    from v05.v02_scene import SceneReport

    # V05 persists results in its report folder. Stage the two report inputs and
    # expose each raw bag by a directory symlink so every write stays in OUTPUT.
    original = SceneReport(V05_REPORT)
    root = output_dir / "aps_003_v05"
    staged = root / V05_REPORT.name
    staged.mkdir(parents=True, exist_ok=True)
    for file in (V05_REPORT / "validation.json", original.final):
        write_output(staged / file.name, file.read_text(encoding="utf-8"))
    for name, _, _ in original.cases.values():
        raw_bag = original._resolve_bag_path(name).resolve(strict=True)
        link = root / name
        if not link.is_symlink():
            link.symlink_to(raw_bag, target_is_directory=True)
        if link.resolve(strict=True) != raw_bag:
            raise ValueError(f"V05 staged bag target mismatch: {link}")
    scene = SceneReport(staged)
    initial = scene.data["initial"]
    results = dict(tf_static=v05_metrics(initial, initial))
    external = {
        **paths,
        "dyn_152645_from_tf": OUT / "aps_003_eval/dyn_152645_from_tf_front_anchor.yaml",
    }
    if include_suggested:
        external["suggested"] = scene.final
    for label, path in external.items():
        print("aps_003 V05", label, flush=True)
        evaluation = scene.evaluate_external(path, progress=lambda message: print(message, flush=True))
        results[label] = v05_metrics(evaluation["rows"], initial)
        results[label]["external_evaluation_directory"] = evaluation["_directory"]
        if evaluation["summary"] != results[label]["official_front_summary"]:
            raise ValueError(f"V05 front summary mismatch for {label}")
    return dict(report_directory=str(V05_REPORT), evaluation_report_copy=str(staged),
                suggested_provenance="V05 in-scene fitted baseline on aps_003" if include_suggested else None,
                ideal_mean_corner_max_cm=2.0, relaxed_mean_corner_max_cm=3.0, candidates=results)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", action="append", type=Path, help="ROS bag directory (specify one or two)")
    parser.add_argument("--artifacts-name", default=DEFAULT_ARTIFACTS_NAME, help="Bag-local artifact directory name")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="Directory for legacy YAMLs and run report")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel workers (default: %(default)s)")
    parser.add_argument("--rebuild-tracks", action="store_true", help="Regenerate LiDAR odometry and static TF caches")
    parser.add_argument("--rebuild-patches", action="store_true", help="Recompute and replace planar patch caches")
    parser.add_argument("--suggested", type=Path, help="Optional reference extrinsics YAML")
    v05 = parser.add_mutually_exclusive_group()
    v05.add_argument("--skip-v05", action="store_true", help="Skip aps_003 V05 evaluation")
    v05.add_argument("--v05", action="store_true", help="Enable aps_003 V05 evaluation in single-bag mode")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    name = args.artifacts_name
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        parser.error("--artifacts-name must be one directory name")
    bags = args.bag if args.bag is not None else [ROOT / "data" / f"base2sensorkit_20261214_{tag}" for tag in BAGS]
    args.bag = [bag.resolve() for bag in bags]
    if len(bags) > 2 or len(set(args.bag)) != len(bags):
        parser.error("specify one or two distinct --bag directories")
    args.output_dir = args.output_dir.resolve()
    args.skip_v05 = args.skip_v05 or (len(bags) == 1 and not args.v05)
    return args


def load_suggested(path):
    if path is None or not path.is_file():
        return None
    poses = yaml.safe_load(path.read_text(encoding="utf-8"))[KIT]
    return {s: pose_to_mat(poses[FRAMES[s]]) for s in SENSORS}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PreparedBag:
    tracks: dict
    frames: dict
    static_frames: dict
    groups: list
    original: dict
    reference: dict | None


def fit_bag(name, store, args, suggested, fit_suggested, timings, trained, paths):
    start = perf_counter()
    tracks, original, sources = load_tracks(store, args.workers, rebuild=args.rebuild_tracks)
    timings["load_tracks"] = perf_counter() - start
    frames, sampling, static_frames, groups = prepare(
        store, tracks, workers=args.workers, rebuild_patches=args.rebuild_patches, timings=timings)
    reference = anchor(suggested, original["front"]) if suggested is not None else None
    seeds = {"tf": original}
    if fit_suggested and reference is not None:
        seeds["sug"] = reference
    fits = {}
    for kind, seed in seeds.items():
        label = f"joint_from_{kind}_{name}"
        print(name, "joint fit from", kind, flush=True)
        phase_start = perf_counter()
        trained[label], fits[kind] = refine(frames, seed, workers=args.workers, artifacts=store, seed=kind)
        timings["refine"][kind] = perf_counter() - phase_start
        fits[kind]["correction_from_tf_static"] = {s: corrections(trained[label][s], original[s]) for s in VARIABLES}
        description = f"Offline fit on {name} from {kind}, front fixed to factory TF."
        path = args.output_dir / f"{label}.yaml"
        write_mounts(path, trained[label], description)
        paths[label] = path
        if kind == "tf":
            relative = "results/calibrated_extrinsics.yaml"
            write_mounts(store.root / relative, trained[label], description)
            store.record(relative)
        print(label, {key: fits[kind][key] for key in ("iterations", "converged")},
              "condition", fits[kind]["information"]["condition_number"], flush=True)
    timings["fit_total"] = perf_counter() - start
    return (PreparedBag(tracks, frames, static_frames, groups, original, reference),
            dict(sampling=sampling, training=fits), sources)


def score_holdout(tracks, frames, candidates, other, workers):
    # The single-track evaluator uses its "suggested" input to group turns.
    # Supply the factory mounts as the grouping baseline when no YAML was supplied.
    if "suggested" in candidates:
        motion = evaluate(tracks, candidates)
    else:
        motion = evaluate(tracks, {**candidates, "suggested": candidates["tf_static"]})
        del motion["ground"]["suggested"]
        for pair in motion["pairs"].values():
            del pair["extrinsics"]["suggested"]
    return dict(fitted_on=other, point_to_plane=score_clouds(frames, candidates, moving_only=True, workers=workers),
                ground=motion["ground"], moving_ground=score_moving_ground(tracks, candidates),
                motion_pairs=motion["pairs"])


def validate_bag(name, bag, other, trained, phases, report, workers):
    phase_start = perf_counter()
    candidates = dict(tf_static=bag.original)
    if bag.reference is not None:
        candidates["suggested"] = bag.reference
    if other is not None:
        candidates["held_out"] = trained[f"joint_from_tf_{other}"]
        print(name, "scoring dynamic holdout", flush=True)
        report["dynamic_holdout"] = score_holdout(bag.tracks, bag.frames, candidates, other, workers)
        phases["holdout"] = perf_counter() - phase_start
    print(name, "scoring reserved stationary scans", flush=True)
    phase_start = perf_counter()
    report["pure_static"] = score_static(bag.tracks, bag.static_frames, bag.groups,
                                        {**candidates, "same_bag": trained[f"joint_from_tf_{name}"]}, workers=workers)
    phases["static_self_check"] = perf_counter() - phase_start
    if other is not None:
        phases["holdout"] += phases["static_self_check"]


def main(argv=None):
    args = parse_args(argv)
    start = perf_counter()
    started_at = utc_now()
    stores = [ArtifactStore(bag, args.artifacts_name) for bag in args.bag]
    names = [bag_id(store.bag) for store in stores]
    if len(set(names)) != len(names):
        names = [f"{store.bag.name}_{i}" for i, store in enumerate(stores, start=1)]
    with ExitStack() as stack:
        for store in sorted(stores, key=lambda store: store.bag):
            stack.enter_context(store.run())
        run_calibration(args, dict(zip(names, stores)), started_at, start)


def run_calibration(args, stores, started_at, start):
    timings = dict(bags={})
    suggested = load_suggested(args.suggested)
    trained, prepared, report_bags, paths, track_sources = {}, {}, {}, {}, {}
    first, *rest = stores
    second = rest[0] if rest else None
    for name, store in stores.items():
        phases = timings["bags"][name] = dict(refine={})
        prepared[name], report_bags[name], track_sources[name] = fit_bag(
            name, store, args, suggested, name == first, phases, trained, paths)

    # Freeze all factory-start candidates before giving either bag access to its holdout.
    for name in stores:
        other = second if name == first else first
        validate_bag(name, prepared.pop(name), other, trained, timings["bags"][name],
                     report_bags[name], args.workers)
    first_fit = trained[f"joint_from_tf_{first}"]
    suggested_fit = trained.get(f"joint_from_sug_{first}")
    report = dict(
        frame=KIT, anchor="front at each bag's original /tf_static", bags=report_bags,
        direction_convention="a<-b maps source b to target a; both patches are moved to kit for residuals.",
        information_definition="Sum over directions of J.T @ diag(w^2) @ J / match_count. "
                               "J columns are rotation [rx, ry, rz] in rad then translation [x, y, z] "
                               "in m for left, right and top. Left increments act about the kit origin.",
        differences_definition="Absolute kit and pair-reference axis differences. "
                               "XYZ Euler angles of R_first @ R_second.T, and direct t_first - t_second.",
        validation_definition="Dynamic cloud scoring uses moving query scans and shared source patches "
                              "with separate nearest neighbors. Ground/structure use the reference match "
                              "normal in kit axes. Ground is reported both for all contemporaneous "
                              "cached planes and for moving scans. Static scoring uses single scans from four-way stationary intervals; "
                              "the scored scans are withheld from query and map patches during training.",
        settings=dict(workers=args.workers, inner_steps=INNER_STEPS, map_radius_s=MAP_RADIUS_NS * 1e-9, map_voxel_m=MAP_VOXEL_M,
                      midpoint_ms=MIDPOINT_NS * 1e-6, min_query_spacing_s=SAMPLE_NS * 1e-9,
                      match_distance_m=MATCH_DISTANCE_M, match_normal_cosine=MATCH_NORMAL_COSINE,
                      ground_normal_z=GROUND_NORMAL_Z, robust_scales_m=SCALES_M, robust_weight_power=2,
                      damping=DAMPING, coarse_iterations=COARSE_ITERATIONS, max_iterations=MAX_ITERATIONS,
                      rotation_cap_rad=ROTATION_CAP_RAD, translation_cap_m=TRANSLATION_CAP_M,
                      rotation_tolerance_rad=ROTATION_TOLERANCE_RAD,
                      translation_tolerance_m=TRANSLATION_TOLERANCE_M,
                      moving_speed_m_s=MIN_SPEED, static_speed_m_s=STATIC_SPEED_M_S,
                      static_omega_rad_s=STATIC_OMEGA_RAD_S, static_min_run_s=STATIC_MIN_RUN_NS * 1e-9,
                      static_sample_s=STATIC_SAMPLE_NS * 1e-9, static_sync_ms=GROUND_MATCH_NS * 1e-6),
        cross_bag_absolute_difference=compare_mounts(first_fit, trained[f"joint_from_tf_{second}"])
        if second is not None else None,
        reference_for_scoring="suggested" if suggested is not None else "tf_static",
    )
    report[f"initialization_absolute_difference_{first}"] = (
        compare_mounts(first_fit, suggested_fit) if suggested_fit is not None else None)

    parameters = dict(report["settings"], bags=[str(bag) for bag in args.bag], artifacts_name=args.artifacts_name,
                      output_dir=str(args.output_dir), rebuild_tracks=args.rebuild_tracks,
                      rebuild_patches=args.rebuild_patches, skip_v05=args.skip_v05,
                      suggested=str(args.suggested.resolve()) if args.suggested is not None else None,
                      suggested_loaded=suggested is not None)
    for name, store in stores.items():
        bag_report = report_bags[name]
        phases = timings["bags"][name]
        phases["total"] = phases["fit_total"] + phases.get("holdout", phases["static_self_check"])
        tf_fit = bag_report["training"]["tf"]
        convergence = {seed: dict(iterations=fit["iterations"], updates=fit["updates"], converged=fit["converged"],
                                  condition_number=fit["information"]["condition_number"])
                       for seed, fit in bag_report["training"].items()}
        store.write_json("results/calibration_summary.json",
                         dict(correction_from_tf_static=tf_fit["correction_from_tf_static"],
                              training=tf_fit, pure_static=bag_report["pure_static"], timings=phases))
        store.finish(bag_id=name, started_at=started_at, finished_at=utc_now(), parameters=parameters,
                     timings=phases, convergence=convergence,
                     cache_sources=dict(tracks=track_sources[name], patches=phases["patch_cache_source"]))

    phase_start = perf_counter()
    report["aps_003_v05"] = None if args.skip_v05 else evaluate_aps(paths, args.output_dir, suggested is not None)
    timings["v05"] = None if args.skip_v05 else perf_counter() - phase_start
    timings["total"] = perf_counter() - start
    report["timings"] = timings
    path = args.output_dir / "report.json"
    write_json(path, report)
    print(path, flush=True)


if __name__ == "__main__":
    main()
