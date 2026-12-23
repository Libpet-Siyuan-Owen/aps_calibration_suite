"""Stationary trihedral target localization and V05 evaluation in kit coordinates."""

from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from v05 import lidar_cube_processing as v05
from v05.lidar_cube_core import Transform, in_bounds, load_calibration, read_xyz, stamp_ns
from v05.v02_scene import Scene, hull
from v05.v03_planes import ANGLES, MIN_POINTS, make_extractor
from v05.v03_selection import SEEDS
from v05.v04_face_selection import confirm_geometry, identity
from v05.v05_advanced_filter import extract_fine_face_points, refine_ortho_trihedral

from ._calibration_runtime import check_cancel, checkpoint, output_lock, writable_output
from .align_relative_3d import apply_tf
from .calibrate_flat_ground import FRAMES, TOPICS
from .calibrate_four_lidars_joint import DEFAULT_ARTIFACTS_NAME, PAIRS, SENSORS, write_json
from .channel_bias import (
    AIRY_SENSORS,
    apply_mod4_bias,
    bias_meters_by_sensor,
    estimate_mod4_bias_mcap,
    format_mod4_summary,
    read_xyz_and_channel,
)
from .check_lidar_extrinsics import KIT, MIDPOINT_NS, bag_files, bag_messages, inverse, transform


HEIGHT_BAND_M = (1.0, 2.0)
WEAK_FACE_MIN_INLIERS = 100
ROI_OVERRIDES_FILENAME = "roi_overrides.json"
ROI_KEYS = tuple(f"{axis}_{edge}" for axis in "xyz" for edge in ("min", "max"))
EMPTY = np.empty((0, 3))
STATUSES = ("SKIPPED", "PASS", "WARN", "FAIL")
MODES = ("free_reextract", "locked_native_planes")
VOXEL_M = .05
CONNECT_M = .18
ROI_PADDING_M = .10
MCAP_TIME_PAD_NS = 1_000_000_000
FILTER = v05.FilterConfig()


def _finite_cloud(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Point clouds must have shape (N, 3)")
    return points[np.isfinite(points).all(axis=1)]


def _bounds(value, shape):
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != shape or not np.isfinite(bounds).all() or np.any(bounds[..., 0] >= bounds[..., 1]):
        raise ValueError(f"Expected finite, increasing bounds with shape {shape}")
    return bounds


def _roi(bounds, *, source, used_fallback=False):
    return dict(zip(ROI_KEYS, bounds.ravel().tolist()), center=bounds.mean(axis=1).tolist(),
                source=source, used_fallback_height_band=used_fallback)


def _roi_bounds(roi):
    if isinstance(roi, dict):
        roi = [[roi[f"{axis}_min"], roi[f"{axis}_max"]] for axis in "xyz"]
    return _bounds(roi, (3, 2))


def load_roi_overrides(directory) -> dict[str, dict[str, float]]:
    """Read the manual ROI bounds keyed by segment ID."""
    path = Path(directory) / ROI_OVERRIDES_FILENAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def save_roi_override(directory, segment_id, roi_override) -> Path:
    """Update one segment without losing other segments' saved bounds."""
    bounds = _roi_bounds(roi_override)
    directory = writable_output(directory)
    path = directory / ROI_OVERRIDES_FILENAME
    writable_output(path)
    with output_lock(directory):
        overrides = load_roi_overrides(directory)
        overrides[str(segment_id)] = dict(zip(ROI_KEYS, bounds.ravel().tolist()))
        write_json(path, overrides)
    return path


def clear_roi_override(directory, segment_id) -> bool:
    """Remove one segment's saved bounds, if present."""
    key = str(segment_id)
    if key not in load_roi_overrides(directory):
        return False
    directory = writable_output(directory)
    path = directory / ROI_OVERRIDES_FILENAME
    writable_output(path)
    with output_lock(directory):
        overrides = load_roi_overrides(directory)
        if key not in overrides:
            return False
        del overrides[key]
        write_json(path, overrides)
    return True


def scene_roi_directory(scene_dir) -> Path:
    """Locate the shared ROI store for a scene or use its standalone directory."""
    scene = Path(scene_dir).resolve()
    return scene.parent.parent if scene.parent.name == "scenes" else scene


def _ground_cell_labels(cells):
    low = cells.min(axis=0)
    high = cells.max(axis=0)
    x_span = int(high[0]) - int(low[0])
    width = int(high[1]) - int(low[1]) + 1
    limit = np.iinfo(np.int64).max
    if width > limit or x_span * width + width - 1 > limit:
        # A user-supplied search range can be too wide for a packed int64 key.
        order = np.lexsort((cells[:, 1], cells[:, 0]))
        sorted_cells = cells[order]
        labels = np.empty(len(cells), dtype=np.intp)
        labels[order] = np.cumsum(np.r_[False, np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)])
        return labels
    # Offset both axes and make X the most significant coordinate to preserve
    # the lexicographic cell numbering of unique(axis=0), including negative XY.
    keys = (cells[:, 0] - low[0]) * width + (cells[:, 1] - low[1])
    return np.unique(keys, return_inverse=True)[1]


def _ground_low_returns(points):
    cells = np.floor(points[:, :2] / .5).astype(np.int64)
    labels = _ground_cell_labels(cells)
    order = np.lexsort((points[:, 2], labels))
    _, starts, counts = np.unique(labels[order], return_index=True, return_counts=True)
    return points[order[starts + (counts * .1).astype(int)]].astype(float)


def _ground_plane(points):
    """Fit a near-horizontal plane to the low returns of equally weighted XY cells."""
    low = _ground_low_returns(points)
    pool = low[low[:, 2] <= np.quantile(low[:, 2], .40)]
    if len(pool) >= 3:
        samples = pool[np.random.default_rng(0).integers(len(pool), size=(256, 3))]
        a, b, c = samples.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        valid = (lengths > .04) & (abs(normals[:, 2]) >= .96 * lengths)
        normals = normals[valid] / lengths[valid, None]
        if len(normals):
            offsets = -np.einsum("ij,ij->i", normals, a[valid])
            inliers = np.abs(low @ normals.T + offsets) <= .07
            support = low[inliers[:, inliers.sum(axis=0).argmax()]]
            if len(support) >= 8 and np.all(np.ptp(support[:, :2], axis=0) >= 1.0):
                center = support.mean(axis=0)
                _, _, basis = np.linalg.svd(support - center, full_matrices=False)
                normal = basis[-1] * np.sign(basis[-1, 2])
                if normal[2] >= .96:
                    return normal, -float(normal @ center)
    return np.array([0., 0., 1.]), -float(np.quantile(low[:, 2], .05))


def _planes(points, *, config=FILTER, seed=0):
    if len(points) < 3 * MIN_POINTS:
        return []
    extractor = make_extractor(seed, config.voxel_size, [], ANGLES, soft_corner=True)
    planes, _ = extractor(points)
    return planes


def _roi_voxels(points):
    """Match V05's first point per voxel and input order, keeping aligned hit counts."""
    points = np.asarray(points, dtype=np.float32)
    keys = np.floor(points / VOXEL_M).astype(np.int64)
    _, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    order = np.argsort(first)
    return points[first[order]], counts[order]


def _roi_clusters(sampled, counts, cancel_check, quantiles=(.75, .85, .92)):
    """Only split oversized components, consuming one density level per pass."""
    if len(sampled) < 2 * MIN_POINTS:
        return
    check_cancel(cancel_check)
    edges = cKDTree(sampled).query_pairs(CONNECT_M, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(sampled), len(sampled)))
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    for indices in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        check_cancel(cancel_check)
        if len(indices) < 2 * MIN_POINTS:
            continue
        cluster = sampled[indices]
        extent = np.ptp(cluster, axis=0)
        if extent.min() < .14:
            continue
        if extent.max() <= 2.2:
            yield cluster
            continue

        # A moving object's sparse trail can connect a stationary target to clutter.
        hits = counts[indices]
        if not quantiles or hits.max() < 4:
            continue
        minimum = hits.min()
        for level, q in enumerate(quantiles):
            threshold = max(4, np.quantile(hits, q))
            if threshold <= minimum:
                continue
            keep = hits >= threshold
            yield from _roi_clusters(cluster[keep], hits[keep], cancel_check, quantiles[level + 1:])
            break


def _cluster_roi(clouds, ground, band, cancel_check):
    normal, offset = ground
    sliced = {}
    for sensor, cloud in clouds.items():
        height = cloud @ normal + offset
        sliced[sensor] = cloud[(height >= band[0]) & (height <= band[1])]
    sampled, counts = _roi_voxels(np.concatenate(list(sliced.values())))
    best_score, best_bounds = None, None
    for cluster in _roi_clusters(sampled, counts, cancel_check):
        search_bounds = np.column_stack((cluster.min(axis=0) - VOXEL_M, cluster.max(axis=0) + VOXEL_M))
        tree = cKDTree(cluster)
        nearby = {}
        for sensor, cloud in sliced.items():
            points = in_bounds(cloud, search_bounds)
            nearby[sensor] = points[tree.query(points)[0] <= np.sqrt(3) * VOXEL_M]

        config = replace(FILTER, voxel_size=.025)
        fit_cloud = v05.filter_points(np.concatenate(list(nearby.values())), config)
        planes = _planes(fit_cloud, config=config)
        corner = v05.trihedral_corner(planes)
        if corner is None:
            continue
        support = np.concatenate([plane.points for plane in planes])
        shared = cKDTree(support)
        visible = sum(np.count_nonzero(shared.query(v05.voxel_downsample(points, .025))[0] <= .06)
                      >= 2 * MIN_POINTS for points in nearby.values())
        points = np.vstack((support, corner))
        bounds = np.column_stack((points.min(axis=0) - ROI_PADDING_M,
                                  points.max(axis=0) + ROI_PADDING_M))
        # Validate with the same crop and filter as the final per-LiDAR fit.
        # Using the full-height crop avoids using the search band's cut edges as faces.
        trihedral_sensors = 0
        for cloud in clouds.values():
            check_cancel(cancel_check)
            trihedral_sensors += len(_fit_roi_planes(in_bounds(cloud, bounds))[1]) == 3
        score = (trihedral_sensors >= 2, trihedral_sensors, visible, min(len(plane.points) for plane in planes))
        if best_score is None or score > best_score:
            best_score, best_bounds = score, bounds
    return best_bounds, best_score


def locate_target_roi(clouds_kit, ground_plane=None, *, roi_override=None, height_band_m=HEIGHT_BAND_M,
                      fallback_height_band_m=(.4, 2.5), allow_height_fallback=True, range_m=(1., 7.),
                      vehicle_xy_bounds=((-1.25, 1.25), (-.8, .8)), cancel_check=None):
    """Locate a trihedral ROI or return None if neither search band yields a target.

    Ground uses n·x+d=0 with the normal oriented upward. Supply the plane when
    searching scans with little ground support. Manual bounds can be either the
    six named ROI coordinates or a V05-style (3, 2) array.
    """
    check_cancel(cancel_check)
    if roi_override is not None:
        return _roi(_roi_bounds(roi_override), source="manual")

    near, far = _bounds(range_m, (2,))
    band = _bounds(height_band_m, (2,))
    car = _bounds(vehicle_xy_bounds, (2, 2))
    clouds = {}
    for sensor, cloud in clouds_kit.items():
        points = _finite_cloud(cloud)
        radius = np.hypot(points[:, 0], points[:, 1])
        vehicle = np.all((points[:, :2] >= car[:, 0]) & (points[:, :2] <= car[:, 1]), axis=1)
        clouds[sensor] = points[(radius >= near) & (radius <= far) & ~vehicle]
    if not clouds or not any(len(cloud) for cloud in clouds.values()):
        return None

    if ground_plane is None:
        ground = _ground_plane(np.concatenate(list(clouds.values())))
    else:
        normal, offset = ground_plane
        normal = np.asarray(normal, dtype=float)
        length = np.linalg.norm(normal)
        if (normal.shape != (3,) or not np.isfinite(length) or length <= 1e-12
                or normal[2] == 0 or not np.isfinite(offset)):
            raise ValueError("A ground plane needs a finite normal with a nonzero vertical component and finite offset")
        scale = np.sign(normal[2]) / length
        ground = normal * scale, float(offset * scale)

    bounds, score = _cluster_roi(clouds, ground, band, cancel_check)
    if score is not None and score[0]:
        return _roi(bounds, source="auto")
    if allow_height_fallback:
        fallback = _bounds(fallback_height_band_m, (2,))
        if fallback[0] < band[0] or fallback[1] > band[1]:
            fallback_bounds, fallback_score = _cluster_roi(clouds, ground, fallback, cancel_check)
            if fallback_score is not None and (score is None or fallback_score > score):
                return _roi(fallback_bounds, source="auto", used_fallback=True)
    return _roi(bounds, source="auto") if bounds is not None else None


def _status(statuses):
    return max(statuses, key=STATUSES.index, default="SKIPPED")


def _fit_roi_planes(roi_raw_points):
    cloud = v05.filter_points(roi_raw_points, FILTER)
    return cloud, _planes(cloud)


def _vote_planes(points, cancel_check):
    if len(points) < 3 * MIN_POINTS:
        return [], []

    proposals = {}
    for seed in SEEDS:
        check_cancel(cancel_check)
        faces = _planes(points, seed=seed)
        if len(faces) == 3:
            proposals[seed] = faces
    check_cancel(cancel_check)

    # Keep the original seed-zero fit for sparse or ambiguous observations.
    fallback = proposals.get(0, [])
    if len(proposals) < 2:
        return fallback, []

    normals = {seed: [face.normal for face in faces] for seed, faces in proposals.items()}
    aligned = {}
    # Use the orientation that can label the most proposals as the reference.
    for axes in normals.values():
        matches = {seed: v05.match_plane_directions(axes, other)[0]
                   for seed, other in normals.items()}
        group = {seed: order for seed, order in matches.items() if order}
        if len(group) > len(aligned):
            aligned = group
        if len(aligned) == len(proposals):
            break

    slots = [{seed: proposals[seed][order[axis][1]] for seed, order in aligned.items()}
             for axis in range(3)]
    winners = [identity(slot) for slot in slots]
    confirm_geometry(winners)
    if all(vote["confirmed"] for _, vote in winners):
        return [face for face, _ in winners], [vote["votes"] for _, vote in winners]
    return fallback, []


def _fit_clouds(native, mounts, bounds, cancel_check, *, transformed=None, independent=None):
    filtered, planes, fit_stats = {}, {}, {}
    for sensor, points in native.items():
        check_cancel(cancel_check)
        kit_points = apply_tf(points, mounts[sensor]) if transformed is None else transformed[sensor]
        roi_raw_points = in_bounds(kit_points, bounds)
        filtered[sensor] = v05.filter_points(roi_raw_points, FILTER)
        faces, votes = _vote_planes(filtered[sensor], cancel_check)
        stats = fit_stats[sensor] = dict(roi_point_count=len(roi_raw_points))
        if votes:
            stats.update(plane_fit_method="vote10", vote_seeds=len(SEEDS), face_votes=votes)
        if len(faces) == 3:
            pre_ortho_dev = max(
                abs(90.0 - float(np.degrees(np.arccos(np.clip(abs(float(a.normal @ b.normal)), 0.0, 1.0)))))
                for a, b in combinations(faces, 2)
            )
            stats["pre_ortho_right_angle_deviation_deg"] = pre_ortho_dev
            fit_pts = extract_fine_face_points(roi_raw_points, faces, fine_voxel=0.01, edge_margin=0.025)
            refined, audit = refine_ortho_trihedral(faces, fit_points=fit_pts)
            if len(audit) == 3 and all(row["status"] == "refined" for row in audit):
                faces = refined
                if independent is not None:
                    # Fit on the same fine points, score on the original V05 support.
                    try:
                        fits = [v05.fit_plane(points) for points in fit_pts]
                    except np.linalg.LinAlgError:
                        pass  # Optional diagnostic only.
                    else:
                        independent[sensor] = [
                            replace(face, normal=fit.normal, offset=fit.offset)
                            for face, fit in zip(faces, fits)
                        ]
                stats["plane_fit_method"] = "vote10+ortho3" if votes else "ortho3"
        planes[sensor] = faces
    return filtered, planes, fit_stats


def _transform_planes(planes, mount):
    transformed = []
    for plane in planes:
        normal = mount[:3, :3] @ plane.normal
        transformed.append(replace(plane, normal=normal, offset=plane.offset - normal @ mount[:3, 3],
                                   points=apply_tf(plane.points, mount)))
    return transformed


def _check_pair(result):
    """Preserve V05 quality, escalating only the suite's aggregate status."""
    corner = result["corner_distance_m"]
    directional = [result.get(f"{direction}_point_to_plane_rms_m")
                   for direction in ("reference_to_source", "source_to_reference")]
    worst = max((v for v in directional if v is not None), default=None)
    result["worst_direction_rms_m"] = worst
    checks = {}
    if corner > .05:
        checks["corner_distance_m"] = "FAIL" if corner > .08 else "WARN"
    if worst is not None and worst > .05:
        checks["worst_direction_rms_m"] = "WARN"
    result["checks"] = checks
    result["status"] = _status([result["status"], *checks.values()])


def observation_pairs(segment):
    """Count one calibrated observation per pair and stop, never both fitting modes."""
    candidate = segment.get("candidates", {}).get("calibrated", {})
    return (candidate.get("locked_native_planes", {}).get("pairs")
            or candidate.get("free_reextract", {}).get("pairs", {}))


def target_coverage(segments):
    expected = {f"{a}-{b}" for a, b in PAIRS}
    covered = set()
    passed = total = 0
    for segment in segments:
        for name, pair in observation_pairs(segment).items():
            total += 1
            passed += pair.get("status", pair.get("quality")) == "PASS"
            if pair.get("matched_planes", 3) == 3:
                covered.add("-".join(sorted(name.split("-"))))
    return dict(passed_observations=passed, total_observations=total,
                unique_pairs=len(expected & covered), possible_pairs=len(expected),
                covered_pairs=sorted(expected & covered), missing_pairs=sorted(expected - covered))


def _pair_metrics(first, second, reference=None):
    if reference is None:
        result = v05.compute_pair_metrics(first, second)
    elif reference["matches"]:
        # The planes are already in the candidate kit frame. Identity leaves
        # them there while V05 scores the face correspondence from the reference.
        result = v05.validate_transformed_pair(first, second, reference["matches"], np.eye(3), np.zeros(3))
    else:
        result = dict(reference)
    a, b = v05.trihedral_corner(first), v05.trihedral_corner(second)
    delta = b - a
    distance = float(np.linalg.norm(delta))
    result.update(corner_distance_m=distance, corner_distance_cm=100 * distance,
                  dx=float(delta[0]), dy=float(delta[1]), dz=float(delta[2]),
                  status={"WARNING": "WARN"}.get(result["quality"], result["quality"]))
    for field in ("reference_to_source", "source_to_reference"):
        key = f"{field}_point_to_plane_rms_m"
        result[key] = max((row[key] for row in result["matches"]), default=None)
    _check_pair(result)
    return result


def _add_comparisons(pairs, independent):
    for name, pair in pairs.items():
        a, b = name.split("-")
        if a in independent and b in independent and pair.get("matches"):
            score = v05.validate_transformed_pair(
                independent[a], independent[b], pair["matches"], np.eye(3), np.zeros(3))
            pair.update(unconstrained_rms_m=score["point_to_plane_rms_m"],
                        unconstrained_mean_normal_error_deg=score["mean_normal_error_deg"])


def _mode_metrics(clouds, planes, fit_stats, cancel_check, reference_pairs=None):
    sensors, weak_sensors = {}, []
    for sensor, points in clouds.items():
        inliers = [int(np.count_nonzero(plane.inlier_mask)) for plane in planes[sensor]]
        minimum = min(inliers, default=None)
        trihedral = len(inliers) == 3
        weak = trihedral and minimum < WEAK_FACE_MIN_INLIERS
        fallback = trihedral and "vote10" not in fit_stats[sensor].get("plane_fit_method", "")
        sensors[sensor] = dict(
            point_count=len(points), plane_count=len(inliers), plane_inliers=inliers,
            min_plane_inliers=minimum, weak_face=weak, vote_fallback=fallback,
            weak_face_warning=(f"最小面仅 {minimum} 点，低于 {WEAK_FACE_MIN_INLIERS} 点门限，角点拟合可能退化"
                               if weak else None),
            **fit_stats[sensor])
        if weak:
            weak_sensors.append(dict(sensor=sensor, plane_inliers=inliers,
                                     min_plane_inliers=minimum, vote_fallback=fallback))

    pairs = {}
    for a, b in PAIRS:
        check_cancel(cancel_check)
        if planes[a] and planes[b]:
            name = f"{a}-{b}"
            reference = None if reference_pairs is None else reference_pairs[name]
            pairs[name] = _pair_metrics(planes[a], planes[b], reference)
            pairs[name]["weak_face_involved"] = sensors[a]["weak_face"] or sensors[b]["weak_face"]
    return dict(status=_status(row["status"] for row in pairs.values()), pairs=pairs,
                valid_pairs=[name for name, row in pairs.items() if row["matched_planes"] == 3],
                sensors=sensors, weak_sensors=weak_sensors)


def _scene_metadata(clouds, planes, roi, mounts):
    faces = {s: [hull(plane) for plane in planes[s]] for s in clouds}
    corners = {s: v05.trihedral_corner(planes[s]) for s in clouds}
    return dict(frame=KIT, frames=FRAMES, bounds=_roi_bounds(roi).tolist() if roi else None,
                mounts={s: dict(translation=mounts[s][:3, 3].tolist(),
                                quaternion_xyzw=Rotation.from_matrix(mounts[s][:3, :3]).as_quat().tolist())
                        for s in clouds}, faces=faces,
                corners={s: corner.tolist() if corner is not None else None
                         for s, corner in corners.items()})


def _snapshot(native, extrinsics, reference, roi, *, selected=None, cancel_check=None,
              include_views=True, reference_kit=None):
    bounds = _roi_bounds(roi)
    ref_independent = {}
    ref_clouds, ref_planes, ref_fits = _fit_clouds(
        native, extrinsics[reference], bounds, cancel_check, transformed=reference_kit, independent=ref_independent)
    ref_metrics = _mode_metrics(ref_clouds, ref_planes, ref_fits, cancel_check)
    inverse_ref = {s: inverse(extrinsics[reference][s]) for s in native}
    locked = {s: _transform_planes(ref_planes[s], inverse_ref[s]) for s in native}
    locked_clouds = {s: apply_tf(ref_clouds[s], inverse_ref[s]) for s in native}

    results, views = {}, {}
    for key in (extrinsics if selected is None else (selected,)):
        check_cancel(cancel_check)
        mounts = extrinsics[key]
        independent = ref_independent if key == reference else {}
        if key == reference:
            free_clouds, free_planes, free_fits = ref_clouds, ref_planes, ref_fits
        else:
            free_clouds, free_planes, free_fits = _fit_clouds(
                native, mounts, bounds, cancel_check, independent=independent)
        locked_kit = {s: _transform_planes(locked[s], mounts[s]) for s in native}
        locked_points = {s: apply_tf(locked_clouds[s], mounts[s]) for s in native}
        results[key] = {
            MODES[0]: (ref_metrics if key == reference else
                       _mode_metrics(free_clouds, free_planes, free_fits, cancel_check)),
            MODES[1]: _mode_metrics(locked_points, locked_kit, ref_fits, cancel_check, ref_metrics["pairs"]),
        }
        locked_comparison = {s: _transform_planes(faces, mounts[s] @ inverse_ref[s])
                             for s, faces in ref_independent.items()}
        _add_comparisons(results[key][MODES[0]]["pairs"], independent)
        _add_comparisons(results[key][MODES[1]]["pairs"], locked_comparison)
        statuses = {results[key][mode]["status"] for mode in MODES}
        results[key]["status"] = "WARN" if statuses == {"PASS", "SKIPPED"} else _status(statuses)
        if include_views:
            views[key] = {
                MODES[0]: Scene(free_clouds, _scene_metadata(free_clouds, free_planes, roi, mounts)),
                MODES[1]: Scene(locked_points, _scene_metadata(locked_points, locked_kit, roi, mounts)),
            }
    return results, views, locked, locked_clouds


def _apply_desawtooth(native, channels_native, mod4_info, enabled):
    bias_by_sensor = bias_meters_by_sensor(mod4_info, enabled=enabled)
    out = {}
    for sensor, points in native.items():
        ch = None if channels_native is None else channels_native.get(sensor)
        if sensor in AIRY_SENSORS and ch is not None and np.any(bias_by_sensor[sensor]):
            out[sensor] = apply_mod4_bias(points, ch, bias_by_sensor[sensor])
        else:
            out[sensor] = points
    return out


def _mod4_metadata(mod4_info, enabled):
    sensors = mod4_info.get("sensors", {}) if isinstance(mod4_info, dict) else {}
    return dict(
        enabled=bool(enabled),
        any_applied=bool(enabled and any(info.get("applied") for info in sensors.values())),
        sensors=sensors,
        summary=format_mod4_summary(mod4_info, enabled=enabled),
        artifact_path=mod4_info.get("artifact_path") if isinstance(mod4_info, dict) else None,
    )


def _save_scene(directory, result, native, extrinsics, views, locked, locked_clouds, *, channels_native=None):
    reference = result["reference_extrinsics"]
    roi = result["roi"]
    if views:
        main = views[reference][MODES[0]]
    else:
        empty_clouds = {s: EMPTY for s in native}
        main = Scene(empty_clouds, _scene_metadata(empty_clouds, {s: [] for s in native},
                                                  roi, extrinsics[reference]))
    arrays = dict(main.points)
    arrays.update({f"raw_native/{s}": points for s, points in native.items()})
    if channels_native:
        for s, ch in channels_native.items():
            if ch is not None:
                arrays[f"raw_channels/{s}"] = np.asarray(ch, dtype=np.int64)
    locked_meta, view_meta = {}, {}
    for s, planes in locked.items():
        arrays[f"locked_native/{s}"] = locked_clouds[s]
        corner = v05.trihedral_corner(planes)
        faces = []
        for i, plane in enumerate(planes):
            name = f"locked_native/{s}/plane_{i}"
            arrays[name] = plane.points
            faces.append(dict(hull(plane), inliers=name))
        locked_meta[s] = dict(faces=faces, corner=corner.tolist() if corner is not None else None)
    for key, modes in views.items():
        view_meta[key] = {}
        for mode, scene in modes.items():
            view_meta[key][mode] = scene.metadata
            for s, points in scene.points.items():
                arrays[f"{key}/{mode}/kit/{s}"] = points
                if mode == MODES[0]:
                    arrays[f"{key}/{mode}/native/{s}"] = apply_tf(points, inverse(extrinsics[key][s]))
    meta = dict(main.metadata, schema_version=1, roi=roi, result=result,
                mod4_desawtooth=result.get("mod4_desawtooth"),
                extrinsics={key: {s: mount.tolist() for s, mount in mounts.items()}
                            for key, mounts in extrinsics.items()},
                locked_native_planes=locked_meta, views=view_meta)
    Scene(arrays, meta).save(directory / "clouds.npz")
    write_json(directory / "scene_meta.json", meta)


def evaluate_segment_target(clouds_native, extrinsics, *, segment_id=None, output_dir=None, roi_override=None,
                            ground_plane=None, height_band_m=HEIGHT_BAND_M, fallback_height_band_m=(.4, 2.5),
                            allow_height_fallback=True, channels_native=None, mod4_desawtooth=None,
                            enable_mod4_desawtooth=True, cancel_check=None, roi_override_store=None):
    """Evaluate one stop with kit-from-sensor 4x4 transforms keyed by candidate.

    All four sensor names are reported, including missing scans. The calibrated
    candidate sets the segment gate and supplies the locked native planes; if
    omitted, the factory TF (or first available candidate) is the reference.
    The delta is the second named LiDAR's corner minus the first, in kit metres.
    When supplied, output_dir is the directory for this segment's V05 scene.
    """
    if not extrinsics:
        raise ValueError("At least one set of candidate extrinsics is required")
    raw_native = {}
    clean_channels = {}
    for s in SENSORS:
        pts = np.asarray(clouds_native.get(s, EMPTY), dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("Point clouds must be (N, 3) arrays")
        finite = np.isfinite(pts).all(axis=1)
        raw_native[s] = pts[finite]
        ch = None if channels_native is None else channels_native.get(s)
        if ch is not None:
            ch_arr = np.asarray(ch, dtype=np.int64)
            if ch_arr.shape != (len(pts),):
                raise ValueError(f"Channel array for {s} does not match point cloud length")
            clean_channels[s] = ch_arr[finite]
        else:
            clean_channels[s] = None

    mod4_meta = _mod4_metadata(mod4_desawtooth, enable_mod4_desawtooth)
    native = _apply_desawtooth(raw_native, clean_channels, mod4_desawtooth, enable_mod4_desawtooth)
    extrinsics = {key: {s: np.asarray(mounts[s], dtype=float) for s in native}
                  for key, mounts in extrinsics.items()}
    for mounts in extrinsics.values():
        for sensor, matrix in mounts.items():
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1])
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
                raise ValueError(f"Invalid rigid extrinsics for {sensor}")
    reference = next(key for key in ("calibrated", "tf_static", *extrinsics) if key in extrinsics)
    kit = None
    if roi_override is None:
        kit = {s: apply_tf(points, extrinsics[reference][s]) for s, points in native.items()}
    roi = locate_target_roi(kit or {}, ground_plane, roi_override=roi_override, height_band_m=height_band_m,
                            fallback_height_band_m=fallback_height_band_m,
                            allow_height_fallback=allow_height_fallback, cancel_check=cancel_check)
    if roi_override_store is not None and roi_override is not None:
        roi["override_store"] = roi_override_store
    result = dict(segment_id=segment_id, roi=roi, reference_extrinsics=reference,
                  mod4_desawtooth=mod4_meta,
                  point_counts={s: len(points) for s, points in native.items()})
    candidates, views, locked, locked_clouds = {}, {}, {}, {}
    if roi is not None:
        candidates, views, locked, locked_clouds = _snapshot(
            native, extrinsics, reference, roi, cancel_check=cancel_check,
            include_views=output_dir is not None, reference_kit=kit)
    result.update(candidates=candidates, status=candidates.get(reference, {}).get("status", "SKIPPED"))
    if result["status"] == "SKIPPED":
        result["reason"] = "no_valid_lidar_pairs" if roi else "target_roi_not_found"
    if output_dir is not None:
        check_cancel(cancel_check)
        directory = writable_output(output_dir)
        result["artifacts"] = dict(scene_dir=str(directory), clouds=str(directory / "clouds.npz"),
                                   scene_meta=str(directory / "scene_meta.json"))
        with output_lock(directory):
            _save_scene(directory, result, raw_native, extrinsics, views, locked, locked_clouds,
                        channels_native=clean_channels)
    return result


def _missing_comparisons(candidates):
    for key, candidate in candidates.items():
        for mode in MODES:
            metrics = candidate.get(mode, {})
            sensors = metrics.get("sensors", {})
            for name, pair in metrics.get("pairs", {}).items():
                if (pair.get("matches") and "unconstrained_rms_m" not in pair
                        and all("plane_a_index" in m and "plane_b_index" in m for m in pair["matches"])
                        and all("ortho3" in sensors.get(s, {}).get("plane_fit_method", "")
                                for s in name.split("-"))):
                    yield key, mode, name, pair


def _backfill_comparisons(missing, native, extrinsics, reference, roi, cancel_check):
    """Reconstruct fine supports once per fit, retaining the archived V05 correspondences."""
    fits = {}
    for key, mode, name, pair in missing:
        check_cancel(cancel_check)
        source = reference if mode == "locked_native_planes" else key
        if source not in fits:
            fits[source] = {}
            _fit_clouds(native, extrinsics[source], _roi_bounds(roi), cancel_check, independent=fits[source])
        independent = fits[source]
        if mode == "locked_native_planes":
            independent = {
                s: _transform_planes(independent[s], extrinsics[key][s] @ inverse(extrinsics[source][s]))
                for s in name.split("-") if s in independent
            }
        _add_comparisons({name: pair}, independent)


def reload_and_reevaluate_scene(scene_dir, *, roi_override=None, extrinsics_key=None,
                                enable_mod4_desawtooth=None, cancel_check=None,
                                persist_roi=False, use_saved_roi=False, reset_auto_roi=False):
    """Return the segment result plus V05 Scene views by candidate and mode.

    With the saved ROI and unchanged Mod-4 toggle, load the exact measured faces
    and pair metrics. With an edited ROI or toggled Mod-4 desawtooth, remeasure
    from the saved native scans and lock the reference faces once for the new
    settings, even when displaying a different candidate. Persistence is opt-in.
    reset_auto_roi restores automatic localization for a manually cropped scene.
    """
    check_cancel(cancel_check)
    directory = scene_roi_directory(scene_dir)
    save_override = persist_roi and roi_override is not None
    if save_override:
        writable_output(directory)
    override_store = None
    with np.load(Path(scene_dir) / "clouds.npz", allow_pickle=False) as arrays:
        meta = json.loads(str(arrays["metadata"]))
        result = meta["result"]
        segment_id = result["segment_id"]
        measured_roi = result["roi"]
        if use_saved_roi and roi_override is None:
            roi_override = load_roi_overrides(directory).get(str(segment_id))
            if roi_override is not None:
                override_store = "target_eval"
            elif (measured_roi or {}).get("override_store") == "target_eval":
                # The measured scene used a local override that has since been cleared.
                reset_auto_roi = True
        locate_auto = (reset_auto_roi and roi_override is None
                       and (measured_roi or {}).get("source") == "manual")
        if extrinsics_key is not None and extrinsics_key not in meta["extrinsics"]:
            raise KeyError(f"Unknown candidate extrinsics: {extrinsics_key}")
        keys = tuple(meta["extrinsics"]) if extrinsics_key is None else (extrinsics_key,)
        saved_mod4 = meta.get("mod4_desawtooth") or result.get("mod4_desawtooth")
        saved_enabled = bool(saved_mod4.get("enabled", False)) if isinstance(saved_mod4, dict) else False
        target_enabled = saved_enabled if enable_mod4_desawtooth is None else bool(enable_mod4_desawtooth)
        mod4_changed = (enable_mod4_desawtooth is not None) and (target_enabled != saved_enabled)

        views = {}
        reuse = roi_override is None and not mod4_changed and not locate_auto
        missing = []
        if reuse:
            candidates = {key: result["candidates"][key] for key in keys if key in result["candidates"]}
            for key in candidates:
                views[key] = {
                    mode: Scene({s: arrays[f"{key}/{mode}/kit/{s}"] for s in meta["frames"]}, view)
                    for mode, view in meta["views"][key].items()
                }
            if measured_roi and all(f"raw_native/{s}" in arrays.files for s in meta["frames"]):
                missing = list(_missing_comparisons(candidates))
        if not reuse or missing:
            roi = measured_roi
            if roi_override is not None:
                roi = locate_target_roi({}, roi_override=roi_override)
            extrinsics = {key: {s: np.asarray(mount) for s, mount in meta["extrinsics"][key].items()}
                          for key in dict.fromkeys((*keys, result["reference_extrinsics"]))}
            raw_native = {s: arrays[f"raw_native/{s}"] for s in meta["frames"]}
            raw_channels = {
                s: (arrays[f"raw_channels/{s}"] if f"raw_channels/{s}" in arrays else None)
                for s in meta["frames"]
            }
            native = _apply_desawtooth(raw_native, raw_channels, saved_mod4, target_enabled)
            if locate_auto:
                reference_mounts = extrinsics[result["reference_extrinsics"]]
                kit = {s: apply_tf(points, reference_mounts[s]) for s, points in native.items()}
                roi = locate_target_roi(kit, cancel_check=cancel_check)
            if reuse:
                _backfill_comparisons(missing, native, extrinsics, result["reference_extrinsics"], roi, cancel_check)
            else:
                if roi is not None:
                    candidates, views, _, _ = _snapshot(native, extrinsics, result["reference_extrinsics"], roi,
                                                         selected=extrinsics_key, cancel_check=cancel_check)
                else:
                    candidates = {}
                result["roi"] = roi
                if isinstance(saved_mod4, dict):
                    result["mod4_desawtooth"] = _mod4_metadata(saved_mod4, target_enabled)

    if save_override:
        check_cancel(cancel_check)
        save_roi_override(directory, segment_id, roi_override)
        override_store = "target_eval"
    if override_store is not None:
        result["roi"]["override_store"] = override_store

    result.pop("reason", None)
    result["candidates"] = candidates
    result["views"] = views
    shown = extrinsics_key or result["reference_extrinsics"]
    result["status"] = candidates.get(shown, {}).get("status", "SKIPPED")
    if result["status"] == "SKIPPED":
        result["reason"] = "no_valid_lidar_pairs" if result["roi"] else "target_roi_not_found"
    return result


def _read_factory_mounts(bag, cancel_check):
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage

    mounts = {}
    by_frame = {frame: s for s, frame in FRAMES.items()}
    for _, raw in bag_messages(bag, ["/tf_static"]):
        check_cancel(cancel_check)
        for edge in deserialize_message(raw, TFMessage).transforms:
            if edge.header.frame_id != KIT or edge.child_frame_id not in by_frame:
                continue
            sensor = by_frame[edge.child_frame_id]
            pose = Transform.from_ros(edge.transform)
            mount = transform(pose.rotation.as_matrix(), pose.translation)
            if sensor in mounts and not np.allclose(mounts[sensor], mount, atol=1e-7, rtol=0):
                raise ValueError(f"{bag}: conflicting /tf_static for {sensor}")
            mounts[sensor] = mount
    if set(mounts) != set(FRAMES):
        raise ValueError(f"{bag}: incomplete kit-to-LiDAR /tf_static")
    return mounts


def _yaml_mounts(path):
    edges = load_calibration(path)
    return {s: transform(edges[KIT, frame].rotation.as_matrix(), edges[KIT, frame].translation)
            for s, frame in FRAMES.items()}


def _read_segment_clouds(bag, segments, cancel_check, *, include_channels=False):
    """Use the padded log-time index for recordings with bounded clock skew."""
    from mcap.reader import make_reader
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    chunks = [{s: [] for s in SENSORS} for _ in segments]
    ch_chunks = [{s: [] for s in SENSORS} for _ in segments]

    def collect(messages, indices):
        for _, channel, message in messages:
            check_cancel(cancel_check)
            scan = deserialize_message(message.data, PointCloud2)
            mid = stamp_ns(scan.header.stamp) + MIDPOINT_NS
            matching = [index for index in indices
                        if segments[index]["start_ns"] <= mid <= segments[index]["end_ns"]]
            if matching:
                sensor = TOPICS[channel.topic]
                if scan.header.frame_id != FRAMES[sensor]:
                    raise ValueError(f"{bag} {sensor}: unexpected frame {scan.header.frame_id}")
                ch_arr = None
                if include_channels:
                    parsed = read_xyz_and_channel(scan)
                    if parsed is not None:
                        points, ch_arr = parsed
                        finite = np.isfinite(points).all(axis=1)
                        points = points[finite]
                        ch_arr = ch_arr[finite]
                    else:
                        points = read_xyz(scan)
                else:
                    points = read_xyz(scan)
                for index in matching:
                    chunks[index][sensor].append(points)
                    if include_channels:
                        ch_chunks[index][sensor].append(ch_arr)

    for file in bag_files(bag) if segments else ():
        check_cancel(cancel_check)
        with file.open("rb") as stream:
            reader = make_reader(stream)
            summary = reader.get_summary()
            # The original scan uses file and record order, including ties or
            # out-of-order log timestamps. Keep that order within each segment.
            options = dict(topics=TOPICS, log_time_order=False)
            if summary is None or not summary.chunk_indexes:
                collect(reader.iter_messages(**options), range(len(segments)))
                continue
            for index, segment in enumerate(segments):
                check_cancel(cancel_check)
                # The index uses log_time; the inclusive midpoint filter above
                # still decides membership. MCAP's upper bound is exclusive.
                collect(reader.iter_messages(
                    **options, start_time=max(0, segment["start_ns"] - MCAP_TIME_PAD_NS),
                    end_time=segment["end_ns"] + MCAP_TIME_PAD_NS + 1), (index,))
    for clouds, ch_map in zip(chunks, ch_chunks):
        native = {s: np.concatenate(parts) for s, parts in clouds.items() if parts}
        clouds.clear()
        if include_channels:
            channels_out = {
                s: (np.concatenate(parts) if parts and all(p is not None for p in parts) else None)
                for s, parts in ch_map.items() if parts
            }
            ch_map.clear()
            yield native, channels_out
            del native, channels_out
        else:
            yield native
            del native


def evaluate_targets(bag, *, segments_path, lidar_extrinsics_yaml, output_dir, suggested=None, roi_overrides=None,
                     height_band_m=HEIGHT_BAND_M, enable_mod4_desawtooth=True,
                     artifacts_name=DEFAULT_ARTIFACTS_NAME, progress_cb=None, cancel_check=None):
    """Pipeline hook for all target_static stops, with a strict-JSON report."""
    start = perf_counter()
    timings = dict(read_clouds_s=0., evaluate_s=0., mod4_estimate_s=0.)
    notify = partial(checkpoint, progress_cb, cancel_check, "target_eval")
    notify(0., "Reading target static segments")
    seg_doc = json.loads(Path(segments_path).read_text(encoding="utf-8"))
    stops = seg_doc.get("target_static", [])
    start_static = seg_doc.get("start_static")
    output = writable_output(output_dir)
    report_path = output / "target_eval_report.json"
    rows = []
    artifacts = dict(target_eval_report=str(report_path), scenes={})
    mod4_info = None
    with output_lock(output):
        if stops:
            ids = [str(stop["id"]) for stop in stops]
            if (len(set(ids)) != len(ids) or
                    any(not name or name in (".", "..") or "/" in name or "\\" in name for name in ids)):
                raise ValueError("Target segment IDs must be unique directory names")
            bag = Path(bag)
            phase = perf_counter()
            mod4_info = estimate_mod4_bias_mcap(
                bag,
                start_static=start_static,
                artifacts_name=artifacts_name,
                cancel_check=cancel_check,
            )
            timings["mod4_estimate_s"] = perf_counter() - phase
            if mod4_info.get("artifact_path"):
                artifacts["channel_bias_mod4"] = mod4_info["artifact_path"]
            mounts = dict(tf_static=_read_factory_mounts(bag, cancel_check),
                          calibrated=_yaml_mounts(lidar_extrinsics_yaml))
            if suggested is not None:
                mounts["suggested"] = _yaml_mounts(suggested)
            artifact_overrides = load_roi_overrides(Path(segments_path).parent)
            output_overrides = load_roi_overrides(output)
            explicit_overrides = roi_overrides or {}
            notify(.05, "Reading stationary LiDAR scans")
            clouds = _read_segment_clouds(bag, stops, cancel_check, include_channels=True)
            for index, (stop, segment_id) in enumerate(zip(stops, ids)):
                phase = perf_counter()
                native, channels_native = next(clouds)
                timings["read_clouds_s"] += perf_counter() - phase
                phase = perf_counter()
                notify(.1 + .85 * index / len(stops), f"Evaluating target segment {segment_id}")
                override_store = None
                if segment_id in explicit_overrides or stop["id"] in explicit_overrides:
                    override = explicit_overrides.get(segment_id, explicit_overrides.get(stop["id"]))
                elif segment_id in output_overrides:
                    override, override_store = output_overrides[segment_id], "target_eval"
                else:
                    override = artifact_overrides.get(segment_id)
                    if override is not None:
                        override_store = "artifact_root"
                row = evaluate_segment_target(
                    native, mounts, segment_id=stop["id"], output_dir=output / "scenes" / segment_id,
                    roi_override=override, roi_override_store=override_store,
                    height_band_m=height_band_m,
                    channels_native=channels_native,
                    mod4_desawtooth=mod4_info,
                    enable_mod4_desawtooth=enable_mod4_desawtooth,
                    cancel_check=cancel_check)
                row.update(start_ns=stop["start_ns"], end_ns=stop["end_ns"])
                timings["evaluate_s"] += perf_counter() - phase
                del native, channels_native
                rows.append(row)
                artifacts["scenes"][segment_id] = row["artifacts"]

        counts = Counter(row["status"] for row in rows)
        status = _status(counts) if stops else "skipped"
        if status == "PASS" and counts["SKIPPED"]:
            status = "WARN"
        report = dict(status=status, segments=rows, summary=dict(segment_count=len(stops),
                      status_counts={key: counts[key] for key in STATUSES}, **target_coverage(rows)),
                      mod4_desawtooth=_mod4_metadata(mod4_info, enable_mod4_desawtooth),
                      artifacts=artifacts, timings=timings)
        if not stops:
            report["reason"] = "no_target_static_segments"
        notify(.98, "Publishing target evaluation report")
        timings["total_s"] = perf_counter() - start
        write_json(report_path, report)
    if progress_cb is not None:
        progress_cb("target_eval", 1., "Target evaluation report published")
    return report
