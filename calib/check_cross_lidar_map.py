"""Check cross-LiDAR alignment and refine six mount parameters on separate bags."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .align_relative_3d import apply_tf, deskew_points, extract_planar_patches, unpack_timed_pc2
from .calibrate_flat_ground import mat_to_pose, pose_to_mat
from .check_lidar_extrinsics import (
    BAGS, FRAMES, GROUND_MATCH_NS, KIT, MAX_CONDITION, MAX_GAP_NS, MIDPOINT_NS,
    MIN_MATCHES, OUT, ROOT, SENSORS, TOPICS, bag_messages, evaluate, fingerprint,
    interpolate_poses, inverse, load_cache, nearest_indices, transform,
)


MAP_RADIUS_NS = 4_000_000_000
SAMPLE_NS = 1_000_000_000
MAP_VOXEL_M = 0.14
MATCH_DISTANCE_M = 0.35
MATCH_NORMAL_COSINE = 0.91
GROUND_NORMAL_Z = 0.85
ROBUST_SCALES_M = (0.055, 0.025)
MAX_ITERATIONS = 160
ROTATION_TOLERANCE_RAD = 3e-5
TRANSLATION_TOLERANCE_M = 1e-4
CORRECTION_KEYS = ("delta_roll_deg", "delta_pitch_deg", "delta_yaw_deg",
                   "delta_x_cm", "delta_y_cm", "delta_z_cm")
OUTPUT = OUT / "cross_map"


def window_indices(times_ns, flags, center_ns):
    """Return quality-approved midpoints within the inclusive integer-ns window."""
    start = np.searchsorted(times_ns, center_ns - MAP_RADIUS_NS, side="left")
    stop = np.searchsorted(times_ns, center_ns + MAP_RADIUS_NS, side="right")
    return start + np.flatnonzero(flags[start:stop] == 0)


def scan_velocities(track):
    """Centered scanner-frame velocity, with a one-sided estimate beside rejected frames."""
    times = track["times_ns"]
    poses = track["poses"]
    good = track["flags"] == 0
    adjacent = good[:-1] & good[1:] & (np.diff(times) <= MAX_GAP_NS)
    ids = np.arange(len(times))
    lo = ids - np.r_[False, adjacent]
    hi = ids + np.r_[adjacent, False]
    use = np.flatnonzero(lo < hi)
    if not len(use):
        return {}
    dt = (times[hi[use]] - times[lo[use]]) * 1e-9
    before = inverse(poses[use]) @ poses[lo[use]]
    after = inverse(poses[use]) @ poses[hi[use]]
    omega = Rotation.from_matrix(after[:, :3, :3] @ before[:, :3, :3].transpose(0, 2, 1))
    velocity = (after[:, :3, 3] - before[:, :3, 3]) / dt[:, None]
    return dict(zip(use, zip(omega.as_rotvec() / dt[:, None], velocity)))


def select_scans(tracks, velocities):
    top = tracks["top"]
    times = top["times_ns"]
    selected = {"top": list(velocities["top"])}
    for sensor in SENSORS[1:]:
        source_times = tracks[sensor]["times_ns"]
        ids = np.asarray(list(velocities[sensor]), dtype=int)
        ids = ids[(source_times[ids] >= times[0]) & (source_times[ids] <= times[-1])]
        if not len(ids):
            raise ValueError(f"{sensor}: no qualified scans in the top trajectory time range")
        top_poses, lo, hi = interpolate_poses(times, top["poses"], source_times[ids])
        good = ((top["flags"][lo] == 0) & (top["flags"][hi] == 0) &
                (times[hi] - times[lo] <= MAX_GAP_NS))
        ids, top_poses = ids[good], top_poses[good]
        if not len(ids):
            raise ValueError(f"{sensor}: no qualified top interpolation support")
        _, first = np.unique((source_times[ids] - source_times[0]) // SAMPLE_NS, return_index=True)
        selected[sensor] = dict(zip(ids[first], top_poses[first]))
    return selected


def read_scans(bag, tracks, selected, velocities):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    expected = {
        sensor: {int(tracks[sensor]["times_ns"][index]): index for index in selected[sensor]}
        for sensor in SENSORS
    }
    clouds = {sensor: {} for sensor in SENSORS}
    for topic, raw in bag_messages(bag, list(TOPICS)):
        sensor = TOPICS[topic]
        msg = deserialize_message(raw, PointCloud2)
        stamp = msg.header.stamp
        time = stamp.sec * 1_000_000_000 + stamp.nanosec + MIDPOINT_NS
        index = expected[sensor].get(time)
        if index is None:
            continue
        if msg.header.frame_id != FRAMES[sensor]:
            raise ValueError(f"{bag.name} {sensor}: unexpected frame {msg.header.frame_id}")
        try:
            points, offsets = unpack_timed_pc2(msg, 22 if sensor == "top" else 18)
        except ValueError:
            continue
        expected[sensor].pop(time)
        keep = np.einsum("ij,ij->i", points, points) >= 0.25**2
        points = deskew_points(points[keep], offsets[keep], *velocities[sensor][index])
        patches, normals = extract_planar_patches(points)
        if sensor == "top":
            pose = tracks[sensor]["poses"][index]
            patches, normals = apply_tf(patches, pose), normals @ pose[:3, :3].T
        clouds[sensor][index] = patches, normals
    if any(expected.values()):
        raise ValueError(f"{bag.name}: selected timestamps missing in MCAP")
    return clouds


@dataclass
class LocalFrame:
    """Source patches in scanner coordinates and reference patches in kit axes."""
    source: np.ndarray
    source_normals: np.ndarray
    reference: np.ndarray
    reference_normals: np.ndarray

    def __post_init__(self):
        self.tree = cKDTree(self.reference)

    def match(self, mount):
        rotation, translation = mount[:3, :3], mount[:3, 3]
        rotated = self.source @ rotation.T
        points = rotated + translation
        distance, indices = self.tree.query(points, distance_upper_bound=MATCH_DISTANCE_M)
        ids = np.flatnonzero(np.isfinite(distance))
        normals = self.reference_normals[indices[ids]]
        cosine = np.einsum("ij,ij->i", self.source_normals[ids] @ rotation.T, normals)
        keep = np.abs(cosine) > MATCH_NORMAL_COSINE
        ids, normals = ids[keep], normals[keep]
        residual = np.einsum("ij,ij->i", points[ids] - self.reference[indices[ids]], normals)
        # Rotation increments act on scanner points around the mount translation.
        jacobian = np.column_stack((np.cross(rotated[ids], normals), normals))
        return ids, residual, normals, jacobian


def prepare(bag, tracks, top_mount):
    velocities = {sensor: scan_velocities(track) for sensor, track in tracks.items()}
    selected = select_scans(tracks, velocities)
    print(bag.name, "reading MCAP and independently deskewing", flush=True)
    clouds = read_scans(bag, tracks, selected, velocities)
    top_times = tracks["top"]["times_ns"]
    top_flags = tracks["top"]["flags"]
    frames, sampling = {}, {}
    for sensor in SENSORS[1:]:
        times = tracks[sensor]["times_ns"]
        frames[sensor], map_scans = [], []
        for index, top_pose in selected[sensor].items():
            neighbors = window_indices(top_times, top_flags, times[index])
            neighbors = sorted((i for i in neighbors if i in clouds["top"]),
                               key=lambda i: abs(top_times[i] - times[index]))
            if not neighbors:
                raise ValueError(f"{bag.name} {sensor}: empty top neighborhood")
            patches, normals = zip(*(clouds["top"][i] for i in neighbors))
            points = np.concatenate(patches)
            cells = np.floor(points / MAP_VOXEL_M).astype(np.int64)
            cells -= cells.min(axis=0)
            keys = np.ravel_multi_index(cells.T, cells.max(axis=0) + 1)
            # Retain the closest-in-time patch in each occupied voxel.
            _, unique = np.unique(keys, return_index=True)
            reference_mount = top_mount @ inverse(top_pose)
            frames[sensor].append(LocalFrame(
                *clouds[sensor][index], apply_tf(points[unique], reference_mount),
                np.concatenate(normals)[unique] @ reference_mount[:3, :3].T))
            map_scans.append(len(neighbors))
        offsets = (times[list(selected[sensor])] - times[0]) * 1e-9
        sampling[sensor] = dict(scans=len(offsets), first_offset_s=float(offsets[0]),
                                last_offset_s=float(offsets[-1]),
                                track_duration_s=float((times[-1] - times[0]) * 1e-9),
                                max_sample_gap_s=float(np.diff(offsets).max(initial=0)),
                                top_scans_per_map_min=min(map_scans),
                                top_scans_per_map_max=max(map_scans))
        print(bag.name, sensor, sampling[sensor], flush=True)
    return frames, sampling


def residual_stats(residual, normal_z):
    ground = np.abs(normal_z) > GROUND_NORMAL_Z

    def stats(values):
        return dict(count=len(values),
                    median_abs_mm=float(np.median(np.abs(values)) * 1000) if len(values) else None,
                    rms_mm=float(np.sqrt(np.mean(values**2)) * 1000) if len(values) else None)

    return dict(overall=stats(residual), ground=stats(residual[ground]),
                structure=stats(residual[~ground]))


def weighted_system(residual, jacobian, scale):
    weight = 1 / (1 + (residual / scale)**2)
    weighted = jacobian * weight[:, None]
    return weighted.T @ weighted, weighted.T @ (weight * residual)


def observability(hessian, count):
    eigenvalues = np.linalg.eigvalsh(hessian)
    maximum = eigenvalues[-1]
    rank = int(np.count_nonzero(eigenvalues > maximum * 1e-10))
    condition = float(maximum / eigenvalues[0]) if rank == 6 else None
    return dict(rank=rank, condition_number=condition, eigenvalues=eigenvalues.tolist(),
                min_eigenvalue=float(eigenvalues[0]),
                min_eigenvalue_per_match=float(eigenvalues[0] / count) if count else None,
                delta_z_conditional_information=float(1 / np.linalg.inv(hessian)[5, 5])
                if rank == 6 else None,
                all_six_well_conditioned=(count >= MIN_MATCHES and rank == 6
                                          and condition <= MAX_CONDITION))


def refine(frames, initial):
    mount = initial.copy()
    converged = False

    def system(scale):
        matches = [frame.match(mount) for frame in frames]
        residual = np.concatenate([item[1] for item in matches])
        jacobian = np.concatenate([item[3] for item in matches])
        hessian, gradient = weighted_system(residual, jacobian, scale)
        info = observability(hessian, len(residual))
        if not info["all_six_well_conditioned"]:
            raise ValueError(f"Cross-LiDAR refinement is underconstrained: {info}")
        return hessian, gradient, info, matches

    for iteration in range(1, MAX_ITERATIONS + 1):
        scale = ROBUST_SCALES_M[0] if iteration == 1 else ROBUST_SCALES_M[1]
        hessian, gradient, _, _ = system(scale)
        update = -np.linalg.solve(hessian, gradient)
        rotation = Rotation.from_rotvec(update[:3]).as_matrix() @ mount[:3, :3]
        mount = transform(rotation, mount[:3, 3] + update[3:])
        rotation_step = float(np.linalg.norm(update[:3]))
        translation_step = float(np.linalg.norm(update[3:]))
        if rotation_step < ROTATION_TOLERANCE_RAD and translation_step < TRANSLATION_TOLERANCE_M:
            converged = True
            break

    _, _, info, matches = system(ROBUST_SCALES_M[-1])
    scores = residual_stats(np.concatenate([item[1] for item in matches]),
                            np.concatenate([item[2][:, 2] for item in matches]))
    return mount, dict(iterations=iteration, converged=converged, information=info,
                       last_rotation_step_rad=rotation_step, last_translation_step_m=translation_step,
                       training_point_to_plane=scores)


def score(frames, mounts):
    """Score all mounts on the same source observations with per-mount correspondences."""
    samples = {label: [] for label in mounts}
    counts = dict.fromkeys(mounts, 0)
    source_count = sum(len(frame.source) for frame in frames)
    for frame in frames:
        matches = {label: frame.match(mount) for label, mount in mounts.items()}
        shared = np.ones(len(frame.source), dtype=bool)
        for label, (ids, *_) in matches.items():
            valid = np.zeros(len(frame.source), dtype=bool)
            valid[ids] = True
            counts[label] += len(ids)
            shared &= valid
        for label, (ids, residual, normals, jacobian) in matches.items():
            use = shared[ids]
            samples[label].append((residual[use], normals[use, 2], jacobian[use]))
    result = {}
    for label, batch in samples.items():
        residual, normal_z, jacobian = (np.concatenate(parts) for parts in zip(*batch))
        hessian, _ = weighted_system(residual, jacobian, ROBUST_SCALES_M[-1])
        result[label] = dict(residuals=residual_stats(residual, normal_z),
                             information=observability(hessian, len(residual)),
                             source_patches=source_count, matched_before_intersection=counts[label],
                             shared_source_fraction=len(residual) / source_count)
    return result


def corrections(mount, prior):
    angle = Rotation.from_matrix(mount[:3, :3] @ prior[:3, :3].T).as_euler("xyz", degrees=True)
    return dict(zip(CORRECTION_KEYS, np.r_[angle, 100 * (mount[:3, 3] - prior[:3, 3])].tolist()))


def paired_ground_correction(tracks, suggested, sensor):
    top, other = tracks["top"], tracks[sensor]
    top_times, sensor_times = top["ground_times_ns"], other["ground_times_ns"]
    if not len(top_times) or not len(sensor_times):
        return dict(count=0, delta_z_cm=None)
    nearest = nearest_indices(sensor_times, top_times)
    use = np.abs(top_times - sensor_times[nearest]) <= GROUND_MATCH_NS
    p = top["planes"][use] @ inverse(suggested["top"])
    q = other["planes"][nearest[use]] @ inverse(suggested[sensor])
    diff = 100 * (q[:, 3] / q[:, 2] - p[:, 3] / p[:, 2])
    return dict(count=len(diff), delta_z_cm=float(np.median(diff)) if len(diff) else None)


def compare_diagnostics(tracks, suggested, prior_report, sensor, point_cloud):
    hand_eye = prior_report["diagnostics"][sensor]["corrections"] or {}
    ground = paired_ground_correction(tracks, suggested, sensor)
    prior_ground = prior_report["ground"]["suggested"]["sensors"]
    ground["reported_unpaired_p50_difference_cm"] = (
        prior_ground["top"]["height_cm"]["p50"] - prior_ground[sensor]["height_cm"]["p50"])
    comparison = {}
    for key, value in point_cloud.items():
        reference = ground["delta_z_cm"] if key == "delta_z_cm" else hand_eye.get(key)
        comparison[key] = dict(cross_map=value,
                               reference_method="paired_ground" if key == "delta_z_cm" else "hand_eye",
                               reference=reference,
                               cross_map_minus_reference=value - reference if reference is not None else None)
    return dict(by_parameter=comparison, ground=ground)


def main():
    prior = yaml.safe_load((ROOT / "data/suggested_extrinsics.yaml").read_text())[KIT]
    suggested = {s: pose_to_mat(prior[FRAMES[s]]) for s in SENSORS}
    baseline = json.loads((OUT / "report.json").read_text())["bags"]
    prepared, trained, report_bags = {}, {}, {}
    for name in BAGS:
        bag = ROOT / "data" / f"base2sensorkit_20261214_{name}"
        key = fingerprint(bag)
        tracks = {s: load_cache(OUT / name / f"{s}.npz", key) for s in SENSORS}
        original = load_cache(OUT / name / "tf_static.npz", key)
        if any(track is None for track in tracks.values()) or original is None:
            raise ValueError(f"{bag.name}: missing or stale LiDAR/TF cache")
        frames, sampling = prepare(bag, tracks, suggested["top"])
        prepared[name] = tracks, original, frames
        mounts, fits, comparison = {"top": suggested["top"]}, {}, {}
        for sensor in SENSORS[1:]:
            mounts[sensor], fits[sensor] = refine(frames[sensor], suggested[sensor])
            correction = corrections(mounts[sensor], suggested[sensor])
            comparison[sensor] = compare_diagnostics(tracks, suggested, baseline[name], sensor, correction)
            print(name, sensor, correction, fits[sensor]["converged"], flush=True)
        trained[name] = mounts
        report_bags[name] = dict(sampling=sampling, training=fits, diagnostic_comparison=comparison)

    # Candidates and solver settings are frozen before any held-out scoring.
    for name, train in (BAGS, BAGS[::-1]):
        tracks, original, frames = prepared.pop(name)
        mounts_by_label = dict(tf_static=original, suggested=suggested, held_out=trained[train])
        holdout = report_bags[name]
        holdout["refined_on"] = train
        holdout["point_to_plane"] = {
            sensor: score(frames[sensor], {
                label: suggested["top"] @ inverse(mounts["top"]) @ mounts[sensor]
                for label, mounts in mounts_by_label.items()})
            for sensor in SENSORS[1:]}
        metrics = evaluate(tracks, mounts_by_label)
        holdout["motion_pairs"], holdout["ground"] = metrics["pairs"], metrics["ground"]

    differences = {}
    for sensor in SENSORS[1:]:
        first, second = [corrections(trained[name][sensor], suggested[sensor]) for name in BAGS]
        differences[sensor] = {key: abs(first[key] - second[key]) for key in CORRECTION_KEYS}
    report = dict(
        bags=report_bags, frame=KIT,
        correction_definition="R_new = Rotation.from_euler('xyz', [delta_roll, delta_pitch, delta_yaw]) "
                              "@ R_suggested; t_new = t_suggested + [delta_x, delta_y, delta_z] in kit "
                              "axes. Top suggested mount fixed. Angles in degrees and translations in cm.",
        relative_mount="T_top_from_sensor = inv(T_kit_from_top) @ T_kit_from_sensor",
        ground_reference="Signed top minus Airy height in suggested kit coordinates, median of nearest "
                         "time-matched native planes (within 40 ms), equivalent to additive kit delta_z "
                         "at fixed prior rotation. Unpaired per-sensor p50 difference from the prior "
                         "report is also included.",
        point_to_plane_definition="Absolute residual median and unweighted RMS on shared source "
                                  "patches with separately queried matches for each mount. Ground "
                                  "classification uses each matched top normal in local suggested kit axes.",
        independent_deskew="Each scanner uses its own cached midpoint motion, centered when both "
                           "adjacent intervals pass quality, one-sided otherwise.",
        validation="Each bag fits independently from suggested mounts using only its own scans and "
                   "tracks. Held-out scoring only evaluates the other bag's frozen fit.",
        settings=dict(midpoint_offset_ms=MIDPOINT_NS * 1e-6, time_radius_s=MAP_RADIUS_NS * 1e-9,
                      sample_bin_s=SAMPLE_NS * 1e-9, map_voxel_m=MAP_VOXEL_M,
                      match_distance_m=MATCH_DISTANCE_M, match_normal_cosine=MATCH_NORMAL_COSINE,
                      ground_normal_z_strict_min=GROUND_NORMAL_Z, robust_weight_power=2,
                      robust_scales_m=ROBUST_SCALES_M, max_iterations=MAX_ITERATIONS,
                      rotation_tolerance_rad=ROTATION_TOLERANCE_RAD,
                      translation_tolerance_m=TRANSLATION_TOLERANCE_M,
                      min_matches=MIN_MATCHES, max_information_condition=MAX_CONDITION),
        information_definition="H = sum(w^2 J^T J), w = 1/(1+(r/scale)^2), final scale 0.025 m. "
                               "Columns are local kit-axis rotation in rad then additive kit translation "
                               "in m, with a 1 m characteristic length. Delta-z conditional information "
                               "is 1/(H^-1)[z,z].",
        cross_bag_absolute_correction_difference=differences,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, mounts in trained.items():
        path = OUTPUT / f"refined_{name}.yaml"
        path.write_text(f"# Offline reference fitted only on {name}. Angles in radians.\n"
                        + yaml.safe_dump({KIT: {FRAMES[s]: mat_to_pose(mounts[s]) for s in SENSORS}},
                                         sort_keys=False))
    path = OUTPUT / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
