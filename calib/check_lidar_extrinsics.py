"""Compare four independent point-cloud odometries with two LiDAR extrinsic sets."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .align_relative_3d import apply_tf, deskew_points, extract_planar_patches, unpack_timed_pc2
from .calibrate_flat_ground import FRAMES, TOPICS, fit_ground_plane, pose_to_mat


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/lidar_extrinsics"
BAGS = ("152645", "151234")
SENSORS = ("top", "front", "left", "right")
KIT = "sensor_kit_base_link"
CACHE_VERSION = 2
MIDPOINT_NS = 50_000_000
WINDOW_NS = 1_000_000_000
MAX_GAP_NS = 150_000_000
MIN_SPEED = 0.12
TURN_DEG_S = 5.0
GROUND_MATCH_NS = 40_000_000
ITERATIONS = 20
MIN_MATCHES = 250
MIN_MATCH_FRACTION = 0.18
MAX_MEDIAN_M = 0.020
MAX_CONDITION = 1e5

# Each frame can fail more than one gate. The first scan only anchors the map.
BOOTSTRAP, GAP, SUPPORT, RESIDUAL, DEGENERATE, UNCONVERGED, IMPLAUSIBLE = (1 << i for i in range(7))
FAILURES = dict(bootstrap=BOOTSTRAP, gap=GAP, insufficient_support=SUPPORT,
                high_residual=RESIDUAL, degenerate=DEGENERATE,
                unconverged=UNCONVERGED, implausible_motion=IMPLAUSIBLE)


def transform(rotation, translation):
    pose = np.zeros(rotation.shape[:-2] + (4, 4))
    pose[..., :3, :3] = rotation
    pose[..., :3, 3] = translation
    pose[..., 3, 3] = 1
    return pose


def inverse(pose):
    rotation = np.swapaxes(pose[..., :3, :3], -1, -2)
    return transform(rotation, -(rotation @ pose[..., :3, 3, None])[..., 0])


def bag_files(bag):
    metadata = yaml.safe_load((bag / "metadata.yaml").read_text())
    return [bag / name for name in metadata["rosbag2_bagfile_information"]["relative_file_paths"]]


def bag_messages(bag, topics):
    from mcap.reader import make_reader

    for file in bag_files(bag):
        with file.open("rb") as stream:
            for _, channel, message in make_reader(stream).iter_messages(
                    topics=topics, log_time_order=False):
                yield channel.topic, message.data


def fingerprint(bag):
    sources = []
    for file in [bag / "metadata.yaml", *bag_files(bag)]:
        stat = file.stat()
        sources.append([file.name, stat.st_size, stat.st_mtime_ns])
    return json.dumps([CACHE_VERSION, str(bag.resolve()), sources])


def save_cache(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez(stream, **fields)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_cache(path, key):
    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved["key"].item() == key:
                return {name: saved[name] for name in saved.files if name != "key"}
    except (OSError, ValueError, KeyError):
        pass
    return None


def correspondences(tree, reference, current, pose):
    ref_points, ref_normals = reference
    points, normals = current
    points = apply_tf(points, pose)
    distances, indices = tree.query(points)
    target_normals = ref_normals[indices]
    cosine = np.einsum("ij,ij->i", normals @ pose[:3, :3].T, target_normals)
    keep = (distances < 0.35) & (np.abs(cosine) > 0.91)
    p, n = points[keep], target_normals[keep]
    residual = np.einsum("ij,ij->i", p - ref_points[indices[keep]], n)
    return residual, np.column_stack((np.cross(p, n), n))


def information(residual, jacobian, scale):
    # Multiplying both sides of least squares by w gives an information weight w².
    w = 1 / (1 + (residual / scale) ** 2)
    weighted = jacobian * w[:, None]
    hessian = weighted.T @ weighted
    spectrum = np.linalg.eigvalsh(hessian)
    condition = spectrum[-1] / spectrum[0] if spectrum[0] > 0 else np.inf
    return hessian, weighted.T @ (w * residual), condition


def registration(reference, current, initial):
    tree = cKDTree(reference[0])
    pose = initial
    converged = False
    minimum = max(MIN_MATCHES, MIN_MATCH_FRACTION * len(current[0]))
    for iteration in range(1, ITERATIONS + 1):
        residual, jacobian = correspondences(tree, reference, current, pose)
        if len(residual) < minimum:
            break
        hessian, gradient, condition = information(
            residual, jacobian, 0.055 if iteration == 1 else 0.025)
        if condition > MAX_CONDITION:
            break
        update = -np.linalg.solve(hessian, gradient)
        pose = transform(Rotation.from_rotvec(update[:3]).as_matrix(), update[3:]) @ pose
        if np.linalg.norm(update[:3]) < 3e-5 and np.linalg.norm(update[3:]) < 1e-4:
            converged = True
            break

    # Score correspondences at the returned pose, using the final robust scale.
    residual, jacobian = correspondences(tree, reference, current, pose)
    count = len(residual)
    median = float(np.median(np.abs(residual))) if count else np.inf
    condition = information(residual, jacobian, 0.025)[2]
    flags = (
        (SUPPORT if count < minimum else 0)
        | (RESIDUAL if median > MAX_MEDIAN_M else 0)
        | (DEGENERATE if condition > MAX_CONDITION else 0)
        | (UNCONVERGED if not converged else 0)
    )
    return pose, (count, median, condition, iteration, converged), flags


def native_ground(points, sensor):
    """Fit a ground plane in scanner coordinates using a coarse hardware height band."""
    top = sensor == "top"
    axes = [0, 1, 2] if top else [1, 2, 0]
    height = {"top": -1.83, "front": -0.75, "left": -0.32, "right": -0.34}[sensor]
    limits = (2.2, 7.0) if top else (0.55, 3.5)
    plane = fit_ground_plane(points[:, axes], *limits, height - 0.23, height + 0.23)
    if plane is None:
        return None
    z, ax, ay, median_cm, count = plane
    if count < 300 or median_cm > 0.9 or np.hypot(ax, ay) > 0.15:
        return None
    coeff = np.empty(4)
    coeff[axes] = [-ax, -ay, 1]
    coeff[3] = -z
    return coeff / np.linalg.norm(coeff[:3])


def check_skipped_scans(bag, sensor, counts, total, *, min_valid=0):
    """Check a single sensor before publishing its track or motion cache."""
    skipped = sum(counts.values())
    valid = total - skipped
    if not skipped and valid >= min_valid:
        return
    details = (f"skipped={skipped}/{total} zero_stamp={counts['zero_stamp']} "
               f"non_increasing={counts['non_increasing']} bad_points={counts['bad_points']}")
    if valid < min_valid:
        raise ValueError(f"{bag.name} {sensor}: insufficient scans ({valid} < {min_valid}), {details}")
    if skipped > 5 and skipped / total > 0.10:
        raise ValueError(f"{bag.name} {sensor}: too many skipped scans, {details}")
    print(f"WARNING {bag.name} {sensor}: {details}", flush=True)


def lidar_odometry(bag, sensor, cache, key):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    topic = next(name for name, scanner in TOPICS.items() if scanner == sensor)
    max_range = 22 if sensor == "top" else 18
    times, poses, quality, flags, ground_times, planes = [], [], [], [], [], []
    local = []
    pose = np.eye(4)
    omega, velocity = np.zeros((2, 3))
    skipped = Counter()
    restart = False
    for _, raw in bag_messages(bag, [topic]):
        msg = deserialize_message(raw, PointCloud2)
        if msg.header.frame_id != FRAMES[sensor]:
            raise ValueError(f"{bag.name} {sensor}: unexpected frame {msg.header.frame_id}")
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            skipped["zero_stamp"] += 1
            restart = True
            continue
        time = stamp.sec * 1_000_000_000 + stamp.nanosec + MIDPOINT_NS
        gap = time - times[-1] if times else 0
        if times and gap <= 0:
            skipped["non_increasing"] += 1
            restart = True
            continue
        try:
            points, offsets = unpack_timed_pc2(msg, max_range)
        except ValueError:
            skipped["bad_points"] += 1
            restart = True
            continue
        dt = gap * 1e-9
        flag = BOOTSTRAP if not times else GAP if restart or gap > MAX_GAP_NS else 0
        restart = False
        if flag:
            local.clear()
            omega, velocity = np.zeros((2, 3))
        in_range = np.einsum("ij,ij->i", points, points) >= 0.25**2
        points, offsets = points[in_range], offsets[in_range]
        scan = deskew_points(points, offsets, omega, velocity)
        try:
            current = extract_planar_patches(scan)
        except ValueError:
            current = (np.empty((0, 3)), np.empty((0, 3)))
        metrics = (0, np.inf, np.inf, 0, False)
        if len(current[0]) < MIN_MATCHES:
            flag |= SUPPORT
        if not flag and not local:
            flag = BOOTSTRAP
        if not flag:
            guess = transform(Rotation.from_rotvec(omega * dt).as_matrix(), velocity * dt)
            relative = [(inverse(pose) @ old_pose, cloud) for old_pose, cloud in local]
            reference = (np.vstack([apply_tf(p, m) for m, (p, _) in relative]),
                         np.vstack([n @ m[:3, :3].T for m, (_, n) in relative]))
            delta, metrics, flag = registration(reference, current, guess)
            new_omega = Rotation.from_matrix(delta[:3, :3]).as_rotvec() / dt
            new_velocity = delta[:3, 3] / dt
            if np.linalg.norm(new_velocity) > 3 or np.linalg.norm(new_omega) > 2:
                flag |= IMPLAUSIBLE
            pose = pose @ (guess if flag else delta)
            if not flag:
                omega, velocity = new_omega, new_velocity
        if flag:
            # Restart the local map at this scan. No valid window may cross the restart.
            local.clear()
            omega, velocity = np.zeros((2, 3))
        if len(current[0]) >= MIN_MATCHES:
            local = local[-2:] + [(pose, current)]

        if flag in (0, BOOTSTRAP):
            plane = native_ground(scan, sensor)
            if plane is not None:
                ground_times.append(time)
                planes.append(plane)
        times.append(time)
        poses.append(pose)
        quality.append((len(points), len(current[0]), *metrics))
        flags.append(flag)
        if len(times) % 200 == 0:
            print(bag.name, sensor, len(times), "scans", flush=True)

    check_skipped_scans(bag, sensor, skipped, len(times) + sum(skipped.values()), min_valid=15)
    save_cache(cache, key=key, times_ns=times, poses=poses, quality=quality,
               flags=flags, ground_times_ns=np.asarray(ground_times, dtype=np.int64),
               planes=np.asarray(planes).reshape(-1, 4))
    print(bag.name, sensor, f"{np.count_nonzero(np.asarray(flags) == 0)}/{len(times)} accepted",
          flush=True)


def interpolate_poses(times, poses, queries):
    """Interpolate T(t) = T0 exp(alpha log(inv(T0) T1)) and return scan brackets."""
    if queries.min() < times[0] or queries.max() > times[-1]:
        raise ValueError("SE(3) interpolation would extrapolate")
    hi = np.searchsorted(times, queries)
    lo = np.maximum(hi - 1, 0)
    lo = np.where(times[hi] == queries, hi, lo)
    alpha = (queries - times[lo]) / np.maximum(times[hi] - times[lo], 1)
    delta = inverse(poses[lo]) @ poses[hi]
    omega = Rotation.from_matrix(delta[:, :3, :3]).as_rotvec()
    theta = np.linalg.norm(omega, axis=1)
    # Invert the SO(3) left Jacobian to recover the translation of log(delta).
    coefficient = np.full_like(theta, 1 / 12)
    use = theta > 1e-4
    half = theta[use] / 2
    coefficient[use] = (1 - half / np.tan(half)) / theta[use]**2
    p = delta[:, :3, 3]
    cross = np.cross(omega, p)
    tangent = p - 0.5 * cross + coefficient[:, None] * np.cross(omega, cross)

    omega *= alpha[:, None]
    tangent *= alpha[:, None]
    theta *= alpha
    # Apply the left Jacobian at alpha*omega (including its zero-angle limit).
    a = 0.5 * np.sinc(theta / (2 * np.pi))**2
    b = 1 / 6 - theta**2 / 120
    use = theta > 1e-3
    b[use] = (theta[use] - np.sin(theta[use])) / theta[use]**3
    cross = np.cross(omega, tangent)
    p = tangent + a[:, None] * cross + b[:, None] * np.cross(omega, cross)
    return poses[lo] @ transform(Rotation.from_rotvec(omega).as_matrix(), p), lo, hi


def lidar_windows(track, starts):
    times = track["times_ns"]
    first, lo, _ = interpolate_poses(times, track["poses"], starts)
    last, _, hi = interpolate_poses(times, track["poses"], starts + WINDOW_NS)
    bad = np.r_[0, np.cumsum(track["flags"] != 0)]
    good = bad[hi + 1] == bad[lo]
    delta = inverse(first) @ last
    duration = WINDOW_NS * 1e-9
    speed = np.linalg.norm(delta[:, :3, 3], axis=1) / duration
    angular_speed = np.rad2deg(Rotation.from_matrix(delta[:, :3, :3]).magnitude()) / duration
    motion = (speed >= MIN_SPEED) | (angular_speed >= TURN_DEG_S)
    return delta, good, motion


def pair_windows(one, other):
    a, good_a, moving_a = one
    b, good_b, moving_b = other
    quality = good_a & good_b
    moving = moving_a & moving_b
    use = quality & moving
    counts = dict(total=len(use), failed_quality=int((~quality).sum()),
                  failed_motion_after_quality=int((quality & ~moving).sum()),
                  accepted=int(use.sum()))
    return a[use], b[use], counts


def conjugate(motion, mount):
    return mount @ motion @ inverse(mount)


def differences(a, b):
    rotation = a[..., :3, :3] @ np.swapaxes(b[..., :3, :3], -1, -2)
    return rotation, a[..., :3, 3] - b[..., :3, 3]


def motion_metrics(a, b):
    keys = ("angle_deg", "roll_deg", "pitch_deg", "yaw_deg", "translation_3d_cm",
            "translation_xy_cm", "translation_z_cm")
    if not len(a):
        return dict(count=0, rms=dict.fromkeys(keys))
    rotation, translation = differences(a, b)
    error = Rotation.from_matrix(rotation)
    samples = np.column_stack((
        np.rad2deg(error.magnitude()), error.as_euler("xyz", degrees=True),
        100 * np.linalg.norm(translation, axis=1),
        100 * np.linalg.norm(translation[:, :2], axis=1), 100 * translation[:, 2],
    ))
    return dict(count=len(a), rms=dict(zip(keys, np.sqrt(np.mean(samples**2, axis=0)).tolist())))


def diagnose(reference, sensor_motion, mount):
    """Estimate kit-axis rotation and additive kit-frame XY mount displacement."""
    report = dict(count=len(reference), delta_z_cm=None,
                  delta_z_status="unobservable under planar motion; fixed at zero",
                  corrections=None, condition_number=None)
    if len(reference) < 5:
        return dict(report, status="insufficient_windows")

    def residual(x):
        rotation = Rotation.from_euler("xyz", x[:3]).as_matrix() @ mount[:3, :3]
        corrected = transform(rotation, mount[:3, 3] + np.r_[x[3:], 0.0])
        rotation_diff, translation = differences(reference, conjugate(sensor_motion, corrected))
        # Use a 1 m characteristic lever arm to put angle and translation on the same scale.
        return np.column_stack((Rotation.from_matrix(rotation_diff).as_rotvec(), translation)).ravel()

    fit = least_squares(residual, np.zeros(5), loss="soft_l1", f_scale=0.01)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-6))
    condition = float((singular[0] / singular[-1])**2) if rank == 5 else None
    correction = np.r_[np.rad2deg(fit.x[:3]), fit.x[3:] * 100].tolist()
    return dict(report, status="ok" if fit.success and rank == 5 else
                "rank_deficient" if rank < 5 else "solver_failed", rank=rank,
                information_eigenvalues=(singular**2).tolist(), condition_number=condition,
                corrections=dict(zip(("delta_roll_deg", "delta_pitch_deg", "delta_yaw_deg",
                                      "delta_x_cm", "delta_y_cm"), correction))
                if fit.success and rank == 5 else None,
                residual_rms_before=float(np.sqrt(np.mean(residual(np.zeros(5))**2))),
                residual_rms_after=float(np.sqrt(np.mean(fit.fun**2))))


def percentiles(values):
    values = values[np.isfinite(values)]
    return dict(zip(("p50", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist())) \
        if len(values) else dict.fromkeys(("p50", "p95", "max"))


def track_metrics(track):
    points, patches, matches, residual, condition, iterations, converged = track["quality"].T
    flags = track["flags"]
    return dict(frames=len(flags), accepted=int(np.count_nonzero(flags == 0)),
                accepted_fraction=float(np.mean(flags == 0)),
                registration_attempts=int(np.count_nonzero(iterations)),
                converged=int(converged.sum()),
                rejections={name: int(np.count_nonzero(flags & bit)) for name, bit in FAILURES.items()},
                raw_filtered_points=percentiles(points), planar_points=percentiles(patches),
                correspondences=percentiles(matches[iterations > 0]),
                median_residual_mm=percentiles(residual * 1000),
                information_condition=percentiles(condition),
                infinite_information_condition=int(np.count_nonzero((iterations > 0) & ~np.isfinite(condition))))


def nearest_indices(times, queries):
    right = np.clip(np.searchsorted(times, queries), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(times[left] - queries) < abs(times[right] - queries), left, right)


def ground_metrics(tracks, mounts, *, match_ns=GROUND_MATCH_NS):
    """Transform independently fitted planes and compare contemporaneous observations."""
    observations = {}
    for sensor in SENSORS:
        track = tracks[sensor]
        planes = track["planes"] @ inverse(mounts[sensor])
        normal = planes[:, :3]
        orient = np.where(normal[:, 2] < 0, -1, 1)
        normal = normal * orient[:, None]
        height = -100 * planes[:, 3] * orient / normal[:, 2]
        observations[sensor] = (track["ground_times_ns"], normal, height)

    per_sensor = {}
    for sensor, (times, normal, height) in observations.items():
        tilt = np.rad2deg(np.arctan2(np.linalg.norm(normal[:, :2], axis=1), normal[:, 2]))
        per_sensor[sensor] = dict(samples=len(times), height_cm=percentiles(height),
                                  tilt_deg=percentiles(tilt),
                                  median_normal=np.median(normal, axis=0).tolist() if len(times) else None)
    def normal_angle(a, b):
        return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1),
                                    np.einsum("ij,ij->i", a, b)))

    pairs = {}
    for a, b in combinations(SENSORS, 2):
        ta, na, za = observations[a]
        tb, nb, zb = observations[b]
        if len(tb):
            j = nearest_indices(tb, ta)
            use = abs(ta - tb[j]) <= match_ns
            j = j[use]
        else:
            use, j = np.zeros(len(ta), dtype=bool), np.empty(0, dtype=int)
        angle = normal_angle(na[use], nb[j])
        pairs[f"{a}-{b}"] = dict(
            count=len(j), height_diff_rms_cm=float(np.sqrt(np.mean((za[use] - zb[j])**2))) if len(j) else None,
            normal_angle_rms_deg=float(np.sqrt(np.mean(angle**2))) if len(j) else None)
    heights = [value["height_cm"]["p50"] for value in per_sensor.values()]
    common = dict(count=0, height_span_rms_cm=None, max_normal_angle_rms_deg=None)
    if all(len(obs[0]) for obs in observations.values()):
        top_times = observations["top"][0]
        indices = {s: nearest_indices(obs[0], top_times) for s, obs in observations.items()}
        stamps = np.column_stack([observations[s][0][idx] for s, idx in indices.items()])
        use = np.ptp(stamps, axis=1) <= match_ns
        if use.any():
            rows = {s: idx[use] for s, idx in indices.items()}
            span = np.ptp(np.column_stack([observations[s][2][idx] for s, idx in rows.items()]), axis=1)
            angles = [normal_angle(observations[a][1][rows[a]], observations[b][1][rows[b]])
                      for a, b in combinations(SENSORS, 2)]
            common = dict(count=int(use.sum()), height_span_rms_cm=float(np.sqrt(np.mean(span**2))),
                          max_normal_angle_rms_deg=float(np.sqrt(np.mean(np.max(angles, axis=0)**2))))
    return dict(sensors=per_sensor, pairs=pairs, all_four_common=common,
                median_height_span_cm=float(np.ptp(heights)) if None not in heights else None)


def static_mounts(bag, cache, key):
    saved = load_cache(cache, key)
    if saved is not None:
        return saved
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage

    mounts = {}
    by_frame = {frame: sensor for sensor, frame in FRAMES.items()}
    for _, raw in bag_messages(bag, ["/tf_static"]):
        for edge in deserialize_message(raw, TFMessage).transforms:
            if edge.header.frame_id != KIT or edge.child_frame_id not in by_frame:
                continue
            sensor = by_frame[edge.child_frame_id]
            q, p = edge.transform.rotation, edge.transform.translation
            mount = transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                              np.array([p.x, p.y, p.z]))
            if sensor in mounts and not np.allclose(mount, mounts[sensor], atol=1e-7, rtol=0):
                raise ValueError(f"{bag.name}: conflicting /tf_static for {sensor}")
            mounts[sensor] = mount
    if set(mounts) != set(SENSORS):
        raise ValueError(f"{bag.name}: incomplete kit-to-LiDAR /tf_static")
    save_cache(cache, key=key, **mounts)
    return mounts


def evaluate(tracks, extrinsics):
    top = tracks["top"]["times_ns"]
    first = max(track["times_ns"][0] for track in tracks.values())
    last = min(track["times_ns"][-1] for track in tracks.values())
    starts = top[(top >= first) & (top + WINDOW_NS <= last)]
    if not len(starts):
        raise ValueError("No common one-second window across the four tracks")
    windows = {sensor: lidar_windows(track, starts) for sensor, track in tracks.items()}
    suggested = extrinsics["suggested"]
    report = dict(quality={sensor: track_metrics(track) for sensor, track in tracks.items()},
                  top_grid_windows=len(starts), pairs={}, diagnostics={}, phase_ms={}, ground={})
    report["scan_period_ms"] = {
        sensor: percentiles(np.diff(track["times_ns"]) * 1e-6) for sensor, track in tracks.items()}
    for sensor in SENSORS[1:]:
        times = tracks[sensor]["times_ns"]
        common = top[(top >= times[0]) & (top <= times[-1])]
        phase = (times[nearest_indices(times, common)] - common) * 1e-6
        last_index = min(len(top), len(times)) - 1
        report["phase_ms"][sensor] = dict(
            first_same_index=float((times[0] - top[0]) * 1e-6),
            last_same_index=float((times[last_index] - top[last_index]) * 1e-6),
            nearest_count=len(phase), nearest_p05=float(np.percentile(phase, 5)),
            nearest_p50=float(np.median(phase)), nearest_p95=float(np.percentile(phase, 95)))
    for a, b in combinations(SENSORS, 2):
        ma, mb, counts = pair_windows(windows[a], windows[b])
        name = f"{a}-{b}"
        if len(ma):
            yaw = np.mean([Rotation.from_matrix(conjugate(m, suggested[s])[:, :3, :3])
                           .as_euler("xyz", degrees=True)[:, 2] for s, m in ((a, ma), (b, mb))],
                          axis=0) / (WINDOW_NS * 1e-9)
        else:
            yaw = np.empty(0)
        left, right = yaw > TURN_DEG_S, yaw < -TURN_DEG_S
        groups = dict(overall=np.ones(len(yaw), dtype=bool), straight=~(left | right),
                      left_turn=left, right_turn=right)
        scores = {}
        for label, mounts in extrinsics.items():
            ka, kb = conjugate(ma, mounts[a]), conjugate(mb, mounts[b])
            scores[label] = {group: motion_metrics(ka[mask], kb[mask]) for group, mask in groups.items()}
        report["pairs"][name] = dict(windows=counts, extrinsics=scores)
        if a == "top":
            report["diagnostics"][b] = diagnose(conjugate(ma, suggested[a]), mb, suggested[b])
    report["ground"] = {label: ground_metrics(tracks, mounts) for label, mounts in extrinsics.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="parallel LiDAR odometry processes")
    parser.add_argument("--rebuild", action="store_true", help="regenerate odometry and static TF caches")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    bags = {name: ROOT / "data" / f"base2sensorkit_20261214_{name}" for name in BAGS}
    keys = {name: fingerprint(bag) for name, bag in bags.items()}
    tracks = {name: {} for name in BAGS}
    pending = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, bag in bags.items():
            for sensor in SENSORS:
                path = OUT / name / f"{sensor}.npz"
                cached = None if args.rebuild else load_cache(path, keys[name])
                if cached is None:
                    pending[name, sensor] = (path, pool.submit(lidar_odometry, bag, sensor, path, keys[name]))
                else:
                    tracks[name][sensor] = cached
                    print(name, sensor, "cache hit", flush=True)
        for (name, sensor), (path, future) in pending.items():
            future.result()
            tracks[name][sensor] = load_cache(path, keys[name])

    yaml_data = yaml.safe_load((ROOT / "data/suggested_extrinsics.yaml").read_text())[KIT]
    suggested = {s: pose_to_mat(yaml_data[FRAMES[s]]) for s in SENSORS}
    report = dict(
        frame=KIT, suggested_source="data/suggested_extrinsics.yaml", tf_static_source="/tf_static",
        midpoint_offset_ms=50, window_s=1.0, grid="top scan midpoints, common coverage of four LiDARs",
        motion_gate=dict(each_sensor_min_translation_m_s=MIN_SPEED, each_sensor_min_angle_deg_s=TURN_DEG_S),
        turn_grouping="mean kit yaw rate of the pair under suggested mounts, fixed across both sets",
        turn_threshold_deg_s=TURN_DEG_S,
        registration=dict(map_scans=3, robust_weight_power=2, max_iterations=ITERATIONS,
                          max_gap_ms=MAX_GAP_NS * 1e-6, min_matches=MIN_MATCHES,
                          min_match_fraction=MIN_MATCH_FRACTION, max_median_m=MAX_MEDIAN_M,
                          max_information_condition=MAX_CONDITION),
        cache_quality_columns=["filtered_points", "planar_points", "correspondences", "median_residual_m",
                               "information_condition", "iterations", "converged"],
        cache_flag_bits=FAILURES,
        diagnostics_definition="suggested mount rotation left-multiplied in kit axes and mount XY added in kit; top fixed",
        diagnostics_condition="condition of robust 5x5 Gauss-Newton information, radians and meters (1 m lever arm)",
        ground_definition="native planes from a fixed coarse hardware height band and qualified scan poses",
        ground_max_time_span_ms=GROUND_MATCH_NS * 1e-6,
        phase_definition="descriptive scan-index and nearest-time offsets; interpolation uses exact midpoints",
        bags={},
    )
    for name, bag in bags.items():
        key = keys[name]
        if args.rebuild:
            (OUT / name / "tf_static.npz").unlink(missing_ok=True)
        original = static_mounts(bag, OUT / name / "tf_static.npz", key)
        report["bags"][name] = evaluate(tracks[name], dict(suggested=suggested, tf_static=original))
    path = OUT / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
