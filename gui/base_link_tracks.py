"""Build base_link review trajectories from frozen calibration artifacts."""
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from calib import adaptive_wheel_calibration as wheel
from calib.calibrate_base import groups, yaw_of
from calib.calibrate_flat_ground import SENSORS
from calib.keyframe_selection import BUDGET, nonoverlapping_pairs


def ground_plane(run):
    """Fit one plane using world-space normals and signed plane offsets.

    The archive stores planes in the old base frame, and the LIO world can
    have any orientation. Transform each plane at its own stamp. Take
    coordinate-wise medians per LiDAR, then equal-weight medians across
    LiDARs. This uses the observed normals even on a narrow or sloped path.
    """
    poses = run["poses"] @ np.linalg.inv(run["old"])
    times = run["track"][:, 0]
    rotations = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))
    normals, centers = [], []
    for sensor in SENSORS:
        observations = np.asarray(run[sensor]).reshape(-1, 4)
        valid = (np.isfinite(observations).all(axis=1) &
                 (observations[:, 0] >= times[0]) & (observations[:, 0] <= times[-1]))
        stamps, z0, ax, ay = observations[valid].T
        if not len(stamps):
            continue
        at_stamp = rotations(stamps)
        normal = at_stamp.apply(np.column_stack((-ax, -ay, np.ones(len(z0)))))
        normals.append(normal / np.linalg.norm(normal, axis=1, keepdims=True))
        translations = np.column_stack([np.interp(stamps, times, col) for col in poses[:, :3, 3].T])
        centers.append(translations + at_stamp.apply(np.column_stack((z0 * 0, z0 * 0, z0))))
    if not centers:
        return None

    normal = np.median([np.median(rows, axis=0) for rows in normals], axis=0)
    length = np.linalg.norm(normal)
    if length < .5:
        return None
    normal /= length
    offsets = [points @ normal for points in centers]
    offset = float(np.median([np.median(rows) for rows in offsets]))
    residual = np.concatenate(offsets) - offset
    tilt = np.degrees(np.arccos(np.clip(np.concatenate(normals) @ normal, -1., 1.)))
    level = np.eye(4)
    axis = np.cross(normal, [0., 0., 1.])
    sine = np.linalg.norm(axis)
    if sine > 1e-12:
        level[:3, :3] = Rotation.from_rotvec(axis * (np.arctan2(sine, normal[2]) / sine)).as_matrix()
    elif normal[2] < 0:
        level[:3, :3] = np.diag([1., -1., -1.])
    level[2, 3] = -offset
    return dict(world_to_ground=level, rms_cm=100 * float(np.sqrt(np.mean(residual**2))),
                median_abs_cm=100 * float(np.median(np.abs(residual))),
                tilt_median=float(np.median(tilt)), used=len(residual))


def holdout_selection(run, lag):
    """Evenly sample disjoint evaluation windows from the blind run itself."""
    times = run["track"][:, 0]
    stamps = times + lag
    wheels = run["wheels"]
    indices = np.flatnonzero((stamps >= wheels[0, 0]) & (stamps <= wheels[-1, 0]))
    pairs = indices[nonoverlapping_pairs(times[indices])]
    if not len(pairs):
        return {}
    if len(wheels) < 2:
        return {}
    intervals = stamps[pairs]
    raw = wheel.wheel_deltas(wheels, intervals)
    masks = groups((raw, None, np.diff(intervals, axis=1).ravel()))
    active = np.flatnonzero(masks["all"])
    selected = active[np.linspace(0, len(active) - 1, min(len(active), BUDGET), dtype=int)]
    return dict(selected_in_greedy_order=[
        dict(start_s=times[i], end_s=times[j], is_straight=bool(masks["straight"][k]))
        for k, (i, j) in zip(selected, pairs[selected])])


def _anchor_wheel(blue, odometry):
    """Start at the LiDAR position and integrate level with its initial yaw."""
    start = np.eye(4)
    start[:3, :3] = Rotation.from_euler("z", np.arctan2(blue[1, 0], blue[0, 0])).as_matrix()
    start[:3, 3] = blue[:3, 3]
    anchored = start @ (np.linalg.inv(odometry[0]) @ odometry)
    anchored[0] = start
    return anchored


def track_view(run, extrinsic, model, ground, segments):
    times = run["track"][:, 0]
    world_blue = run["poses"] @ np.linalg.inv(extrinsic)
    blue = ground["world_to_ground"] @ world_blue if ground else world_blue
    paths = []
    metrics = {}
    if ground:
        heights = blue[:, 2, 3] * 100
        angles = Rotation.from_matrix(blue[:, :3, :3]).as_euler("xyz", degrees=True)
        metrics.update(z_median=float(np.median(heights)), z_max=float(np.max(np.abs(heights))),
                       roll=float(np.mean(np.abs(angles[:, 0]))), pitch=float(np.mean(np.abs(angles[:, 1]))))

    wheels = run["wheels"]
    lag = model["wheel_offset_s"]
    stamps = times + lag
    valid = (stamps >= wheels[0, 0]) & (stamps <= wheels[-1, 0])
    odometry = wheel.modeled_wheel_poses(wheels, stamps, model["s_omega"], model["b_v"], model["s_v"])
    endpoints, window_dz, headings, distances = [], [], [], []
    for number, (direction, segment) in enumerate(segments, 1):
        orange = None
        if ground and valid[segment].all():
            orange = _anchor_wheel(blue[segment.start], odometry[segment])
            end = blue[segment.stop - 1]
            delta_cm = 100 * (end[:3, 3] - orange[-1, :3, 3])
            endpoints.append(np.linalg.norm(delta_cm))
            window_dz.append(abs(delta_cm[2]))
            yaw = np.diff(yaw_of(np.stack((orange[-1], end))))[0]
            headings.append(abs(np.degrees(np.arctan2(np.sin(yaw), np.cos(yaw)))))
        points = blue[segment, :2, 3]
        distances.append(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        paths.append(dict(number=number, direction=direction, segment=segment, orange=orange))
    if distances:
        metrics["distance"] = float(sum(distances))
    if endpoints:
        metrics.update(endpoint_mean=float(np.mean(endpoints)), endpoint_max=float(np.max(endpoints)),
                       window_dz_mean=float(np.mean(window_dz)), window_dz_max=float(np.max(window_dz)),
                       yaw_mean=float(np.mean(headings)), yaw_max=float(np.max(headings)))
    if ground and np.count_nonzero(valid) >= 2:
        anchored = _anchor_wheel(blue[valid][0], odometry[valid][[0, -1]])
        metrics["drift"] = 100 * float(np.linalg.norm(blue[valid][-1, :2, 3] - anchored[-1, :2, 3]))

    # Report residuals use body-frame increments before display leveling and
    # per-window alignment, with direction masks derived from raw wheel motion.
    motion = {}
    try:
        pairs = wheel.sliding_pairs(run, lag)
    except ValueError:
        pass
    else:
        i, j = pairs.T
        dt = stamps[j] - stamps[i]
        raw = wheel.wheel_deltas(wheels, stamps[pairs])
        predicted = np.linalg.inv(world_blue[i]) @ world_blue[j]
        measured = np.linalg.inv(odometry[i]) @ odometry[j]
        motion = wheel.score_motion((measured, predicted, dt), np.eye(4), groups((raw, predicted, dt)))

    directions = Counter(direction for direction, _ in segments)
    return dict(blue=blue, times=times, paths=paths, metrics=metrics, motion=motion, ground=ground,
                counts=dict(total=len(paths), straight=directions["straight"],
                            left_turn=directions["left"], right_turn=directions["right"]))
