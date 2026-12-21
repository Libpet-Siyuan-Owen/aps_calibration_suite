"""Read-only Airy diagnostics on raw scans reserved for the opening stop."""
from pathlib import Path

import numpy as np

from .calibrate_flat_ground import fit_ground_plane
from .channel_bias import AIRY_SENSORS, AIRY_TOPICS, _iter_mcap_topics, read_xyz_and_channel
from .check_lidar_extrinsics import MIDPOINT_NS


def _pitch_table(xyz, channels):
    """Fit theta = theta_inf + k/r per channel, omitting ill-conditioned fits."""
    r = np.linalg.norm(xyz, axis=1)
    keep = (r > .4) & (channels >= 0) & (channels < 96)
    c = channels[keep]
    x = 1 / r[keep]
    y = np.degrees(np.arctan2(xyz[keep, 2], np.hypot(*xyz[keep, :2].T)))
    count = np.bincount(c, minlength=96)

    def mean(values):
        return np.bincount(c, weights=values, minlength=96) / np.maximum(count, 1)

    mx, my = mean(x), mean(y)
    dx = x - mx[c]
    variance = mean(dx**2)
    valid = (count >= 20) & (variance > 1e-6)
    table = np.full(96, np.nan)
    table[valid] = my[valid] - mx[valid] * mean(dx * (y - my[c]))[valid] / variance[valid]
    return table


def _ground_bend(points):
    """Use factory rotation only for vertical. Both rings are sensor-centered."""
    radius = np.hypot(*points[:, :2].T)
    near = (radius >= .55) & (radius <= 1.5)
    if near.sum() < 100:
        return None
    low = np.percentile(points[near, 2], 20)
    seed = fit_ground_plane(points, .55, 1.5, low - .18, low + .18)
    if seed is None:
        return None
    normals = []
    for mask in (near, (radius >= 2.5) & (radius <= 5.5)):
        # Start on the near ground, then trim and refit each ring independently.
        x, y, z = points[mask].T
        design = np.column_stack((np.ones(len(z)), x, y))
        plane = seed[:3]
        for limit in (.05, .035, .025, .02, .02, .02):
            good = np.abs(z - design @ plane) < limit
            if good.sum() < 80:
                return None
            plane, _, rank, _ = np.linalg.lstsq(design[good], z[good], rcond=None)
            if rank < 3:
                return None
        # A narrow arc is unreliable for estimating tilt across a ring.
        # A uniform 90-degree arc has mean unit vector length ~0.90.
        rays = design[good, 1:] / radius[mask][good, None]
        if np.linalg.norm(rays.mean(axis=0)) > .90:
            return None
        normals.append(np.array([-plane[1], -plane[2], 1.]))
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(*normals)), np.dot(*normals))))


def assess_health(tables, bends):
    # The channel-wise median protects the reference from a single outlier.
    angles = np.stack([tables[s] for s in AIRY_SENSORS])
    common = angles[:, np.isfinite(angles).all(axis=0)]
    deltas = (np.median(common - np.median(common, axis=0), axis=1)
              if common.shape[1] >= 48 else [None] * len(angles))
    sensors = {}
    for sensor, table, delta in zip(AIRY_SENSORS, angles, deltas):
        spacing = np.diff(table)
        spacing = spacing[np.isfinite(spacing)]
        bend = bends[sensor]
        issues = []
        if delta is not None and abs(delta) > .40:
            issues.append("pitch")
        if bend is not None and bend > .70:
            issues.append("ground_bend")
        sensors[sensor] = dict(valid_channels=int(np.isfinite(table).sum()),
                               pitch_delta_deg=float(delta) if delta is not None else None,
                               spacing_std_deg=float(spacing.std()) if len(spacing) >= 2 else None,
                               ground_bend_deg=bend, issues=issues)
    status = "PASS" if deltas[0] is not None or any(b is not None for b in bends.values()) else "SKIPPED"
    if any(row["issues"] for row in sensors.values()):
        status = "WARN"
    result = dict(status=status, common_channels=common.shape[1], sensors=sensors)
    if status == "WARN":
        result["hint"] = "疑似固件或通道角度表异常"
    return result


def sensor_health(bag, start_static, factory, cancel_check=None):
    if not start_static or not {"start_ns", "end_ns"} <= start_static.keys():
        return dict(status="SKIPPED", reason="no_start_static")
    if not any(Path(bag).glob("*.mcap")):
        return dict(status="SKIPPED", reason="no_raw_scans")
    from mcap.exceptions import McapError
    try:
        return _read_health(bag, start_static, factory, cancel_check)
    except (OSError, McapError, EOFError):
        return dict(status="SKIPPED", reason="unreadable_raw_scans")


def _read_health(bag, start_static, factory, cancel_check):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    start, end = start_static["start_ns"], start_static["end_ns"]
    frames = {s: [] for s in AIRY_SENSORS}
    for topic, raw in _iter_mcap_topics(bag, set(AIRY_TOPICS), start, end, cancel_check):
        scans = frames[AIRY_TOPICS[topic]]
        if len(scans) >= 4:
            continue
        msg = deserialize_message(raw, PointCloud2)
        stamp = msg.header.stamp
        if not start <= stamp.sec * 10**9 + stamp.nanosec + MIDPOINT_NS <= end:
            continue
        parsed = read_xyz_and_channel(msg)
        if parsed is not None:
            scans.append(parsed)
        if all(len(group) >= 4 for group in frames.values()):
            break

    tables, bends = {}, {}
    for sensor, scans in frames.items():
        if not scans:
            tables[sensor], bends[sensor] = np.full(96, np.nan), None
            continue
        xyz, channels = (np.concatenate(parts) for parts in zip(*scans))
        finite = np.isfinite(xyz).all(axis=1)
        tables[sensor] = _pitch_table(xyz[finite], channels[finite])
        bends[sensor] = _ground_bend(xyz[finite] @ factory[sensor][:3, :3].T)
    result = assess_health(tables, bends)
    result["frames"] = {s: len(group) for s, group in frames.items()}
    return result
