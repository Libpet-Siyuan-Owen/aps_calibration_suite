"""Extract time-stamped odometry and ground observations from an APS MCAP bag."""
import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu, PointCloud2
from tf2_msgs.msg import TFMessage
from autoware_vehicle_msgs.msg import VelocityReport
from scipy.spatial.transform import Rotation

from .align_relative_3d import (apply_tf, deskew_points, extract_planar_patches,
                                point_pool, register, unpack_timed_pc2)
from .calibrate_flat_ground import SENSORS, TOPICS, FRAMES, VEL_TOPIC, fit_ground_plane, pose_to_mat
from .check_lidar_extrinsics import KIT, bag_messages as messages, check_skipped_scans, inverse, transform

IMU = "/sensors/imu/data"


class MotionData(NamedTuple):
    wheels: np.ndarray
    gyro: np.ndarray
    edges: dict[tuple[str, str], np.ndarray]
    imu_frame: str
    imu_prior: np.ndarray


def add_static_transforms(edges, data):
    for edge in deserialize_message(data, TFMessage).transforms:
        key = edge.header.frame_id, edge.child_frame_id
        q, p = edge.transform.rotation, edge.transform.translation
        mat = transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                        np.array([p.x, p.y, p.z]))
        if key in edges and not np.allclose(mat, edges[key], atol=1e-7, rtol=0):
            raise ValueError(f"冲突的 TF {key}")
        edges[key] = mat


def resolve_tf(edges, parent, child):
    """Resolve T_{parent <- child} and check consistency in the reachable TF graph."""
    graph = defaultdict(list)
    for (src, dst), mat in edges.items():
        graph[src].append((dst, mat))
        graph[dst].append((src, inverse(mat)))

    poses = {parent: np.eye(4)}
    pending = deque([parent])
    conflict = None
    while pending:
        src = pending.popleft()
        for dst, edge in graph[src]:
            pose = poses[src] @ edge
            if dst not in poses:
                poses[dst] = pose
                pending.append(dst)
            elif not np.allclose(poses[dst], pose, atol=1e-7, rtol=0):
                conflict = (src, dst)
    if child not in poses:
        raise ValueError(f"TF 不可达：{parent} <- {child}")
    if conflict is not None:
        raise ValueError(f"TF 存在冲突路径：{parent} <- {child}，不一致的边 {conflict}")
    return poses[child]


def _kit_gyro(gyro, imu_prior):
    return np.column_stack((gyro[:, 0], gyro[:, 1:4] @ imu_prior[:3, :3].T))


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _sanitize_time_series(values, *, max_glitch_ratio=0.005, max_backstep_s=0.02):
    """Allow rare sub-20ms driver/UDP timestamp reorderings while rejecting real corruption."""
    if len(values) < 10 or not np.isfinite(values).all():
        raise ValueError("轮速或 IMU 数据不足、非有限或时间戳乱序")
    dt = np.diff(values[:, 0])
    if np.all(dt > 0):
        return values
    bad = dt <= 0
    if bad.mean() > max_glitch_ratio or dt.min() < -max_backstep_s:
        raise ValueError("轮速或 IMU 数据不足、非有限或时间戳乱序")
    ordered = values[np.argsort(values[:, 0], kind="mergesort")]
    keep = np.r_[True, np.diff(ordered[:, 0]) > 0]
    cleaned = ordered[keep]
    if len(cleaned) < 10:
        raise ValueError("轮速或 IMU 数据不足、非有限或时间戳乱序")
    return cleaned


def motion_data(bag, raw=False):
    wheels, gyro, edges = [], [], {}
    imu_frame = None
    for topic, data in messages(bag, [VEL_TOPIC, IMU, "/tf_static"]):
        if topic == VEL_TOPIC:
            msg = deserialize_message(data, VelocityReport)
            wheels.append([stamp(msg.header), msg.longitudinal_velocity, 0., msg.heading_rate])
        elif topic == IMU:
            msg = deserialize_message(data, Imu)
            frame = msg.header.frame_id
            if not frame.strip():
                raise ValueError(f"{IMU} 的 IMU frame_id 为空")
            if imu_frame is not None and frame != imu_frame:
                raise ValueError(f"{IMU} 的 IMU frame_id 不一致：{imu_frame!r} 与 {frame!r}")
            imu_frame = frame
            a = msg.angular_velocity
            f = msg.linear_acceleration
            gyro.append([stamp(msg.header), a.x, a.y, a.z, f.x, f.y, f.z])
        else:
            add_static_transforms(edges, data)
    wheels = _sanitize_time_series(np.asarray(wheels))
    gyro = _sanitize_time_series(np.asarray(gyro))
    if np.max(np.diff(gyro[:, 0])) > 0.1:
        raise ValueError("IMU 数据间隔超过 100 ms")
    imu_prior = resolve_tf(edges, KIT, imu_frame)
    return MotionData(wheels, gyro if raw else _kit_gyro(gyro, imu_prior),
                      edges, imu_frame, imu_prior)


def extract(bag, output, relative, pure=False, workers=1):
    with point_pool(workers) as pool:
        _extract(bag, output, relative, pure, workers, pool)


def _extract(bag, output, relative, pure, workers, pool):
    if pure and relative is None:
        raise ValueError("独立标定需要四雷达相对外参")
    wheels, gyro, edges, imu_frame, imu_prior = motion_data(bag, raw=True)
    scans, scan_sizes, local = [], [], []
    prev_omega = np.zeros(3)
    old = resolve_tf(edges, "base_link", KIT)
    if relative is not None:
        overrides = yaml.safe_load(relative.read_text())[KIT]
        edges.update({(KIT, frame): pose_to_mat(overrides[frame]) for frame in FRAMES.values()})
    mounts = {s: edges[KIT, frame] for s, frame in FRAMES.items()}
    if not all(np.isfinite(m).all() for m in mounts.values()):
        raise ValueError("雷达外参有非有限值")
    if relative is not None:
        imu_prior = resolve_tf(edges, KIT, imu_frame)
    if not pure:
        gyro = _kit_gyro(gyro, imu_prior)
    print(bag.name, len(wheels), "wheel", len(gyro), "imu", flush=True)
    origin = wheels[0, 0]
    ground = {s: [] for s in FRAMES}
    last = dict.fromkeys(FRAMES, -np.inf)
    previous = None
    velocity = np.zeros(3)
    track, quality = [], []
    pose = np.eye(4)
    last_scan = -np.inf
    top_total = 0
    top_skipped = Counter()
    for topic, data in messages(bag, list(TOPICS)):
        s = TOPICS[topic]
        msg = deserialize_message(data, PointCloud2)
        if msg.header.frame_id != FRAMES[s]:
            raise ValueError(f"{s} 点云 frame 不匹配")
        if s == "top":
            top_total += 1
        scan_stamp = stamp(msg.header)
        if scan_stamp == 0:
            if s == "top":
                top_skipped["zero_stamp"] += 1
            continue
        t = scan_stamp + 0.05
        if s == "top" and t <= last_scan:
            top_skipped["non_increasing"] += 1
            continue
        if not pure and (t < max(gyro[0, 0], wheels[0, 0]) or t > min(gyro[-1, 0], wheels[-1, 0])):
            continue
        sample = t - last[s] >= 0.48
        use_scan = s == "top" and (pure or t - last_scan >= 0.18)
        if not (sample or use_scan):
            continue
        try:
            points, offsets = unpack_timed_pc2(msg, 22 if s == "top" else 6)
        except ValueError:
            if s == "top":
                top_skipped["bad_points"] += 1
            continue
        if sample:
            last[s] = t
            w = np.interp(t, wheels[:, 0], wheels[:, 3])
            if abs(w) < 0.08:
                pts = apply_tf(points, old @ mounts[s])
                limits = (1.5, 7.) if s == "top" else (0.55, 3.5)
                plane = fit_ground_plane(pts, *limits)
                if plane and plane[3] < 0.9 and plane[4] >= 300:
                    ground[s].append([t - origin, *plane[:3]])
        if not use_scan:
            continue
        dt = t - last_scan
        if previous is not None and not 0 < dt <= 0.32:
            raise ValueError(f"顶雷达帧间断 {dt:.3f} s")
        k = mounts["top"]
        if pure:
            scans.append(np.column_stack((points, offsets)).astype('f4'))
            scan_sizes.append(len(points))
            omega = prev_omega
        else:
            omega = np.array([np.interp(t, gyro[:, 0], row) for row in gyro[:, 1:].T]) @ k[:3, :3]
        scan = deskew_points(points, offsets, omega, velocity)
        current = extract_planar_patches(scan, workers, pool=pool)
        if previous is not None:
            guess = np.eye(4)
            guess[:3, :3] = Rotation.from_rotvec(0.5 * (prev_omega + omega) * dt).as_matrix()
            guess[:3, 3] = velocity * dt
            if pure:
                # Express the recent local map in the last scan's frame.
                inv = np.linalg.inv(pose)
                refs = [(inv @ frame, p, n) for frame, (p, n) in local]
                previous = (np.vstack([apply_tf(p, m) for m, p, n in refs]),
                            np.vstack([n @ m[:3, :3].T for m, p, n in refs]))
            delta, count, error = register(previous, current, guess, workers=workers, pool=pool)
            if pure:
                omega = Rotation.from_matrix(delta[:3, :3]).as_rotvec() / dt
            velocity = delta[:3, 3] / dt
            if np.linalg.norm(velocity) > 2.0 or error > 0.05:
                raise ValueError(f"顶雷达配准异常 t={t-origin:.2f}s, median={error:.4f}m")
            quality.append([count, error])
            pose = pose @ delta
        if pure:
            local = local[-2:] + [(pose, current)]
        last_scan, previous, prev_omega = t, current, omega
        track.append([t - origin, *pose.ravel()])
        if len(track) % 100 == 0:
            print("top poses", len(track), "t", round(t-origin, 1), flush=True)

    check_skipped_scans(bag, "top", top_skipped, top_total)
    if len(track) < 15:
        raise ValueError("顶雷达有效轨迹不足")
    wheels[:, 0] -= origin
    gyro[:, 0] -= origin
    output.parent.mkdir(parents=True, exist_ok=True)
    print("ground", {s: len(rows) for s, rows in ground.items()}, "ICP median mm",
          np.median(quality, axis=0)[1]*1000, flush=True)
    if pure:
        np.savez(output.with_suffix(".scans.npz"), points=np.concatenate(scans), sizes=scan_sizes)
    np.savez(output, imu_frame=imu_frame, imu_prior=imu_prior, mode="lo" if pure else "assisted",
             old=old, track=track, quality=quality, wheels=wheels, gyro=gyro,
             mounts=[mounts[s] for s in SENSORS], bag=str(bag.resolve()), start=origin,
             source=str(relative.resolve()) if relative else "tf_static", **ground)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path, help="本机中间结果 .npz")
    parser.add_argument("--relative", type=Path, help="可选的四雷达相对外参 YAML")
    parser.add_argument("--pure", action="store_true", help="纯雷达局部地图配准并缓存原始 IMU 与点云")
    args = parser.parse_args()
    extract(args.bag, args.output, args.relative, args.pure)
