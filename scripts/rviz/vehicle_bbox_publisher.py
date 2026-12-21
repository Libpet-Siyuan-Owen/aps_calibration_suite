#!/usr/bin/env python3
"""Publish a translucent vehicle bounding box in base_link from front/left/top/right LiDARs + base_link TF."""

from __future__ import annotations

import argparse
import array
import math
import select
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener


TARGET_ROLES = ("front", "left", "top", "right")
RAW_TOPICS = {s: f"/sensing/lidar/{s}/pointcloud_raw_ex" for s in TARGET_ROLES}
VOXEL_SIZE_M = 0.03
RIGHT_RADIUS_M = 0.40


def voxel_downsample_xyz(xyz: np.ndarray, voxel_size: float = VOXEL_SIZE_M) -> np.ndarray:
    """Fast NumPy voxel grid downsample (keeps first raw point per voxel, ~2-3 ms/frame)."""
    if xyz.shape[0] == 0 or voxel_size <= 0.0:
        return xyz
    q = np.floor(xyz / np.float32(voxel_size)).astype(np.int64)
    q -= q.min(axis=0)
    dims = q.max(axis=0) + 1
    # Pack 3D voxel index into 1D int64 key
    keys = q[:, 0] + dims[0] * (q[:, 1] + dims[1] * q[:, 2])
    _, idx = np.unique(keys, return_index=True)
    return xyz[idx]


def unpack_raw_xyz(msg: PointCloud2) -> np.ndarray:
    """Fast zero-filter XYZ extraction from PointCloud2."""
    n_pts = int(msg.width) * int(msg.height)
    if n_pts <= 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float32)
    offsets = {f.name: f.offset for f in msg.fields}
    if not all(k in offsets for k in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float32)
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4", "<f4", "<f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": int(msg.point_step),
        }
    )
    arr = np.frombuffer(msg.data, dtype=dtype, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]


def pack_xyz_pc2(points: np.ndarray, frame_id: str, stamp) -> PointCloud2:
    pts = np.ascontiguousarray(points, dtype=np.float32)
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.is_bigendian = False
    msg.is_dense = True
    msg.point_step = 12
    msg.row_step = 12 * msg.width
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg._data = array.array("B", pts.tobytes())
    return msg


def right_raw_points(offsets: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Offsets are sensor-relative XYZ rotated into base_link axes, before translation."""
    dist2 = np.einsum("ij,ij->i", offsets, offsets)
    mask = (offsets[:, 1] <= 0.0) & (dist2 <= np.square(offsets.dtype.type(RIGHT_RADIUS_M)))
    return offsets[mask] + center


def build_right_markers(frame_id: str, stamp, center: tuple[float, float, float], count: int) -> MarkerArray:
    rx, ry, rz = center
    r = RIGHT_RADIUS_M
    bottom, top = max(0.0, rz - r), rz + r
    shell, wire, label = Marker(), Marker(), Marker()
    markers = MarkerArray(markers=[shell, wire, label])
    for i, marker in enumerate(markers.markers):
        marker.header.frame_id = frame_id
        marker.header.stamp = stamp
        marker.ns = "right_raw_40cm"
        marker.id = i
        marker.pose.orientation.w = 1.0

    shell.type = Marker.TRIANGLE_LIST
    shell.scale.x = shell.scale.y = shell.scale.z = 1.0
    shell.color.r, shell.color.g, shell.color.b, shell.color.a = (1.0, 0.85, 0.15, 0.14)
    wire.type = Marker.LINE_LIST
    wire.scale.x = 0.012
    wire.color.r, wire.color.g, wire.color.b, wire.color.a = (1.0, 0.90, 0.20, 0.92)

    segments = 48
    for i in range(segments + 1):
        theta = math.pi * i / segments
        x, y = rx + r * math.cos(theta), ry - r * math.sin(theta)
        lo, hi = Point(x=x, y=y, z=bottom), Point(x=x, y=y, z=top)
        if i:
            shell.points.extend([prev_lo, prev_hi, hi, prev_lo, hi, lo])
            wire.points.extend([prev_lo, lo, prev_hi, hi])
        else:
            first_lo, first_hi = lo, hi
        if i % (segments // 4) == 0:
            wire.points.extend([lo, hi])
        prev_lo, prev_hi = lo, hi
    wire.points.extend([first_lo, lo, first_hi, hi])

    label.type = Marker.TEXT_VIEW_FACING
    label.pose.position.x, label.pose.position.y, label.pose.position.z = rx, ry - r / 2, top + 0.10
    label.scale.z = 0.09
    label.color = wire.color
    label.text = f"Right Raw 40cm ({count} pts)"
    return markers


def pick_lidar_frames(frame_names: list[str]) -> dict[str, str]:
    """Match front/left/top/right LiDAR frames from TF frame list."""
    selected: dict[str, str] = {}
    for role in TARGET_ROLES:
        candidates = []
        for name in frame_names:
            low = name.lower()
            is_top_rslidar = role == "top" and low == "rslidar"
            if not is_top_rslidar:
                if role not in low:
                    continue
                if not any(k in low for k in ("lidar", "rslidar", "airy", "velodyne", "hesai", "livox")):
                    continue
            # Prefer exact sensor frame over auxiliary/base_link frames
            score = 0
            if is_top_rslidar or low.endswith(f"_{role}") or low.endswith(f"/{role}") or low == f"lidar_{role}":
                score += 20
            if "rslidar" in low or "airy" in low:
                score += 10
            if "base_link" in low:
                score -= 5
            if "optical" in low or "imu" in low:
                score -= 20
            candidates.append((score, -len(name), name))
        if candidates:
            candidates.sort(reverse=True)
            selected[role] = candidates[0][2]
    return selected


class VehicleBBoxPublisher(Node):
    def __init__(self, base_frame: str = "base_link", *, best_effort: bool = False, max_hz: float = 5.0) -> None:
        super().__init__("aps_vehicle_bbox_publisher")
        self.base_frame = base_frame
        self._period = 1.0 / max_hz
        self._next_publish: dict[str, float] = {}
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        raw_qos = QoSProfile(depth=2, reliability=QoSReliabilityPolicy.RELIABLE)
        pc_qos = QoSProfile(
            depth=2,
            reliability=QoSReliabilityPolicy.BEST_EFFORT if best_effort else QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.pub = self.create_publisher(MarkerArray, "/aps_calib_check/vehicle_bbox", qos)
        self.right_raw_pc_pub = self.create_publisher(
            PointCloud2, "/aps_calib_check/right_raw_40cm/pointcloud", pc_qos
        )
        self.right_raw_marker_pub = self.create_publisher(
            MarkerArray, "/aps_calib_check/right_raw_40cm/marker", qos
        )
        self.voxel_pubs = {
            s: self.create_publisher(PointCloud2, f"/aps_calib_check/raw_voxel/{s}/pointcloud", pc_qos)
            for s in TARGET_ROLES
        }
        self.raw_subs = {
            s: self.create_subscription(
                PointCloud2,
                RAW_TOPICS[s],
                lambda msg, role=s: self._on_raw_cloud(role, msg),
                raw_qos,
            )
            for s in TARGET_ROLES
        }
        self._last_summary: str | None = None
        self._last_right_pts_count = 0
        self._right_center: tuple[float, float, float] | None = None
        self.timer = self.create_timer(1.0, self._on_timer)
        self.get_logger().info(
            f"Waiting for /tf_static and 4x pointcloud_raw_ex (voxel={VOXEL_SIZE_M:.2f}m, right 40cm raw, max={max_hz:g}Hz)..."
        )

    def _on_raw_cloud(self, role: str, msg: PointCloud2) -> None:
        now = time.monotonic()
        if now < self._next_publish.get(role, 0.0):
            return
        self._next_publish[role] = now + self._period
        xyz = unpack_raw_xyz(msg)
        src_frame = msg.header.frame_id.lstrip("/") or (
            "rslidar" if role == "top" else f"rslidar_airy_{role}"
        )

        # 1. Publish voxel-filtered raw cloud for all 4 LiDARs (in sensor frame)
        ds = voxel_downsample_xyz(xyz, VOXEL_SIZE_M)
        self.voxel_pubs[role].publish(pack_xyz_pc2(ds, src_frame, msg.header.stamp))

        # 2. For right LiDAR, ALSO publish all raw points in the outward 40 cm hemisphere
        if role == "right":
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, src_frame, rclpy.time.Time())
            except Exception:
                return
            t = tf.transform.translation
            q = tf.transform.rotation
            center = (float(t.x), float(t.y), float(t.z))
            self._right_center = center

            rot = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix().astype(np.float32)
            tr = np.array(center, dtype=np.float32)
            cropped = right_raw_points(xyz @ rot.T, tr)
            self._last_right_pts_count = len(cropped)
            self.right_raw_pc_pub.publish(pack_xyz_pc2(cropped, self.base_frame, msg.header.stamp))

    def _on_timer(self) -> None:
        raw_yaml = self.tf_buffer.all_frames_as_yaml()
        if not raw_yaml or raw_yaml.strip() == "[]":
            return
        data = yaml.safe_load(raw_yaml)
        if not isinstance(data, dict) or not data:
            return

        matched = pick_lidar_frames(list(data.keys()))
        if not matched:
            if self._last_summary != f"UNMATCHED:{sorted(data.keys())}":
                self._last_summary = f"UNMATCHED:{sorted(data.keys())}"
                self.get_logger().warning(f"TF frames seen but no LiDAR matched: {sorted(data.keys())}")
            return

        points = [(0.0, 0.0, 0.0)]  # include base_link origin
        coords: dict[str, tuple[float, float, float]] = {}
        for role, frame in matched.items():
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, frame, rclpy.time.Time())
                t = tf.transform.translation
                pt = (float(t.x), float(t.y), float(t.z))
                points.append(pt)
                coords[role] = pt
            except Exception:
                continue

        if len(coords) < 2:
            return

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        zs = [p[2] for p in points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        min_z, max_z = min(zs), max(zs)

        lx = max(max_x - min_x, 0.05)
        ly = max(max_y - min_y, 0.05)
        lz = max(max_z - min_z, 0.05)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        cz = 0.5 * (min_z + max_z)

        summary = (
            f"frames={matched} | "
            f"X=[{min_x:.3f}, {max_x:.3f}] Y=[{min_y:.3f}, {max_y:.3f}] Z=[{min_z:.3f}, {max_z:.3f}] | "
            f"size=({lx:.3f} x {ly:.3f} x {lz:.3f}) m"
        )
        if summary != self._last_summary:
            self.get_logger().info(summary)
            self._last_summary = summary

        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()

        # 1. Translucent solid box
        cube = Marker()
        cube.header.frame_id = self.base_frame
        cube.header.stamp = stamp
        cube.ns = "vehicle_bbox"
        cube.id = 0
        cube.type = Marker.CUBE
        cube.action = Marker.ADD
        cube.pose.position.x = cx
        cube.pose.position.y = cy
        cube.pose.position.z = cz
        cube.pose.orientation.w = 1.0
        cube.scale.x = lx
        cube.scale.y = ly
        cube.scale.z = lz
        cube.color.r = 0.15
        cube.color.g = 0.85
        cube.color.b = 1.0
        cube.color.a = 0.22
        arr.markers.append(cube)

        # 2. Crisp wireframe edges (12 edges)
        wire = Marker()
        wire.header.frame_id = self.base_frame
        wire.header.stamp = stamp
        wire.ns = "vehicle_bbox"
        wire.id = 1
        wire.type = Marker.LINE_LIST
        wire.action = Marker.ADD
        wire.pose.orientation.w = 1.0
        wire.scale.x = 0.015
        wire.color.r = 0.30
        wire.color.g = 0.95
        wire.color.b = 1.0
        wire.color.a = 0.85

        corners = [
            (min_x, min_y, min_z), (max_x, min_y, min_z),
            (max_x, max_y, min_z), (min_x, max_y, min_z),
            (min_x, min_y, max_z), (max_x, min_y, max_z),
            (max_x, max_y, max_z), (min_x, max_y, max_z),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for i, j in edges:
            wire.points.append(Point(x=corners[i][0], y=corners[i][1], z=corners[i][2]))
            wire.points.append(Point(x=corners[j][0], y=corners[j][1], z=corners[j][2]))
        arr.markers.append(wire)

        # 3. Heading arrow (+X direction from base_link)
        arrow = Marker()
        arrow.header.frame_id = self.base_frame
        arrow.header.stamp = stamp
        arrow.ns = "vehicle_bbox"
        arrow.id = 2
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.points = [
            Point(x=0.0, y=0.0, z=0.05),
            Point(x=max(max_x, 0.5), y=0.0, z=0.05),
        ]
        arrow.scale.x = 0.03
        arrow.scale.y = 0.08
        arrow.scale.z = 0.12
        arrow.color.r = 1.0
        arrow.color.g = 0.85
        arrow.color.b = 0.10
        arrow.color.a = 0.85
        arr.markers.append(arrow)

        # 4. Size label above top
        label = Marker()
        label.header.frame_id = self.base_frame
        label.header.stamp = stamp
        label.ns = "vehicle_bbox"
        label.id = 3
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = cx
        label.pose.position.y = cy
        label.pose.position.z = max_z + 0.18
        label.pose.orientation.w = 1.0
        label.scale.z = 0.14
        label.color.r = 0.85
        label.color.g = 0.98
        label.color.b = 1.0
        label.color.a = 0.95
        label.text = f"APS BBox: {lx:.2f} x {ly:.2f} x {lz:.2f} m"
        arr.markers.append(label)

        self.pub.publish(arr)

        right_center = self._right_center or coords.get("right")
        if right_center is not None:
            self.right_raw_marker_pub.publish(
                build_right_markers(self.base_frame, stamp, right_center, self._last_right_pts_count)
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--best-effort", action="store_true", help="Publish PointCloud2 with BEST_EFFORT QoS.")
    parser.add_argument("--max-hz", type=float, default=5.0, help="Maximum publish rate per LiDAR (default: 5 Hz).")
    args = parser.parse_args(rclpy.utilities.remove_ros_args()[1:])
    if not math.isfinite(args.max_hz) or args.max_hz <= 0:
        parser.error("--max-hz must be positive and finite")
    rclpy.init()
    node = VehicleBBoxPublisher(best_effort=args.best_effort, max_hz=args.max_hz)
    # Non-PTY SSH may leave the remote process alive after disconnect.
    channel = select.poll()
    if sys.argv[0] == "-":
        channel.register(sys.stdout, select.POLLERR | select.POLLHUP)
    try:
        while rclpy.ok() and not channel.poll(0):
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
