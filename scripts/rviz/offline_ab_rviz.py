#!/usr/bin/env python3
"""Offline A/B RViz2 comparator for OLD vs NEW /tf_static extrinsics on identical LiDAR frames.

Reuses aps_calib_check.rviz topics:
  - /tf_static
  - /aps_calib_check/raw_voxel/{top,front,left,right}/pointcloud  (sensor-frame clouds)
  - /sensing/lidar/concatenated/pointcloud           (base_link fused cloud for Concatenated_Z_Height)
  - /aps_calib_check/vehicle_bbox                    (translucent vehicle bbox + OLD/NEW label)
"""

from __future__ import annotations

import argparse
import array
from collections import OrderedDict, deque
from contextlib import ExitStack, redirect_stdout
import json
import math
from pathlib import Path
import select
import sqlite3
import sys
import termios
import threading
import time
import tty

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from calib._calibration_runtime import bootstrap_runtime_paths

bootstrap_runtime_paths()

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.serialization import deserialize_message
from geometry_msgs.msg import Point, TransformStamped
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

from calib.calibrate_flat_ground import FRAMES, TOPICS
from v05.lidar_cube_core import read_xyz, stamp_ns
from scripts.rviz.vehicle_bbox_publisher import (
    VOXEL_SIZE_M, build_right_markers, right_raw_points, voxel_downsample_xyz,
)


SENSORS = ("top", "front", "left", "right")
BASE_FRAME = "base_link"


def _pose_to_mat(x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
    mat[:3, 3] = [x, y, z]
    return mat


def _quat_to_mat(x: float, y: float, z: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    mat[:3, 3] = [x, y, z]
    return mat


def load_tf_tree_from_yaml(path: Path) -> dict[tuple[str, str], np.ndarray]:
    """Load Autoware /tf_static tree YAML ({parent: {child: {x,y,z,roll,pitch,yaw}}})."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root in {path}")
    edges: dict[tuple[str, str], np.ndarray] = {}
    for parent, children in data.items():
        if not isinstance(children, dict):
            continue
        for child, vals in children.items():
            if not isinstance(vals, dict) or "x" not in vals:
                continue
            if all(k in vals for k in ("qx", "qy", "qz", "qw")):
                mat = _quat_to_mat(
                    float(vals["x"]), float(vals["y"]), float(vals["z"]),
                    float(vals["qx"]), float(vals["qy"]), float(vals["qz"]), float(vals["qw"]),
                )
            else:
                mat = _pose_to_mat(
                    float(vals["x"]), float(vals["y"]), float(vals["z"]),
                    float(vals.get("roll", 0.0)), float(vals.get("pitch", 0.0)), float(vals.get("yaw", 0.0)),
                )
            edges[(str(parent), str(child))] = mat
    if not edges:
        raise ValueError(f"No TF edges found in {path}")
    return edges


def _iter_mcap_file(mcap_path: Path, topics: tuple[str, ...]):
    from mcap.reader import make_reader

    with mcap_path.open("rb") as stream:
        for _, channel, message in make_reader(stream).iter_messages(
            topics=topics, log_time_order=False
        ):
            yield channel.topic, message.data


def _iter_db3_file(db3_path: Path, topics: tuple[str, ...]):
    conn = sqlite3.connect(db3_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        placeholders = ",".join("?" for _ in topics)
        sql = (
            f"SELECT t.name, m.data FROM messages m "
            f"JOIN topics t ON m.topic_id = t.id "
            f"WHERE t.name IN ({placeholders}) "
            f"ORDER BY m.timestamp"
        )
        cur = conn.execute(sql, topics)
        for topic_name, raw in cur:
            yield str(topic_name), bytes(raw)
    finally:
        conn.close()


def iter_bag_messages(bag_path: Path, topics: tuple[str, ...]):
    """Read (topic, raw_cdr_bytes) from a ROS 2 bag directory or single .mcap / .db3 file."""
    if bag_path.is_file():
        suf = bag_path.suffix.lower()
        if suf == ".mcap":
            yield from _iter_mcap_file(bag_path, topics)
            return
        if suf == ".db3":
            yield from _iter_db3_file(bag_path, topics)
            return
        raise ValueError(f"Unsupported bag file format: {bag_path}")

    meta_file = bag_path / "metadata.yaml"
    if meta_file.is_file():
        meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
        rel_files = meta["rosbag2_bagfile_information"]["relative_file_paths"]
        files = [bag_path / name for name in rel_files]
    else:
        files = sorted(bag_path.glob("*.mcap")) or sorted(bag_path.glob("*.db3"))
    if not files:
        raise FileNotFoundError(f"No .mcap or .db3 files found in {bag_path}")

    for f in files:
        suf = f.suffix.lower()
        if suf == ".mcap":
            yield from _iter_mcap_file(f, topics)
        elif suf == ".db3":
            yield from _iter_db3_file(f, topics)
        else:
            raise ValueError(f"Unsupported bag chunk format: {f}")


def load_tf_tree_from_bag(bag_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    """Extract all static TF edges from /tf_static in a ROS 2 MCAP/DB3 bag."""
    edges: dict[tuple[str, str], np.ndarray] = {}
    for _topic, raw in iter_bag_messages(bag_dir, ("/tf_static",)):
        msg = deserialize_message(raw, TFMessage)
        for tr in msg.transforms:
            p = tr.header.frame_id.lstrip("/")
            c = tr.child_frame_id.lstrip("/")
            t = tr.transform.translation
            q = tr.transform.rotation
            edges[(p, c)] = _quat_to_mat(t.x, t.y, t.z, q.x, q.y, q.z, q.w)
    if not edges:
        raise ValueError(f"No /tf_static transforms found in {bag_dir}")
    return edges


def resolve_from_base(edges: dict[tuple[str, str], np.ndarray], base: str = BASE_FRAME) -> dict[str, np.ndarray]:
    """Compute T_base_frame for every reachable frame in TF tree."""
    adj: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (p, c), mat in edges.items():
        adj.setdefault(p, []).append((c, mat))
        adj.setdefault(c, []).append((p, np.linalg.inv(mat)))
    mats: dict[str, np.ndarray] = {base: np.eye(4, dtype=np.float64)}
    queue = deque([base])
    while queue:
        cur = queue.popleft()
        for nxt, rel in adj.get(cur, []):
            if nxt not in mats:
                mats[nxt] = mats[cur] @ rel
                queue.append(nxt)
    return mats


class BagTimeline:
    """Fast random-access time-indexed reader for ROS 2 .mcap and .db3 bags."""

    def __init__(self, bag_path: Path) -> None:
        self.bag_path = bag_path
        self.topic_to_sensor = dict(TOPICS)
        self.topics = tuple(self.topic_to_sensor.keys())
        self.frame_ids: dict[str, str] = {s: FRAMES[s] for s in SENSORS}
        self._mcap_entries: list[tuple[Path, int, int, object, object]] = []
        self._db3_entries: list[tuple[Path, int, int, sqlite3.Connection]] = []
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self._max_cache = 40
        self._mcap_window = None
        try:
            self._open_files()
        except Exception:
            self.close()
            raise

    def _open_files(self) -> None:
        if self.bag_path.is_file():
            files = [self.bag_path]
        else:
            meta_file = self.bag_path / "metadata.yaml"
            if meta_file.is_file():
                meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
                files = [self.bag_path / name for name in meta["rosbag2_bagfile_information"]["relative_file_paths"]]
            else:
                files = sorted(self.bag_path.glob("*.mcap")) or sorted(self.bag_path.glob("*.db3"))
        if not files:
            raise FileNotFoundError(f"No .mcap or .db3 files found in {self.bag_path}")

        starts: list[int] = []
        ends: list[int] = []
        for f in files:
            suf = f.suffix.lower()
            if suf == ".mcap":
                from mcap.reader import make_reader

                stream = f.open("rb")
                reader = make_reader(stream)
                summary = reader.get_summary()
                if summary is not None and summary.statistics is not None:
                    s_ns = int(summary.statistics.message_start_time)
                    e_ns = int(summary.statistics.message_end_time)
                else:
                    s_ns, e_ns = 0, 0
                self._mcap_entries.append((f, s_ns, e_ns, stream, reader))
                if s_ns > 0 and e_ns >= s_ns:
                    starts.append(s_ns)
                    ends.append(e_ns)
            elif suf == ".db3":
                conn = sqlite3.connect(f.resolve().as_uri() + "?mode=ro&immutable=1", uri=True,
                                       check_same_thread=False)
                row = conn.execute("SELECT MIN(timestamp), MAX(timestamp) FROM messages").fetchone()
                s_ns, e_ns = (int(row[0]), int(row[1])) if row and row[0] is not None else (0, 0)
                self._db3_entries.append((f, s_ns, e_ns, conn))
                if s_ns > 0 and e_ns >= s_ns:
                    starts.append(s_ns)
                    ends.append(e_ns)

        if not starts:
            raise ValueError(f"Could not determine time range from {self.bag_path}")
        self.start_ns = min(starts)
        self.end_ns = max(ends)
        self.duration_s = max(0.0, (self.end_ns - self.start_ns) / 1e9)

    def close(self) -> None:
        for _, _, _, stream, _ in self._mcap_entries:
            try:
                stream.close()
            except Exception:
                pass
        for _, _, _, conn in self._db3_entries:
            try:
                conn.close()
            except Exception:
                pass
        self._mcap_entries.clear()
        self._db3_entries.clear()

    def read_frame_at(self, rel_s: float, *, interrupted=None) -> dict[str, np.ndarray] | None:
        """Only automatic playback may abandon an in-flight read for a command."""
        if interrupted and interrupted():
            return None
        rel_clamped = max(0.0, min(self.duration_s, float(rel_s)))
        # Two bookmarks in one tenth of a second can straddle a frame boundary.
        key = self.start_ns + round(rel_clamped * 1e9)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        target_ns = key
        win_start = max(self.start_ns, target_ns - 140_000_000)
        win_end = min(self.end_ns + 1, target_ns + 140_000_000)

        # Only decode the nearest usable return. A 280 ms window normally
        # contains multiple full scans per sensor. Keep the original tie order.
        candidates = {sensor: [] for sensor in SENSORS}

        def _consider(topic: str, raw: bytes, log_ns: int) -> None:
            sensor = self.topic_to_sensor.get(topic)
            if sensor is not None:
                candidates[sensor].append((abs(log_ns - target_ns), raw))

        for _, s_ns, e_ns, _stream, reader in self._mcap_entries:
            if e_ns < win_start or s_ns > win_end:
                continue
            # Consecutive 100 ms ticks overlap by 180 ms. Reuse one window
            # of raw records during forward playback, keeping file order for
            # random seeks and split bags.
            rolling = interrupted is not None and len(self._mcap_entries) == 1
            start = win_start
            records = []
            if rolling and self._mcap_window:
                left, right, previous = self._mcap_window
                if left <= win_start < right <= win_end:
                    records = [rec for rec in previous if rec[2] >= win_start]
                    start = right
            if start < win_end:
                for _, channel, message in reader.iter_messages(
                    topics=self.topics, start_time=start, end_time=win_end, log_time_order=False
                ):
                    if interrupted and interrupted():
                        return None
                    records.append((channel.topic, message.data, int(message.log_time)))
            if rolling:
                self._mcap_window = (win_start, win_end, records)
            for record in records:
                _consider(*record)

        if self._db3_entries:
            placeholders = ",".join("?" for _ in self.topics)
            sql = (
                f"SELECT t.name, m.data, m.timestamp FROM messages m "
                f"JOIN topics t ON m.topic_id = t.id "
                f"WHERE t.name IN ({placeholders}) AND m.timestamp BETWEEN ? AND ? "
                f"ORDER BY m.timestamp"
            )
            params = (*self.topics, win_start, win_end)
            for _, s_ns, e_ns, conn in self._db3_entries:
                if e_ns < win_start or s_ns > win_end:
                    continue
                for topic_name, raw, ts in conn.execute(sql, params):
                    if interrupted and interrupted():
                        return None
                    _consider(str(topic_name), bytes(raw), int(ts))

        clouds = {}
        frame_ids = {}
        for sensor, scans in candidates.items():
            clouds[sensor] = np.empty((0, 3), dtype=np.float32)
            for _, raw in sorted(scans, key=lambda scan: scan[0]):
                if interrupted and interrupted():
                    return None
                msg = deserialize_message(raw, PointCloud2)
                xyz = read_xyz(msg)  # already removes non-finite points
                if xyz.size:
                    clouds[sensor] = xyz.astype(np.float32, copy=False)
                    fid = msg.header.frame_id.lstrip("/")
                    if fid:
                        frame_ids[sensor] = fid
                    break
        if interrupted and interrupted():
            return None
        self.frame_ids.update(frame_ids)
        self._cache[key] = clouds
        if len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        return clouds


def load_clouds_from_bag(
    bag_dir: Path,
    *,
    offset_s: float = 1.0,
    num_frames: int = 3,
) -> tuple[dict[str, np.ndarray], dict[str, str], float]:
    """Read synchronized native sensor-frame clouds around offset_s from MCAP bag."""
    topic_to_sensor = dict(TOPICS)
    collected: dict[str, list[np.ndarray]] = {s: [] for s in SENSORS}
    frame_ids: dict[str, str] = {s: FRAMES[s] for s in SENSORS}
    t0_ns: int | None = None
    target_ns: int | None = None

    for topic, raw in iter_bag_messages(bag_dir, tuple(topic_to_sensor.keys())):
        sensor = topic_to_sensor.get(topic)
        if sensor is None:
            continue
        msg = deserialize_message(raw, PointCloud2)
        msg_ns = stamp_ns(msg.header.stamp)
        if t0_ns is None:
            t0_ns = msg_ns
            target_ns = t0_ns + int(offset_s * 1e9)
        if msg_ns < target_ns:
            continue
        if len(collected[sensor]) >= num_frames:
            if all(len(collected[s]) >= num_frames for s in SENSORS):
                break
            continue
        xyz = read_xyz(msg)
        if xyz.size == 0:
            continue
        collected[sensor].append(xyz.astype(np.float32, copy=False))
        fid = getattr(msg.header, "frame_id", "").lstrip("/")
        if fid:
            frame_ids[sensor] = fid
        if all(len(collected[s]) >= num_frames for s in SENSORS):
            break

    clouds: dict[str, np.ndarray] = {}
    for s in SENSORS:
        if collected[s]:
            clouds[s] = np.concatenate(collected[s], axis=0)
        else:
            clouds[s] = np.empty((0, 3), dtype=np.float32)
    return clouds, frame_ids, offset_s


def make_pointcloud2(points: np.ndarray, frame_id: str, stamp) -> PointCloud2:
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


def format_diff_table(
    old_edges: dict[tuple[str, str], np.ndarray],
    new_edges: dict[tuple[str, str], np.ndarray],
    frame_ids: dict[str, str],
) -> str:
    old_base = resolve_from_base(old_edges)
    new_base = resolve_from_base(new_edges)
    lines = ["=== OLD -> NEW 外参变化速览 (在 base_link 下) ==="]
    lines.append(f"{'Frame':<24} {'dx(cm)':>8} {'dy(cm)':>8} {'dz(cm)':>8} {'|dt|(cm)':>9} {'dAngle(°)':>10}")
    check_frames = ["sensor_kit_base_link"] + [frame_ids[s] for s in SENSORS]
    for f in check_frames:
        if f not in old_base or f not in new_base:
            continue
        t_old, t_new = old_base[f], new_base[f]
        dt = (t_new[:3, 3] - t_old[:3, 3]) * 100.0
        dt_norm = float(np.linalg.norm(dt))
        r_rel = t_old[:3, :3].T @ t_new[:3, :3]
        ang_deg = float(np.degrees(Rotation.from_matrix(r_rel).magnitude()))
        lines.append(f"{f:<24} {dt[0]:+8.2f} {dt[1]:+8.2f} {dt[2]:+8.2f} {dt_norm:9.2f} {ang_deg:10.3f}")
    return "\n".join(lines)


class OfflineABNode(Node):
    def __init__(
        self,
        clouds: dict[str, np.ndarray],
        frame_ids: dict[str, str],
        old_edges: dict[tuple[str, str], np.ndarray],
        new_edges: dict[tuple[str, str], np.ndarray],
        old_label: str,
        new_label: str,
        initial_mode: str = "new",
        timeline: BagTimeline | None = None,
        start_time_s: float = 0.0,
        play_rate: float = 1.0,
        controlled: bool = False,
        autoplay: bool = True,
    ) -> None:
        super().__init__("aps_offline_ab_rviz")
        self.clouds = clouds
        self.frame_ids = frame_ids
        self.trees = {"old": old_edges, "new": new_edges}
        self.labels = {"old": old_label, "new": new_label}
        self.resolved = {k: resolve_from_base(v) for k, v in self.trees.items()}
        self.mode = initial_mode
        self.auto_blink = False
        self._last_blink = time.monotonic()
        self._lock = threading.Lock()

        # Dynamic playback state (enabled when timeline is provided)
        self.timeline = timeline
        self.controlled = controlled
        self.control_pending = None
        self.playing = timeline is not None and autoplay
        self.cur_time_s = float(start_time_s)
        self.play_rates = (0.25, 0.5, 1.0, 2.0)
        self.play_rate = float(play_rate)
        self._last_step_wall = time.monotonic()
        self._last_pub_wall = 0.0

        # Precompute fused base_link clouds + raw right 40cm hemisphere for both OLD and NEW
        self.fused: dict[str, np.ndarray] = {}
        self.bboxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
        self.right_raw_pts: dict[str, np.ndarray] = {}
        self.right_centers: dict[str, tuple[float, float, float] | None] = {}
        self._rebuild_cloud_messages()

        tf_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        pc_qos = QoSProfile(
            depth=2,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        marker_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.tf_pub = self.create_publisher(TFMessage, "/tf_static", tf_qos)
        self.pc_pubs = {
            s: self.create_publisher(PointCloud2, f"/aps_calib_check/raw_voxel/{s}/pointcloud", pc_qos)
            for s in SENSORS
        }
        self.concat_pub = self.create_publisher(PointCloud2, "/sensing/lidar/concatenated/pointcloud", pc_qos)
        self.bbox_pub = self.create_publisher(MarkerArray, "/aps_calib_check/vehicle_bbox", marker_qos)
        self.right_raw_pc_pub = self.create_publisher(
            PointCloud2, "/aps_calib_check/right_raw_40cm/pointcloud", pc_qos
        )
        self.right_raw_marker_pub = self.create_publisher(
            MarkerArray, "/aps_calib_check/right_raw_40cm/marker", marker_qos
        )

        self.publish_all()
        timer_period = 0.05 if self.timeline is not None or controlled else 1.0
        self.timer = self.create_timer(timer_period, self._on_timer)

    def _rebuild_cloud_messages(self) -> None:
        for mode in ("old", "new"):
            self.fused[mode], self.bboxes[mode], self.right_raw_pts[mode], self.right_centers[mode] = (
                self._build_fused_and_bbox(mode)
            )
        init_stamp = self.get_clock().now().to_msg()
        self.sensor_pc_msgs = {
            s: make_pointcloud2(voxel_downsample_xyz(self.clouds[s], VOXEL_SIZE_M), self.frame_ids[s], init_stamp)
            for s in SENSORS
            if self.clouds[s].size > 0
        }
        self.fused_pc_msgs = {
            mode: make_pointcloud2(self.fused[mode], BASE_FRAME, init_stamp)
            for mode in ("old", "new")
        }
        self.right_raw_pc_msgs = {
            mode: make_pointcloud2(self.right_raw_pts[mode], BASE_FRAME, init_stamp)
            for mode in ("old", "new")
        }

    def _print_status(self) -> None:
        if self.controlled:
            return
        if self.timeline is not None:
            st = f"PLAY {self.play_rate:g}x" if self.playing else "PAUSED"
            mtag = "OLD" if self.mode == "old" else "NEW"
            n_r = len(self.right_raw_pts.get(self.mode, ()))
            print(
                f"\r[{st:<10}] t={self.cur_time_s:6.1f}s / {self.timeline.duration_s:5.1f}s | "
                f"[{mtag}] | right40cm={n_r:5d} pts        ",
                end="",
                flush=True,
            )
        else:
            tag = "OLD (旧/原厂外参)" if self.mode == "old" else "NEW (新/标定外参)"
            print(f"\r>>> 当前外参: [{tag}]  ({self.labels[self.mode]})                    ", flush=True)

    def seek_to(self, target_s: float, *, pause: bool = False, interrupted=None) -> None:
        if self.timeline is None:
            return
        with self._lock:
            target = max(0.0, min(self.timeline.duration_s, float(target_s)))
            clouds = self.timeline.read_frame_at(target, interrupted=interrupted)
            if clouds is None:
                return  # keep the last published timestamp and all four clouds
            self.cur_time_s = target
            if pause:
                self.playing = False
            self.clouds = clouds
            self._rebuild_cloud_messages()
            self._last_step_wall = time.monotonic()
        self.publish_all()
        self._print_status()

    def step_by(self, delta_s: float, *, pause: bool = False) -> None:
        if self.timeline is None:
            return
        self.seek_to(self.cur_time_s + delta_s, pause=pause)

    def toggle_play(self) -> None:
        if self.timeline is None:
            return
        with self._lock:
            self.playing = not self.playing
            if self.playing and self.cur_time_s >= self.timeline.duration_s - 0.05:
                self.cur_time_s = 0.0
            self._last_step_wall = time.monotonic()
        self._print_status()

    def change_rate(self, direction: int) -> None:
        if self.timeline is None:
            return
        with self._lock:
            idx = min(range(len(self.play_rates)), key=lambda i: abs(self.play_rates[i] - self.play_rate))
            idx = max(0, min(len(self.play_rates) - 1, idx + direction))
            self.play_rate = self.play_rates[idx]
        self._print_status()

    def _build_fused_and_bbox(
        self, mode: str
    ) -> tuple[
        np.ndarray,
        tuple[tuple[float, float, float], tuple[float, float, float]],
        np.ndarray,
        tuple[float, float, float] | None,
    ]:
        mats = self.resolved[mode]
        pts_for_bbox = [(0.0, 0.0, 0.0)]
        for s in SENSORS:
            fid = self.frame_ids[s]
            if fid in mats:
                t = mats[fid][:3, 3]
                pts_for_bbox.append((float(t[0]), float(t[1]), float(t[2])))
        arr = np.asarray(pts_for_bbox, dtype=np.float64)
        bmin = tuple(float(v) for v in arr.min(axis=0))
        bmax = tuple(float(v) for v in arr.max(axis=0))

        # Crop box slightly around sensor footprint to mimic self_cropped
        cmin = np.array([bmin[0] - 0.15, bmin[1] - 0.10, -0.50], dtype=np.float32)
        cmax = np.array([bmax[0] + 0.10, bmax[1] + 0.10, bmax[2] + 0.20], dtype=np.float32)

        fused_chunks = []
        right_raw_pts = np.empty((0, 3), dtype=np.float32)
        right_center: tuple[float, float, float] | None = None
        for s in SENSORS:
            fid = self.frame_ids[s]
            pts = self.clouds[s]
            if pts.size == 0 or fid not in mats:
                continue
            mat = mats[fid]
            rot = mat[:3, :3].astype(np.float32)
            tr = mat[:3, 3].astype(np.float32)
            offsets = pts @ rot.T
            if s == "right":
                right_center = (float(tr[0]), float(tr[1]), float(tr[2]))
                right_raw_pts = right_raw_points(offsets, tr)

            # Only the fused display cuts near/far returns. Keep raw inputs intact.
            dist2 = np.einsum("ij,ij->i", pts, pts)
            world = offsets[(dist2 > 0.04) & (dist2 <= 40.0 ** 2)] + tr
            in_self = (
                (world[:, 0] >= cmin[0]) & (world[:, 0] <= cmax[0])
                & (world[:, 1] >= cmin[1]) & (world[:, 1] <= cmax[1])
                & (world[:, 2] >= cmin[2]) & (world[:, 2] <= cmax[2])
            )
            fused_chunks.append(world[~in_self])
        fused = np.concatenate(fused_chunks, axis=0) if fused_chunks else np.empty((0, 3), dtype=np.float32)
        return fused, (bmin, bmax), right_raw_pts, right_center

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode
        self.publish_all()
        self._print_status()

    def toggle_mode(self) -> None:
        with self._lock:
            nxt = "old" if self.mode == "new" else "new"
        self.set_mode(nxt)

    def _on_timer(self) -> None:
        now = time.monotonic()
        if self.auto_blink and (now - self._last_blink) >= 2.0:
            self._last_blink = now
            self.toggle_mode()
            return
        if self.timeline is not None:
            if self.playing:
                step_wall = 0.1 / max(self.play_rate, 0.1)
                if (now - self._last_step_wall) >= step_wall:
                    if self.controlled:
                        # Account for decode and rebuild time when playback costs more than a frame.
                        steps = int((now - self._last_step_wall) / step_wall)
                        tick = self._last_step_wall + steps * step_wall
                        nxt = min(self.timeline.duration_s, self.cur_time_s + steps * 0.1)
                        self.seek_to(nxt, pause=nxt >= self.timeline.duration_s,
                                     interrupted=self.control_pending)
                        self._last_step_wall = tick
                        return
                    nxt = self.cur_time_s + 0.1
                    if nxt > self.timeline.duration_s:
                        self.playing = False
                        self._print_status()
                    else:
                        self.seek_to(nxt, pause=False)
            elif (now - self._last_pub_wall) >= 1.0:
                self.publish_all()
            return
        if not self.controlled or now - self._last_pub_wall >= 1.0:
            self.publish_all()

    def publish_all(self) -> None:
        if not rclpy.ok():
            return
        with self._lock:
            mode = self.mode
            sensor_msgs = self.sensor_pc_msgs
            fused_msg = self.fused_pc_msgs[mode]
            right_msg = self.right_raw_pc_msgs[mode]
            bbox = self.bboxes[mode]
            rc = self.right_centers[mode]
            right_cnt = len(self.right_raw_pts[mode])
            cur_t = self.cur_time_s
        self._last_pub_wall = time.monotonic()
        stamp = self.get_clock().now().to_msg()

        # 1. /tf_static
        tf_msg = TFMessage()
        for (parent, child), mat in self.trees[mode].items():
            tr = TransformStamped()
            tr.header.stamp = stamp
            tr.header.frame_id = parent
            tr.child_frame_id = child
            tr.transform.translation.x = float(mat[0, 3])
            tr.transform.translation.y = float(mat[1, 3])
            tr.transform.translation.z = float(mat[2, 3])
            q = Rotation.from_matrix(mat[:3, :3]).as_quat()
            tr.transform.rotation.x = float(q[0])
            tr.transform.rotation.y = float(q[1])
            tr.transform.rotation.z = float(q[2])
            tr.transform.rotation.w = float(q[3])
            tf_msg.transforms.append(tr)
        self.tf_pub.publish(tf_msg)

        # 2. Sensor-frame clouds (slight stagger in static mode; tight in playback)
        stagger = 0.004 if self.timeline is not None else 0.02
        for s, pc_msg in sensor_msgs.items():
            pc_msg.header.stamp = stamp
            self.pc_pubs[s].publish(pc_msg)
            if not self.controlled:
                time.sleep(stagger)

        # 3. Fused base_link cloud for Concatenated_Z_Height + raw right 40cm hemisphere
        fused_msg.header.stamp = stamp
        self.concat_pub.publish(fused_msg)

        right_msg.header.stamp = stamp
        self.right_raw_pc_pub.publish(right_msg)

        # 4. Translucent vehicle bbox with distinct OLD (orange) / NEW (cyan) color & label
        (min_x, min_y, min_z), (max_x, max_y, max_z) = bbox
        lx = max(max_x - min_x, 0.05)
        ly = max(max_y - min_y, 0.05)
        lz = max(max_z - min_z, 0.05)
        cx, cy, cz = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y), 0.5 * (min_z + max_z)

        is_old = mode == "old"
        col = (1.0, 0.55, 0.15) if is_old else (0.15, 0.85, 1.0)
        edge_col = (1.0, 0.70, 0.20) if is_old else (0.30, 0.95, 1.0)
        time_suffix = f"  t={cur_t:.1f}s/{self.timeline.duration_s:.1f}s" if self.timeline is not None else ""
        mode_text = (
            f"[OLD / Factory]{time_suffix}  {lx:.2f}x{ly:.2f}x{lz:.2f}m"
            if is_old
            else f"[NEW / Calibrated]{time_suffix}  {lx:.2f}x{ly:.2f}x{lz:.2f}m"
        )

        arr = MarkerArray()
        cube = Marker()
        cube.header.frame_id = BASE_FRAME
        cube.header.stamp = stamp
        cube.ns = "vehicle_bbox"
        cube.id = 0
        cube.type = Marker.CUBE
        cube.action = Marker.ADD
        cube.pose.position.x, cube.pose.position.y, cube.pose.position.z = cx, cy, cz
        cube.pose.orientation.w = 1.0
        cube.scale.x, cube.scale.y, cube.scale.z = lx, ly, lz
        cube.color.r, cube.color.g, cube.color.b, cube.color.a = col[0], col[1], col[2], 0.22
        arr.markers.append(cube)

        wire = Marker()
        wire.header.frame_id = BASE_FRAME
        wire.header.stamp = stamp
        wire.ns = "vehicle_bbox"
        wire.id = 1
        wire.type = Marker.LINE_LIST
        wire.action = Marker.ADD
        wire.pose.orientation.w = 1.0
        wire.scale.x = 0.015
        wire.color.r, wire.color.g, wire.color.b, wire.color.a = edge_col[0], edge_col[1], edge_col[2], 0.90
        corners = [
            (min_x, min_y, min_z), (max_x, min_y, min_z),
            (max_x, max_y, min_z), (min_x, max_y, min_z),
            (min_x, min_y, max_z), (max_x, min_y, max_z),
            (max_x, max_y, max_z), (min_x, max_y, max_z),
        ]
        for i, j in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
            wire.points.append(Point(x=corners[i][0], y=corners[i][1], z=corners[i][2]))
            wire.points.append(Point(x=corners[j][0], y=corners[j][1], z=corners[j][2]))
        arr.markers.append(wire)

        arrow = Marker()
        arrow.header.frame_id = BASE_FRAME
        arrow.header.stamp = stamp
        arrow.ns = "vehicle_bbox"
        arrow.id = 2
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD
        arrow.points = [Point(x=0.0, y=0.0, z=0.05), Point(x=max(max_x, 0.5), y=0.0, z=0.05)]
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.03, 0.08, 0.12
        arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.0, 0.85, 0.10, 0.90
        arr.markers.append(arrow)

        label = Marker()
        label.header.frame_id = BASE_FRAME
        label.header.stamp = stamp
        label.ns = "vehicle_bbox"
        label.id = 3
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x, label.pose.position.y, label.pose.position.z = cx, cy, max_z + 0.22
        label.pose.orientation.w = 1.0
        label.scale.z = 0.16
        label.color.r, label.color.g, label.color.b, label.color.a = edge_col[0], edge_col[1], edge_col[2], 0.98
        label.text = mode_text
        arr.markers.append(label)

        self.bbox_pub.publish(arr)

        if rc is not None:
            self.right_raw_marker_pub.publish(
                build_right_markers(BASE_FRAME, stamp, rc, right_cnt)
            )


def keyboard_loop(node: OfflineABNode, stop_event: threading.Event) -> None:
    if not sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.15)
            if not r:
                continue
            ch = sys.stdin.read(1)
            # Handle arrow keys (\x1b[D = Left, \x1b[C = Right)
            if ch == "\x1b":
                if select.select([sys.stdin], [], [], 0.02)[0]:
                    ch2 = sys.stdin.read(1)
                    if ch2 == "[" and select.select([sys.stdin], [], [], 0.02)[0]:
                        ch3 = sys.stdin.read(1)
                        if node.timeline is not None:
                            if ch3 == "D":
                                node.step_by(-1.0)
                            elif ch3 == "C":
                                node.step_by(+1.0)
                continue

            if ch == "1":
                node.auto_blink = False
                node.set_mode("old")
            elif ch == "2":
                node.auto_blink = False
                node.set_mode("new")
            elif ch in ("t", "T"):
                node.auto_blink = False
                node.toggle_mode()
            elif ch == " ":
                if node.timeline is not None:
                    node.toggle_play()
                else:
                    node.auto_blink = False
                    node.toggle_mode()
            elif ch in ("a", "A"):
                node.auto_blink = not node.auto_blink
                node._last_blink = time.monotonic()
                state = "开启 (每 2 秒自动交替 OLD <-> NEW)" if node.auto_blink else "关闭"
                print(f"\r>>> 自动闪烁对比: {state}                                ", flush=True)
            elif node.timeline is not None and ch in ("j", "J"):
                node.step_by(-1.0)
            elif node.timeline is not None and ch in ("l", "L"):
                node.step_by(+1.0)
            elif node.timeline is not None and ch == "[":
                node.step_by(-5.0)
            elif node.timeline is not None and ch == "]":
                node.step_by(+5.0)
            elif node.timeline is not None and ch == ",":
                node.step_by(-0.1, pause=True)
            elif node.timeline is not None and ch == ".":
                node.step_by(+0.1, pause=True)
            elif node.timeline is not None and ch == "-":
                node.change_rate(-1)
            elif node.timeline is not None and ch in ("=", "+"):
                node.change_rate(+1)
            elif node.timeline is not None and ch in ("r", "R"):
                node.seek_to(0.0, pause=False)
            elif ch in ("q", "Q", "\x03"):
                stop_event.set()
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def save_static_snapshot(
    out_path: Path,
    clouds: dict[str, np.ndarray],
    frame_ids: dict[str, str],
    old_edges: dict[tuple[str, str], np.ndarray],
    source_desc: str,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "meta_json": np.array(
            yaml.safe_dump(
                {
                    "source": source_desc,
                    "frame_ids": frame_ids,
                    "tf_edges": [
                        {"parent": p, "child": c, "matrix": m.tolist()}
                        for (p, c), m in old_edges.items()
                    ],
                },
                sort_keys=False,
            )
        )
    }
    for s in SENSORS:
        payload[f"cloud_{s}"] = np.ascontiguousarray(clouds[s], dtype=np.float32)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_static_snapshot(
    npz_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[tuple[str, str], np.ndarray], str]:
    with np.load(npz_path, allow_pickle=False) as data:
        meta = yaml.safe_load(str(data["meta_json"]))
        frame_ids = {s: str(meta["frame_ids"][s]) for s in SENSORS}
        old_edges: dict[tuple[str, str], np.ndarray] = {}
        for item in meta.get("tf_edges", []):
            old_edges[(str(item["parent"]), str(item["child"]))] = np.asarray(item["matrix"], dtype=np.float64)
        clouds = {s: np.asarray(data[f"cloud_{s}"], dtype=np.float32) for s in SENSORS}
        source_desc = str(meta.get("source", npz_path.name))
    return clouds, frame_ids, old_edges, source_desc


def validate_command(cmd, last_seq):
    """Wire format: {cmd, seq, t|abs_ns|delta|speed|mode|enabled}."""
    if not isinstance(cmd, dict) or type(cmd.get("seq")) is not int or cmd["seq"] <= last_seq:
        raise ValueError("seq 必须是递增整数")
    op = cmd.get("cmd")

    def number(key):
        value = cmd.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} 必须是有限数值")
        return value

    if op == "seek":
        if "abs_ns" in cmd:
            if type(cmd["abs_ns"]) is not int or "t" in cmd or not 0 <= cmd["abs_ns"] < 2**64:
                raise ValueError("请单独指定整数 abs_ns")
        else:
            number("t")
    elif op == "step":
        number("delta")
    elif op == "speed":
        if not 0.25 <= number("speed") <= 2:
            raise ValueError("倍速范围为 0.25–2")
    elif op == "mode":
        if cmd.get("mode") not in ("old", "new"):
            raise ValueError("mode 必须是 old 或 new")
    elif op == "blink":
        if type(cmd.get("enabled")) is not bool:
            raise ValueError("enabled 必须为布尔值")
    elif op not in ("play", "pause", "quit"):
        raise ValueError("未知播放命令")


class Control:
    """Single producer, ROS-thread consumer. Only the consumer writes stdout."""

    def __init__(self, output):
        self.output = output
        self.pending = deque()
        self.lock = threading.Lock()
        self.seq = 0
        self.last_emit = 0.0
        self.timeline = None
        self.node = None
        self.diff = ""

    def read(self, stream):
        last = 0
        for line in stream:
            cmd = None
            try:
                cmd = json.loads(line)
                validate_command(cmd, last)
                last = cmd["seq"]
            except (ValueError, OverflowError, RecursionError) as exc:
                seq = cmd.get("seq") if isinstance(cmd, dict) else None
                cmd = dict(cmd="error", seq=seq if type(seq) is int else last, message=str(exc))
            with self.lock:
                if cmd["cmd"] == "seek" and self.pending and self.pending[-1]["cmd"] == "seek":
                    self.pending.pop()
                self.pending.append(cmd)
            if cmd["cmd"] == "quit":
                return
        with self.lock:
            self.pending.append(dict(cmd="quit", seq=last))

    def emit(self, event, **extra):
        tl, node = self.timeline, self.node
        t = node.cur_time_s if node else 0.0
        start = tl.start_ns if tl else 0
        data = dict(event=event, seq=self.seq, t=t, start_ns=start, abs_ns=start + round(t * 1e9),
                    duration=tl.duration_s if tl else 0.0, paused=not (node and node.playing),
                    mode=node.mode if node else "new", blink=bool(node and node.auto_blink),
                    speed=node.play_rate if node else 1.0, diff_summary=self.diff)
        if node:
            data["points"] = {s: len(x) for s, x in node.clouds.items()}
        data.update(extra)
        print("APS_AB_JSON " + json.dumps(data, ensure_ascii=False, allow_nan=False),
              file=self.output, flush=True)
        self.last_emit = time.monotonic()

    def process(self):
        node = self.node
        with self.lock:
            cmd = self.pending.popleft() if self.pending else None
        if cmd is None:
            if time.monotonic() - self.last_emit >= 0.1:
                self.emit("state")
            return True
        op = cmd["cmd"]
        if op == "error":
            self.emit("error", seq=cmd["seq"], message=cmd["message"])
            return True
        self.seq = cmd["seq"]
        if op == "quit":
            node.playing = False
            self.emit("state", quitting=True)
            return False
        if op == "mode":
            node.auto_blink = False
            node.set_mode(cmd["mode"])
        elif op == "blink":
            node.auto_blink = cmd["enabled"]
            node._last_blink = time.monotonic()
        elif not self.timeline:
            self.emit("error", message="快照没有时间轴")
            return True
        elif op == "seek":
            t = ((cmd["abs_ns"] - self.timeline.start_ns) / 1e9
                 if "abs_ns" in cmd else cmd["t"])
            node.seek_to(t, pause=True)
        elif op == "step":
            node.step_by(cmd["delta"], pause=True)
        elif op == "speed":
            node.play_rate = cmd["speed"]
            node._last_step_wall = time.monotonic()
        elif node.playing != (op == "play"):
            node.toggle_play()
        self.emit("state")
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline A/B RViz2 comparator for OLD vs NEW /tf_static extrinsics.")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--bag", type=Path, help="ROS 2 MCAP bag directory containing 4 LiDAR topics (and /tf_static).")
    src_group.add_argument("--snapshot", type=Path, help="Pre-extracted static snapshot .npz file.")
    parser.add_argument("--new-yaml", type=Path, default=None, help="Calibrated *_calibrated_tf_static.yaml path.")
    parser.add_argument("--old-yaml", type=Path, default=None, help="Optional OLD /tf_static YAML (default: extracted from bag/snapshot).")
    parser.add_argument("--time", type=float, default=None, help="Seconds from bag start (static mode: 1.0s; --play mode start offset).")
    parser.add_argument("--frames", type=int, default=1, help="Number of frames per LiDAR to accumulate in static mode (default: 1).")
    parser.add_argument("--play", action="store_true", help="Dynamic playback mode: play entire bag with pause/seek/step/speed + live OLD/NEW toggle.")
    parser.add_argument("--rate", type=float, default=1.0, help="Initial playback speed multiplier in --play mode (default: 1.0).")
    parser.add_argument("--save-snapshot", type=Path, default=None, help="Save extracted static clouds + old /tf_static to .npz and optionally exit if --new-yaml omitted.")
    parser.add_argument("--initial", choices=("old", "new"), default="new", help="Initial extrinsics mode (default: new).")
    parser.add_argument("--control-stdin", action="store_true", help="Line-delimited JSON control instead of keyboard.")
    args = parser.parse_args()
    if args.time is None:
        args.time = 0.0 if args.play else 1.0
    elif not args.control_stdin and args.play and args.time == 1.0:
        args.time = 0.0  # Original keyboard CLI treats 1.0 as the default.
    control = Control(sys.stdout) if args.control_stdin else None
    with ExitStack() as stack:
        if control:
            stack.enter_context(redirect_stdout(sys.stderr))
        try:
            return run(args, control, stack)
        except (Exception, SystemExit) as exc:
            if not control:
                raise
            control.emit("error", message=str(exc))
            return 1


def run(args, control, stack):
    timeline = None
    if args.play and not args.bag:
        raise SystemExit("错误: --play 动态播放模式需要传入 --bag (.mcap/.db3 录包或目录)")
    if args.snapshot:
        if control:
            control.emit("loading")
        print(f"[offline_ab] 正在加载静止点云快照: {args.snapshot} ...", flush=True)
        clouds, frame_ids, bag_old_edges, old_default_label = load_static_snapshot(args.snapshot)
        start_t = 0.0
    else:
        if control:
            control.emit("indexing")
        if args.play or control:
            print(f"[offline_ab] 正在索引录包时间轴: {args.bag} ...", flush=True)
            timeline = BagTimeline(args.bag)
            stack.callback(timeline.close)
            if control:
                control.timeline = timeline
                control.emit("loading")
            start_t = max(0.0, min(timeline.duration_s, args.time))
            clouds = timeline.read_frame_at(start_t)
            frame_ids = timeline.frame_ids
            print(f"[offline_ab] 时间轴就绪: 总时长 {timeline.duration_s:.1f}s (起点 t={start_t:.1f}s)", flush=True)
        else:
            print(f"[offline_ab] 正在读取录包静止片段: {args.bag} (t={args.time}s, frames={args.frames}) ...", flush=True)
            clouds, frame_ids, start_t = load_clouds_from_bag(args.bag, offset_s=args.time, num_frames=args.frames)
        bag_old_edges = {} if args.old_yaml else load_tf_tree_from_bag(args.bag)
        old_default_label = f"{args.bag.name} (/tf_static)"

    if args.old_yaml:
        bag_old_edges = load_tf_tree_from_yaml(args.old_yaml)
        old_default_label = args.old_yaml.name
    counts = ", ".join(f"{s}:{clouds[s].shape[0]}" for s in SENSORS)
    print(f"[offline_ab] 点云就绪 ({counts})", flush=True)

    if args.save_snapshot is not None:
        saved = save_static_snapshot(
            args.save_snapshot,
            clouds,
            frame_ids,
            bag_old_edges,
            f"{args.bag.name} (t={args.time}s, frames={args.frames})" if args.bag else str(args.snapshot),
        )
        size_mb = saved.stat().st_size / (1024 * 1024)
        print(f"[offline_ab] 已保存静止点云文件: {saved} ({size_mb:.2f} MB)", flush=True)
        if args.new_yaml is None:
            return 0

    if args.new_yaml is None:
        raise SystemExit("错误: 运行 RViz 对比时必须提供 --new-yaml")

    old_edges, old_label = bag_old_edges, old_default_label
    new_edges = load_tf_tree_from_yaml(args.new_yaml)
    new_label = args.new_yaml.name
    diff = format_diff_table(old_edges, new_edges, frame_ids)
    print(diff, flush=True)
    if control:
        control.diff = diff
        for name, edges in (("OLD", old_edges), ("NEW", new_edges)):
            missing = set(frame_ids.values()) - resolve_from_base(edges).keys()
            if missing:
                raise ValueError(f"{name} 缺少 base_link 到 {sorted(missing)} 的完整外参")
    elif timeline is not None:
        print(
            "\n动态播放按键: [Space] 播放/暂停 | [←/→] 后退/前进 1s | [[/]] 后退/前进 5s | [,/ .] 逐帧 0.1s\n"
            "              [-/=] 减速/加速 | [1] 旧外参(橙框) | [2] 新外参(青框) | [r] 重头播 | [q] 退出\n",
            flush=True,
        )
    else:
        print("\n按键控制: [1] 旧/原厂外参(橙框) | [2] 新/标定外参(青框) | [Space] 秒切 | [a] 2秒自动闪烁对比 | [q] 退出\n", flush=True)

    rclpy.init()
    stack.callback(rclpy.try_shutdown)
    node = OfflineABNode(
        clouds,
        frame_ids,
        old_edges,
        new_edges,
        old_label,
        new_label,
        initial_mode=args.initial,
        timeline=timeline,
        start_time_s=start_t,
        play_rate=args.rate,
        controlled=bool(control),
        autoplay=args.play,
    )
    stack.callback(node.destroy_node)
    stop_event = threading.Event()
    if control:
        control.node = node
        node.control_pending = lambda: bool(control.pending)
        control.emit("ready")
        reader = threading.Thread(target=control.read, args=(sys.stdin.buffer,), daemon=True)
    else:
        reader = threading.Thread(target=keyboard_loop, args=(node, stop_event), daemon=True)
    reader.start()
    try:
        while rclpy.ok() and not stop_event.is_set():
            if control:
                if not control.process():
                    break
                # Do not insert another costly playback tick between commands.
                if control.pending:
                    continue
            rclpy.spin_once(node, timeout_sec=0.01 if control else 0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        if "context is invalid" not in str(exc):
            raise
    finally:
        stop_event.set()
        if not control:
            reader.join(timeout=0.3)
        print("", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
