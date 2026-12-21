"""In-memory Airy Mod-4 periodic range bias estimation and compensation for MCAP bags."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from v05.v05_channel_bias import _extract_roi_planes, _field_dtype, _read_xyz_channel

from ._calibration_runtime import check_cancel, writable_output
from .calibrate_flat_ground import TOPICS
from .calibrate_four_lidars_joint import DEFAULT_ARTIFACTS_NAME, fingerprint, write_json

AIRY_SENSORS = ("front", "left", "right")
AIRY_TOPICS = {topic: sensor for topic, sensor in TOPICS.items() if sensor in AIRY_SENSORS}

SCHEMA_VERSION = 1
DEFAULT_MAX_FRAMES = 4
DEFAULT_MIN_RANGE_M = 0.4
DEFAULT_MAX_RANGE_M = 6.0
DEFAULT_PLANE_THRESHOLD_M = 0.045
DEFAULT_MIN_COS_INC = 0.35
DEFAULT_MIN_PHASE_SAMPLES = 30
DEFAULT_MIN_BLOCKS = 4
DEFAULT_MIN_PTP_MM = 6.0
DEFAULT_CLIP_MM = 20.0
DEFAULT_BLOCK_START = 8
DEFAULT_BLOCK_STOP = 76
DEFAULT_PAD_NS = 1_000_000_000


def apply_mod4_bias(xyz, channels, bias_4_m):
    """Apply 4-phase radial range compensation in-place-safe vectorized numpy."""
    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must be an (N, 3) array")
    if len(points) == 0:
        return points.copy()
    if channels is None:
        return points.copy()
    bias = np.asarray(bias_4_m, dtype=np.float64)
    if bias.shape != (4,):
        raise ValueError("bias_4_m must have shape (4,)")
    if not np.any(bias):
        return points.copy()
    ch = np.asarray(channels, dtype=np.int64)
    if ch.shape != (len(points),):
        raise ValueError("channels must match xyz length")
    ranges = np.linalg.norm(points, axis=1)
    corr = points.copy()
    valid = np.isfinite(ranges) & (ranges > 1e-6)
    if np.any(valid):
        r = ranges[valid]
        delta = bias[ch[valid] % 4]
        scale = (r - delta) / r
        corr[valid] = points[valid] * scale[:, None]
    return corr


def estimate_mod4_from_points(
    xyz,
    channels,
    *,
    min_range_m: float = DEFAULT_MIN_RANGE_M,
    max_range_m: float = DEFAULT_MAX_RANGE_M,
    plane_threshold_m: float = DEFAULT_PLANE_THRESHOLD_M,
    min_cos_inc: float = DEFAULT_MIN_COS_INC,
    min_phase_samples: int = DEFAULT_MIN_PHASE_SAMPLES,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
    min_ptp_mm: float = DEFAULT_MIN_PTP_MM,
    clip_mm: float = DEFAULT_CLIP_MM,
) -> dict:
    """Estimate zero-mean 4-phase periodic range bias (mm) from sensor-frame points."""
    pts = np.asarray(xyz, dtype=np.float64)
    ch = np.asarray(channels, dtype=np.int64)
    empty = dict(
        mod4_mm=[0.0, 0.0, 0.0, 0.0],
        applied_mod4_mm=[0.0, 0.0, 0.0, 0.0],
        ptp_mm=0.0,
        n_blocks=0,
        applied=False,
        status="insufficient_data",
    )
    if pts.ndim != 2 or pts.shape[1] != 3 or ch.shape != (len(pts),):
        return empty
    ranges = np.linalg.norm(pts, axis=1)
    keep = np.isfinite(pts).all(axis=1) & (ranges > min_range_m) & (ranges < max_range_m)
    pts = pts[keep]
    ch = ch[keep]
    if len(pts) < 1000 or int(ch.max()) < 32:
        return empty

    planes = _extract_roi_planes(
        pts,
        max_planes=1,
        threshold=plane_threshold_m,
        min_inliers=1000,
        iterations=250,
    )
    if not planes:
        return {**empty, "status": "no_dominant_plane"}

    normal, offset = planes[0]
    ranges = np.linalg.norm(pts, axis=1)
    rays = pts / np.maximum(ranges[:, None], 1e-9)
    res = pts @ normal + offset
    cos_inc = rays @ normal
    ok = (np.abs(res) <= plane_threshold_m) & (np.abs(cos_inc) >= min_cos_inc)
    if int(ok.sum()) < 500:
        return {**empty, "status": "insufficient_plane_inliers"}

    rb = 1000.0 * res[ok] / cos_inc[ok]
    ch_ok = ch[ok]
    by_ch = {}
    for c in np.unique(ch_ok):
        mc = ch_ok == c
        if int(mc.sum()) >= min_phase_samples:
            by_ch[int(c)] = float(np.median(rb[mc]))

    buckets = {0: [], 1: [], 2: [], 3: []}
    for base in range(DEFAULT_BLOCK_START, DEFAULT_BLOCK_STOP, 4):
        if all((base + k) in by_ch for k in range(4)):
            vals = [by_ch[base + k] for k in range(4)]
            mu = float(np.mean(vals))
            for k in range(4):
                buckets[k].append(vals[k] - mu)

    n_blocks = len(buckets[0])
    if n_blocks < min_blocks:
        return {**empty, "n_blocks": n_blocks, "status": "insufficient_blocks"}

    meds = np.asarray([float(np.median(buckets[k])) for k in range(4)], dtype=np.float64)
    meds -= float(np.mean(meds))
    ptp_mm = float(meds.max() - meds.min())
    clipped = np.clip(meds, -clip_mm, clip_mm)
    applied = ptp_mm >= min_ptp_mm
    applied_mm = clipped.tolist() if applied else [0.0, 0.0, 0.0, 0.0]
    return dict(
        mod4_mm=meds.tolist(),
        applied_mod4_mm=applied_mm,
        ptp_mm=ptp_mm,
        n_blocks=n_blocks,
        applied=applied,
        status="applied" if applied else "clean",
    )


def read_xyz_and_channel(msg):
    """Extract finite/raw (xyz, channel) from a PointCloud2 message."""
    channel_name = None
    if _field_dtype(msg, ("x", "y", "z", "channel")) is not None:
        channel_name = "channel"
    elif _field_dtype(msg, ("x", "y", "z", "ring")) is not None:
        channel_name = "ring"
    if channel_name is None:
        return None
    parsed = _read_xyz_channel(msg, channel_name)
    if parsed is None:
        return None
    _, xyz, channels = parsed
    return xyz, channels


def _iter_mcap_topics(bag: Path, topics: set[str], start_ns: int | None, end_ns: int | None,
                      cancel_check: Callable | None):
    from mcap.reader import make_reader

    files = sorted(Path(bag).glob("*.mcap"))
    if not files:
        raise FileNotFoundError(f"No .mcap files found in {bag}")
    for path in files:
        check_cancel(cancel_check)
        with path.open("rb") as handle:
            reader = make_reader(handle)
            summary = reader.get_summary()
            kwargs = {"topics": topics}
            if start_ns is not None and end_ns is not None and summary and summary.chunk_indexes:
                kwargs["start_time"] = max(0, int(start_ns) - DEFAULT_PAD_NS)
                kwargs["end_time"] = int(end_ns) + DEFAULT_PAD_NS
            for _, channel, message in reader.iter_messages(**kwargs):
                check_cancel(cancel_check)
                yield channel.topic, message.data


def _collect_static_airy_frames(
    bag: Path,
    *,
    start_static: dict | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    min_range_m: float = DEFAULT_MIN_RANGE_M,
    max_range_m: float = DEFAULT_MAX_RANGE_M,
    cancel_check: Callable | None = None,
):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    collected_xyz = {s: [] for s in AIRY_SENSORS}
    collected_ch = {s: [] for s in AIRY_SENSORS}
    frame_counts = {s: 0 for s in AIRY_SENSORS}
    topics = set(AIRY_TOPICS)
    start_ns = int(start_static["start_ns"]) if start_static and "start_ns" in start_static else None
    end_ns = int(start_static["end_ns"]) if start_static and "end_ns" in start_static else None

    for topic, raw in _iter_mcap_topics(bag, topics, start_ns, end_ns, cancel_check):
        sensor = AIRY_TOPICS.get(topic)
        if sensor is None or frame_counts[sensor] >= max_frames:
            continue
        frame_counts[sensor] += 1
        msg = deserialize_message(raw, PointCloud2)
        parsed = read_xyz_and_channel(msg)
        if parsed is None:
            continue
        xyz, channels = parsed
        ranges = np.linalg.norm(xyz, axis=1)
        keep = np.isfinite(xyz).all(axis=1) & (ranges > min_range_m) & (ranges < max_range_m)
        if np.any(keep):
            collected_xyz[sensor].append(xyz[keep])
            collected_ch[sensor].append(channels[keep])
        if all(c >= max_frames for c in frame_counts.values()):
            break

    return collected_xyz, collected_ch, frame_counts


def channel_bias_artifact_path(bag, artifacts_name: str = DEFAULT_ARTIFACTS_NAME) -> Path:
    return Path(bag) / artifacts_name / "channel_bias_mod4.json"


def _load_valid_cache(path: Path, expected_fp: str, params: dict) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        isinstance(data, dict)
        and data.get("schema_version") == SCHEMA_VERSION
        and data.get("bag_fingerprint") == expected_fp
        and data.get("parameters") == params
        and isinstance(data.get("sensors"), dict)
        and all(s in data["sensors"] for s in AIRY_SENSORS)
    ):
        return data
    return None


def estimate_mod4_bias_mcap(
    bag,
    *,
    start_static: dict | None = None,
    artifacts_name: str = DEFAULT_ARTIFACTS_NAME,
    cache_path: Path | None = None,
    save_cache: bool = True,
    rebuild: bool = False,
    max_frames: int = DEFAULT_MAX_FRAMES,
    min_ptp_mm: float = DEFAULT_MIN_PTP_MM,
    clip_mm: float = DEFAULT_CLIP_MM,
    min_phase_samples: int = DEFAULT_MIN_PHASE_SAMPLES,
    min_blocks: int = DEFAULT_MIN_BLOCKS,
    cancel_check: Callable | None = None,
) -> dict:
    """Estimate Mod-4 bias for Airy front/left/right directly from MCAP and cache JSON."""
    bag_path = Path(bag).resolve()
    fp = fingerprint(bag_path)
    params = dict(
        max_frames=int(max_frames),
        min_ptp_mm=float(min_ptp_mm),
        clip_mm=float(clip_mm),
        min_phase_samples=int(min_phase_samples),
        min_blocks=int(min_blocks),
        start_ns=int(start_static["start_ns"]) if start_static and "start_ns" in start_static else None,
        end_ns=int(start_static["end_ns"]) if start_static and "end_ns" in start_static else None,
    )
    target_cache = Path(cache_path) if cache_path is not None else channel_bias_artifact_path(bag_path, artifacts_name)
    if not rebuild:
        cached = _load_valid_cache(target_cache, fp, params)
        if cached is not None:
            return {**cached, "cache_hit": True, "artifact_path": str(target_cache)}

    collected_xyz, collected_ch, frame_counts = _collect_static_airy_frames(
        bag_path,
        start_static=start_static,
        max_frames=max_frames,
        cancel_check=cancel_check,
    )
    sensors = {}
    for sensor in AIRY_SENSORS:
        if collected_xyz[sensor]:
            xyz = np.concatenate(collected_xyz[sensor])
            ch = np.concatenate(collected_ch[sensor])
            est = estimate_mod4_from_points(
                xyz,
                ch,
                min_phase_samples=min_phase_samples,
                min_blocks=min_blocks,
                min_ptp_mm=min_ptp_mm,
                clip_mm=clip_mm,
            )
        else:
            est = estimate_mod4_from_points(np.empty((0, 3)), np.empty((0,), dtype=np.int64))
        est["frames_used"] = int(frame_counts[sensor])
        sensors[sensor] = est

    result = dict(
        schema_version=SCHEMA_VERSION,
        bag=str(bag_path),
        bag_fingerprint=fp,
        parameters=params,
        sensors=sensors,
        any_applied=any(info["applied"] for info in sensors.values()),
    )
    artifact_written = None
    if save_cache:
        try:
            safe_path = writable_output(target_cache)
        except ValueError:
            safe_path = None
        if safe_path is not None:
            write_json(safe_path, result)
            artifact_written = str(safe_path)
    return {**result, "cache_hit": False, "artifact_path": artifact_written}


def bias_meters_by_sensor(mod4_info: dict | None, *, enabled: bool = True) -> dict[str, np.ndarray]:
    """Return {sensor: np.ndarray(4,) in meters} for active Airy sensors."""
    zeros = {s: np.zeros(4, dtype=np.float64) for s in AIRY_SENSORS}
    if not enabled or not mod4_info:
        return zeros
    sensors = mod4_info.get("sensors", {})
    out = {}
    for sensor in AIRY_SENSORS:
        info = sensors.get(sensor, {})
        if info.get("applied"):
            vals = info.get("applied_mod4_mm") or info.get("mod4_mm") or [0.0, 0.0, 0.0, 0.0]
            out[sensor] = np.asarray(vals, dtype=np.float64) * 1e-3
        else:
            out[sensor] = np.zeros(4, dtype=np.float64)
    return out


def format_mod4_summary(mod4_info: dict | None, *, enabled: bool = True) -> str:
    """Build a concise human-readable diagnostic summary for GUI and HTML reports."""
    if not mod4_info or not mod4_info.get("sensors"):
        return "Mod-4 去锯齿：未估计"
    parts = []
    for sensor in AIRY_SENSORS:
        info = mod4_info["sensors"].get(sensor)
        if not info:
            continue
        ptp = float(info.get("ptp_mm", 0.0))
        if info.get("applied"):
            tag = "已补偿" if enabled else "已关闭"
        else:
            tag = "clean <6 mm"
        parts.append(f"{sensor} {ptp:.1f} mm [{tag}]")
    return " · ".join(parts) if parts else "Mod-4 去锯齿：无 Airy 数据"
