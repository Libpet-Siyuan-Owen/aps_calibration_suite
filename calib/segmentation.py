"""Find stationary validation intervals and reserve their scans from training."""
import json
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

from .calibrate_four_lidars_joint import (
    DEFAULT_ARTIFACTS_NAME,
    GROUND_MATCH_NS,
    MAX_GAP_NS,
    SENSORS,
    STATIC_MIN_RUN_NS,
    STATIC_OMEGA_RAD_S,
    STATIC_SAMPLE_NS,
    STATIC_SPEED_M_S,
    nearest_indices,
    write_output,
)
from .check_lidar_extrinsics import fingerprint, load_cache


NS_PER_S = 1_000_000_000
STATIC_SYNC_NS = 60_000_000


_WHEEL_CACHE_NAME = "wheel_signal_cache.npz"
_WHEEL_CACHE_VERSION = 1


def cached_wheel_samples(store, read_samples):
    # Cache the parsed signal independently of the current LiDAR track overlap.
    source = fingerprint(store.bag)
    key = json.dumps([_WHEEL_CACHE_VERSION, source])
    try:
        with (store.root / _WHEEL_CACHE_NAME).open("rb") as stream:
            cached = load_cache(stream, key)
        if cached is not None:
            times, speeds = cached["times_ns"], cached["speeds"]
            if (times.ndim == 1 and times.dtype == np.int64 and speeds.shape == times.shape
                    and speeds.dtype == np.float64 and np.all(times[1:] > times[:-1])):
                store.record(_WHEEL_CACHE_NAME)
                return times, speeds
    except (OSError, AttributeError, EOFError, KeyError, RuntimeError, TypeError, BadZipFile, ZlibError):
        pass

    times, speeds = read_samples()
    if fingerprint(store.bag) == source:
        store.write_npz(_WHEEL_CACHE_NAME, key=key, times_ns=times, speeds=speeds)
    return times, speeds


def _to_ns(seconds):
    value = round(seconds * NS_PER_S)
    if seconds < 0:
        raise ValueError("duration must be nonnegative")
    return value


def _interval(start, end, origin):
    return dict(start_ns=int(start), end_ns=int(end),
                start_offset_s=(int(start) - origin) / NS_PER_S,
                end_offset_s=(int(end) - origin) / NS_PER_S,
                duration_s=(int(end) - int(start)) / NS_PER_S)


def _wheel_still(times, wheel_times_ns, wheel_speeds, threshold, max_gap_s):
    wheel_times = np.asarray(wheel_times_ns, dtype=np.int64)
    speeds = np.asarray(wheel_speeds, dtype=float)
    if wheel_times.ndim != 1 or speeds.shape != wheel_times.shape:
        raise ValueError("wheel timestamps and speeds must be matching 1-D arrays")
    if np.any(np.diff(wheel_times) <= 0):
        raise ValueError("wheel timestamps must be strictly increasing")
    if not len(wheel_times):
        return np.zeros(len(times), dtype=bool)

    # Subtract the integer epoch before interpolation to retain nanosecond precision.
    base = wheel_times[0]
    speed = np.interp(times - base, wheel_times - base, speeds, left=np.nan, right=np.nan)
    still = np.abs(speed) < threshold
    if max_gap_s is not None:
        right = np.searchsorted(wheel_times, times).clip(0, len(wheel_times) - 1)
        gap = wheel_times[right] - wheel_times[np.maximum(right - 1, 0)]
        still &= (wheel_times[right] == times) | (gap <= _to_ns(max_gap_s))
    return still


def _static_segments(times, velocities, origin, finish, *, wheel_still,
                     ground_match_ns, max_gap_ns, omega_limit, speed_limit, min_run_ns, sample_ns):
    top = times["top"]
    indices = {s: nearest_indices(times[s], top) for s in SENSORS}
    stamps = np.column_stack([times[s][indices[s]] for s in SENSORS])
    use = (top >= origin) & (top <= finish) & (np.ptp(stamps, axis=1) <= ground_match_ns)
    for sensor in SENSORS:
        still = np.zeros(len(times[sensor]), dtype=bool)
        for index, (omega, speed) in velocities[sensor].items():
            still[index] = np.linalg.norm(omega) < omega_limit and np.linalg.norm(speed) < speed_limit
        use &= still[indices[sensor]]
    if wheel_still is not None:
        use &= wheel_still

    rows = np.flatnonzero(use)
    breaks = np.flatnonzero((np.diff(rows) != 1) | (np.diff(top[rows]) > max_gap_ns)) + 1
    segments = []
    for run in np.split(rows, breaks):
        if not len(run) or top[run[-1]] - top[run[0]] < min_run_ns:
            continue
        # Enclose the synchronized scans from all four sensors at both ends.
        start = max(origin, int(stamps[run[0]].min()))
        end = min(finish, int(stamps[run[-1]].max()))
        inner = run[1:-1]
        inner = inner[(stamps[inner].min(axis=1) >= start) & (stamps[inner].max(axis=1) <= end)]
        _, first = np.unique((top[inner] - top[inner[:1]]) // sample_ns, return_index=True)
        segment = _interval(start, end, origin)
        segment["id"] = len(segments) + 1
        segment["all_indices"] = {
            s: np.arange(times[s].searchsorted(start), times[s].searchsorted(end, side="right"))
            for s in SENSORS
        }
        segment["sample_indices"] = {s: indices[s][inner[first]] for s in SENSORS}
        segments.append(segment)
    return segments


def detect_segments(tracks, velocities, *, wheel_times_ns=None, wheel_speeds=None,
                    wheel_static_speed_m_s=0.03, wheel_max_gap_s=None, boundary_margin_s=3.0,
                    ground_match_ns=STATIC_SYNC_NS, max_gap_ns=MAX_GAP_NS,
                    static_omega_rad_s=STATIC_OMEGA_RAD_S, static_speed_m_s=STATIC_SPEED_M_S,
                    static_min_run_s=STATIC_MIN_RUN_NS / NS_PER_S,
                    static_sample_s=STATIC_SAMPLE_NS / NS_PER_S):
    """Segment the common four-track span into closed integer-nanosecond intervals.

    Tracks contain sorted scan timestamps and velocities map scan indices to
    (angular velocity, linear velocity), as returned by scan_velocities().
    Optional wheel speeds are interpolated at the top LiDAR timestamps. Coverage
    is required and wheel_max_gap_s can limit interpolation across missing samples.
    """
    if (wheel_times_ns is None) != (wheel_speeds is None):
        raise ValueError("wheel timestamps and speeds must be supplied together")
    margin = _to_ns(boundary_margin_s)
    min_run = _to_ns(static_min_run_s)
    sample = _to_ns(static_sample_s)
    if sample == 0:
        raise ValueError("static_sample_s must be at least one nanosecond")

    times = {s: np.asarray(tracks[s]["times_ns"], dtype=np.int64) for s in SENSORS}
    result = dict(origin_ns=None, finish_ns=None, duration_total_s=0.0,
                  start_static=None, target_static=[], end_static=None, dynamic=[])
    if any(not len(t) for t in times.values()):
        return result
    origin = max(int(t[0]) for t in times.values())
    finish = min(int(t[-1]) for t in times.values())
    if finish < origin:
        return result
    result.update(origin_ns=origin, finish_ns=finish, duration_total_s=(finish - origin) / NS_PER_S)

    wheel_still = None
    if wheel_times_ns is not None:
        wheel_still = _wheel_still(times["top"], wheel_times_ns, wheel_speeds,
                                   wheel_static_speed_m_s, wheel_max_gap_s)
    segments = _static_segments(times, velocities, origin, finish, wheel_still=wheel_still,
                                ground_match_ns=ground_match_ns, max_gap_ns=max_gap_ns,
                                omega_limit=static_omega_rad_s, speed_limit=static_speed_m_s,
                                min_run_ns=min_run, sample_ns=sample)
    cursor = origin
    for segment in segments:
        start, end = segment["start_ns"], segment["end_ns"]
        if segment is segments[0] and start - origin <= margin:
            segment["role"] = "start_static"
            result["start_static"] = segment
        elif segment is segments[-1] and finish - end <= margin:
            segment["role"] = "end_static"
            result["end_static"] = segment
        else:
            segment["role"] = "target_static"
            result["target_static"].append(segment)
        if cursor < start:
            result["dynamic"].append(_interval(cursor, start - 1, origin))
        cursor = end + 1
    if cursor <= finish:
        result["dynamic"].append(_interval(cursor, finish, origin))
    return result


def _stationary_segments(segmentation):
    return [segment for segment in (segmentation["start_static"], *segmentation["target_static"],
                                    segmentation["end_static"]) if segment is not None]


def training_exclusion_mask(tracks, segmentation, *, buffer_s=0.0):
    """Mark every scan inside an inclusive stationary interval or its buffer."""
    buffer_ns = _to_ns(buffer_s)
    masks = {}
    for sensor, track in tracks.items():
        times = np.asarray(track["times_ns"])
        mask = np.zeros(len(times), dtype=bool)
        for segment in _stationary_segments(segmentation):
            lo = times.searchsorted(segment["start_ns"] - buffer_ns)
            hi = times.searchsorted(segment["end_ns"] + buffer_ns, side="right")
            mask[lo:hi] = True
        masks[sensor] = mask
    return masks


def apply_zero_leakage_flags(tracks, segmentation, *, buffer_s=0.0):
    """Copy track flags and reject reserved scans in queries and local maps."""
    masks = training_exclusion_mask(tracks, segmentation, buffer_s=buffer_s)
    flags = {sensor: np.array(track["flags"], copy=True) for sensor, track in tracks.items()}
    for sensor, excluded in masks.items():
        flags[sensor][excluded & (flags[sensor] == 0)] = 1
    return flags


def verify_zero_leakage(tracks, segmentation, queries, map_neighbor_indices_by_sensor=None, *,
                        buffer_s=0.0):
    """Report leaking index occurrences from flat query and map index iterables by sensor."""
    masks = training_exclusion_mask(tracks, segmentation, buffer_s=buffer_s)
    leaks = {"query": [], "map_neighbor": []}
    for source, by_sensor in (("query", queries), ("map_neighbor", map_neighbor_indices_by_sensor)):
        if by_sensor is None:
            continue
        for sensor, indices in by_sensor.items():
            mask = masks[sensor]
            for index in indices:
                if not 0 <= index < len(mask):
                    raise IndexError(f"{sensor}: scan index {index} out of bounds")
                if mask[index]:
                    leaks[source].append(dict(sensor=sensor, index=int(index),
                                              time_ns=int(tracks[sensor]["times_ns"][index])))
    count = len(leaks["query"]) + len(leaks["map_neighbor"])
    return dict(zero_leakage=count == 0, leak_count=count, query_leak_count=len(leaks["query"]),
                map_neighbor_leak_count=len(leaks["map_neighbor"]), leaks=leaks)


def to_static_groups(segments):
    """Convert a segmentation, one segment, or a sequence of segments for score_static()."""
    if isinstance(segments, dict):
        segments = _stationary_segments(segments) if "origin_ns" in segments else [segments]
    if segments is None:
        return []
    return [{s: np.asarray(segment["sample_indices"][s], dtype=np.intp) for s in SENSORS}
            for segment in segments if segment is not None]


def segmentation_to_dict(segmentation):
    """Copy segmentation into a JSON-compatible tree, preserving integer timestamps."""
    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    return convert(segmentation)


def segments_artifact_path(bag_path, artifacts_name=DEFAULT_ARTIFACTS_NAME):
    return Path(bag_path) / artifacts_name / "segments.json"


def write_segments_json(path, segmentation):
    write_output(Path(path), json.dumps(segmentation_to_dict(segmentation), indent=2, allow_nan=False) + "\n")


def load_segments_json(path):
    """Read a segment artifact and restore the per-sensor index arrays."""
    segmentation = json.loads(Path(path).read_text(encoding="utf-8"))
    for segment in _stationary_segments(segmentation):
        for field in ("all_indices", "sample_indices"):
            segment[field] = {s: np.asarray(indices, dtype=np.intp) for s, indices in segment[field].items()}
    return segmentation
