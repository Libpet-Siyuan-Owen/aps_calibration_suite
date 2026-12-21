"""ROI-only channel bias correction and compact ROS 2 bag writer."""

from pathlib import Path
import hashlib
import json
import shutil
import tempfile

import numpy as np
import yaml


_POINT_TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4',
                6: 'u4', 7: 'f4', 8: 'f8'}


def load_channel_bias(path):
    """Load side -> channel -> bias_mm from a small YAML calibration file."""
    if not path:
        return {}
    root = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    radars = root.get('radars', root)
    result = {}
    for side, value in radars.items():
        if not isinstance(value, dict):
            continue
        values = value.get('bias_mm', value.get('bias', {}))
        result[str(side)] = {int(channel): float(bias)
                             for channel, bias in (values or {}).items()}
    return result


def _field_dtype(msg, names):
    fields = {field.name: field for field in msg.fields}
    if any(name not in fields for name in names):
        return None
    endian = '>' if msg.is_bigendian else '<'
    return np.dtype({
        'names': list(names),
        'formats': [endian + _POINT_TYPES[fields[name].datatype] for name in names],
        'offsets': [fields[name].offset for name in names],
        'itemsize': msg.point_step,
    })


def _records(msg):
    if msg.height <= 0 or msg.width <= 0 or msg.point_step <= 0:
        return np.empty((0,), dtype=np.dtype('V1'))
    return np.ndarray(
        (msg.height, msg.width),
        dtype=np.dtype(f'V{msg.point_step}'),
        buffer=bytes(msg.data),
        strides=(msg.row_step, msg.point_step),
    ).reshape(-1)


def _read_xyz_channel(msg, channel_name):
    dtype = _field_dtype(msg, ('x', 'y', 'z', channel_name))
    if dtype is None:
        return None
    values = np.ndarray(
        (msg.height, msg.width),
        dtype=dtype,
        buffer=bytes(msg.data),
        strides=(msg.row_step, msg.point_step),
    ).reshape(-1)
    xyz = np.column_stack((values['x'], values['y'], values['z'])).astype(np.float64)
    channel = values[channel_name].astype(np.int64)
    return values, xyz, channel


def _in_bounds(points, bounds):
    return np.logical_and(points >= bounds[:, 0], points <= bounds[:, 1]).all(axis=1)


def _correct_message(msg, side, bounds, mount, bias_mm, margin_m=.03):
    bounds = np.asarray(bounds, dtype=float)
    channel_name = 'channel' if _field_dtype(msg, ('x', 'y', 'z', 'channel')) is not None else 'ring'
    parsed = _read_xyz_channel(msg, channel_name)
    if parsed is None:
        return msg, dict(input_points=0, roi_points=0, corrected_points=0,
                         channel_field=None, reason='missing x/y/z or channel/ring')
    _, xyz, channels = parsed
    finite = np.isfinite(xyz).all(axis=1)
    world = mount.apply(xyz)
    expanded = np.asarray(bounds, dtype=float).copy()
    expanded[:, 0] -= margin_m
    expanded[:, 1] += margin_m
    candidate = finite & _in_bounds(world, expanded)
    selected_ids = np.flatnonzero(candidate)
    if len(selected_ids):
        selected_xyz = xyz[selected_ids].copy()
        ranges = np.linalg.norm(selected_xyz, axis=1)
        valid_range = ranges > 1e-9
        biases = np.asarray([bias_mm.get(int(channel), 0.0) for channel in channels[selected_ids]],
                            dtype=float) / 1000.0
        scales = np.ones(len(selected_ids), dtype=float)
        scales[valid_range] = (ranges[valid_range] - biases[valid_range]) / ranges[valid_range]
        selected_xyz[valid_range] *= scales[valid_range, None]
        corrected_world = mount.apply(selected_xyz)
        keep = _in_bounds(corrected_world, bounds)
    else:
        selected_xyz = np.empty((0, 3), dtype=float)
        keep = np.empty((0,), dtype=bool)
    selected_ids = selected_ids[keep]
    selected_xyz = selected_xyz[keep]

    records = _records(msg)
    selected_records = records[selected_ids].copy() if len(selected_ids) else records[:0].copy()
    if len(selected_records):
        buffer = bytearray(selected_records.tobytes())
        dtype = _field_dtype(msg, ('x', 'y', 'z'))
        values = np.ndarray((len(selected_records),), dtype=dtype, buffer=buffer)
        values['x'] = selected_xyz[:, 0].astype(values['x'].dtype, copy=False)
        values['y'] = selected_xyz[:, 1].astype(values['y'].dtype, copy=False)
        values['z'] = selected_xyz[:, 2].astype(values['z'].dtype, copy=False)
        data = bytes(buffer)
    else:
        data = b''

    from sensor_msgs.msg import PointCloud2

    output = PointCloud2()
    output.header = msg.header
    output.height = 1
    output.width = len(selected_records)
    output.fields = msg.fields
    output.is_bigendian = msg.is_bigendian
    output.point_step = msg.point_step
    output.row_step = msg.point_step * len(selected_records)
    output.is_dense = True
    output.data = data
    return output, dict(input_points=int(len(xyz)), roi_points=int(len(selected_ids)),
                        corrected_points=int(np.count_nonzero(
                            [int(channel) in bias_mm for channel in channels[selected_ids]])),
                        channel_field=channel_name, reason='')



def _reader_uri(input_bag):
    """Return a rosbag2 URI, correcting stale single-file metadata when possible."""
    if not input_bag.is_dir():
        return str(input_bag)
    metadata = input_bag / 'metadata.yaml'
    if not metadata.is_file():
        return str(input_bag)
    try:
        info = yaml.safe_load(metadata.read_text(encoding='utf-8')) or {}
        relative = info.get('rosbag2_bagfile_information', {}).get(
            'relative_file_paths', [])
    except (OSError, TypeError, yaml.YAMLError):
        return str(input_bag)
    if relative and all((input_bag / name).is_file() for name in relative):
        return str(input_bag)
    actual = sorted(input_bag.glob('*.db3'))
    if len(actual) == 1:
        return str(actual[0])
    return str(input_bag)


def _topic_metadata(topics, topic):
    return next((item for item in topics if item.name == topic), None)



def _cache_digest(input_bag, bounds, mounts, side_topics, bias_by_side):
    mount_key = {}
    for side, mount in sorted(mounts.items()):
        rotation = mount.rotation
        mount_key[side] = {
            'quaternion_xyzw': np.asarray(rotation.as_quat(), dtype=float).round(12).tolist(),
            'rotation_matrix': np.asarray(rotation.as_matrix(), dtype=float).round(12).tolist(),
            'translation_m': np.asarray(mount.translation, dtype=float).round(12).tolist(),
        }
    key = json.dumps({
        'bag': str(input_bag),
        'bounds': np.asarray(bounds, dtype=float).round(9).tolist(),
        'mounts': mount_key,
        'sides': sorted(side_topics),
        'bias': {side: {str(k): float(v) for k, v in values.items()}
                 for side, values in sorted(bias_by_side.items())},
    }, sort_keys=True)
    return hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]


def _extract_roi_planes(points, max_planes=3, threshold=0.03, min_inliers=150, iterations=200):
    """Extract up to max_planes dominant faces in sensor-frame ROI points."""
    rng = np.random.default_rng(0)
    rem = np.asarray(points, dtype=np.float64)
    planes = []
    for _ in range(max_planes):
        if len(rem) < min_inliers:
            break
        sub = rem[::max(1, len(rem) // 4000)]
        best_cnt = -1
        best_plane = None
        for _ in range(iterations):
            p0, p1, p2 = sub[rng.choice(len(sub), 3, replace=False)]
            n = np.cross(p1 - p0, p2 - p0)
            ln = np.linalg.norm(n)
            if ln < 1e-6:
                continue
            n /= ln
            d = -float(n @ p0)
            cnt = int((np.abs(sub @ n + d) <= threshold).sum())
            if cnt > best_cnt:
                best_cnt = cnt
                best_plane = (n, d)
        if best_plane is None:
            break
        n, d = best_plane
        inl = np.abs(rem @ n + d) <= threshold
        if int(inl.sum()) < min_inliers:
            break
        pts = rem[inl]
        c = pts.mean(axis=0)
        n_fit = np.linalg.svd(pts - c, full_matrices=False)[2][-1]
        d_fit = -float(n_fit @ c)
        planes.append((n_fit, d_fit))
        rem = rem[~inl]
    return planes


def estimate_mod4_roi_bias(input_bag, bounds, mounts, side_topics,
                           margin_m=.03, max_planes=3, clip_mm=20.0,
                           min_phase_samples=30, max_frames=4,
                           min_blocks=4, min_ptp_mm=6.0):
    """Estimate 3-DOF zero-sum mod-4 periodic range bias per Airy radar.

    Uses the full-FOV dominant large plane (typically the room floor, 30k-60k
    points across 40+ channels) in the same bag so weak-coverage 40 cm ROIs
    cannot destabilize the estimate. Block-wise 4-channel detrending eliminates
    plane-tilt coupling, and radars with mod4 peak-to-peak < min_ptp_mm are
    left untouched. Skips 'top' (16-line) automatically.
    """
    input_bag = Path(input_bag).expanduser().resolve()
    target_topics = {
        topic: side for side, topic in side_topics.items()
        if side != 'top'
    }
    if not target_topics:
        return {}

    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from sensor_msgs.msg import PointCloud2

    collected_xyz = {side: [] for side in target_topics.values()}
    collected_ch = {side: [] for side in target_topics.values()}
    frame_counts = {side: 0 for side in target_topics.values()}

    reader = SequentialReader()
    reader.open(StorageOptions(uri=_reader_uri(input_bag), storage_id='sqlite3'),
                ConverterOptions('', ''))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        side = target_topics.get(topic)
        if side is None or frame_counts[side] >= max_frames:
            continue
        frame_counts[side] += 1
        msg = deserialize_message(data, PointCloud2)
        channel_name = 'channel' if _field_dtype(msg, ('x', 'y', 'z', 'channel')) is not None else 'ring'
        parsed = _read_xyz_channel(msg, channel_name)
        if parsed is None:
            continue
        _, xyz, channels = parsed
        ranges = np.linalg.norm(xyz, axis=1)
        keep = np.isfinite(xyz).all(axis=1) & (ranges > 0.4) & (ranges < 6.0)
        if keep.any():
            collected_xyz[side].append(xyz[keep])
            collected_ch[side].append(channels[keep])
        if all(c >= max_frames for c in frame_counts.values()):
            break

    bias_by_side = {}
    for side in sorted(collected_xyz):
        if not collected_xyz[side]:
            continue
        xyz = np.concatenate(collected_xyz[side])
        channels = np.concatenate(collected_ch[side])
        if len(xyz) < 1000 or int(channels.max()) < 32:
            continue
        planes = _extract_roi_planes(
            xyz, max_planes=1, threshold=0.045, min_inliers=1000, iterations=250)
        if not planes:
            continue
        normal, offset = planes[0]
        ranges = np.linalg.norm(xyz, axis=1)
        rays = xyz / np.maximum(ranges[:, None], 1e-9)
        res = xyz @ normal + offset
        cos_inc = rays @ normal
        ok = (np.abs(res) <= 0.045) & (np.abs(cos_inc) >= 0.35)
        if int(ok.sum()) < 500:
            continue
        rb = 1000.0 * res[ok] / cos_inc[ok]
        ch_ok = channels[ok]

        by_ch = {}
        for c in np.unique(ch_ok):
            mc = ch_ok == c
            if int(mc.sum()) >= min_phase_samples:
                by_ch[int(c)] = float(np.median(rb[mc]))

        buckets = {0: [], 1: [], 2: [], 3: []}
        for base in range(8, 76, 4):
            if all((base + k) in by_ch for k in range(4)):
                vals = [by_ch[base + k] for k in range(4)]
                mu = float(np.mean(vals))
                for k in range(4):
                    buckets[k].append(vals[k] - mu)
        if len(buckets[0]) < min_blocks:
            continue
        meds = np.asarray([float(np.median(buckets[k])) for k in range(4)], dtype=np.float64)
        meds -= float(np.mean(meds))
        if float(meds.max() - meds.min()) < min_ptp_mm:
            continue
        meds = np.clip(meds, -clip_mm, clip_mm)
        max_ch = int(max(95, int(channels.max())))
        bias_by_side[side] = {ch: float(meds[ch % 4]) for ch in range(max_ch + 1)}
    return bias_by_side


def ensure_roi_corrected_bag(input_bag, output_root, bounds, mounts, side_topics,
                             bias_by_side, margin_m=.03):
    """Create or reuse a compact bag containing corrected ROI scans and /tf_static."""
    input_bag = Path(input_bag).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    digest = _cache_digest(input_bag, bounds, mounts, side_topics, bias_by_side)
    output = output_root / f'{input_bag.name}_roi_corrected_{digest}'
    if (output / 'metadata.yaml').is_file():
        return output, dict(reused=True, path=str(output))

    from rclpy.serialization import deserialize_message, serialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, SequentialWriter, StorageOptions
    from sensor_msgs.msg import PointCloud2

    temp_parent = Path(tempfile.mkdtemp(prefix='.roi_corrected_', dir=output_root))
    temp = temp_parent / 'bag'
    stats = dict(input_bag=str(input_bag), output_bag=str(output), topics={})
    try:
        reader = SequentialReader()
        reader.open(StorageOptions(uri=_reader_uri(input_bag), storage_id='sqlite3'),
                    ConverterOptions('', ''))
        topics = reader.get_all_topics_and_types()
        keep_topics = set(side_topics.values()) | {'/tf_static'}
        selected_metadata = [item for item in topics if item.name in keep_topics]
        writer = SequentialWriter()
        writer.open(StorageOptions(uri=str(temp), storage_id='sqlite3'),
                    ConverterOptions('', ''))
        for metadata in selected_metadata:
            writer.create_topic(metadata)
        while reader.has_next():
            topic, data, timestamp = reader.read_next()
            if topic not in keep_topics:
                continue
            if topic == '/tf_static':
                writer.write(topic, data, timestamp)
                continue
            side = next(side for side, name in side_topics.items() if name == topic)
            msg = deserialize_message(data, PointCloud2)
            corrected, row = _correct_message(
                msg, side, bounds, mounts[side], bias_by_side.get(side, {}), margin_m)
            writer.write(topic, serialize_message(corrected), timestamp)
            totals = stats['topics'].setdefault(side, dict(frames=0, input_points=0,
                                                           roi_points=0, corrected_points=0))
            totals['frames'] += 1
            for name in ('input_points', 'roi_points', 'corrected_points'):
                totals[name] += row[name]
        del writer
        (temp / 'channel_bias_manifest.json').write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.rename(output)
        temp_parent.rmdir()
    except Exception:
        shutil.rmtree(temp_parent, ignore_errors=True)
        raise
    return output, stats
