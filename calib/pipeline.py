"""Single-bag calibration with optional blind validation and target evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from importlib import import_module
import inspect
import json
from math import isfinite, sqrt
from pathlib import Path
from threading import Event, RLock
from time import perf_counter

import numpy as np
import yaml

from . import DEFAULT_IMU_FRAME
from ._calibration_runtime import (
    CalibrationCancelled, ReadOnlySourceError, checkpoint, default_workers, output_lock,
    resolve_artifact_root, writable_output,
)
from .base_link import run_base_link_calibration
from .calibrate_flat_ground import FRAMES, mat_to_pose, pose_to_mat
from .calibrate_four_lidars_joint import PAIRS, SENSORS, write_json, write_output
from .check_lidar_extrinsics import KIT, MAX_CONDITION
from .calibrate_four_lidars_joint import DEFAULT_FLAT_GROUND_WEIGHT
from .four_lidars import run_four_lidars_calibration


def _read_factory_tf(bag):
    from .extract_motion import add_static_transforms, messages

    edges = {}
    for _, raw in messages(bag, ["/tf_static"]):
        add_static_transforms(edges, raw)
    return edges


def _factory_geometry(bag, edges=None):
    """Read the factory IMU and base_link transforms for --skip-base-link."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu

    from .extract_motion import IMU, messages, resolve_tf

    imu_frame = DEFAULT_IMU_FRAME
    for _, raw in messages(bag, [IMU]):
        frame = deserialize_message(raw, Imu).header.frame_id
        if frame.strip():
            imu_frame = frame
        break

    if edges is None:
        edges = _read_factory_tf(bag)
    return (imu_frame, mat_to_pose(resolve_tf(edges, KIT, imu_frame)),
            mat_to_pose(resolve_tf(edges, "base_link", KIT)))


def _delivery_transforms(kit, base_pose, imu_frame, imu_pose, factory_edges):
    from .extract_motion import resolve_tf

    parents = [parent for parent, child in factory_edges if child == imu_frame]
    if len(parents) > 1:
        raise ValueError(f"Factory IMU frame {imu_frame} has multiple parents: {parents}")
    imu_parent = parents[0] if parents else KIT
    if imu_parent != KIT:
        if imu_parent in kit:
            kit_from_parent = pose_to_mat(kit[imu_parent])
        else:
            # Replace factory mounts with the calibrated ones before resolving
            # intermediate frames in the remaining factory graph.
            edges = {(parent, child): pose for (parent, child), pose in factory_edges.items()
                     if child not in kit}
            edges.update({(KIT, frame): pose_to_mat(pose) for frame, pose in kit.items()})
            kit_from_parent = resolve_tf(edges, KIT, imu_parent)
        imu_pose = mat_to_pose(np.linalg.inv(kit_from_parent) @ pose_to_mat(imu_pose))

    transforms = {KIT: {frame: kit[frame] for frame in FRAMES.values()},
                  "base_link": {KIT: base_pose}}
    if imu_frame in transforms.get(imu_parent, {}):
        raise ValueError(f"Duplicate calibration transform: {imu_parent} <- {imu_frame}")
    transforms.setdefault(imu_parent, {})[imu_frame] = imu_pose

    _unique_tf_parents((parent, child) for parent, frames in transforms.items() for child in frames)
    return transforms, imu_parent


def _unique_tf_parents(edges):
    parents = {}
    for parent, child in edges:
        if child in parents:
            raise ValueError(f"Calibration frame {child} has multiple parents: {parents[child]}, {parent}")
        parents[child] = parent
    return parents


_TF_STATIC_SUFFIX = "_calibrated_tf_static.yaml"
_TF_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")
_LIDAR_FRAMES = tuple(FRAMES[sensor] for sensor in SENSORS)
_GENERIC_BAG_PARENTS = {"data", "bags", "bag", "tmp", "temp", "outputs", "output", "recordings"}


def infer_vehicle_id(bag: Path, vehicle_id: str | None = None) -> str:
    """Choose a safe filename fragment for the vehicle's static TF YAML."""
    if not vehicle_id:
        bag = Path(bag).resolve()
        parent = bag.parent.name
        vehicle_id = parent if parent and parent.lower() not in _GENERIC_BAG_PARENTS else bag.name
    if (not vehicle_id or vehicle_id == "." or ".." in vehicle_id
            or any(char in '/\\<>:"|?*' or ord(char) < 32 for char in vehicle_id)
            or vehicle_id != vehicle_id.strip()):
        raise ValueError("vehicle_id must be a single filename fragment")
    return vehicle_id


def build_calibrated_tf_static(bag, calibrated_transforms, *, factory_edges=None):
    """Merge a delivery YAML's nested poses into the training bag's static TF graph."""
    if factory_edges is None:
        factory_edges = _read_factory_tf(Path(bag))
    calibrated = {(parent, child): {field: float(pose[field]) for field in _TF_FIELDS}
                  for parent, frames in calibrated_transforms.items() for child, pose in frames.items()}
    replaced = _unique_tf_parents(calibrated)
    factory = {edge: matrix for edge, matrix in factory_edges.items() if edge[1] not in replaced}
    parents = _unique_tf_parents([*factory, *calibrated])
    # A bag can also contain separate static branches. Validate each for cycles.
    checked = set()
    for child in parents:
        branch = set()
        while child in parents and child not in checked:
            if child in branch:
                raise ValueError(f"Calibration TF contains a cycle at {child}")
            branch.add(child)
            child = parents[child]
        checked.update(branch)

    poses = {}
    for edge, matrix in factory.items():
        matrix = np.asarray(matrix)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid factory TF matrix for {edge}")
        poses[edge] = mat_to_pose(matrix)
    for edge, pose in calibrated.items():
        if not all(isfinite(value) for value in pose.values()):
            raise ValueError(f"Non-finite calibration transform for {edge}")
        poses[edge] = pose

    preserved = set(factory)
    anchor = (KIT, FRAMES["front"])
    if anchor in factory_edges and anchor in calibrated and np.allclose(
            factory_edges[anchor], pose_to_mat(calibrated[anchor]), rtol=0, atol=1e-12):
        preserved.add(anchor)

    parent_order = ("base_link", KIT, FRAMES["front"])
    tree, preserved_by_parent = {}, {}
    for parent, child in sorted(poses, key=lambda edge: (
            parent_order.index(edge[0]) if edge[0] in parent_order else len(parent_order),
            edge[0],
            _LIDAR_FRAMES.index(edge[1]) if edge[0] == KIT and edge[1] in _LIDAR_FRAMES else len(_LIDAR_FRAMES),
            edge[1])):
        tree.setdefault(parent, {})[child] = poses[parent, child]
        if (parent, child) in preserved:
            preserved_by_parent.setdefault(parent, []).append(child)
    return tree, preserved_by_parent


def _bag_display_path(bag):
    path = Path(bag).expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    return str(path.relative_to(repo) if path.is_relative_to(repo) else path)


def format_calibrated_tf_static_yaml(vehicle_id, bag, tree, preserved_edges, *, holdout_bag=None,
                                     base_report=None, imu_parent=None, imu_frame=None) -> str:
    """Serialize the static TF tree with calibration provenance in YAML comments."""
    base_report = base_report or {}
    factory_base = base_report.get("status") == "skipped"
    if factory_base:
        base_note = imu_note = "using factory TF (skip_base_link)"
    else:
        wheel = base_report.get("wheel_intrinsics", {})
        lag = wheel.get("wheel_offset_s", base_report.get("timing", {}).get("wheel_offset_s", "unavailable"))
        base_note = (f'{base_report.get("method", "base_link calibration")} '
                     f'(s_omega={wheel.get("s_omega", "unavailable")}, b_v={wheel.get("b_v", "unavailable")}, '
                     f's_v={wheel.get("s_v", "unavailable")}, lag={lag} s)')
        imu_note = "IMU roll/pitch calibrated (x, y, z, yaw fixed to factory TF prior)"
    lines = [
        f"# {vehicle_id} calibrated static TF extrinsics (Autoware /tf_static tree format).",
        "# Units: x, y, z in meters; roll, pitch, yaw in radians (intrinsic ZYX / extrinsic XYZ).",
        f"# Primary calibration bag: {_bag_display_path(bag)}",
    ]
    if holdout_bag:
        lines.append(f"# Cross-validated against: {_bag_display_path(holdout_bag)}")
    lines.extend([
        "#",
        "# Calibrated edges:",
        f"#   - base_link -> {KIT}: {base_note}",
        f"#   - {KIT} -> rslidar_airy_{{left,right}}, rslidar: "
        "18-DoF all-6-pairs closed-loop joint calibration (rslidar_airy_front fixed as anchor)",
    ])
    if imu_parent and imu_frame:
        lines.append(f"#   - {imu_parent} -> {imu_frame}: {imu_note}")
    lines.append("# Preserved factory /tf_static edges (not calibrated in this pipeline):")
    for parent, children in preserved_edges.items():
        labels = [f"{child} (anchor)" if (parent, child) == (KIT, FRAMES["front"]) else child
                  for child in children]
        lines.append(f"#   - {parent} -> {', '.join(labels)}")
    header = "\n".join(line.replace("\n", "\\n").replace("\r", "\\r") for line in lines)
    return header + "\n" + yaml.safe_dump(tree, sort_keys=False)


def _tf_static_artifact_paths(out, bag, vehicle_id, *, write_to_bag=True):
    filename = f"{vehicle_id}{_TF_STATIC_SUFFIX}"
    paths = {"calibrated_tf_static": out / filename}
    writable_output(paths["calibrated_tf_static"])
    if write_to_bag:
        try:
            writable_output(bag)
            writable_output(bag / filename)
        except ReadOnlySourceError:
            pass
        else:
            paths["bag_calibrated_tf_static"] = bag / filename
    return paths


def export_calibrated_tf_static_from_report(report_path, *, output_dir=None, vehicle_id=None,
                                            write_to_bag=True) -> dict:
    """Backfill the whole-vehicle YAML from a report and its existing delivery YAML."""
    report_path = Path(report_path).expanduser().resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    params = report["parameters"]
    bag = Path(params["bag"]).expanduser().resolve()
    vehicle_id = infer_vehicle_id(bag, vehicle_id or params.get("vehicle_id"))
    out = writable_output(output_dir if output_dir is not None else report_path.parent)

    delivery_yaml = report_path.with_name("sensor_kit_calibration.yaml")
    recorded = report.get("artifacts", {}).get("sensor_kit_calibration")
    if not delivery_yaml.is_file() and recorded:
        delivery_yaml = report_path.parent / Path(recorded).expanduser()
    transforms = yaml.safe_load(delivery_yaml.read_text(encoding="utf-8"))
    tree, preserved = build_calibrated_tf_static(bag, transforms)
    base = report["base_link"]
    imu_frame = base.get("imu_frame", DEFAULT_IMU_FRAME)
    imu_parent = report.get("imu_parent") or next(
        (parent for parent, frames in transforms.items() if imu_frame in frames), None)
    if params.get("skip_base_link"):
        base = {**base, "status": "skipped"}
    payload = format_calibrated_tf_static_yaml(
        vehicle_id, bag, tree, preserved, holdout_bag=params.get("holdout_bag"),
        base_report=base, imu_parent=imu_parent, imu_frame=imu_frame)
    paths = _tf_static_artifact_paths(out, bag, vehicle_id, write_to_bag=write_to_bag)
    with output_lock(out, name=".calibration_pipeline.lock"):
        for path in dict.fromkeys(paths.values()):
            write_output(path, payload)
    return {key: str(path) for key, path in paths.items()}


def _static_metrics(score):
    pairs = score["point_to_plane"]["pairs"]
    results = {}
    for name in ("tf_static", "calibrated"):
        stats = [pair[name]["overall"] for pair in pairs.values()]
        count = sum(row["count"] for row in stats)
        rms = sqrt(sum(row["count"] * row["rms_mm"]**2 for row in stats if row["count"]) / count) if count else None
        supported = [(a, b) for a, b in PAIRS
                     if pairs.get(f"{a}-{b}", {}).get(name, {}).get("overall", {}).get("count", 0) > 0]
        results[name] = dict(point_to_plane_rms_mm=rms, matches=count,
                             supported_pairs=len(supported),
                             supported_pair_names=[f"{a}-{b}" for a, b in supported],
                             z_span_rms_cm=score["z_span_rms_cm"][name])
    return results


def _residual(row, metric):
    value = row.get(metric)
    if row.get("count", 1) > 0 and value is not None and isfinite(value) and value >= 0:
        return value


def _regressed(before, after):
    return after > before * 1.10 and after - before > 5


def _static_pair_alerts(score, scope):
    alerts = []
    for pair, values in score["point_to_plane"]["pairs"].items():
        old, new = (values[name]["overall"] for name in ("tf_static", "calibrated"))
        rms = _residual(new, "rms_mm")
        # Guard the RMS tail directly. For relative drift prefer the robust
        # median of absolute errors, falling back to RMS on older inputs.
        metric = "median_abs_mm"
        if any(_residual(row, metric) is None for row in (old, new)):
            metric = "rms_mm"
        before, after = _residual(old, metric), _residual(new, metric)
        high = rms is not None and rms > 65
        worse = before is not None and after is not None and _regressed(before, after)
        if high or worse:
            alerts.append(dict(scope=scope, pair=pair, rms_mm=rms, above_limit=high,
                               regressed=worse, metric=metric, before_mm=before, after_mm=after))
    return alerts


def _health_gate(lidars):
    train = lidars.get("sensor_health", dict(status="SKIPPED"))
    blind = (lidars.get("holdout") or {}).get("sensor_health")
    gate = dict(status=train["status"], train=train)
    if blind:
        gate["holdout"] = blind
        gate["status"] = max(train["status"], blind["status"], key=("SKIPPED", "PASS", "WARN").index)
    return gate


def _holdout_regression(scores):
    alerts = []
    checked = 0
    for name, direction in scores.get("directions", {}).items():
        residuals = direction["residuals"]
        for surface in ("overall", "structure", "ground"):
            old, new = (residuals.get(label, {}).get(surface, {}) for label in ("tf_static", "held_out"))
            before, after = _residual(old, "rms_mm"), _residual(new, "rms_mm")
            if before is None or after is None:
                continue
            checked += 1
            if _regressed(before, after):
                alerts.append(dict(direction=name, surface=surface, before_mm=before, after_mm=after,
                                   median_before_mm=_residual(old, "median_abs_mm"),
                                   median_after_mm=_residual(new, "median_abs_mm")))
    return dict(status="WARN" if alerts else "PASS" if checked else "SKIPPED",
                checked=checked, alerts=alerts)


def _consistency(lidars, scores):
    training = lidars["training"].get("training_point_to_plane", {})
    sources = [
        ("holdout", {p: [v.get("held_out", {})] for p, v in scores.get("pairs", {}).items()}),
        ("training", {f"{a}-{b}": [training.get(f"{a}<-{b}", {}), training.get(f"{b}<-{a}", {})]
                      for a, b in PAIRS}),
    ]
    for scope in ("all", "start_end"):
        pairs = lidars["static_self_check"][scope]["point_to_plane"]["pairs"]
        sources.append((scope, {p: [v["calibrated"]] for p, v in pairs.items()}))

    for source, pairs in sources:
        # Never mix metrics or recordings in a ratio. Training reports store
        # directions separately, so give the two directions equal weight.
        for metric in ("median_abs_mm", "rms_mm"):
            values = {}
            for pair, rows in pairs.items():
                residuals = [_residual(row.get("overall", {}), metric) for row in rows]
                if None not in residuals:
                    values[pair] = float(np.median(residuals))
            # Static scans often lack one non-overlapping pair.
            if len(values) < (5 if source in ("all", "start_end") else 6):
                continue
            sensors = {}
            for sensor in SENSORS:
                related, others = [], []
                for pair, value in values.items():
                    (related if sensor in pair.split("-") else others).append(value)
                baseline = float(np.median(others))
                if baseline > 0:
                    ratio = float(np.median(related)) / baseline
                    sensors[sensor] = dict(ratio=ratio, high_risk=ratio > 1.8)
            if len(sensors) == len(SENSORS):
                alerts = [s for s, row in sensors.items() if row["ratio"] > 1.5]
                return dict(status="WARN" if alerts else "PASS", source=source, metric=metric,
                            pairs_mm=values, sensors=sensors, alerts=alerts)
    return dict(status="SKIPPED", reason="insufficient_pair_data")


def _static_gate(static):
    scopes = {scope: _static_metrics(static[scope]) for scope in ("start_end", "all")}
    issues = []
    if len(static["endpoint_roles"]) < 2:
        issues.append("Missing a sampled start or end stationary interval")
    for scope, candidates in scopes.items():
        factory, fitted = candidates["tf_static"], candidates["calibrated"]
        supported = [name.split("-") for name in fitted["supported_pair_names"]]
        reached = {SENSORS[0]}
        for _ in SENSORS[1:]:
            reached.update(sensor for pair in supported if reached.intersection(pair) for sensor in pair)
        if fitted["supported_pairs"] < 5:
            issues.append(f"{scope}: fewer than five LiDAR pairs have shared point-to-plane matches")
        if reached != set(SENSORS):
            issues.append(f"{scope}: supported LiDAR pairs do not connect all four sensors")
        for metric in ("point_to_plane_rms_mm", "z_span_rms_cm"):
            if fitted[metric] is None or factory[metric] is None:
                issues.append(f"{scope}: missing {metric}")
            elif fitted[metric] > factory[metric]:
                issues.append(f"{scope}: {metric} increased from factory TF")
    alerts = [item for scope in scopes for item in _static_pair_alerts(static[scope], scope)]
    return dict(status="WARN" if issues or alerts else "PASS", pair_alerts=alerts,
                endpoint_roles=static["endpoint_roles"],
                metrics=scopes, issues=issues)


def _gates(lidars, base, target):
    train = lidars["training"]
    info = train["information"]
    condition = info["condition_number"]
    good_rank = info["rank"] == 18 and condition is not None and isfinite(condition)
    condition_status = "FAIL" if not good_rank else "WARN" if condition > MAX_CONDITION else "PASS"
    isolation = {"train": lidars["zero_leakage"]}
    if lidars["holdout"] is not None:
        isolation["holdout"] = lidars["holdout"]["zero_leakage"]
    scores = (lidars["holdout"] or {}).get("scores", {}).get("point_to_plane", {})
    gates = dict(
        zero_leakage=dict(status="PASS" if all(row["zero_leakage"] for row in isolation.values()) else "FAIL",
                          leak_counts={name: row["leak_count"] for name, row in isolation.items()}),
        four_lidars_convergence=dict(status="PASS" if train["converged"] else "FAIL", iterations=train["iterations"]),
        four_lidars_condition=dict(status=condition_status, rank=info["rank"], condition_number=condition,
                                   warn_above=MAX_CONDITION),
        sensor_health=_health_gate(lidars),
        per_lidar_consistency=_consistency(lidars, scores),
        holdout_regression=_holdout_regression(scores),
        static_self_check=_static_gate(lidars["static_self_check"]),
    )
    if base is None:
        gates["base_link_keyframes"] = dict(status="SKIPPED", reason="skip_base_link")
    else:
        counts = base["keyframes"]
        missing = [name for name in ("straight", "left_turn", "right_turn") if counts[name] == 0]
        status = "FAIL" if counts["total"] == 0 else "WARN" if missing else "PASS"
        gates["base_link_keyframes"] = dict(status=status, counts=counts, missing_directions=missing)
    status = str(target["status"]).upper()
    gates["target_eval"] = dict(status=status if status in ("PASS", "WARN", "FAIL", "SKIPPED", "PENDING") else "WARN")
    if "unique_pairs" in target.get("summary", {}):
        gates["target_eval"]["summary"] = target["summary"]
    return gates


def _evaluate_targets(hook, bag, *, skip, segments_path, lidar_extrinsics_yaml, output_dir,
                      suggested, progress_cb, cancel_check,
                      enable_mod4_desawtooth=True, artifacts_name="lidar_calib_artifacts"):
    if skip:
        return {"status": "skipped"}
    if hook is None:
        try:
            module = import_module(".target_eval", __package__)
        except ModuleNotFoundError as exc:
            if exc.name != f"{__package__}.target_eval":
                raise
        else:
            hook = getattr(module, "evaluate_targets", None)
    if hook is None:
        return {"status": "pending"}
    output_dir = writable_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(segments_path=segments_path, lidar_extrinsics_yaml=lidar_extrinsics_yaml,
                  output_dir=output_dir, suggested=suggested, progress_cb=progress_cb, cancel_check=cancel_check)
    try:
        sig = inspect.signature(hook)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_var_kw or "enable_mod4_desawtooth" in sig.parameters:
            kwargs["enable_mod4_desawtooth"] = enable_mod4_desawtooth
        if accepts_var_kw or "artifacts_name" in sig.parameters:
            kwargs["artifacts_name"] = artifacts_name
    except (TypeError, ValueError):
        pass
    result = hook(bag, **kwargs)
    if not isinstance(result, dict) or "status" not in result:
        raise ValueError("target_eval must return a result dictionary with a status")
    return result


def _scaled_progress(notify, start, end):
    return lambda stage, progress, message: notify(stage, start + (end - start) * progress, message)


def _run_overlapping_stages(run_base, run_target, progress_cb, cancel_check):
    stop = Event()
    callback_lock = RLock()
    fractions = [0., 0.]

    def cancelled():
        with callback_lock:
            return stop.is_set() or (cancel_check is not None and cancel_check())

    def progress(index, stage, fraction, message):
        with callback_lock:
            fractions[index] = max(fractions[index], fraction)
            overall = .60 + .30 * fractions[0] + .08 * fractions[1]
            checkpoint(progress_cb, cancelled, stage, overall, message)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="calibration") as pool:
        try:
            base = pool.submit(run_base, partial(progress, 0), cancelled)
            target = pool.submit(run_target, partial(progress, 1), cancelled)
            for future in as_completed((base, target)):
                future.result()
            return base.result(), target.result()
        finally:
            # Set this before the executor joins, including on KeyboardInterrupt.
            stop.set()


def run_calibration_pipeline(bag, *, output_dir=None, holdout_bag=None, suggested=None,
                             artifacts_name="lidar_calib_artifacts", workers=1,
                             rebuild_tracks=False, rebuild_patches=False, rebuild_motion=False,
                             buffer_s=0.0, skip_base_link=False, skip_target_eval=False,
                             enable_mod4_desawtooth=True, flat_ground_weight=DEFAULT_FLAT_GROUND_WEIGHT,
                             target_eval_fn=None, progress_cb=None, cancel_check=None, vehicle_id=None):
    """Return the quality report after publishing the unified YAML and JSON.

    Progress spans the full run and is reported as (stage, fraction, message).
    The optional target hook receives the training bag and keyword arguments
    segments_path, lidar_extrinsics_yaml, output_dir, suggested, progress_cb
    (stage-local fraction) and cancel_check, and returns a JSON-ready dict.
    Skipping base_link fills the IMU and base transforms from factory TF.
    """
    start = perf_counter()
    notify = partial(checkpoint, progress_cb, cancel_check)
    notify("pipeline", 0.0, "Starting calibration")
    bag = Path(bag).resolve()
    vehicle_id = infer_vehicle_id(bag, vehicle_id)
    holdout_bag = Path(holdout_bag).resolve() if holdout_bag is not None else None
    suggested = Path(suggested).resolve() if suggested is not None else None
    out = writable_output(output_dir) if output_dir is not None else None
    root = resolve_artifact_root(bag, artifacts_name, output_dir=out)
    if out is None:
        out = writable_output(root / "delivery")
    tf_paths = _tf_static_artifact_paths(out, bag, vehicle_id)
    params = dict(bag=str(bag), vehicle_id=vehicle_id, holdout_bag=str(holdout_bag) if holdout_bag else None,
                  suggested=str(suggested) if suggested else None, output_dir=str(out),
                  artifacts_name=artifacts_name, workers=workers, rebuild_tracks=rebuild_tracks,
                  rebuild_patches=rebuild_patches, rebuild_motion=rebuild_motion, buffer_s=buffer_s,
                  skip_base_link=skip_base_link, skip_target_eval=skip_target_eval,
                  enable_mod4_desawtooth=enable_mod4_desawtooth, flat_ground_weight=flat_ground_weight,
                  target_eval_hook_supplied=target_eval_fn is not None)
    with output_lock(out, name=".calibration_pipeline.lock"):
        phase = perf_counter()
        lidars = run_four_lidars_calibration(
            bag, output_dir=out if output_dir is not None else None,
            holdout_bag=holdout_bag, suggested=suggested, artifacts_name=artifacts_name,
            workers=workers, rebuild_tracks=rebuild_tracks, rebuild_patches=rebuild_patches,
            buffer_s=buffer_s, flat_ground_weight=flat_ground_weight,
            progress_cb=_scaled_progress(notify, 0.0, 0.60), cancel_check=cancel_check)
        timings = {"four_lidars": perf_counter() - phase}
        relative = Path(lidars["calibrated_extrinsics_yaml"])
        lidar_yaml = relative.read_bytes()
        digest = sha256(lidar_yaml).hexdigest()
        if digest != lidars["lidar_extrinsics_sha256"]:
            raise RuntimeError("The LiDAR calibration output changed before base_link calibration")

        phase = perf_counter()
        factory_edges = _read_factory_tf(bag)
        factory_time = perf_counter() - phase

        def run_base(progress, cancelled):
            started = perf_counter()
            if skip_base_link:
                progress("base_link_skipped", 0., "Using factory IMU and base_link transforms")
                result = None
                geometry = _factory_geometry(bag, factory_edges)
            else:
                result = run_base_link_calibration(
                    bag, relative, output_dir=writable_output(out / "base_link"), holdout_bag=holdout_bag,
                    rebuild_motion=rebuild_motion, workers=workers, progress_cb=progress, cancel_check=cancelled)
                if result["lidar_extrinsics_sha256"] != digest:
                    raise RuntimeError("base_link used a different LiDAR calibration output")
                geometry = (result.get("imu_frame", DEFAULT_IMU_FRAME),
                            result["imu_extrinsic"], result["candidate"])
            return result, geometry, factory_time + (perf_counter() - started)

        def run_target(progress, cancelled):
            progress("target_eval", 0., "Checking target evaluation availability")
            started = perf_counter()
            result = _evaluate_targets(
                target_eval_fn, bag, skip=skip_target_eval, segments_path=Path(lidars["segments_path"]),
                lidar_extrinsics_yaml=relative, output_dir=out / "target_eval", suggested=suggested,
                enable_mod4_desawtooth=enable_mod4_desawtooth, artifacts_name=artifacts_name,
                progress_cb=progress, cancel_check=cancelled)
            return result, perf_counter() - started

        if not skip_base_link and not skip_target_eval:
            base_phase, target_phase = _run_overlapping_stages(run_base, run_target, progress_cb, cancel_check)
        else:
            base_phase = run_base(_scaled_progress(notify, .60, .90), cancel_check)
            target_phase = run_target(_scaled_progress(notify, .90, .98), cancel_check)
        base, (imu_frame, imu_pose, base_pose), timings["base_link"] = base_phase
        target, timings["target_eval"] = target_phase
        notify("pipeline_finalize", 0.98, "Publishing the unified calibration and quality report")
        if sha256(relative.read_bytes()).hexdigest() != digest:
            raise RuntimeError("The LiDAR calibration output changed before publication")
        kit = yaml.safe_load(lidar_yaml)[KIT]
        transforms, imu_parent = _delivery_transforms(kit, base_pose, imu_frame, imu_pose, factory_edges)
        tree, preserved = build_calibrated_tf_static(bag, transforms, factory_edges=factory_edges)
        base_report = base or {"status": "skipped", "imu_frame": imu_frame}
        tf_yaml = format_calibrated_tf_static_yaml(
            vehicle_id, bag, tree, preserved, holdout_bag=holdout_bag,
            base_report=base_report, imu_parent=imu_parent, imu_frame=imu_frame)

        gates = _gates(lidars, base, target)
        statuses = {gate["status"] for gate in gates.values()}
        overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
        yaml_path = out / "sensor_kit_calibration.yaml"
        report_path = out / "calibration_report.json"
        artifacts = dict(sensor_kit_calibration=str(yaml_path), calibration_report=str(report_path),
                         four_lidars=lidars["artifacts"], target_eval=target.get("artifacts", {}),
                         **{key: str(path) for key, path in tf_paths.items()})
        if lidars["holdout"] is not None:
            artifacts["four_lidars_holdout"] = lidars["holdout"]["artifacts"]
        if base is not None:
            artifacts["base_link"] = base["artifacts"]
        timings["total"] = perf_counter() - start
        report = dict(schema_version=1, overall_status=overall, gates=gates, parameters=params, timings=timings,
                      artifacts=artifacts, four_lidars=lidars,
                      base_link=base_report,
                      imu_parent=imu_parent,
                      transform_sources=dict(lidars="calibrated", imu_and_base="tf_static" if base is None else "calibrated"),
                      target_eval=target)
        # Validate strict JSON before publishing the final deliverables.
        json.dumps(report, allow_nan=False)
        write_output(yaml_path, "# Extrinsics in meters and radians.\n" + yaml.safe_dump(transforms, sort_keys=False))
        for path in dict.fromkeys(tf_paths.values()):
            write_output(path, tf_yaml)
        write_json(report_path, report)
    if progress_cb is not None:
        progress_cb("pipeline_finalize", 1.0, "Calibration delivery published")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="Training ROS 2 MCAP bag directory")
    parser.add_argument("--output-dir", type=Path, help="Delivery directory (default: <bag>/<artifacts-name>/delivery)")
    parser.add_argument("--vehicle-id", help="Vehicle ID for the whole-vehicle static TF YAML")
    parser.add_argument("--holdout-bag", type=Path, help="Independent recording for blind validation")
    parser.add_argument("--suggested", type=Path, help="Comparison LiDAR transforms YAML")
    parser.add_argument("--artifacts-name", default="lidar_calib_artifacts", help="Calibration artifact folder in the bag")
    parser.add_argument("--workers", type=int, default=default_workers(), help="LiDAR preparation and optimization worker count (default: %(default)s)")
    parser.add_argument("--rebuild-tracks", action="store_true")
    parser.add_argument("--rebuild-patches", action="store_true")
    parser.add_argument("--rebuild-motion", action="store_true")
    parser.add_argument("--buffer-s", type=float, default=0.0, help="Seconds withheld on both sides of each stop")
    parser.add_argument("--skip-base-link", action="store_true", help="Deliver the factory IMU and base_link transforms")
    parser.add_argument("--skip-target-eval", action="store_true")
    parser.add_argument("--mod4-desawtooth", dest="enable_mod4_desawtooth",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Enable in-memory Airy Mod-4 desawtooth compensation for target evaluation")
    parser.add_argument("--flat-ground-weight", type=float, default=DEFAULT_FLAT_GROUND_WEIGHT,
                        help="Weight for the top-referenced endpoint ground constraint (default: %(default)s)")
    parser.add_argument("--no-flat-ground-constraint", action="store_true",
                        help="Disable the endpoint ground constraint")
    args = parser.parse_args(argv)
    if args.vehicle_id:
        try:
            infer_vehicle_id(args.bag, args.vehicle_id)
        except ValueError as exc:
            parser.error(str(exc))
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not isfinite(args.buffer_s) or args.buffer_s < 0:
        parser.error("--buffer-s must be finite and nonnegative")
    if not isfinite(args.flat_ground_weight) or args.flat_ground_weight < 0:
        parser.error("--flat-ground-weight must be finite and nonnegative")
    if args.no_flat_ground_constraint:
        args.flat_ground_weight = 0.0
    del args.no_flat_ground_constraint
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run_calibration_pipeline(**vars(args), progress_cb=lambda stage, progress, message:
                                          print(f"[{progress:6.1%}] {stage} | {message}", flush=True))
    except (CalibrationCancelled, KeyboardInterrupt):
        return 130
    print(f"{report['overall_status']} {report['artifacts']['calibration_report']}")
    return int(report["overall_status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
