"""Calibrate the front-anchored four-LiDAR rig with reserved stationary scans."""
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from . import calibrate_four_lidars_joint as joint
from . import segmentation
from ._calibration_runtime import check_cancel, checkpoint, resolve_artifact_root, writable_output
from .calibrate_flat_ground import VEL_TOPIC
from .calibrate_four_lidars_joint import DEFAULT_FLAT_GROUND_WEIGHT
from .segmentation import STATIC_SYNC_NS
from .sensor_health import sensor_health


def _read_wheel_samples(bag, check):
    messages = joint.bag_messages(bag, [VEL_TOPIC])
    rows = {}
    for _, raw in messages:
        check()
        from autoware_vehicle_msgs.msg import VelocityReport
        from rclpy.serialization import deserialize_message

        msg = deserialize_message(raw, VelocityReport)
        stamp = msg.header.stamp
        rows[stamp.sec * segmentation.NS_PER_S + stamp.nanosec] = msg.longitudinal_velocity
    times = np.array(sorted(rows), dtype=np.int64)
    speeds = np.array([rows[t] for t in times])
    return times, speeds


def _wheel_signal(store, tracks, check):
    times, speeds = segmentation.cached_wheel_samples(
        store, partial(_read_wheel_samples, store.bag, check))
    # Use wheels only if the signal can support the full four-track overlap.
    first = max(t["times_ns"][0] for t in tracks.values())
    last = min(t["times_ns"][-1] for t in tracks.values())
    max_gap_s = 0.3
    if (len(times) >= 2 and times[0] <= first and times[-1] >= last
            and np.diff(times).max() <= max_gap_s * segmentation.NS_PER_S
            and np.isfinite(speeds).all()):
        return dict(wheel_times_ns=times, wheel_speeds=speeds, wheel_max_gap_s=max_gap_s)
    return {}


def _prepare(store, *, workers, rebuild_tracks, rebuild_patches, buffer_s, ground_match_ns,
             timings, update, check, holdout_store=None):
    update("four_lidars_tracks", "Loading four LiDAR tracks and factory transforms")
    start = perf_counter()
    stores = (store,) if holdout_store is None else (store, holdout_store)
    tracks, factory, sources = joint.load_tracks_batch(
        stores, workers, rebuild=rebuild_tracks, check=check)[0]
    timings["load_tracks"] = perf_counter() - start

    update("segmentation", "Detecting and reserving stationary intervals")
    start = perf_counter()
    velocities = {s: joint.scan_velocities(track) for s, track in tracks.items()}
    wheel = _wheel_signal(store, tracks, check)
    segments = segmentation.detect_segments(tracks, velocities, ground_match_ns=ground_match_ns, **wheel)
    segmentation.write_segments_json(store.root / "segments.json", segments)
    store.record("segments.json")
    flags = segmentation.apply_zero_leakage_flags(tracks, segments, buffer_s=buffer_s)
    # Reference-pose interpolation must also stay outside the reserved intervals.
    masked_tracks = {s: dict(track, flags=flags[s]) for s, track in tracks.items()}
    queries = joint.pick_queries(masked_tracks, flags, velocities)
    groups = segmentation.to_static_groups(segments)
    groups = [group for group in groups if len(group["top"])]
    timings["select_scans"] = perf_counter() - start

    update("four_lidars_patches", "Loading independently deskewed planar patches")
    start = perf_counter()
    clouds = joint.read_patches(store, tracks, velocities, workers=workers,
                                rebuild=rebuild_patches, timings=timings)
    timings["read_patches"] = perf_counter() - start

    update("four_lidars_maps", "Building and checking isolated local maps")
    start = perf_counter()
    neighbors = {s: set() for s in joint.SENSORS}
    frames, sampling, counts = joint._build_local_maps(
        store.bag, tracks, velocities, clouds, flags, queries, workers,
        neighbors_by_sensor=neighbors, check=check)
    isolation = segmentation.verify_zero_leakage(
        tracks, segments, queries, {s: sorted(ids) for s, ids in neighbors.items()}, buffer_s=buffer_s)
    isolation.update(query_count=sum(map(len, queries.values())),
                     map_window_count=sum(map(len, counts.values())),
                     unique_map_neighbor_count=sum(map(len, neighbors.values())))
    timings["build_localmaps"] = perf_counter() - start
    joint.write_selection(store, tracks, velocities, queries, groups, frames, sampling, counts)
    if not isolation["zero_leakage"]:
        store.write_json("results/zero_leakage_failure.json", isolation)
        raise RuntimeError(f"{store.bag}: stationary scans leaked into LiDAR calibration data")
    return tracks, factory, segments, frames, clouds, groups, isolation, sources, sampling, bool(wheel)


def _static_score(tracks, clouds, groups, candidates, workers, ground_match_ns):
    static_frames = joint._build_static_frames(clouds, groups, workers)
    score = joint._score_static(tracks, static_frames, groups, candidates, workers=workers,
                                ground_match_ns=ground_match_ns)
    score["z_span_rms_cm"] = {
        label: score["ground_all"]["metrics"][label]["all_four_common"]["height_span_rms_cm"]
        if score["ground_all"] is not None else None for label in candidates
    }
    return score


def run_four_lidars_calibration(bag, *, output_dir=None, holdout_bag=None, suggested=None,
                                artifacts_name="lidar_calib_artifacts", workers=1,
                                rebuild_tracks=False, rebuild_patches=False, buffer_s=0.0,
                                ground_match_ns=STATIC_SYNC_NS, flat_ground_weight=DEFAULT_FLAT_GROUND_WEIGHT,
                                progress_cb=None, cancel_check=None):
    """Fit the training bag from factory TF and score a frozen solution on any holdout.

    The holdout's caches live beneath the training artifact directory. The
    holdout bag itself is opened read-only. Progress is a fraction in [0, 1].
    """
    bag = Path(bag).resolve()
    holdout_bag = Path(holdout_bag).resolve() if holdout_bag is not None else None
    if holdout_bag == bag:
        raise ValueError("LiDAR holdout must be a different bag")
    if workers < 1 or not isfinite(buffer_s) or buffer_s < 0 or ground_match_ns <= 0:
        raise ValueError("workers and ground_match_ns must be positive and buffer_s nonnegative")
    if not isfinite(flat_ground_weight) or flat_ground_weight < 0:
        raise ValueError("flat_ground_weight must be finite and nonnegative")
    output_dir = writable_output(output_dir) if output_dir is not None else None
    root = resolve_artifact_root(bag, artifacts_name, output_dir=output_dir)
    suggested = Path(suggested).resolve() if suggested is not None else None
    if suggested is not None and not suggested.is_file():
        raise FileNotFoundError(suggested)
    comparison = joint.load_suggested(suggested)
    check = partial(check_cancel, cancel_check)
    notify = partial(checkpoint, progress_cb, cancel_check)
    check()
    store = joint.ArtifactStore(bag, artifacts_name, root=root)
    relative = "results/calibrated_extrinsics.yaml"
    timings = {}
    start = perf_counter()
    started_at = joint.utc_now()
    prepare_options = dict(workers=workers, rebuild_tracks=rebuild_tracks, rebuild_patches=rebuild_patches,
                           buffer_s=buffer_s, ground_match_ns=ground_match_ns, check=check)
    train_progress = iter((0.0, 0.10, 0.20, 0.35))
    with ExitStack() as locks:
        locks.enter_context(store.run())
        holdout_store = None
        if holdout_bag is not None:
            holdout_root = writable_output(root / "holdout")
            if holdout_root == root or not holdout_root.is_relative_to(root):
                raise ValueError(f"Holdout artifacts must resolve under the training artifacts: {holdout_root}")
            holdout_store = joint.ArtifactStore(holdout_bag, root=holdout_root)
            if workers >= 2:
                locks.enter_context(holdout_store.run())
        (tracks, factory, segments, frames, clouds, groups, isolation, sources,
         sampling, wheel_used) = _prepare(
            store, timings=timings, update=lambda stage, msg: notify(stage, next(train_progress), msg),
            holdout_store=holdout_store if workers >= 2 else None, **prepare_options)

        notify("four_lidars_optimization", 0.50, "Fitting the 18-parameter closed-loop LiDAR model")
        phase = perf_counter()
        endpoints = [segments["start_static"], segments["end_static"]]
        endpoint_groups = [group for group in segmentation.to_static_groups(endpoints) if len(group["top"])]
        ground_constraints = (joint.extract_flat_ground_constraints(tracks, endpoint_groups, match_ns=ground_match_ns)
                              if flat_ground_weight > 0 else None)
        mounts, fit = joint._refine(
            frames, factory, workers=workers, artifacts=store, check=check,
            ground_constraints=ground_constraints, flat_ground_weight=flat_ground_weight)
        timings["refine"] = perf_counter() - phase
        del frames
        fit["correction_from_tf_static"] = {
            s: joint.corrections(mounts[s], factory[s]) for s in joint.VARIABLES
        }

        notify("four_lidars_static", 0.68, "Scoring the reserved stationary scans")
        phase = perf_counter()
        candidates = dict(tf_static=factory, calibrated=mounts)
        if comparison is not None:
            candidates["suggested"] = joint.anchor(comparison, factory["front"])
        endpoint_roles = [segment["role"] for segment in endpoints
                          if segment is not None and len(segment["sample_indices"]["top"])]
        static = dict(
            endpoint_roles=endpoint_roles,
            start_end=_static_score(tracks, clouds, endpoint_groups, candidates, workers, ground_match_ns),
            all=_static_score(tracks, clouds, groups, candidates, workers, ground_match_ns))
        timings["static_self_check"] = perf_counter() - phase
        del clouds, tracks
        phase = perf_counter()
        health = sensor_health(bag, segments["start_static"], factory, cancel_check)
        timings["sensor_health"] = perf_counter() - phase

        holdout = None
        if holdout_store is not None:
            phase = perf_counter()
            if workers == 1:
                locks.enter_context(holdout_store.run())
            holdout_options = dict(prepare_options, rebuild_tracks=rebuild_tracks and workers == 1)
            holdout = _evaluate_holdout(holdout_store, bag, mounts, comparison, notify, holdout_options)
            timings["holdout"] = perf_counter() - phase
        notify("four_lidars_finalize", 0.98, "Publishing LiDAR transforms and diagnostics")
        joint.write_mounts(root / relative, mounts, "Joint calibration from factory TF. Front fixed.")
        store.record(relative)
        (root / "results/zero_leakage_failure.json").unlink(missing_ok=True)
        timings["total"] = perf_counter() - start
        summary = dict(bag=str(bag), calibrated_extrinsics_yaml=str(root / relative),
                       lidar_extrinsics_sha256=sha256((root / relative).read_bytes()).hexdigest(),
                       segments_path=str(root / "segments.json"), segments=segmentation.segmentation_to_dict(segments),
                       wheel_used_for_segmentation=wheel_used, zero_leakage=isolation, sampling=sampling,
                       training=fit, sensor_health=health, static_self_check=static, holdout=holdout, timings=timings,
                       ground_match_ns=ground_match_ns)
        summary_path = "results/calibration_summary.json"
        store.record(summary_path)
        summary["artifacts"] = {name: str(root / name) for name in sorted(store.files | {"manifest.json"})}
        if output_dir is not None:
            summary["artifacts"]["four_lidars_report"] = str(output_dir / "four_lidars_report.json")
        store.write_json(summary_path, summary)
        parameters = dict(workers=workers, artifacts_name=artifacts_name, rebuild_tracks=rebuild_tracks,
                          rebuild_patches=rebuild_patches, buffer_s=buffer_s, ground_match_ns=ground_match_ns,
                          flat_ground_weight=flat_ground_weight, suggested=str(suggested) if suggested else None,
                          holdout_bag=str(holdout_bag) if holdout_bag else None)
        convergence = {key: fit[key] for key in ("iterations", "updates", "converged")}
        convergence["condition_number"] = fit["information"]["condition_number"]
        store.finish(bag_id=joint.bag_id(bag), started_at=started_at, finished_at=joint.utc_now(),
                     parameters=parameters, timings=timings, convergence=dict(tf=convergence),
                     cache_sources=dict(tracks=sources, patches=timings["patch_cache_source"]))
        if output_dir is not None:
            joint.write_json(output_dir / "four_lidars_report.json", summary)
    if progress_cb is not None:
        progress_cb("four_lidars_finalize", 1.0, "LiDAR calibration artifacts published")
    return summary


def _evaluate_holdout(store, train_bag, mounts, comparison, notify, options):
    bag, root = store.bag, store.root
    timings = {}
    started_at, start = joint.utc_now(), perf_counter()
    holdout_progress = iter((0.73, 0.77, 0.81, 0.85))
    (tracks, factory, segments, frames, clouds, groups, isolation, sources, _,
     wheel_used) = _prepare(
        store, timings=timings,
        update=lambda stage, msg: notify(f"{stage}_holdout", next(holdout_progress), msg), **options)
    notify("four_lidars_holdout", 0.92, "Scoring frozen LiDAR transforms on the holdout")
    candidates = dict(tf_static=factory, held_out=mounts)
    if comparison is not None:
        candidates["suggested"] = joint.anchor(comparison, factory["front"])
    workers = options["workers"]
    phase = perf_counter()
    metrics = joint.score_holdout(tracks, frames, candidates, str(train_bag), workers)
    metrics["static"] = _static_score(tracks, clouds, groups, candidates, workers, options["ground_match_ns"])
    timings["scoring"] = perf_counter() - phase
    phase = perf_counter()
    health = sensor_health(bag, segments["start_static"], factory, options["check"])
    timings.update(sensor_health=perf_counter() - phase, total=perf_counter() - start)
    result = dict(bag=str(bag), zero_leakage=isolation, sensor_health=health, scores=metrics, timings=timings,
                  wheel_used_for_segmentation=wheel_used)
    store.record("results/holdout_summary.json")
    result["artifacts"] = {name: str(root / name) for name in sorted(store.files | {"manifest.json"})}
    store.write_json("results/holdout_summary.json", result)
    store.finish(bag_id=joint.bag_id(bag), started_at=started_at, finished_at=joint.utc_now(),
                 timings=timings, fitted=False, fitted_on=str(train_bag),
                 cache_sources=dict(tracks=sources, patches=timings["patch_cache_source"]))
    return result
