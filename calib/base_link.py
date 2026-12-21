"""Run pure LO, IMU calibration, corrected LIO and adaptive wheel hand-eye fitting."""
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile
import zlib

import yaml

from . import adaptive_wheel_calibration as wheel
from . import calibrate_base, calibrate_imu, iterated_lio
from ._calibration_runtime import check_cancel, checkpoint, output_lock, writable_output
from .calibrate_flat_ground import estimate_level, ground_report, mat_to_pose, pose_to_mat
from .check_lidar_extrinsics import KIT, fingerprint
from .calibrate_four_lidars_joint import (
    _cancellable_process_pool, _wait_for_jobs, write_json, write_output,
)


# Bump when iterated_lio or any of its numerical dependencies changes.
LIO_CACHE_VERSION = 1


def _signature(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _cache_matches(manifest, path, scans, key):
    try:
        return json.loads(manifest.read_text(encoding="utf-8")) == dict(
            key=key, lo=_signature(path), scans=_signature(scans))
    except (FileNotFoundError, ValueError):
        return False


def _pure_lo_key(bag, relative_sha256):
    return dict(schema_version=1, mode="lo", bag=fingerprint(bag), relative_sha256=relative_sha256)


def _pure_lo_cache_matches(path, key):
    return _cache_matches(path.with_suffix(".cache.json"), path, path.with_suffix(".scans.npz"), key)


def _verify_lo_inputs(bag, relative, key):
    if (sha256(relative.read_bytes()).hexdigest() != key["relative_sha256"]
            or fingerprint(bag) != key["bag"]):
        raise RuntimeError("The recording or its LiDAR transforms changed during pure LO extraction")


def _publish_pure_lo(fresh, path, key):
    fresh_scans = fresh.with_suffix(".scans.npz")
    signatures = dict(lo=_signature(fresh), scans=_signature(fresh_scans))
    manifest = path.with_suffix(".cache.json")
    manifest.unlink(missing_ok=True)
    fresh_scans.replace(path.with_suffix(".scans.npz"))
    fresh.replace(path)
    write_json(manifest, dict(key=key, **signatures))


def _pure_lo(bag, relative, relative_sha256, path, rebuild, check=None, *, workers=1):
    key = _pure_lo_key(bag, relative_sha256)
    if not rebuild and _pure_lo_cache_matches(path, key):
        return True
    from . import extract_motion

    with TemporaryDirectory(dir=path.parent) as directory:
        fresh = Path(directory) / path.name
        extract_motion.extract(bag, fresh, relative=relative, pure=True, workers=workers)
        if check is not None:
            check()
        _verify_lo_inputs(bag, relative, key)
        _publish_pure_lo(fresh, path, key)
    return False


def _parallel_pure_lo(recordings, relative, digest, check, workers):
    # Keep worker output under parent-owned staging so even a stopped worker
    # cannot leave a partially published LO/scans/cache trio.
    with TemporaryDirectory(dir=recordings[0][2].parent) as staging:
        work = [(bag, path, Path(staging) / path.name, _pure_lo_key(bag, digest))
                for _, bag, path in recordings]
        per_bag = max(1, min(4, workers // 2))
        with _cancellable_process_pool(2) as pool:
            jobs = set()
            for bag, _, fresh, _ in work:
                check()
                jobs.add(pool.submit(_pure_lo, bag, relative, digest, fresh, True, workers=per_bag))
            _wait_for_jobs(jobs, check)
        for bag, _, fresh, key in work:
            _verify_lo_inputs(bag, relative, key)
            if not _pure_lo_cache_matches(fresh, key):
                raise ValueError(f"{bag}: invalid generated pure LO cache")
        check()
        for _, path, fresh, key in work:
            _publish_pure_lo(fresh, path, key)
    return dict.fromkeys((role for role, _, _ in recordings), False)


def _prepare_pure_lo(bag, holdout_bag, relative, digest, train_path, test_path,
                     rebuild, workers, notify, check):
    recordings = [("train", bag, train_path)]
    if test_path is not None:
        recordings.append(("holdout", holdout_bag, test_path))
        if workers >= 2 and (rebuild or not any(
                _pure_lo_cache_matches(path, _pure_lo_key(recording, digest))
                for _, recording, path in recordings)):
            notify("base_link_lo_holdout", 0.18, "Preparing training and holdout pure LiDAR odometry")
            return _parallel_pure_lo(recordings, relative, digest, check, workers)

    cache = {}
    for role, recording, path in recordings:
        if role == "holdout":
            notify("base_link_lo_holdout", 0.18, "Preparing the holdout pure LiDAR odometry")
        cache[role] = _pure_lo(recording, relative, digest, path, rebuild, check, workers=min(4, workers))
    return cache


def _file_revision(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _file_fingerprint(path, previous=None):
    revision = _file_revision(path)
    if os.name == "posix" and previous and previous.get("revision") == revision:
        checksum = previous.get("sha256")
        if isinstance(checksum, str) and len(checksum) == 64:
            return dict(revision=revision, sha256=checksum)
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(partial(stream.read, 1024 * 1024), b""):
            digest.update(chunk)
    if _file_revision(path) != revision:
        raise RuntimeError(f"{path} changed while being fingerprinted")
    return dict(revision=revision, sha256=digest.hexdigest())


def _lio_key(train, holdout, calibration, bias_only, previous_scans=None):
    imu = json.loads(calibration.read_text(encoding="utf-8"))
    canonical = json.dumps(imu, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return dict(version=LIO_CACHE_VERSION, bias_only=bias_only,
                train=_file_fingerprint(train),
                holdout=_file_fingerprint(holdout) if holdout is not None else None,
                # The scans can be hundreds of MiB. Reuse their digest only
                # while file identity, size, mtime and filesystem ctime match.
                scans=_file_fingerprint(train.with_suffix(".scans.npz"), previous_scans),
                imu_sha256=sha256(canonical.encode("utf-8")).hexdigest())


def _corrected_lio(train, holdout, calibration, output, rebuild, check, *, bias_only=False, workers=1):
    manifest = output.with_suffix(".cache.json")
    saved = {}
    if not rebuild:
        try:
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or not isinstance(saved.get("key"), dict):
                saved = {}
        except (OSError, ValueError):
            pass
    previous_scans = saved.get("key", {}).get("scans")
    key = _lio_key(train, holdout, calibration, bias_only,
                   previous_scans if isinstance(previous_scans, dict) else None)
    check()
    if saved.get("key") == key:
        try:
            if saved.get("output") == _file_fingerprint(output)["sha256"]:
                return calibrate_base.load_run(output), True
        except (OSError, ValueError, KeyError, EOFError, BadZipFile, zlib.error):
            pass
    with TemporaryDirectory(dir=output.parent) as directory:
        fresh = Path(directory) / output.name
        iterated_lio.run(train, fresh, calibration=calibration, bias_only=bias_only, workers=workers)
        check()
        if _lio_key(train, holdout, calibration, bias_only, key["scans"]) != key:
            raise RuntimeError("The LO or IMU inputs changed during corrected LIO")
        run = calibrate_base.load_run(fresh)
        digest = _file_fingerprint(fresh)["sha256"]
        manifest.unlink(missing_ok=True)
        fresh.replace(output)
        write_json(manifest, dict(key=key, output=digest))
    return run, False


def _project_gyro_yaw(run, level):
    """Project raw IMU angular rates onto the leveled sensor-kit yaw axis."""
    if "imu_prior" not in run:
        return run
    gyro = run["gyro"].copy()
    gyro[:, 3] = gyro[:, 1:4] @ (level @ run["imu_prior"])[2, :3]
    return dict(run, gyro=gyro)


def _score(run, lag, pose, heading, s_v):
    wheels = run["wheels"]
    pairs = wheel.sliding_pairs(run, lag)
    intervals, relative, dt = wheel.window_data(run, pairs, lag)
    raw = wheel.wheel_deltas(wheels, intervals), relative, dt
    return dict(motion=wheel.score_both(wheels, intervals, raw, calibrate_base.groups(raw), pose, heading, s_v),
                ground=ground_report({s: rows for s, rows in run["planes"].items() if len(rows)},
                                     run["old"], pose))


def _write_candidate(path, geometry, intrinsics):
    values = ", ".join(f"{name}={value:.16g}" for name, value in intrinsics.items())
    write_output(path, "# Transform base_link <- sensor_kit_base_link. Units m, rad.\n"
                 f"# Wheel model {values}.\n" + yaml.safe_dump({"base_link": {KIT: geometry}}, sort_keys=False))


def run_base_link_calibration(bag, lidar_extrinsics_yaml, *, output_dir, holdout_bag=None,
                              imu_frozen=("rz", "x", "y"), rebuild_motion=False, workers=1,
                              progress_cb=None, cancel_check=None):
    """Train on one recording and optionally score frozen parameters on a second.

    The corrected LIO keyframe solution is primary. Holdout hand-eye residuals
    use its independent pure LO track with the training wheel lag and model.
    """
    bag = Path(bag).resolve()
    relative = Path(lidar_extrinsics_yaml).resolve()
    holdout_bag = Path(holdout_bag).resolve() if holdout_bag is not None else None
    if holdout_bag == bag:
        raise ValueError("base_link holdout must be a different bag")
    if workers < 1:
        raise ValueError("workers must be positive")
    out = writable_output(output_dir)
    notify = partial(checkpoint, progress_cb, cancel_check)
    check = partial(check_cancel, cancel_check)
    check()
    timings = {}
    start = phase = perf_counter()
    with output_lock(out):
        notify("base_link_lo", 0.0, "Preparing pure LiDAR odometry")
        digest = sha256(relative.read_bytes()).hexdigest()
        train_path = out / "train_lo.npz"
        test_path = out / "holdout_lo.npz" if holdout_bag is not None else None
        cache = _prepare_pure_lo(bag, holdout_bag, relative, digest, train_path, test_path,
                                 rebuild_motion, workers, notify, check)
        timings["pure_lo"] = perf_counter() - phase

        notify("base_link_imu", 0.30, "Calibrating IMU against the pure LiDAR track")
        phase = perf_counter()
        imu_path = out / "imu_calibration.json"
        imu = calibrate_imu.calibrate(train_path, test_path, frozen=imu_frozen)
        check()
        write_json(imu_path, imu)
        timings["imu"] = perf_counter() - phase

        notify("base_link_lio", 0.50, "Generating corrected LIO with squared robust weights")
        phase = perf_counter()
        lio_path = out / "corrected_lio.npz"
        lio, lio_hit = _corrected_lio(train_path, test_path, imu_path, lio_path, rebuild_motion, check,
                                      workers=min(4, workers))
        timings["lio"] = perf_counter() - phase

        notify("base_link_keyframes", 0.74, "Fitting the wheel model and adaptive LIO keyframes")
        phase = perf_counter()
        train = calibrate_base.load_run(train_path)
        level = estimate_level(train["planes"], train["old"])
        sync = calibrate_base.timing(train, level)
        if sync["boundary"]:
            raise ValueError("Training time alignment hit the search limit")
        lag = sync["wheel_offset_s"]
        fit = wheel.fit_mode(_project_gyro_yaw(lio, level), level, lag)
        heading = fit["stage_one"]["models"]["affine"]
        keyframes = fit["methods"]["keyframes"]
        coverage = keyframes["training_coverage"]
        distribution = dict(total=coverage["total"], straight=coverage["straight"],
                            left_turn=coverage["left"], right_turn=coverage["right"])
        test = calibrate_base.load_run(test_path) if test_path is not None else None
        candidates = {}
        artifacts = dict(imu_calibration=str(imu_path), corrected_lio=str(lio_path),
                         corrected_lio_cache=str(lio_path.with_suffix(".cache.json")),
                         base_link_report=str(out / "base_link_report.json"))
        for role, path in (("train", train_path), ("holdout", test_path)):
            if path is not None:
                artifacts.update({f"{role}_lo": str(path), f"{role}_scans": str(path.with_suffix(".scans.npz")),
                                  f"{role}_lo_cache": str(path.with_suffix(".cache.json"))})
        for method in ("keyframes", "sliding"):
            check()
            name = f"lio_{method}"
            result = fit["methods"][method]["joint"]
            intrinsics = dict(s_omega=heading["s_omega"], b_v=heading["b_v"], s_v=result["s_v"], wheel_offset_s=lag)
            pose = pose_to_mat(result["pose"])
            candidate_path = out / f"{name}.yaml"
            candidates[name] = dict(
                pose=result["pose"], wheel_intrinsics=intrinsics, yaml=str(candidate_path),
                self_check=_score(lio, lag, pose, heading, result["s_v"]),
                holdout_scores=_score(test, lag, pose, heading, result["s_v"]) if test is not None else None)
            artifacts[name] = str(candidate_path)
        factory_self_check = _score(lio, lag, train["old"], heading, 1.0)
        factory_holdout_scores = _score(test, lag, test["old"], heading, 1.0) if test is not None else None
        timings["keyframes"] = perf_counter() - phase

        notify("base_link_finalize", 0.98, "Publishing base_link candidates and wheel parameters")
        if sha256(relative.read_bytes()).hexdigest() != digest:
            raise RuntimeError("The LiDAR transforms changed during base_link calibration")
        for candidate in candidates.values():
            _write_candidate(Path(candidate["yaml"]), candidate["pose"], candidate["wheel_intrinsics"])
        main = candidates["lio_keyframes"]
        timings["total"] = perf_counter() - start
        summary = dict(bag=str(bag), holdout_bag=str(holdout_bag) if holdout_bag else None,
                       lidar_extrinsics_sha256=digest, motion_cache_hits=cache, cache_hits=dict(cache, lio=lio_hit),
                       imu_frame=imu["imu_frame"], imu_calibration=imu, imu_extrinsic=imu["candidate"],
                       method="lio_keyframes",
                       candidate=main["pose"], base_link_extrinsics_yaml=main["yaml"],
                       wheel_intrinsics=main["wheel_intrinsics"], keyframes=distribution,
                       timing=sync, ground_level=mat_to_pose(level), fit=fit, candidates=candidates,
                       self_check=main["self_check"], holdout_scores=main["holdout_scores"],
                       factory_pose=mat_to_pose(train["old"]), factory_self_check=factory_self_check,
                       factory_holdout_scores=factory_holdout_scores, artifacts=artifacts, timings=timings)
        write_json(out / "base_link_report.json", summary)
    if progress_cb is not None:
        progress_cb("base_link_finalize", 1.0, "base_link calibration artifacts published")
    return summary
