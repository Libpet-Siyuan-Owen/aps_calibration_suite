"""Two-stage offline wheel calibration using frozen LO and corrected LIO tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .calibrate_base import (body_velocity, estimate_level, groups, load_run,
                            residuals, rms, timing, wheel_poses, yaw_of)
from .calibrate_flat_ground import mat_to_pose, pose_to_mat
from .check_excalibur import solve_external
from .heading_gain import KIT, LAG, ROOT
from .keyframe_selection import (ACCEL_SPAN_S, BIAS_SPAN_S, BUDGET, LIMITS, MAX_S,
                                MIN_S, RIDGE, TARGET_S, direction_counts,
                                greedy_select, information_blocks, observability,
                                planar_jacobians, prepare_candidates)


PRIMARY = "152645"
SECONDARY = "151234"
STRAIGHT_QUOTA = 4


def sliding_pairs(run, lag):
    stamps = run["track"][:, 0] + lag
    wheel_times = run["wheels"][:, 0]
    step = max(1, round(1.0 / np.median(np.diff(stamps))))
    indices = np.flatnonzero((stamps >= wheel_times[0]) & (stamps <= wheel_times[-1]))
    if len(indices) - step < 10 or np.max(np.diff(wheel_times)) > .3:
        raise ValueError("Insufficient sliding windows or a gap in wheel data")
    return np.column_stack((indices[:-step], indices[step:]))


def modeled_wheel_poses(wheels, times, s_omega=1., b_v=0., s_v=1.):
    """Apply the yaw model to raw forward speed, then scale only forward speed."""
    corrected = wheels.copy()
    corrected[:, 3] = s_omega * wheels[:, 3] + b_v * wheels[:, 1]
    corrected[:, 1] *= s_v
    return wheel_poses(corrected, times)


def wheel_deltas(wheels, intervals, s_omega=1., b_v=0., s_v=1.):
    start, end = np.split(modeled_wheel_poses(wheels, intervals.T.ravel(), s_omega, b_v, s_v), 2)
    return np.linalg.inv(start) @ end


def window_data(run, pairs, lag):
    intervals = run["track"][pairs, 0] + lag
    wheel_times = run["wheels"][:, 0]
    if np.any(intervals < wheel_times[0]) or np.any(intervals > wheel_times[-1]):
        raise ValueError("The training lag does not cover the requested window endpoints")
    start, end = pairs.T
    k = np.linalg.inv(run["poses"][start]) @ run["poses"][end]
    return intervals, k, intervals[:, 1] - intervals[:, 0]


def yaw_regressors(wheels, intervals, dt):
    """Mean raw yaw rate and signed forward speed from the integrator primitives."""
    wt = wheels[:, 0]
    primitive = cumulative_trapezoid(wheels[:, [3, 1]], wt, axis=0, initial=0.)
    return np.column_stack([
        (np.interp(intervals[:, 1], wt, col) - np.interp(intervals[:, 0], wt, col)) / dt
        for col in primitive.T
    ])


def yaw_rate_error(target, rate, dt):
    # Wrap the yaw increment before dividing by its duration.
    difference = (target - rate) * dt
    return np.degrees(np.arctan2(np.sin(difference), np.cos(difference)) / dt)


def fit_heading(wheels, intervals, k, dt, level, mask):
    design = yaw_regressors(wheels, intervals, dt)
    target = yaw_of(level @ k @ np.linalg.inv(level)) / dt
    results = {}
    for name, columns in (("proportional", 1), ("affine", 2)):
        f = design[:, :columns]
        coeff, _, rank, singular = np.linalg.lstsq(f[mask], target[mask], rcond=None)
        if rank != columns:
            raise ValueError(f"Insufficient yaw excitation for the {name} model")
        results[name] = dict(s_omega=float(coeff[0]), b_v=float(coeff[1]) if columns == 2 else 0.,
                             design_singular_values=singular.tolist(),
                             training_yaw_rate_rms_deg_s=rms(yaw_rate_error(target, f @ coeff, dt)[mask]))
    return dict(models=results, n=int(mask.sum()),
                raw_training_yaw_rate_rms_deg_s=rms(yaw_rate_error(target, design[:, 0], dt)[mask]))


def affine_wheel_motion(wheels, intervals, heading):
    d = wheel_deltas(wheels, intervals, heading["s_omega"], heading["b_v"])
    doubled = wheel_deltas(wheels, intervals, heading["s_omega"], heading["b_v"], s_v=2.)
    return d, doubled[:, :2, 3] - d[:, :2, 3]


def planar_pose(level, x, y, yaw):
    pose = level.copy()
    pose[:2, 3] = [x, y]
    pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix() @ level[:3, :3]
    return pose


def fit_joint(d, k, dt, longitudinal, level):
    """Minimize time-normalized planar translation hand-eye residuals."""
    def cost(params):
        pose = planar_pose(level, *params[:3])
        expected = pose @ k @ np.linalg.inv(pose)
        measured = d[:, :2, 3] + (params[3] - 1.) * longitudinal
        return ((expected[:, :2, 3] - measured) / dt[:, None]).ravel()

    result = least_squares(cost, [*level[:2, 3], 0., 1.],
                           bounds=([-np.inf, -np.inf, -np.inf, 0.], np.inf),
                           ftol=1e-12, xtol=1e-12, gtol=1e-12)
    diagnosis = observability(result.jac.reshape(-1, 2, 4))
    if not result.success or diagnosis["4"]["rank"] < 4:
        raise ValueError("Four-parameter hand-eye fit failed or is rank deficient")
    return planar_pose(level, *result.x[:3]), float(result.x[3]), diagnosis


def select_with_straight_quota(blocks, straight, budget=BUDGET, quota=STRAIGHT_QUOTA):
    required = min(quota, int(straight.sum()))
    if required > budget:
        raise ValueError("Keyframe budget is smaller than the straight quota")
    selected = list(greedy_select(blocks[straight], required))
    selected = np.flatnonzero(straight)[selected].tolist()
    accumulated = blocks[selected].sum(axis=0)
    remaining = np.setdiff1d(np.arange(len(blocks)), selected)
    while len(selected) < min(budget, len(blocks)):
        best = greedy_select(accumulated + blocks[remaining], 1)[0]
        index = remaining[best]
        selected.append(index)
        accumulated += blocks[index]
        remaining = np.delete(remaining, best)
    return np.asarray(selected, dtype=int)


def steady_pairs(run, level, lag):
    # The existing gate evaluates track time + LAG. Move only wheel timestamps
    # in its input so the gate and the integrator use the same training lag.
    wheels = run["wheels"].copy()
    wheels[:, 0] += LAG - lag
    return prepare_candidates(dict(run, wheels=wheels), level)


def fit_mode(run, level, lag):
    wheels = run["wheels"]
    pairs = sliding_pairs(run, lag)
    intervals, k, dt = window_data(run, pairs, lag)
    raw = wheel_deltas(wheels, intervals)
    masks = groups((raw, k, dt))
    heading_fit = fit_heading(wheels, intervals, k, dt, level, masks["all"])
    heading = heading_fit["models"]["affine"]
    d, longitudinal = affine_wheel_motion(wheels, intervals, heading)

    pair_pool, metrics, gate_summary = steady_pairs(run, level, lag)
    if len(pair_pool) < 2:
        raise ValueError("Insufficient eligible steady keyframes")
    pool_intervals, pool_k, pool_dt = window_data(run, pair_pool, lag)
    pool_d, pool_longitudinal = affine_wheel_motion(wheels, pool_intervals, heading)
    raw_pool = wheel_deltas(wheels, pool_intervals), pool_k, pool_dt
    leveled = level @ pool_k @ np.linalg.inv(level)
    jac = planar_jacobians(leveled, pool_longitudinal, pool_dt, yaw=0.)
    straight = groups(raw_pool)["straight"]
    chosen = select_with_straight_quota(information_blocks(jac), straight)
    times = run["track"][:, 0]
    keyframes = dict(gate_summary, eligible_coverage=direction_counts(raw_pool),
                     required_straight_count=min(STRAIGHT_QUOTA, int(straight.sum())),
                     selected_in_greedy_order=[
                         dict(start_s=float(times[pair_pool[i, 0]]),
                              end_s=float(times[pair_pool[i, 1]]),
                              is_straight=bool(straight[i]),
                              gates=dict(zip(LIMITS, metrics[i].tolist())))
                         for i in chosen])
    methods = {}
    for name, data, indices in (
        ("sliding", (d, k, dt, longitudinal, raw), slice(None)),
        ("keyframes", (pool_d, pool_k, pool_dt, pool_longitudinal, raw_pool[0]), chosen),
    ):
        d_fit, k_fit, dt_fit, dp_fit, raw_fit = (item[indices] for item in data)
        pose, s_v, diagnosis = fit_joint(d_fit, k_fit, dt_fit, dp_fit, level)
        fixed, solver_info = solve_external(d_fit, k_fit, level)
        methods[name] = dict(
            training_coverage=direction_counts((raw_fit, k_fit, dt_fit)),
            joint=dict(pose=mat_to_pose(pose), s_v=s_v, observability=diagnosis),
            excalibur=dict(pose=mat_to_pose(fixed), s_v=1., solver_info=solver_info),
        )
    return dict(stage_one=heading_fit, keyframe_selection=keyframes, methods=methods)


def score_motion(win, pose, masks):
    delta, speed, angles = residuals(win, pose)
    dt = win[2]
    lateral = body_velocity(pose @ win[1] @ np.linalg.inv(pose), dt)[:, 1]
    angles = np.arctan2(np.sin(angles), np.cos(angles))
    results = {}
    for name, mask in masks.items():
        row = results[name] = dict(n=int(mask.sum()))
        if row["n"]:
            row.update(translation_rms_cm=100. * rms(np.linalg.norm(delta[mask], axis=1)),
                       lateral_rms_mps=rms(lateral[mask]),
                       lateral_residual_rms_mps=rms(speed[mask, 1]),
                       yaw_rms_deg=rms(np.degrees(angles[mask])),
                       yaw_rate_rms_deg_s=rms(np.degrees(angles[mask] / dt[mask])))
    return results


def score_both(wheels, intervals, raw, masks, pose, heading, s_v):
    adapted = wheel_deltas(wheels, intervals, heading["s_omega"], heading["b_v"], s_v)
    return dict(adapted=score_motion((adapted, *raw[1:]), pose, masks),
                raw=score_motion(raw, pose, masks))


def train_fold(train_id, previous, lio_dir=ROOT):
    lo = load_run(ROOT / f"{train_id}.npz")
    lio = load_run(lio_dir / f"corrected_{train_id}_{train_id}.npz")
    if (str(lo["mode"]), str(lio["mode"])) != ("lo", "corrected"):
        raise ValueError("Unexpected cached training trajectory modes")
    if str(lo["bag"]) != str(lio["bag"]) or not str(lo["bag"]).endswith(f"_{train_id}"):
        raise ValueError("Unexpected cached training bag")
    for key in ("mounts", "wheels", "gyro", "start"):
        np.testing.assert_array_equal(lo[key], lio[key])
    imu = previous["folds"][train_id]["joint"][KIT]["imu_link"]
    np.testing.assert_allclose(lio["kit_imu"], pose_to_mat(imu), atol=1e-10)
    level = estimate_level(lo["planes"], lo["old"])
    sync = timing(lo, level)
    if sync["boundary"]:
        raise ValueError("Training time alignment hit the search limit")
    lag = sync["wheel_offset_s"]
    return dict(train=train_id, level=mat_to_pose(level), timing=sync,
                modes={name: fit_mode(run, level, lag)
                       for name, run in (("lo", lo), ("lio", lio))})


def validate_fold(fold, test_id):
    test = load_run(ROOT / f"{test_id}.npz")
    if test_id == fold["train"] or str(test["mode"]) != "lo" or not str(test["bag"]).endswith(f"_{test_id}"):
        raise ValueError("Holdout must be a different bag's pure LO cache")
    wheels = test["wheels"]
    lag = fold["timing"]["wheel_offset_s"]
    pairs = sliding_pairs(test, LAG)
    fixed_intervals, k, fixed_dt = window_data(test, pairs, LAG)
    fixed_raw = wheel_deltas(wheels, fixed_intervals), k, fixed_dt
    masks = groups(fixed_raw)
    intervals, k, dt = window_data(test, pairs, lag)
    raw = wheel_deltas(wheels, intervals), k, dt
    fold.update(holdout=test_id, holdout_coverage=direction_counts(fixed_raw))
    target = yaw_of(pose_to_mat(fold["level"]) @ k @ np.linalg.inv(pose_to_mat(fold["level"]))) / dt
    design = yaw_regressors(wheels, intervals, dt)
    for mode in fold["modes"].values():
        stage_one = mode["stage_one"]
        stage_one["raw_holdout_yaw_rate_rms_deg_s"] = rms(yaw_rate_error(target, design[:, 0], dt)[masks["all"]])
        for model in stage_one["models"].values():
            rate = design @ [model["s_omega"], model["b_v"]]
            model["holdout_yaw_rate_rms_deg_s"] = rms(yaw_rate_error(target, rate, dt)[masks["all"]])
        for method in mode["methods"].values():
            for solver in ("joint", "excalibur"):
                result = method[solver]
                result["holdout_motion"] = score_both(
                    wheels, intervals, raw, masks, pose_to_mat(result["pose"]),
                    stage_one["models"]["affine"], result["s_v"])


def compare_folds(folds):
    cross = {}
    for mode in ("lo", "lio"):
        first, second = (folds[bag]["modes"][mode] for bag in (PRIMARY, SECONDARY))
        yaw_difference = {}
        for model in ("proportional", "affine"):
            a, b = (item["stage_one"]["models"][model] for item in (first, second))
            yaw_difference[model] = {key: abs(a[key] - b[key]) for key in ("s_omega", "b_v")}
        methods = {}
        for method in first["methods"]:
            methods[method] = {}
            for solver in ("joint", "excalibur"):
                a, b = (item["methods"][method][solver] for item in (first, second))
                p, q = a["pose"], b["pose"]
                yaw = p["yaw"] - q["yaw"]
                methods[method][solver] = dict(
                    abs_dx_m=abs(p["x"] - q["x"]), abs_dy_m=abs(p["y"] - q["y"]),
                    abs_dyaw_rad=abs(float(np.arctan2(np.sin(yaw), np.cos(yaw)))),
                    abs_ds_v=abs(a["s_v"] - b["s_v"]))
        cross[mode] = dict(stage_one_absolute_difference=yaw_difference, methods=methods)
    return cross


def write_candidate(out, mode, fold):
    result = fold["modes"][mode]
    candidate = result["methods"]["sliding"]["joint"]
    heading = result["stage_one"]["models"]["affine"]
    note = (f"# Geometric candidate, {mode}, training bag {PRIMARY}, sliding windows, joint fit.\n"
            "# Transform base_link <- sensor_kit_base_link. Units m, rad.\n"
            f"# Offline wheel fit: s_omega={heading['s_omega']:.16g}, "
            f"b_v={heading['b_v']:.16g} rad/m, s_v={candidate['s_v']:.16g}.\n"
            f"# Training wheel time offset: {fold['timing']['wheel_offset_s']:.6g} s.\n")
    geometry = {"base_link": {KIT: candidate["pose"]}}
    (out / f"candidate_{PRIMARY}_{mode}.yaml").write_text(note + yaml.safe_dump(geometry, sort_keys=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lio-dir", type=Path, default=ROOT, help="Corrected LIO cache directory")
    parser.add_argument("--out", type=Path, default=ROOT / "adaptive_wheel", help="Report and candidate directory")
    args = parser.parse_args(argv)

    previous = json.loads((ROOT / "calibration_report.json").read_text())
    folds = {}
    for train_id, test_id in ((PRIMARY, SECONDARY), (SECONDARY, PRIMARY)):
        fold = train_fold(train_id, previous, args.lio_dir)
        validate_fold(fold, test_id)
        folds[train_id] = fold
    report = dict(
        primary_train=PRIMARY,
        candidate_method="sliding/joint (chosen before holdout scoring)",
        holdout="Pure LO; fixed raw masks and interval indices at +30 ms as in heading_gain; "
                "both scoring conventions use the training lag",
        timing_and_level_source="Training pure LO cache, shared by LO and corrected LIO",
        b_v_unit="rad/m of unscaled signed forward wheel speed",
        lateral_metric="RMS of lateral body velocity from the transformed LiDAR trajectory, "
                       "matching calibrate_base.evaluate; lateral_residual_rms_mps subtracts wheel lateral velocity",
        joint_objective="Planar translation hand-eye residual divided by duration",
        fixed_scale_solver="Excalibur DualQuaternionQCQPPlanar on the same windows, s_v=1",
        keyframes=dict(target_s=TARGET_S, min_s=MIN_S, max_s=MAX_S, logdet_ridge=RIDGE,
                       budget=BUDGET, straight_quota=STRAIGHT_QUOTA, gates=LIMITS,
                       accel_span_s=ACCEL_SPAN_S, imu_bias_span_s=BIAS_SPAN_S),
        folds=folds, cross_bag=compare_folds(folds))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode in folds[PRIMARY]["modes"]:
        write_candidate(out, mode, folds[PRIMARY])
    print(path)


if __name__ == "__main__":
    main()
