"""Compare non-overlapping steady keyframes with the frozen heading-gain baseline."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .calibrate_base import (estimate_level, evaluate, groups, increments, load_run,
                            wheel_poses, yaw_of)
from .calibrate_flat_ground import mat_to_pose, pose_to_mat
from .check_excalibur import solve_external
from .heading_gain import GAIN, KIT, LAG, ROOT, scaled_windows


BAGS = ("151234", "152645")
METHODS = ("sliding", "keyframes")
MODES = ("lo", "lio")
GAINS = (1., GAIN)
TARGET_S = 1.
MIN_S = .5
MAX_S = 1.2
BUDGET = 20
RIDGE = 1e-6
ACCEL_SPAN_S = .3
BIAS_SPAN_S = .5
LIMITS = dict(min_forward_speed_mps=.12, max_linear_accel_mps2=.16,
              max_angular_accel_rad_s2=.35, max_icp_residual_m=.0065,
              max_imu_yaw_rate_rms_deg_s=.20)


def nonoverlapping_pairs(times):
    """Tile a track at scan boundaries with disjoint interval interiors."""
    pairs = []
    begin = 0
    while begin < len(times) - 1:
        end = min(np.searchsorted(times, times[begin] + TARGET_S - 1e-9),
                  len(times) - 1)
        if MIN_S <= times[end] - times[begin] <= MAX_S:
            pairs.append((begin, end))
        begin = end
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def gate_windows(pairs, times, wheel, icp, laser_rate, gyro_rate):
    """Measure gates on raw-wheel-aligned scan stamps and scan-to-scan edges."""
    stamps = times + LAG
    wt = wheel[:, 0]

    def velocity(query):
        return np.column_stack([np.interp(query, wt, col) for col in wheel[:, 1:].T])

    speed = np.abs(velocity(stamps)[:, 0])
    before = np.clip(stamps - ACCEL_SPAN_S / 2, wt[0], wt[-1])
    after = np.clip(stamps + ACCEL_SPAN_S / 2, wt[0], wt[-1])
    span = after - before
    accel = np.full((len(times), 3), np.nan)
    np.divide(velocity(after) - velocity(before), span[:, None], out=accel,
              where=span[:, None] > 0)
    speed_accel = np.linalg.norm(accel[:, :2], axis=1)
    rate_error_deg_s = np.degrees(laser_rate - gyro_rate)
    metrics = []
    for begin, end in pairs:
        samples = slice(begin, end + 1)
        edges = slice(begin, end)
        metrics.append([
            speed[samples].min(),
            speed_accel[samples].max(),
            np.abs(accel[samples, 2]).max(),
            icp[edges].max(),
            np.sqrt(np.mean(rate_error_deg_s[edges] ** 2)),
        ])
    metrics = np.asarray(metrics).reshape(-1, len(LIMITS))
    limits = np.array(list(LIMITS.values()))
    passes = np.column_stack((metrics[:, 0] >= limits[0], metrics[:, 1:] <= limits[1:]))
    return np.isfinite(metrics) & passes, metrics


def prepare_candidates(run, level):
    times = run["track"][:, 0]
    wheel = run["wheels"]
    icp = run["quality"][:, 1]
    if len(icp) != len(times) - 1 or np.any(np.diff(times) <= 0):
        raise ValueError("Unexpected scan timestamps or registration quality layout")
    covered = (times + LAG >= wheel[0, 0]) & (times + LAG <= wheel[-1, 0])
    indices = np.flatnonzero(covered)
    if len(indices) < 2:
        raise ValueError("Wheel data do not cover LiDAR motion")
    pairs = indices[nonoverlapping_pairs(times[indices])]
    dt = np.diff(times)
    laser_rate = yaw_of(level @ increments(run["poses"], 1) @ np.linalg.inv(level)) / dt

    # Use the same raw IMU-z reference as the wheel-consistency experiment.
    gyro = run["gyro"]
    gt, gz = gyro[:, 0], gyro[:, 3]
    bias = gz[gt < gt[0] + BIAS_SPAN_S].mean()
    angle = cumulative_trapezoid(gz - bias, gt, initial=0.)
    gyro_rate = np.diff(np.interp(times, gt, angle, left=np.nan, right=np.nan)) / dt
    passed, metrics = gate_windows(pairs, times, wheel, icp, laser_rate, gyro_rate)
    keep = passed.all(axis=1)
    summary = dict(tiled_count=len(pairs), eligible_count=int(keep.sum()),
                   rejected_count=int((~keep).sum()),
                   failed_by_gate=dict(zip(LIMITS, (~passed).sum(axis=0).tolist())),
                   imu_z_bias_rad_s=float(bias))
    return pairs[keep], metrics[keep], summary


def candidate_windows(run, pairs, gain):
    times = run["track"][:, 0]
    wheel = run["wheels"].copy()
    wheel[:, 3] *= gain
    begin, end = pairs.T
    stamps = times[np.r_[begin, end]] + LAG
    d0, d1 = np.split(wheel_poses(wheel, stamps), 2)
    d = np.linalg.inv(d0) @ d1
    k = np.linalg.inv(run["poses"][begin]) @ run["poses"][end]

    # Translation is affine in longitudinal gain at fixed heading and lateral speed.
    wheel[:, 1] *= 2.
    d0, d1 = np.split(wheel_poses(wheel, stamps), 2)
    longitudinal_delta = (np.linalg.inv(d0) @ d1)[:, :2, 3] - d[:, :2, 3]
    return (d, k, times[end] - times[begin]), longitudinal_delta


def planar_jacobians(levelled, longitudinal_delta, dt, yaw):
    """Differentiate ((I - R_K)t + R(yaw)k - d(s_v)) / dt in SE(2)."""
    angles = yaw_of(levelled)
    c, s = np.cos(angles), np.sin(angles)
    rc, rs = np.cos(yaw), np.sin(yaw)
    kx, ky = levelled[:, :2, 3].T
    jac = np.empty((len(dt), 2, 4))
    jac[:, 0, :3] = np.column_stack((1. - c, s, -rs*kx - rc*ky))
    jac[:, 1, :3] = np.column_stack((-s, 1. - c, rc*kx - rs*ky))
    jac[:, :, 3] = -longitudinal_delta
    return jac / dt[:, None, None]


def information_blocks(jac):
    return jac.transpose(0, 2, 1) @ jac


def observability(jac):
    """Report absolute and sample-normalized singular values of the stacked Jacobian."""
    result = {}
    for dim, params in ((3, ["x", "y", "yaw"]), (4, ["x", "y", "yaw", "s_v"])):
        j = jac[:, :, :dim].reshape(-1, dim)
        _, singular, axes = np.linalg.svd(j, full_matrices=len(j) < dim)
        singular = np.pad(singular, (0, dim - len(singular)))
        rank = int(np.count_nonzero(singular > singular[0] * max(j.shape) * np.finfo(float).eps))
        result[str(dim)] = dict(parameters=params, information_matrix=(j.T @ j).tolist(),
                                singular_values=singular.tolist(), rank=rank,
                                sigma_min=float(singular[-1]),
                                sigma_min_per_sqrt_window=float(singular[-1] / np.sqrt(len(jac))),
                                condition_number=float(singular[0] / singular[-1]) if rank == dim else None,
                                weakest_axis=axes[-1].tolist())
    return result


def greedy_select(blocks, budget, ridge=RIDGE):
    """Maximize regularized log determinant one interval at a time."""
    h = ridge * np.eye(blocks.shape[-1])
    remaining = np.arange(len(blocks))
    selected = []
    for _ in range(min(budget, len(blocks))):
        _, scores = np.linalg.slogdet(h + blocks[remaining])
        best = int(np.argmax(scores))
        index = remaining[best]
        selected.append(index)
        h += blocks[index]
        remaining = np.delete(remaining, best)
    return np.asarray(selected, dtype=int)


def direction_counts(win):
    masks = groups(win)
    return dict(total=len(win[2]), **{key: int(mask.sum()) for key, mask in masks.items()})


def score(test, validation, raw, masks, win, jac, level, directions):
    pose, info = solve_external(*win[:2], level)
    return dict(pose=mat_to_pose(pose), solver_info=info, training_coverage=directions,
                observability=observability(jac),
                holdout=evaluate(test, validation, pose, masks),
                raw_wheel_check=evaluate(test, raw, pose, masks))


def compare(train_id, test_id, previous):
    train, test, lio = [load_run(ROOT / f"{key}.npz") for key in
                        (train_id, test_id, f"corrected_{train_id}_{train_id}")]
    if (str(train["mode"]), str(test["mode"]), str(lio["mode"])) != ("lo", "lo", "corrected"):
        raise ValueError("Unexpected cached odometry modes")
    if str(train["bag"]) == str(test["bag"]) or str(lio["bag"]) != str(train["bag"]):
        raise ValueError("Unexpected training or validation bag")
    np.testing.assert_allclose(train["mounts"], test["mounts"])
    for key in ("mounts", "wheels", "gyro", "start"):
        np.testing.assert_array_equal(train[key], lio[key])
    imu = previous["folds"][train_id]["joint"][KIT]["imu_link"]
    np.testing.assert_allclose(lio["kit_imu"], pose_to_mat(imu), atol=1e-10)

    level = estimate_level(train["planes"], train["old"])
    inverse_level = np.linalg.inv(level)
    nominal_yaw = mat_to_pose(train["old"] @ inverse_level)["yaw"]
    raw = scaled_windows(test, 1.)
    masks = groups(raw)
    results = {str(gain): {} for gain in GAINS}
    validations = {gain: scaled_windows(test, gain) for gain in GAINS}
    candidates = {}
    for mode, run in zip(MODES, (train, lio)):
        pairs, metrics, summary = prepare_candidates(run, level)
        if len(pairs) < 2:
            raise ValueError(f"Insufficient steady keyframes: {train_id} {mode}")
        raw_pool, _ = candidate_windows(run, pairs, 1.)
        raw_sliding = scaled_windows(run, 1.)
        coverage = direction_counts(raw_sliding)
        candidates[mode] = dict(summary, eligible_coverage=direction_counts(raw_pool))

        twice_vx = run["wheels"].copy()
        twice_vx[:, 1] *= 2.
        for gain in GAINS:
            sliding = scaled_windows(run, gain)
            doubled = scaled_windows(dict(run, wheels=twice_vx), gain)[0]
            sliding_dx = doubled[:, :2, 3] - sliding[0][:, :2, 3]
            pool, pool_dx = candidate_windows(run, pairs, gain)
            sliding_j = planar_jacobians(level @ sliding[1] @ inverse_level, sliding_dx,
                                         sliding[2], nominal_yaw)
            pool_j = planar_jacobians(level @ pool[1] @ inverse_level, pool_dx,
                                      pool[2], nominal_yaw)
            chosen = greedy_select(information_blocks(pool_j), BUDGET)
            selected = tuple(value[chosen] for value in pool)
            raw_selected = tuple(value[chosen] for value in raw_pool)
            validation = validations[gain]
            row = results[str(gain)][mode] = dict(
                sliding=score(test, validation, raw, masks, sliding, sliding_j, level, coverage),
                keyframes=score(test, validation, raw, masks, selected, pool_j[chosen], level,
                                direction_counts(raw_selected)))
            times = run["track"][:, 0]
            row["keyframes"]["selected_in_greedy_order"] = [
                dict(start_s=float(times[pairs[i, 0]]), end_s=float(times[pairs[i, 1]]),
                     gates=dict(zip(LIMITS, metrics[i].tolist()))) for i in chosen]
            row["eligible_observability"] = observability(pool_j)
    return dict(train=train_id, test=test_id, nominal_yaw_rad=nominal_yaw,
                validation_coverage=direction_counts(raw), candidates=candidates, scores=results)


def main():
    previous = json.loads((ROOT / "calibration_report.json").read_text())
    report = dict(solver="DualQuaternionQCQPPlanar", forward_gain=1., wheel_offset_s=LAG,
                  heading_gains=GAINS, validation="Full pure LO sliding windows, fixed gain=1 raw masks",
                  diagnostics="J of planar translation residual divided by interval duration; "
                              "x/y in m, yaw in rad, s_v dimensionless; yaw at training TF prior. "
                              "Conditions and singular values are for unregularized J; null condition "
                              "means rank deficient. Sliding windows share samples.",
                  training_coverage="Raw wheel groups from calibrate_base.groups for both gains",
                  keyframe_config=dict(target_s=TARGET_S, min_s=MIN_S, max_s=MAX_S,
                                       budget=BUDGET, logdet_ridge=RIDGE, gates=LIMITS,
                                       accel_span_s=ACCEL_SPAN_S, imu_bias_span_s=BIAS_SPAN_S),
                  folds={train: compare(train, test, previous)
                         for train, test in (BAGS, BAGS[::-1])})
    first, second = (report["folds"][bag]["scores"] for bag in BAGS)
    report["cross_bag_abs_y_mm"] = {
        str(gain): {mode: {method: 1000 * abs(first[str(gain)][mode][method]["pose"]["y"]
                                             - second[str(gain)][mode][method]["pose"]["y"])
                           for method in METHODS}
                    for mode in MODES}
        for gain in GAINS}
    out = ROOT / "keyframe_selection"
    out.mkdir(exist_ok=True)
    path = out / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
