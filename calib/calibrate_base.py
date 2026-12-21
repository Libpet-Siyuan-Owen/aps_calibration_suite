"""Hand-eye calibration of base_link <- sensor_kit_base_link on two APS recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .align_relative_3d import integrate_motion
from .calibrate_flat_ground import SENSORS, estimate_level, ground_report, mat_to_pose


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def yaw_of(delta):
    return np.arctan2(delta[:, 1, 0], delta[:, 0, 0])


def wheel_poses(wheels, t):
    states = integrate_motion(wheels, t)
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = Rotation.from_euler("z", states[:, 2]).as_matrix()
    poses[:, :2, 3] = states[:, :2]
    return poses


def increments(track, steps):
    return np.linalg.inv(track[:-steps]) @ track[steps:]


def load_run(path):
    with np.load(path, allow_pickle=False) as data:
        run = dict(data)
    run["planes"] = {s: run[s][:, 1:] if len(run[s]) else [] for s in SENSORS}
    # Registration produced poses of the top LiDAR, not the kit.
    run["poses"] = run["track"][:, 1:].reshape(-1, 4, 4) @ np.linalg.inv(run["mounts"][SENSORS.index("top")])
    return run


def timing(run, level):
    """Find effective wheel timestamp offset on training data using yaw rates."""
    t = run["track"][:, 0]
    step = max(1, round(0.4 / np.median(np.diff(t))))
    mid = (t[:-step] + t[step:]) / 2
    dt = t[step:] - t[:-step]
    motion = increments(run["poses"], step)
    lidar = yaw_of(level @ motion @ np.linalg.inv(level)) / dt
    gyro = run["gyro"]
    gyro_t, rates = gyro[:, 0], gyro[:, 1:4]
    if "imu_params" in run:
        params = run["imu_params"]
        gyro_t = gyro_t - params[5]
        rates = (rates - params[6:9]) @ run["kit_imu"][:3, :3].T
    elif str(run.get("mode")) == "lo":
        rates = rates @ run["imu_prior"][:3, :3].T
    imu_z = rates @ level[2, :3]
    w = run["wheels"]
    use = (mid > 0.6) & (mid < t[-1] - 0.6)
    if use.sum() < 10 or np.std(lidar[use]) < 0.02:
        raise ValueError("转弯变化不足，无法对齐运动")
    def compare(offset):
        query = t + offset
        headings = integrate_motion(w, query)[:, 2]
        rates = (headings[step:] - headings[:-step]) / dt
        return rms((lidar - rates)[use])
    grid = np.arange(-25, 26) / 100
    errors = [compare(d) for d in grid]
    best = int(np.argmin(errors))
    return dict(wheel_offset_s=float(grid[best]), boundary=best in (0, len(grid)-1),
                yaw_rate_rms_before=compare(0), yaw_rate_rms_after=errors[best],
                lidar_imu_rate_rms=rms((lidar - np.interp(mid, gyro_t, imu_z))[use]))


def windows(run, offset):
    times = run["track"][:, 0] + offset
    steps = max(1, round(1.0 / np.median(np.diff(times))))
    wheels = run["wheels"]
    keep = (times >= wheels[0, 0]) & (times <= wheels[-1, 0])
    times = times[keep]
    dt = times[steps:] - times[:-steps]
    if len(dt) < 10 or np.max(np.diff(wheels[:, 0])) > 0.3:
        raise ValueError("可用窗口不足或轮速断流")
    d = increments(wheel_poses(wheels, times), steps)
    k = increments(run["poses"][keep], steps)
    return d, k, dt


def body_velocity(m, dt):
    """SE(2) log gives mean body velocity, including in curved windows."""
    half = yaw_of(m) / 2
    c, s = np.cos(half), np.sin(half)
    u, v = m[:, 0, 3], m[:, 1, 3]
    return np.column_stack((c*u + s*v, c*v - s*u)) / (dt*np.sinc(half/np.pi))[:, None]


def residuals(windows, x):
    # delta_D = X delta_K X^-1. Express translation error in the initial D frame.
    d, k, dt = windows
    prediction = x @ k @ np.linalg.inv(x)
    delta = prediction[:, :2, 3] - d[:, :2, 3]
    return delta, body_velocity(prediction, dt) - body_velocity(d, dt), yaw_of(prediction) - yaw_of(d)


def groups(win):
    d, _, dt = win
    rate = yaw_of(d) / dt
    forward = np.linalg.norm(d[:, :2, 3], axis=1) / dt
    return dict(all=(forward > 0.06) | (abs(rate) > 0.05),
                straight=(abs(rate) < 0.025) & (forward > 0.12),
                left=rate > 0.05, right=rate < -0.05)


def fit(win, level, mask, fit_scale=True):
    if mask.sum() < 10:
        raise ValueError("拟合窗口不足")
    def transform(params):
        m = level.copy()
        m[:2, 3] = params[:2]
        m[:3, :3] = Rotation.from_euler("z", params[2]).as_matrix() @ level[:3, :3]
        return m

    wheel_velocity = body_velocity(win[0], win[2])

    def cost(params):
        errors = residuals(win, transform(params))[1]
        if fit_scale:
            errors -= (params[3] - 1.) * wheel_velocity
        return errors[mask].ravel()

    initial = [*level[:2, 3], 0.]
    if fit_scale:
        initial.append(1.)
    opt = least_squares(cost, initial, loss="soft_l1", f_scale=0.015)
    singular = np.linalg.svd(opt.jac, compute_uv=False)
    if not opt.success or singular[-1] < 0.002 * singular[0]:
        raise ValueError("手眼求解退化，请检查直行及转弯覆盖")
    return transform(opt.x), float(singular[0] / singular[-1]), float(opt.x[3]) if fit_scale else 1.


def evaluate(run, win, pose, masks=None):
    delta, speed, angles = residuals(win, pose)
    scores = {}
    for name, mask in (groups(win) if masks is None else masks).items():
        scores[name] = dict(n=int(mask.sum()))
        if mask.any():
            scores[name].update(
                dx_rms_mps=rms(speed[mask, 0]), dy_rms_mps=rms(speed[mask, 1]),
                lateral_rms_mps=rms(speed[mask, 1] + body_velocity(win[0], win[2])[:, 1][mask]),
                translation_rms_cm=rms(np.linalg.norm(delta[mask], axis=1)*100),
                yaw_rms_deg=rms(np.degrees(angles[mask])))
    return dict(motion=scores, ground=ground_report(run["planes"], run["old"], pose))


def solve(train_path, holdout_path, out):
    train, holdout = load_run(train_path), load_run(holdout_path)
    if train["bag"] == holdout["bag"] or train["start"] == holdout["start"]:
        raise ValueError("训练和复验须使用不同采集")
    for key in ("mounts", "old"):
        if not np.allclose(train[key], holdout[key], atol=1e-7):
            raise ValueError(f"两包配置不一致: {key}")
    old = train["old"]
    level = estimate_level(train["planes"], old)
    sync = timing(train, level)
    train_win = windows(train, sync["wheel_offset_s"])
    valid_win = windows(holdout, sync["wheel_offset_s"])
    selected = groups(train_win)
    if sync["boundary"]:
        raise ValueError("时间偏移触及搜索边界，请核对传感器时钟")
    candidate, condition, scale = fit(train_win, level, selected["all"])
    fixed, _, _ = fit(train_win, level, selected["all"], fit_scale=False)
    checks = {}
    for direction in ("left", "right"):
        if selected[direction].sum() >= 5 and selected["straight"].sum() >= 5:
            mask = selected["straight"] | selected[direction]
            subset, _, subscale = fit(train_win, level, mask)
            unscaled, _, _ = fit(train_win, level, mask, fit_scale=False)
            checks[direction] = dict(pose=mat_to_pose(subset), scale=subscale, fixed_y_m=float(unscaled[1, 3]))
    results = dict(status="candidate", train=str(train["bag"]), holdout=str(holdout["bag"]),
                   relative=str(train["source"]), timing=sync, condition=condition,
                   speed_scale=scale, fixed_scale_pose=mat_to_pose(fixed),
                   old=mat_to_pose(old), ground_only=mat_to_pose(level),
                   candidate=mat_to_pose(candidate), directional_fits=checks,
                   wheel_frame="base_link = D", kit_to_top=mat_to_pose(train["mounts"][SENSORS.index("top")]))
    for name, run, win in [("train_scores", train, train_win), ("holdout_scores", holdout, valid_win)]:
        results[name] = dict(top_poses=len(run["track"]),
                             median_icp_mm=float(np.median(run["quality"][:, 1])*1000),
                             old=evaluate(run, win, old), fixed_scale=evaluate(run, win, fixed),
                             candidate=evaluate(run, win, candidate))
    warnings = []
    for name, scores in results["holdout_scores"]["candidate"]["motion"].items():
        before = results["holdout_scores"]["old"]["motion"][name]
        if not scores["n"]:
            warnings.append(f"{name} 未覆盖")
        elif scores["translation_rms_cm"] > before["translation_rms_cm"]:
            warnings.append(f"{name} 平移 RMS 上升")
    for sensor in SENSORS:
        ground = results["holdout_scores"]
        before = ground["old"]["ground"][sensor]
        after = ground["candidate"]["ground"][sensor]
        for field in ("median_abs_z_cm", "median_tilt_deg"):
            if after[field] > before[field]:
                warnings.append(f"{sensor}: {field} 上升")
    results["warnings"] = warnings
    results["kit_mounts"] = {s: mat_to_pose(m) for s, m in zip(SENSORS, train["mounts"])}
    results["top_in_base"] = mat_to_pose(candidate @ train["mounts"][SENSORS.index("top")])
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    params = {"base_link": {"sensor_kit_base_link": mat_to_pose(candidate)}}
    note = "# Candidate only. Use the matching kit mounts in report.json. Units: m, rad.\n"
    (out / "candidate.yaml").write_text(note + yaml.safe_dump(params, sort_keys=False))
    print("时间对齐", sync)
    print("纵向速度比例（仅拟合时使用）", scale)
    print("留出复验使用原始轮速", warnings)
    print("候选外参 (m, rad)", results["candidate"])
    print("直行 + 单向转弯复算", checks)
    print("留出包     窗口数     平移 RMS (cm)     横向速度 RMS (m/s)")
    for key in groups(valid_win):
        before, after = [results["holdout_scores"][label]["motion"][key] for label in ("old", "candidate")]
        if before["n"]:
            print(f"{key:9} {before['n']:4d}     {before['translation_rms_cm']:.3f} -> "
                  f"{after['translation_rms_cm']:.3f}        {before['lateral_rms_mps']:.4f} -> "
                  f"{after['lateral_rms_mps']:.4f}")
    print("输出", out)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relative", type=Path, help="MCAP 模式下固定的雷达相对外参")
    args = parser.parse_args()
    if args.train.is_dir() and args.holdout.is_dir():
        if args.train.resolve() == args.holdout.resolve():
            parser.error("训练和复验须使用不同采集")
        from .extract_motion import extract
        for role in ("train", "holdout"):
            cache = args.out / (role + ".npz")
            extract(getattr(args, role), cache, args.relative)
            setattr(args, role, cache)
    elif args.relative or any(p.suffix != ".npz" for p in (args.train, args.holdout)):
        parser.error("请同时提供两个 MCAP 包目录，或两个已经固定相对外参的 .npz 文件")
    solve(args.train, args.holdout, args.out)
