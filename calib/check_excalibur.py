"""Read existing pure LiDAR caches and call Ulm's unchanged planar hand-eye solver."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .calibrate_base import (estimate_level, evaluate, increments, load_run,
                            timing, wheel_poses, windows)
from .calibrate_flat_ground import mat_to_pose, pose_to_mat


def solve_external(a, b, level):
    import motion3d as m3d
    from excalibur.calibration.hand_eye.qcqp_dq import DualQuaternionQCQPPlanar

    # X = inv(plane_D) * X_planar * plane_K. D is already at ground level.
    method = DualQuaternionQCQPPlanar()
    method.set_plane_transforms(m3d.MatrixTransform(), m3d.MatrixTransform(level))
    motions = []
    for sequence in (a, b):
        container = m3d.TransformContainer(has_stamps=False, has_poses=False)
        for delta in sequence:
            container.append(m3d.MatrixTransform(delta))
        motions.append(container)
    method.set_transforms(*motions)
    result = method.calibrate(fast=False)
    if not result.success:
        raise RuntimeError(result.message)
    pose = result.calib.asType(m3d.TransformType.kMatrix).getMatrix().copy()
    diagnostic = result.aux_data.get("conditioning")
    data = dict(is_global=bool(result.aux_data["is_global"]))
    if diagnostic is not None and diagnostic.trans_cond is not None:
        cond = float(diagnostic.trans_cond)
        data["full_3d_translation_condition"] = cond if np.isfinite(cond) else "inf"
        data["full_3d_weak_axis"] = diagnostic.trans_vec.tolist()
    return pose, data


def check_direction():
    t = np.arange(0, 30, .1)
    d = wheel_poses(np.c_[t, .4+.25*np.cos(t), t*0., .3*np.sin(t)], t)
    level = np.eye(4)
    level[:3, :3] = Rotation.from_euler("xyz", [-.012, .007, 0.]).as_matrix()
    level[:3, 3] = [-.11, .02, 1.79]
    x = level.copy()
    x[:3, :3] = Rotation.from_euler("z", -.04).as_matrix() @ level[:3, :3]
    x[:2, 3] = [-.15, .05]
    # Perfect planar motion has a singular *unconstrained 3-D* height direction.
    with np.errstate(divide="ignore"):
        got, info = solve_external(increments(d, 10), increments(d @ x, 10), level)
    assert abs(info["full_3d_weak_axis"][2]) > .999
    np.testing.assert_allclose(got, x, atol=1.e-4)
    return dict(max_abs=float(np.max(abs(got-x))), **info)


def compare(folder, a, b, previous):
    train, test = [load_run(folder / (tag+".npz")) for tag in (a, b)]
    if str(train["mode"]) != "lo" or str(test["mode"]) != "lo":
        raise ValueError("Use pure LO tracks")
    if str(train["bag"]) == str(test["bag"]):
        raise ValueError("Duplicate bag")
    np.testing.assert_allclose(train["mounts"], test["mounts"])
    level = estimate_level(train["planes"], train["old"])
    sync = timing(train, level)
    if sync["boundary"]:
        raise ValueError("Time synchronization hit search limit")
    lag = sync["wheel_offset_s"]
    eval_win = windows(test, lag)
    results = {}
    def record(key, pose, **kw):
        score = evaluate(test, eval_win, pose)
        results[key] = dict(pose=mat_to_pose(pose), holdout=score, **kw)
        s = score["motion"]["all"]
        print(a, key, *np.round([pose[0, 3], pose[1, 3], mat_to_pose(pose)["yaw"],
                                s["translation_rms_cm"], s["lateral_rms_mps"]], 6))

    record("tf", train["old"])
    for mode in ["lo", "corrected"]:
        fit = previous["folds"][a]["modes"][mode]
        if (fit["train"], fit["holdout"]) != (str(train["bag"]), str(test["bag"])):
            raise ValueError("Previous report refers to different bags")
        record(mode, pose_to_mat(fit["fixed_scale_pose"]))
    t = train["track"][:, 0] + lag
    w = train["wheels"]
    keep = (t >= w[0, 0]) & (t <= w[-1, 0])
    t = t[keep]
    d, k = wheel_poses(w, t), train["poses"][keep]
    for step in (1, 5, 10, 20):
        dt = t[step:] - t[:-step]
        ok = (dt > 0) & (dt <= 1.0 if step == 1 else dt <= .12*step)
        x, info = solve_external(increments(d, step)[ok], increments(k, step)[ok], level)
        record("excalibur_"+str(step), x, n=int(ok.sum()), dt_s=float(np.median(dt[ok])),
               **info)
    return dict(train=a, test=b, wheel_offset_s=lag, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("outputs/dual"))
    args = ap.parse_args()
    prev = json.loads((args.folder/"calibration_report.json").read_text())
    report = dict(solver="uulm-mrm/excalibur DualQuaternionQCQPPlanar",
                  synthetic=check_direction(), folds={})
    print("train method x_m y_m yaw_rad translation_cm lateral_mps")
    for a, b in [("151234", "152645"), ("152645", "151234")]:
        report["folds"][a] = compare(args.folder, a, b, prev)
    (args.folder/"excalibur_check.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
