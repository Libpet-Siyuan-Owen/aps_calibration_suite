"""Fixed wheel heading_rate gain before integration. Reuse Excalibur and frozen tracks."""
import json
from pathlib import Path

import numpy as np
import yaml

from .calibrate_base import (estimate_level, evaluate, groups, load_run, rms,
                            windows, yaw_of)
from .calibrate_flat_ground import mat_to_pose, pose_to_mat
from .check_excalibur import solve_external

ROOT = Path("outputs/dual")
GAIN = 1.06
LAG = .030
KIT = "sensor_kit_base_link"


def scaled_windows(run, gain):
    wheel = run["wheels"].copy()
    wheel[:, 3] *= gain
    return windows(dict(run, wheels=wheel), LAG)


def compare(a, b, previous):
    train, test = [load_run(ROOT / f"{name}.npz") for name in (a, b)]
    lio = load_run(ROOT / f"corrected_{a}_{a}.npz")
    if str(train["bag"]) == str(test["bag"]) or str(lio["bag"]) != str(train["bag"]):
        raise ValueError("Unexpected training/test bag")
    np.testing.assert_allclose(train["mounts"], test["mounts"])
    np.testing.assert_allclose(train["mounts"], lio["mounts"])
    np.testing.assert_array_equal(train["wheels"], lio["wheels"])
    imu = previous["folds"][a]["joint"][KIT]["imu_link"]
    np.testing.assert_allclose(lio["kit_imu"], pose_to_mat(imu), atol=1e-10)
    level = estimate_level(train["planes"], train["old"])
    raw = scaled_windows(test, 1.)
    masks = groups(raw)
    scores = {}
    for gain in (1., GAIN):
        ref = scaled_windows(test, gain)
        d, k, dt = ref
        expected = level @ k @ np.linalg.inv(level)
        err = np.degrees(yaw_of(d)-yaw_of(expected))/dt
        row = scores[str(gain)] = dict(
            heading_rate_rms_deg_s=rms(err[masks["all"]]),
            tf=evaluate(test, ref, train["old"], masks))
        for name, run in (("lo", train), ("lio", lio)):
            wd, wk, _ = scaled_windows(run, gain)
            pose, info = solve_external(wd, wk, level)
            holdout = evaluate(test, ref, pose, masks)
            row[name] = dict(pose=mat_to_pose(pose), holdout=holdout,
                             raw_wheel_check=evaluate(test, raw, pose, masks), **info)
            s = holdout["motion"]["all"]
            print(a, gain, name, "x y yaw / yaw rate RMS / cm / lateral m/s",
                  np.round([pose[0, 3], pose[1, 3], row[name]["pose"]["yaw"],
                            row["heading_rate_rms_deg_s"], s["translation_rms_cm"],
                            s["lateral_rms_mps"]], 7))
    return dict(train=a, test=b, scores=scores, imu=imu)


if __name__ == "__main__":
    out = ROOT / "heading_1.06"
    prev = json.loads((ROOT/"calibration_report.json").read_text())
    report = dict(wheel_heading_gain=GAIN, velocity_gain=1., wheel_offset_s=LAG,
                  solver="DualQuaternionQCQPPlanar", validation="pure LO, fixed raw masks",
                  folds={})
    for a, b in [("151234", "152645"), ("152645", "151234")]:
        report["folds"][a] = compare(a, b, prev)
    out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for tag, fold in report["folds"].items():
        for method in ("lo", "lio"):
            joint = {"base_link": {KIT: fold["scores"][str(GAIN)][method]["pose"]},
                     KIT: {"imu_link": fold["imu"]}}
            note = (f"# Candidate only, Excalibur {method}, train {tag}. Units m, rad.\n"
                    "# Wheel heading_rate x1.06 used offline only. IMU unchanged.\n")
            (out/f"{method}_{tag}.yaml").write_text(note + yaml.safe_dump(joint, sort_keys=False))
