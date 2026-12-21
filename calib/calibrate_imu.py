"""Offline flat-motion K <- IMU calibration. All times in seconds, SI units."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, RotationSpline

from . import DEFAULT_IMU_FRAME
from .calibrate_base import load_run
from .calibrate_flat_ground import mat_to_pose

# Local XYZ Euler angles, horizontal lever, time, gyro/accel biases, gravity tilt.
NAMES = "rx ry rz x y lag bgx bgy bgz bax bay baz gx gy".split()
SCALES = np.array([.02]*3 + [.1]*2 + [.03] + [.002]*3 + [.05]*3 + [.1]*2)


def reference(run, width=.16):
    if str(run["mode"]) != "lo":
        raise ValueError("IMU calibration requires a pure lidar track")
    t = run["track"][:, 0]
    poses = np.linalg.inv(run["poses"][0]) @ run["poses"]
    # Smooth in a locally nonsingular Euler chart, differentiate on SO(3).
    e = np.unwrap(Rotation.from_matrix(poses[:, :3, :3]).as_euler("xyz"), axis=0)
    if abs(e[:, 1]).max() > .5:
        raise ValueError("Expected near-planar motion")
    u = np.arange(t[0], t[-1], .02)
    samples = CubicSpline(t, np.c_[poses[:, :3, 3], e])(u)
    smooth = gaussian_filter1d(samples, width/.02, axis=0)
    q = u[50:-50:5]
    rot = RotationSpline(u, Rotation.from_euler("xyz", smooth[:, 3:]))
    a = CubicSpline(u, smooth[:, :3])(q, 2)
    raw = run["gyro"]
    it = np.arange(raw[0, 0], raw[-1, 0], .005)
    filt = gaussian_filter1d(interp1d(raw[:, 0], raw[:, 1:], axis=0)(it), width/.005, axis=0)
    return q, rot(q).inv(), rot(q, 1), rot(q, 2), a, CubicSpline(it, filt, extrapolate=False)


def extrinsic(prior, x):
    m = prior.copy()
    m[:3, :3] = Rotation.from_euler("xyz", x[:3]).as_matrix() @ prior[:3, :3]
    m[:2, 3] += x[3:5]
    return m


def predict(ref, prior, x):
    t, inv, w, alpha, acc, imu = ref
    obs = imu(t + x[5])
    m = extrinsic(prior, x)
    r = m[:3, 3]
    dg = x[12:14]
    up = np.r_[dg, np.sqrt(9.80665**2 - dg @ dg)]
    force = inv.apply(acc + up) + np.cross(alpha, r) + np.cross(w, np.cross(w, r))
    return np.c_[(obs[:, :3]-x[6:9]) @ m[:3, :3].T - w,
                 (obs[:, 3:]-x[9:12]) @ m[:3, :3].T - force]


def errors(ref, prior, x):
    return predict(ref, prior, x) / np.array([.003]*3 + [.06]*3)


def optimize(ref, prior, mask, frozen=()):
    active = np.array([i for i, name in enumerate(NAMES) if name not in frozen])
    def expand(params):
        x = np.zeros(len(NAMES))
        x[active] = params
        return x
    def fun(params):
        return errors(ref, prior, expand(params))[mask].ravel()
    bounds = np.array([.6, .6, 3.14, 1., 1., .2] + [.05]*3 + [.8]*3 + [2., 2.])
    res = least_squares(fun, np.zeros(len(active)), bounds=(-bounds[active], bounds[active]),
                        x_scale=SCALES[active], loss="soft_l1", max_nfev=100)
    if not res.success or res.active_mask.any():
        raise ValueError(f"IMU fit failed/boundary: {res.message}, {res.x}")
    x = expand(res.x)
    # Project bias + gravity out of the robust data Jacobian before the SVD.
    j = res.jac * SCALES[active]
    split = int(sum(active < 6))
    a, b = j[:, :split], j[:, split:]
    proj = a - b @ np.linalg.lstsq(b, a, rcond=None)[0]
    _, s, vt = np.linalg.svd(proj / np.sqrt(mask.sum()), full_matrices=False)
    diag = dict(singular=s.tolist(), weakest=dict(zip([NAMES[i] for i in active[:split]], vt[-1].tolist())))
    return x, diag


def score(ref, prior, x):
    # Gravity orientation is specific to each initial local map. Refit it alone.
    def fun(dg):
        return predict(ref, prior, np.r_[x[:12], dg])[:, 3:].ravel()
    dg = least_squares(fun, [0., 0.], bounds=(-2., 2.), loss="soft_l1", f_scale=.06).x
    r = predict(ref, prior, np.r_[x[:12], dg])
    rms = np.sqrt(np.mean(r*r, axis=0))
    return dict(gyro_rms_rad_s=rms[:3].tolist(), force_rms_m_s2=rms[3:].tolist(),
                up_xy_m_s2=dg.tolist())


def calibrate(train, test=None, frozen=()):
    a = load_run(train)
    b = load_run(test) if test is not None else None
    imu_frame = str(a.get("imu_frame", DEFAULT_IMU_FRAME))
    if b is not None:
        test_frame = str(b.get("imu_frame", DEFAULT_IMU_FRAME))
        if imu_frame != test_frame:
            raise ValueError(f"Two bags must have matching IMU frame_id: {imu_frame!r} != {test_frame!r}")
        if str(a["bag"]) == str(b["bag"]) or not np.allclose(a["imu_prior"], b["imu_prior"]):
            raise ValueError("Two distinct bags with matching priors required")
    prior = a["imu_prior"]
    ref, check = reference(a), reference(b) if b is not None else None
    mask = np.ones(len(ref[0]), dtype=bool)
    raw, info = optimize(ref, prior, mask)
    splits = [optimize(ref, prior, mask & (np.floor(ref[0]/5) % 2 == i))[0] for i in (0, 1)]
    x, diag = optimize(ref, prior, mask, frozen)
    widths = {}
    for width in (.1, .25):
        ref2 = reference(a, width)
        widths[str(width)] = optimize(ref2, prior, mask)[0].tolist()
    candidate = mat_to_pose(extrinsic(prior, x))
    if "rz" in frozen and np.array_equal(prior[:3, :3], np.eye(3)):
        candidate["yaw"] = 0.
    report = dict(train=str(a["bag"]), holdout=str(b["bag"]) if b is not None else None, prior=mat_to_pose(prior),
                  imu_frame=imu_frame, fixed_z_m=float(prior[2, 3]), frozen=list(frozen), raw=raw.tolist(),
                  sensitivity=widths,
                  names=NAMES, raw_svd=info, scales=SCALES.tolist(), svd=diag,
                  alternate_5s=[z.tolist() for z in splits], params=x.tolist(),
                  candidate=candidate, imu_offset_s=float(x[5]))
    for label, data in (("train", ref), ("holdout", check)):
        report[label+"_scores"] = None if data is None else {k: score(data, prior, p) for k, p in
                                  [("prior", np.zeros_like(x)), ("candidate", x),
                                   ("bias_time_only", np.r_[np.zeros(5), x[5:]])]}
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("test", type=Path, nargs="?")
    ap.add_argument("out", type=Path)
    ap.add_argument("--freeze", nargs="*", choices=NAMES[:6], default=[])
    ap.add_argument("--holdout", type=Path)
    args = ap.parse_args(argv)
    if args.holdout is not None and args.test is not None:
        ap.error("supply the holdout either as a positional argument or with --holdout")
    result = calibrate(args.train, args.holdout or args.test, args.freeze)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["candidate"], result["imu_offset_s"])


if __name__ == "__main__":
    main()
