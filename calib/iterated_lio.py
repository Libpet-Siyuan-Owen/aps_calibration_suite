"""Local map point-to-plane iterated error-state EKF. No wheel updates."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ._calibration_runtime import default_workers
from .align_relative_3d import apply_tf, deskew_points, extract_planar_patches, ordered_blocks, point_pool
from .calibrate_flat_ground import SENSORS, pose_to_mat

I3 = np.eye(3)


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp(v):
    return Rotation.from_rotvec(v).as_matrix()


class Filter:
    """State: R_WI (left error), world p, v, IMU-frame bg, ba."""
    def __init__(self, static, bias):
        self.r, self.p, self.v = I3.copy(), np.zeros(3), np.zeros(3)
        self.bg, self.ba = bias[:3].copy(), bias[3:].copy()
        if len(static) < 40 or np.linalg.norm(static[:, :3].mean(0)) > .025:
            raise ValueError("需要静止起步")
        up = static[:, 3:].mean(0) - self.ba
        if abs(np.linalg.norm(up)-9.80665) > .25 or np.max(static[:, 3:].std(0)) > .18:
            raise ValueError("起步段加速度异常")
        self.g = -9.80665 * up / np.linalg.norm(up)
        self.cov = np.diag(np.repeat([.005, .005, .03, .003, .08], 3)**2)
        self.noise = np.diag(np.repeat([.002, 0., .06, .00005, .001], 3)**2)
        self.last_update_iterations = 0
        self.last_update_converged = False

    def propagate(self, imu, start, end):
        ids = np.searchsorted(imu[:, 0], [start, end])
        times = np.r_[start, imu[ids[0]:ids[1], 0], end]
        mids = .5*(times[1:]+times[:-1])
        obs = np.array([np.interp(mids, imu[:, 0], col) for col in imu[:, 1:].T]).T
        for dt, sample in zip(np.diff(times), obs):
            theta = (sample[:3] - self.bg)*dt
            mid = self.r @ exp(.5*theta)
            f = mid @ (sample[3:] - self.ba)
            a = f + self.g
            self.p += (self.v + .5*a*dt)*dt
            self.v += a*dt
            self.r = self.r @ exp(theta)
            F = np.eye(15)
            F[:3, 9:12] = -mid*dt
            F[6:9, :3] = -skew(f)*dt
            F[6:9, 12:] = -mid*dt
            F[3:6] += .5*dt*(F[6:9]+np.eye(15)[6:9])
            self.cov = F @ self.cov @ F.T + self.noise*dt

    def pose(self):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.r, self.p
        return m

    def update(self, local, points, normals, *, workers=1, pool=None):
        if pool is None and workers != 1:
            with point_pool(workers) as owned:
                return self.update(local, points, normals, workers=workers, pool=owned)
        # Fresh correspondences each iteration, one covariance update per scan.
        prior = np.linalg.inv(self.cov)
        ref, normal = (np.vstack(parts) for parts in zip(*local))
        tree = cKDTree(ref, balanced_tree=False, compact_nodes=False)
        legacy_tree = None

        def query(block):
            return tree.query(block, k=2)

        x = np.zeros(15)
        converged = False
        for i in range(20):
            rot = exp(x[:3]) @ self.r
            arm = points @ rot.T
            world = arm + self.p + x[3:6]
            distances, indices = ordered_blocks(query, world, workers, pool)
            dist, idx = distances[:, 0], indices[:, 0]
            # Exact ties can depend on tree traversal. Reproduce the original
            # k=1 choice only for ambiguous correspondences inside the gate.
            tied = (dist == distances[:, 1]) & (dist < .35)
            if tied.any():
                if legacy_tree is None:
                    legacy_tree = cKDTree(ref)
                dist[tied], idx[tied] = legacy_tree.query(world[tied])
            n = normal[idx]
            keep = (dist < .35) & (np.abs(np.sum((normals @ rot.T)*n, axis=1)) > .91)
            if keep.sum() < 100:
                raise ValueError("LIO 点面约束不足")
            n = n[keep]
            residual = np.sum((world[keep]-ref[idx[keep]])*n, axis=1)
            # Left Jacobian maps rotation-vector increments at x into world errors.
            u = skew(x[:3])
            jl = I3 + .5*u + (u@u)/6
            J = np.c_[np.cross(arm[keep], n) @ jl, n]
            scale = 0.055 if i == 0 else 0.025
            weights = 1.0 / (0.05**2 * (1.0 + (residual / scale)**2)**2)
            info = prior.copy()
            info[:6, :6] += (J.T*weights) @ J
            grad = prior @ x
            grad[:6] += J.T @ (weights*residual)
            step = np.linalg.solve(info, -grad)
            x += step
            if np.linalg.norm(step[:3]) < 1e-5 and np.linalg.norm(step[3:6]) < 1e-4:
                converged = True
                break
        if not np.isfinite(x).all() or np.linalg.norm(x[:6]) > .25:
            raise ValueError("LIO 更新异常")
        self.r = exp(x[:3]) @ self.r
        self.p += x[3:6]
        self.v += x[6:9]
        self.bg += x[9:12]
        self.ba += x[12:]
        reset = np.eye(15)
        reset[:3, :3] += .5*skew(x[:3])
        self.cov = reset @ np.linalg.inv(info) @ reset.T
        self.last_update_iterations = i + 1
        self.last_update_converged = converged
        return int(keep.sum()), float(np.median(abs(residual)))


def run(path, out, calibration=None, bias_only=False, workers=None):
    if workers is None:
        workers = min(4, default_workers())
    with point_pool(workers) as pool:
        _run(path, out, calibration, bias_only, workers, pool)


def _run(path, out, calibration, bias_only, workers, pool):
    with np.load(path) as data:
        run = dict(data)
    if str(run["mode"]) != "lo":
        raise ValueError("需要 --pure 缓存")
    with np.load(path.with_suffix(".scans.npz")) as data:
        points, sizes = data["points"], data["sizes"]
    if len(sizes) != len(run["track"]) or sizes.sum() != len(points):
        raise ValueError("点云缓存与时间轴不一致")
    kit_imu = run["imu_prior"]
    params = np.zeros(14)
    mode = "default"
    if calibration:
        report = json.loads(calibration.read_text())
        params = np.array(report["params"])
        mode = "bias" if bias_only else "corrected"
        if not bias_only:
            kit_imu = pose_to_mat(report["candidate"])
    imu_top = np.linalg.inv(kit_imu) @ run["mounts"][SENSORS.index("top")]
    imu = run["gyro"].copy()
    imu[:, 0] -= params[5]
    filt = Filter(imu[imu[:, 0] < imu[0, 0]+.5, 1:], params[6:12])
    local, track, quality, biases = [], [], [], []
    update_iterations, update_converged = [], []
    cursor = 0
    for t, size in zip(run["track"][:, 0], sizes):
        scan = points[cursor:cursor+size].astype(float)
        cursor += size
        if t < imu[0, 0] or t > imu[-1, 0]:
            continue
        if track:
            filt.propagate(imu, track[-1][0], t)
        omega = np.array([np.interp(t, imu[:, 0], c) for c in imu[:, 1:4].T])-filt.bg
        v = filt.r.T @ filt.v + np.cross(omega, imu_top[:3, 3])
        R = imu_top[:3, :3]
        xyz = deskew_points(scan[:, :3], scan[:, 3], R.T @ omega, R.T @ v)
        pts, normals = extract_planar_patches(xyz, workers, pool=pool)
        pts, normals = apply_tf(pts, imu_top), normals @ R.T
        if local:
            quality.append(filt.update(local, pts, normals, workers=workers, pool=pool))
            update_iterations.append(filt.last_update_iterations)
            update_converged.append(filt.last_update_converged)
        local = local[-2:] + [(apply_tf(pts, filt.pose()), normals @ filt.r.T)]
        track.append([t, *(filt.pose() @ imu_top).ravel()])
        biases.append(np.r_[filt.bg, filt.ba])
        if len(track) % 200 == 0:
            print(path.stem, mode, len(track), quality[-1], flush=True)
    if len(track) < len(sizes)-3:
        raise ValueError("IMU 未覆盖雷达轨迹")
    run.update(track=track, quality=quality, mode=mode, biases=biases, kit_imu=kit_imu,
               imu_params=params, calibration=str(calibration))
    # Diagnostics follow quality and track[1:], since the first scan seeds the map.
    np.savez(out, **run, update_iterations=update_iterations, update_converged=update_converged)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--imu", type=Path)
    ap.add_argument("--bias-only", action="store_true")
    args = ap.parse_args()
    run(args.cache, args.out, args.imu, args.bias_only)
