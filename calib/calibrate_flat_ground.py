"""Adapted from aps-lidar-flat-calibration, Stage 2. One correction for the entire kit."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

SENSORS = ("left", "right", "front", "top")
FRAMES = {
    "left": "rslidar_airy_left",
    "right": "rslidar_airy_right",
    "front": "rslidar_airy_front",
    "top": "rslidar",
}
TOPICS = {f"/sensing/lidar/{s}/pointcloud_raw_ex": s for s in SENSORS}
VEL_TOPIC = "/vehicle/status/velocity_status"


def pose_to_mat(pose: dict) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", [pose["roll"], pose["pitch"], pose["yaw"]]).as_matrix()
    m[:3, 3] = [pose["x"], pose["y"], pose["z"]]
    return m


def mat_to_pose(m: np.ndarray) -> dict:
    r, p, y = Rotation.from_matrix(m[:3, :3]).as_euler("xyz")
    return {
        "x": float(m[0, 3]),
        "y": float(m[1, 3]),
        "z": float(m[2, 3]),
        "roll": float(r),
        "pitch": float(p),
        "yaw": float(y),
    }


def fit_ground_plane(pts: np.ndarray, rmin: float, rmax: float, zmin: float = -0.25, zmax: float = 0.15):
    """Robust iteratively trimmed plane fit z = z0 + ax*x + ay*y."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    g = pts[(r >= rmin) & (r <= rmax) & (pts[:, 2] > zmin) & (pts[:, 2] < zmax)]
    if len(g) < 100:
        return None
    A = np.column_stack([np.ones(len(g)), g[:, 0], g[:, 1]])
    z_lo, z_hi = np.percentile(g[:, 2], [10, 75])
    seed = (g[:, 2] >= z_lo) & (g[:, 2] <= z_hi)
    if np.count_nonzero(seed) < 50:
        seed = np.ones(len(g), dtype=bool)
    c, _, _, _ = np.linalg.lstsq(A[seed], g[seed, 2], rcond=None)
    for thr in (0.05, 0.03, 0.025, 0.025):
        res = g[:, 2] - A @ c
        inl = np.abs(res) < thr
        if np.count_nonzero(inl) < 80:
            return None
        c, _, _, _ = np.linalg.lstsq(A[inl], g[inl, 2], rcond=None)
    res = g[:, 2] - A @ c
    inl = np.abs(res) < 0.025
    if np.count_nonzero(inl) < 80:
        return None
    mad_cm = float(np.median(np.abs(res[inl]))) * 100.0
    return float(c[0]), float(c[1]), float(c[2]), mad_cm, int(np.count_nonzero(inl))


def leveling_matrix(z0: float, ax: float, ay: float, pivot: np.ndarray) -> np.ndarray:
    """Minimal-angle zero-yaw Rodrigues leveling matrix mapping z = z0 + ax*x + ay*y onto z = 0."""
    norm = math.sqrt(ax * ax + ay * ay + 1.0)
    n = np.array([-ax / norm, -ay / norm, 1.0 / norm], dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = z0 / norm
    v = np.cross(n, ez)
    s = float(np.linalg.norm(v))
    c = float(np.dot(n, ez))
    if s < 1e-12:
        R = np.eye(3)
    else:
        K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        R = np.eye(3) + K + (K @ K) * ((1.0 - c) / (s * s))
    dz = float(np.dot(n, pivot) - pivot[2] - d)
    t = pivot - R @ pivot + np.array([0.0, 0.0, dz])
    C = np.eye(4)
    C[:3, :3] = R
    C[:3, 3] = t
    return C



def estimate_level(planes, base):
    """Per-sensor median, then equal sensor weight. Planes are in old B."""
    medians = []
    for name in SENSORS:
        samples = planes[name]
        if len(samples) < 4:
            raise ValueError(f"{name}: 仅 {len(samples)} 个有效地面窗口")
        medians.append(np.median(samples, axis=0))
    z0, ax, ay = np.median(medians, axis=0)
    return leveling_matrix(z0, ax, ay, np.zeros(3)) @ base


def ground_report(planes, base, candidate):
    # Dual transform for planes: pi_new = (candidate @ inv(base))^-T pi_old.
    dual = np.linalg.inv(candidate @ np.linalg.inv(base)).T
    report = {}
    for name, rows in planes.items():
        if len(rows) == 0:
            raise ValueError(f"{name}: 验证包无有效地面")
        z0, ax, ay = np.asarray(rows).T
        coeff = np.column_stack((-ax, -ay, np.ones(len(rows)), -z0)) @ dual.T
        height = -coeff[:, 3] / coeff[:, 2]
        tilt = np.arctan2(np.linalg.norm(coeff[:, :2], axis=1), coeff[:, 2])
        report[name] = dict(count=len(rows), median_z_cm=float(np.median(height)*100),
                            median_abs_z_cm=float(np.median(abs(height))*100),
                            median_tilt_deg=float(np.degrees(np.median(tilt))))
    return report
