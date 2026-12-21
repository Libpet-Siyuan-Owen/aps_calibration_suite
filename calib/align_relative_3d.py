"""APS Stage 1 primitives adapted to frame-to-frame top LiDAR odometry."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ._covariance import covariance_function


def apply_tf(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    return pts @ m[:3, :3].T + m[:3, 3]


def unpack_timed_pc2(msg, max_range):
    fields = {f.name: f for f in msg.fields}

    def col(k, kind):
        f = fields[k]
        dtype = np.dtype((">" if msg.is_bigendian else "<") + kind)
        return np.ndarray(
            (msg.height, msg.width),
            dtype=dtype,
            buffer=msg.data,
            offset=f.offset,
            strides=(msg.row_step, msg.point_step),
        ).ravel()

    p = np.column_stack([col(k, "f4") for k in "xyz"]).astype(np.float64)
    r2 = np.einsum("ij,ij->i", p, p)
    ok = np.isfinite(p).all(axis=1) & (r2 > 0.04) & (r2 < max_range**2)
    if "time_stamp" in fields and fields["time_stamp"].datatype == 6:
        pts = p[ok]
        t_raw = col("time_stamp", "u4")[ok].astype(np.float64) * 1e-9
        if len(t_raw):
            valid = t_raw <= 0.25
            if valid.all():
                return pts, t_raw
            if valid.mean() >= 0.95:
                return pts[valid], t_raw[valid]
    raise ValueError(f"{msg.header.frame_id}: 逐点时间缺失或异常")


def integrate_motion(wheels: np.ndarray, times: np.ndarray) -> np.ndarray:
    wt = wheels[:, 0]
    dt = np.diff(wt)
    vx, vy, turn = ((wheels[1:, i] + wheels[:-1, i]) * 0.5 for i in range(1, 4))
    yaw = np.r_[0.0, np.cumsum(turn * dt)]
    angle = (yaw[1:] + yaw[:-1]) * 0.5
    x = np.r_[0.0, np.cumsum((vx * np.cos(angle) - vy * np.sin(angle)) * dt)]
    y = np.r_[0.0, np.cumsum((vx * np.sin(angle) + vy * np.cos(angle)) * dt)]
    return np.column_stack([np.interp(times, wt, a) for a in (x, y, yaw)])



def deskew_points(points, offsets, omega, velocity):
    """Bring a top scan to its midpoint using angular and linear velocity in the scanner frame."""
    dt = offsets - 0.05
    # Rodrigues formula with a single rotation axis per scan.
    rate = np.linalg.norm(omega)
    axis = omega / max(rate, 1e-12)
    angle = (dt * rate)[:, None]
    cross = np.cross(axis, points)
    return (points + np.sin(angle) * cross
            + (1 - np.cos(angle)) * np.cross(axis, cross) + dt[:, None] * velocity)


def point_pool(workers):
    """Own threads for one odometry run. Forked four-LiDAR jobs stay serial."""
    if workers < 1:
        raise ValueError("workers must be positive")
    return ThreadPoolExecutor(workers, thread_name_prefix="aps-points") if workers > 1 else nullcontext()


def ordered_blocks(func, points, workers, pool):
    """Concatenate tuple results in input order, independent of completion order."""
    if workers == 1 or not len(points):
        return func(points)
    if pool is None:
        with point_pool(workers) as owned:
            return ordered_blocks(func, points, workers, owned)
    blocks = np.array_split(points, min(len(points), workers))
    return tuple(np.concatenate(parts) for parts in zip(*pool.map(func, blocks)))


def extract_planar_patches(p, workers=1, *, pool=None):
    # The 16-channel top scanner has sparse vertical sampling.
    cells = np.floor(p / 0.14).astype(np.int64)
    ids = (cells[:, 0] * 1024 + cells[:, 1]) * 1024 + cells[:, 2]
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    p = np.column_stack([np.bincount(inverse, weights=c) / counts for c in p.T])
    if len(p) < 150:
        raise ValueError("顶雷达有效体素不足")
    tree = cKDTree(p)
    covariance = covariance_function()

    def patches(block):
        dist, ids = tree.query(block, k=18)
        vals, vecs = np.linalg.eigh(covariance(p, ids))
        ok = ((dist[:, -1] < 1.45) & (vals[:, 0] < 0.035 * vals.sum(axis=1))
              & (vals[:, 1] > 0.045 * vals[:, 2]))
        return block[ok], vecs[ok, :, 0]

    return ordered_blocks(patches, p, workers, pool)


def register(previous, current, initial, *, workers=1, pool=None):
    """Point-to-plane ICP; return T_previous<-current and quality statistics."""
    if pool is None and workers != 1:
        with point_pool(workers) as owned:
            return register(previous, current, initial, workers=workers, pool=owned)
    reference, normals = previous
    points, source_normals = current
    tree = cKDTree(reference)
    pose = initial.copy()
    for iteration in range(10):
        pts = apply_tf(points, pose)
        dist, idx = ordered_blocks(tree.query, pts, workers, pool)
        normal = normals[idx]
        angular = np.abs(np.einsum("ij,ij->i", source_normals @ pose[:3, :3].T, normal))
        keep = (dist < 0.35) & (angular > 0.91)
        if keep.sum() < 100:
            raise ValueError("顶雷达有效点面对应不足")
        p, n = pts[keep], normal[keep]
        residual = np.einsum("ij,ij->i", p - reference[idx[keep]], n)
        jac = np.column_stack((np.cross(p, n), n))
        weight = 1.0 / (1.0 + (residual / (0.055 if iteration == 0 else 0.025)) ** 2)
        dx, _, rank, singular = np.linalg.lstsq(jac * weight[:, None], -residual * weight, rcond=None)
        if rank < 6 or singular[-1] < singular[0] * 1e-4:
            raise ValueError("顶雷达配准约束退化")
        update = np.eye(4)
        update[:3, :3] = Rotation.from_rotvec(dx[:3]).as_matrix()
        update[:3, 3] = dx[3:]
        pose = update @ pose
        if np.linalg.norm(dx[:3]) < 1e-5 and np.linalg.norm(dx[3:]) < 1e-4:
            break
    return pose, int(keep.sum()), float(np.median(np.abs(residual)))
