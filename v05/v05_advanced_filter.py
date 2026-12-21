"""Experimental plane refinement helpers for V05."""
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from .lidar_cube_processing import fit_plane


def _sor(points, k=8, multiplier=2.5):
    points = np.asarray(points, dtype=float)
    if len(points) <= k + 3:
        return points
    distances = cKDTree(points).query(points, k=k + 1)[0][:, 1:].mean(axis=1)
    median = np.median(distances)
    mad = np.median(np.abs(distances - median))
    limit = median + multiplier * 1.4826 * mad
    return points[distances <= limit]


def _mad_plane(points, repeats=2):
    filtered = np.asarray(points, dtype=float)
    for _ in range(repeats):
        if len(filtered) < 20:
            break
        plane = fit_plane(filtered, .02)
        distances = np.abs(filtered @ plane.normal + plane.offset)
        median = np.median(distances)
        mad = np.median(np.abs(distances - median))
        filtered = filtered[distances <= max(.004, median + 3 * 1.4826 * mad)]
    return filtered


def _mls(points, neighbors=12):
    points = np.asarray(points, dtype=float)
    if len(points) < 6:
        return points
    tree = cKDTree(points)
    projected = []
    for point in points:
        ids = tree.query(point, k=min(neighbors, len(points)))[1]
        nb = points[np.atleast_1d(ids)]
        center = nb.mean(axis=0)
        _, _, axes = np.linalg.svd(nb - center, full_matrices=False)
        normal = axes[-1]
        projected.append(point - normal * np.dot(point - center, normal))
    return np.asarray(projected)


def refine(points):
    """Legacy robust visual refinement retained for the optional viewer tool."""
    return _mls(_mad_plane(_sor(points)))


def refine_plane(plane):
    points = refine(plane.points)
    if len(points) < 20:
        return plane
    fitted = fit_plane(points, plane.distance_threshold or .02)
    return replace(fitted, points=np.asarray(plane.points),
                   distance_threshold=plane.distance_threshold)


def _basis(points, normal):
    center = np.asarray(points, dtype=float).mean(axis=0)
    centered = np.asarray(points, dtype=float) - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    tangent = vh[:2]
    if np.linalg.det(np.vstack((tangent, normal))) < 0:
        tangent[1] *= -1
    return center, tangent


def _core_bounds(support, center, tangent, edge_margin):
    uv = (np.asarray(support, dtype=float) - center) @ tangent.T
    low = np.percentile(uv, 1., axis=0)
    high = np.percentile(uv, 99., axis=0)
    shrunk_low = low + edge_margin
    shrunk_high = high - edge_margin
    if np.any(shrunk_high <= shrunk_low):
        # Very small or sparse supports cannot accommodate a 3 cm border.
        # Keep the robust 1--99 percent box so the experiment remains usable.
        shrunk_low, shrunk_high = low, high
    return shrunk_low, shrunk_high


def refine_core_faces(raw_points, planes, *, edge_margin=.03,
                      intersection_margin=.05, min_points=30):
    """Refit selected faces from all raw-frame points in a fixed core region.

    The input planes only establish face identity and the core rectangle. Each
    face excludes a strip around every other coarse face, removes its own
    in-plane border, gathers every raw point in the remaining region, and is
    then fitted once without voxel averaging. The returned planes keep the
    original orientation and carry audit attributes for reports.
    """
    raw_points = np.asarray(raw_points, dtype=np.float64)
    coarse = list(planes or [])
    if len(coarse) != 3 or len(raw_points) == 0:
        return coarse, [dict(method='raw_core', status='skipped', reason='缺少三面或原始点')]

    refined = []
    audit = []
    coarse_normals = [np.asarray(p.normal, dtype=float) /
                      max(np.linalg.norm(p.normal), 1e-12) for p in coarse]
    coarse_offsets = [float(p.offset) for p in coarse]
    for index, plane in enumerate(coarse):
        support = np.asarray(plane.points, dtype=float)
        if support.ndim != 2 or support.shape[1] != 3 or len(support) < 6:
            refined.append(plane)
            audit.append(dict(method='raw_core', status='skipped', plane_index=index + 1,
                              reason='粗拟合支持点不足'))
            continue
        normal = coarse_normals[index]
        offset = coarse_offsets[index]
        center, tangent = _basis(support, normal)
        low, high = _core_bounds(support, center, tangent, edge_margin)
        coarse_residuals = np.abs(support @ normal + offset)
        distance_limit = float(np.clip(np.percentile(coarse_residuals, 95.) * 1.5,
                                       .015, .03))
        uv = (raw_points - center) @ tangent.T
        mask = np.abs(raw_points @ normal + offset) <= distance_limit
        mask &= (uv[:, 0] >= low[0]) & (uv[:, 0] <= high[0])
        mask &= (uv[:, 1] >= low[1]) & (uv[:, 1] <= high[1])
        for other_index, (other_normal, other_offset) in enumerate(
                zip(coarse_normals, coarse_offsets)):
            if other_index == index:
                continue
            mask &= np.abs(raw_points @ other_normal + other_offset) >= intersection_margin
        selected = raw_points[mask]
        if len(selected) < min_points:
            refined.append(plane)
            audit.append(dict(method='raw_core', status='skipped', plane_index=index + 1,
                              reason=f'核心原始点不足 {len(selected)}/{min_points}',
                              raw_core_count=int(len(selected)),
                              distance_limit_m=distance_limit))
            continue
        fitted = fit_plane(selected, distance_limit)
        if float(fitted.normal @ normal) < 0:
            fitted.normal = -fitted.normal
            fitted.offset = -fitted.offset
        fitted.points = selected.astype(np.float32)
        fitted.distance_threshold = distance_limit
        fitted.raw_inlier_count = int(len(selected))
        fitted.core_bounds = dict(center=center.tolist(), tangent=tangent.tolist(),
                                  low=low.tolist(), high=high.tolist(),
                                  edge_margin_m=edge_margin,
                                  intersection_margin_m=intersection_margin)
        fitted.fit_method = 'raw_core_all_frames'
        refined.append(fitted)
        audit.append(dict(method='raw_core_all_frames', status='refined', plane_index=index + 1,
                          coarse_support_count=int(len(support)), raw_core_count=int(len(selected)),
                          distance_limit_m=distance_limit,
                          core_span_m=(high - low).tolist(),
                          rms_m=float(np.sqrt(np.mean((selected @ fitted.normal + fitted.offset) ** 2)))))
    return refined, audit


def refine_plane_set(raw_points, planes, **kwargs):
    """Alias used by the V05 selection stage."""
    return refine_core_faces(raw_points, planes, **kwargs)


def _irls_plane(points, iterations=5, scale_floor=.002):
    """Fit a plane to equal-area representatives with pseudo-Huber IRLS."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError('At least three representative points are required.')
    center = points.mean(axis=0)
    centered = points - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    offset = -float(normal @ center)
    for _ in range(iterations):
        residual = points @ normal + offset
        mad = np.median(np.abs(residual - np.median(residual)))
        scale = max(scale_floor, 1.4826 * mad)
        weights = 1.0 / np.sqrt(1.0 + (residual / (1.345 * scale)) ** 2)
        center = np.average(points, axis=0, weights=weights)
        centered = points - center
        covariance = (centered * weights[:, None]).T @ centered
        _, _, vh = np.linalg.svd(covariance, full_matrices=False)
        normal = vh[-1]
        normal /= max(np.linalg.norm(normal), 1e-12)
        offset = -float(normal @ center)
    return normal, offset


def _grid_representatives(points, uv, low, step, channels, channel_weights):
    keys = np.floor((uv - low) / step).astype(np.int64)
    representatives = []
    occupied = {}
    for key in np.unique(keys, axis=0):
        cell = np.all(keys == key, axis=1)
        ids = np.flatnonzero(cell)
        if len(ids) == 0:
            continue
        by_channel = []
        for channel in np.unique(channels[ids].astype(np.int64)):
            chosen = ids[channels[ids].astype(np.int64) == channel]
            by_channel.append((channel, np.median(points[chosen], axis=0)))
        if not by_channel:
            continue
        values = np.asarray([row[1] for row in by_channel])
        weights = np.asarray([channel_weights.get(int(row[0]), 1.0) for row in by_channel])
        weights = np.maximum(weights, .05)
        representatives.append(np.average(values, axis=0, weights=weights))
        occupied[tuple(key.tolist())] = int(len(ids))
    return np.asarray(representatives), occupied


def refine_grid_irls(raw_points, coarse_planes, rings=None, *, grid_step=.02,
                     intersection_margin=.02, edge_margin=.005,
                     distance_limit=.03, min_cells=20):
    """Use narrow edge removal, equal-area 2 cm cells and channel-balanced IRLS."""
    raw_points = np.asarray(raw_points, dtype=np.float64)
    coarse = list(coarse_planes or [])
    if len(coarse) != 3 or len(raw_points) == 0:
        return coarse, [dict(method='grid_irls', status='skipped', reason='缺少三面或原始点')]
    if rings is None or len(rings) != len(raw_points):
        rings = np.full(len(raw_points), -1, dtype=np.int64)
    else:
        rings = np.asarray(rings)
    refined, audit = [], []
    normals = [np.asarray(p.normal, dtype=float) / max(np.linalg.norm(p.normal), 1e-12)
               for p in coarse]
    offsets = [float(p.offset) for p in coarse]
    for index, plane in enumerate(coarse):
        support = np.asarray(plane.points, dtype=float)
        if support.ndim != 2 or support.shape[1] != 3 or len(support) < 6:
            refined.append(plane)
            audit.append(dict(method='grid_irls', status='skipped', plane_index=index + 1,
                              reason='粗拟合支持点不足'))
            continue
        center, tangent = _basis(support, normals[index])
        support_uv = (support - center) @ tangent.T
        low = np.percentile(support_uv, .5, axis=0) + edge_margin
        high = np.percentile(support_uv, 99.5, axis=0) - edge_margin
        if np.any(high <= low):
            low = np.percentile(support_uv, .5, axis=0)
            high = np.percentile(support_uv, 99.5, axis=0)
        raw_uv = (raw_points - center) @ tangent.T
        mask = np.abs(raw_points @ normals[index] + offsets[index]) <= distance_limit
        mask &= (raw_uv[:, 0] >= low[0]) & (raw_uv[:, 0] <= high[0])
        mask &= (raw_uv[:, 1] >= low[1]) & (raw_uv[:, 1] <= high[1])
        for other, (other_normal, other_offset) in enumerate(zip(normals, offsets)):
            if other == index:
                continue
            mask &= np.abs(raw_points @ other_normal + other_offset) >= intersection_margin
        selected = raw_points[mask]
        selected_rings = rings[mask]
        if len(selected) < 30:
            refined.append(plane)
            audit.append(dict(method='grid_irls', status='skipped', plane_index=index + 1,
                              reason=f'交线剔除后原始点不足 {len(selected)}',
                              raw_core_count=int(len(selected))))
            continue
        channel_rows = []
        channel_values = []
        for channel in np.unique(selected_rings):
            if channel < 0:
                continue
            channel_mask = selected_rings == channel
            if channel_mask.sum() >= 5:
                channel_rows.append(int(channel))
                channel_values.append(float(np.median(
                    selected[channel_mask] @ normals[index] + offsets[index])))
        channel_values = np.asarray(channel_values, dtype=float)
        channel_weights = {channel: 1.0 for channel in channel_rows}
        downweighted = []
        if len(channel_values) >= 4:
            center_residual = float(np.median(channel_values))
            mad = float(np.median(np.abs(channel_values - center_residual)))
            limit = max(.002, 2.5 * 1.4826 * mad)
            for channel, value in zip(channel_rows, channel_values):
                deviation = abs(value - center_residual)
                if deviation > limit:
                    channel_weights[channel] = float(np.clip(limit / deviation, .15, 1.0))
                    downweighted.append(channel)
        representatives, occupied = _grid_representatives(
            selected, (selected - center) @ tangent.T, low, grid_step,
            selected_rings, channel_weights)
        if len(representatives) < min_cells:
            refined.append(plane)
            audit.append(dict(method='grid_irls', status='skipped', plane_index=index + 1,
                              reason=f'有效网格不足 {len(representatives)}/{min_cells}',
                              raw_core_count=int(len(selected)), grid_cells=int(len(representatives))))
            continue
        fitted_normal, fitted_offset = _irls_plane(representatives)
        if fitted_normal @ normals[index] < 0:
            fitted_normal = -fitted_normal
            fitted_offset = -fitted_offset
        residuals = np.abs(representatives @ fitted_normal + fitted_offset)
        fitted = replace(plane, normal=fitted_normal, offset=float(fitted_offset),
                         inlier_mask=residuals <= distance_limit,
                         residuals=residuals, points=representatives.astype(np.float32),
                         distance_threshold=distance_limit,
                         raw_inlier_count=int(len(selected)))
        fitted.fit_method = 'grid_irls'
        fitted.point_representation = 'equal_area_2cm_channel_balanced'
        fitted.raw_source_count = int(len(selected))
        fitted.grid_cells = int(len(representatives))
        refined.append(fitted)
        audit.append(dict(method='grid_irls', status='refined', plane_index=index + 1,
                          raw_core_count=int(len(selected)), grid_cells=int(len(representatives)),
                          grid_step_m=grid_step, intersection_margin_m=intersection_margin,
                          edge_margin_m=edge_margin, channel_count=int(len(channel_rows)),
                          downweighted_channels=downweighted,
                          rms_m=float(np.sqrt(np.mean(residuals ** 2)))))
    return refined, audit


def extract_fine_face_points(raw_points, faces, fine_voxel=0.01, edge_margin=0.025):
    """从原始 ROI 点云构建固定细体素质心（默认 1 cm）并剥离棱边（默认 2.5 cm）的逐面精修点云。

    用于将最终 ortho3 正交拟合与前端粗体素/半径滤波参数彻底解耦；若某面精细点数不足 10 则自动回退。
    """
    raw = np.asarray(raw_points, dtype=np.float32)
    faces = list(faces or [])
    if len(raw) == 0 or not faces:
        return [np.asarray(f.points, dtype=np.float64) for f in faces]

    keys = np.floor(raw / float(fine_voxel)).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    raw64 = raw.astype(np.float64, copy=False)
    fine = np.empty((n_vox, 3), dtype=np.float64)
    for col in range(3):
        fine[:, col] = np.bincount(inv, weights=raw64[:, col], minlength=n_vox) / counts

    dists = np.column_stack([
        np.abs(fine @ np.asarray(f.normal, dtype=np.float64) + float(f.offset))
        for f in faces
    ])
    nearest = np.argmin(dists, axis=1)
    if len(faces) >= 2:
        part = np.partition(dists, 1, axis=1)
        second_dist = part[:, 1]
    else:
        second_dist = np.full(len(fine), np.inf, dtype=np.float64)

    out = []
    for k, f in enumerate(faces):
        limit = float(f.distance_threshold or 0.02)
        mask = (nearest == k) & (dists[:, k] <= limit) & (second_dist >= float(edge_margin))
        pts = fine[mask]
        if len(pts) < 10:
            pts = np.asarray(f.points, dtype=np.float64)
        out.append(pts)
    return out


def refine_ortho_trihedral(faces, weights=None, fit_points=None):
    """在严格两两正交约束下联合精修三面体法向与截距（ortho3）。

    在 SO(3) 上优化正交基 R=[n0,n1,n2] 使三面点到平面均方残差之和最小，
    支持传入与粗滤波解耦的精细点云 fit_points，同时保留原始 support points 兼容下游显示与指标。
    """
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    faces = list(faces or [])
    if len(faces) != 3:
        return faces, []
    support_list = [np.asarray(f.points, dtype=np.float64) for f in faces]
    pts_list = (
        [np.asarray(p, dtype=np.float64) for p in fit_points]
        if fit_points is not None and len(fit_points) == 3
        else support_list
    )
    if any(p.ndim != 2 or p.shape[1] != 3 or len(p) < 6 for p in pts_list):
        return faces, []

    if weights is not None and len(weights) == 3:
        w = np.clip(np.asarray(weights, dtype=np.float64), 1e-3, None)
        w = w / float(np.mean(w))
    else:
        w = np.ones(3, dtype=np.float64)

    means = [p.mean(axis=0) for p in pts_list]
    covs = [((p - m).T @ (p - m)) / float(len(p)) for p, m in zip(pts_list, means)]

    n_orig = [np.asarray(f.normal, dtype=np.float64) for f in faces]
    n_orig = [n / max(np.linalg.norm(n), 1e-12) for n in n_orig]
    M = np.column_stack(n_orig)
    flip_third = False
    if np.linalg.det(M) < 0:
        M[:, 2] = -M[:, 2]
        flip_third = True
    U, _, Vt = np.linalg.svd(M)
    R0 = U @ Vt
    if np.linalg.det(R0) < 0:
        U[:, -1] *= -1
        R0 = U @ Vt

    def objective(rotvec):
        R = R0 @ Rotation.from_rotvec(rotvec).as_matrix()
        total = 0.0
        for k in range(3):
            nk = R[:, k]
            total += float(w[k]) * float(nk @ covs[k] @ nk)
        return total

    res = minimize(objective, np.zeros(3), method='BFGS', options={'gtol': 1e-10})
    R_opt = R0 @ Rotation.from_rotvec(res.x).as_matrix()

    refined = []
    audit = []
    for k, face in enumerate(faces):
        nk = R_opt[:, k].copy()
        if k == 2 and flip_third:
            nk = -nk
        if float(nk @ n_orig[k]) < 0:
            nk = -nk
        offset = -float(nk @ means[k])
        residuals = np.abs(support_list[k] @ nk + offset)
        limit = float(face.distance_threshold or .02)
        fitted = replace(
            face,
            normal=nk,
            offset=offset,
            inlier_mask=residuals <= limit,
            residuals=residuals,
            distance_threshold=limit,
        )
        refined.append(fitted)
        audit.append(dict(
            method='ortho3_fine' if fit_points is not None else 'ortho3',
            status='refined',
            plane_index=k + 1,
            weight=round(float(w[k]), 3),
            fit_points=int(len(pts_list[k])),
            tilt_deg=round(float(np.degrees(np.arccos(np.clip(abs(nk @ n_orig[k]), -1.0, 1.0)))), 3),
            rms_m=float(np.sqrt(np.mean(residuals ** 2))),
        ))
    return refined, audit
