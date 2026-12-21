"""Stable measured-corner terms derived from the three existing face weights.

The corner and point-plane terms use correlated observations. The global
coefficient expresses calibration preference; it does not add independent
measurement information or a second vote/placement weight.
"""
import numpy as np


def models_by_axis(faces, models):
    """Match saved equations to physical axis slots, including missing axes."""
    aligned = {}
    for axis, points in enumerate(faces):
        p = np.asarray(points)
        if len(p) < 3 or not models:
            continue
        _, _, axes = np.linalg.svd(p - p.mean(0), full_matrices=False)
        aligned[axis] = max(models, key=lambda m: abs(axes[-1] @ np.asarray(m['normal'])))
    return aligned


def corner_observation(faces, weights, models=None):
    if len(faces) != 3 or len(weights) != 3 or any(w <= 0 for w in weights):
        return None, '三面未全部有效，保留其余有效点面约束'
    normals, offsets = [], []
    for points in faces:
        p = np.asarray(points)
        if len(p) < 3:
            return None, '缺少完整实测面，跳过角点项'
        center = p.mean(0)
        _, singular, axes = np.linalg.svd(p - center, full_matrices=False)
        if singular[1] < 1e-9:
            return None, '单面支持近共线，跳过角点项'
        if models is not None:
            if len(models) != 3:
                return None, '缺少三个原始拟合面方程，跳过角点项'
            # Capture surfaces follow physical axes. Saved equations can be in
            # local extraction order, so align them without changing any fit.
            model = max(models, key=lambda m: abs(axes[-1] @ np.asarray(m['normal'])))
            normal = np.asarray(model['normal'], dtype=float)
            length = np.linalg.norm(normal)
            if not np.isfinite(length) or length <= 1e-12:
                return None, '原始面法向无效，跳过角点项'
            normals.append(normal / length)
            offsets.append(float(model['offset']) / length)
        else:
            normals.append(axes[-1])
            offsets.append(-float(axes[-1] @ center))
    n = np.asarray(normals)
    condition = float(np.linalg.cond(n))
    if not np.isfinite(condition) or condition > 100:
        return None, '三面交点病态，跳过角点项'
    corner = np.linalg.solve(n, -np.asarray(offsets))
    # N dc = de and the frozen face precisions imply this relative information.
    information = n.T @ np.diag(weights) @ n
    return dict(corner=corner, whitener=np.linalg.cholesky(information).T,
                face_weights=list(map(float, weights)), normal_condition=condition), ''


def prepare(captures, weights, coefficient, geometry=None):
    if not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError('角点残差系数必须是有限非负数')
    observations, skipped = {}, []
    for k, cap in enumerate(captures):
        models = cap.metadata.get('corner_plane_models', {})
        for side, faces, ws in zip(cap.sides, cap.surfaces, weights[k]):
            observation, reason = corner_observation(faces, ws, models.get(side))
            if observation is None:
                skipped.append(dict(bag=cap.bag.name, sensor=side, reason=reason))
            else:
                observations[k, side] = observation
    if geometry is not None:
        geometry['corner_constraint'] = dict(
            coefficient=float(coefficient), enabled=bool(coefficient),
            complete_observations=len(observations), skipped=skipped,
            weight_rule='N.T @ diag(existing_face_weights) @ N',
            information='relative, correlated with existing point-plane observations',
            fitted_equations=all(bool(c.metadata.get('corner_plane_models')) for c in captures))
    return observations


def residual_jacobian(pose, center, observation):
    """Use co-rotating information and production left-SE(3) increments."""
    rt = pose.rotation.as_matrix().T
    a = observation['whitener'] @ rt
    residual = observation['whitener'] @ (observation['corner'] - rt @ (center - pose.translation))
    source = a @ np.column_stack((np.cross(np.eye(3), center).T, np.eye(3)))
    target = np.column_stack((np.zeros((3, 3)), -a))
    return residual, source, target
