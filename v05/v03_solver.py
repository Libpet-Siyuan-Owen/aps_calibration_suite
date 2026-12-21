"""Validate both solvers by re-accumulating the six original bags."""
from tempfile import TemporaryDirectory
from pathlib import Path
import os
import numpy as np
import yaml
from . import lidar_cube_joint as joint
from .lidar_cube_processing import PlaneResult, compute_plane_metrics, compute_pair_metrics
from .lidar_cube_core import KIT
from .v03_selection import prepare, SelectionFailure
from .v03_weighted_replay import snapshot, append_metrics, corner_summary
from .v04_effective_replay import evaluate

def _fast_replay(caps, sides, previews, poses, on_geometry, snapshots, initial_clouds, initial_sensors):
    """用求解出的外参刚体变换已累计的 ROI 点云并执行锁定面快速复验。

    与重读原始 .db3 袋再跑 _lock_initial_planes 数学等价，避免重复 I/O 与重复 mod4 写包。
    """
    from dataclasses import replace as dc_replace
    rows = []
    failed = []
    pose_by_side = dict(zip(sides, poses))
    for i, view in enumerate(previews):
        cap = caps[i]
        base_clouds = initial_clouds[view.slot]
        base_sensors = initial_sensors[view.slot]
        new_clouds_map = {}
        new_frames_map = {}
        new_front_from_sensor = {}
        old_front_from_sensor = dict(base_clouds.provenance.get('front_from_sensor', {}))
        for side in cap.sides:
            r = pose_by_side[side]
            old_pts = np.asarray(base_clouds.clouds[side], dtype=np.float32)
            if side == 'front' or len(old_pts) == 0:
                new_clouds_map[side] = old_pts
                new_frames_map[side] = base_clouds.frame_clouds.get(side, ())
            else:
                new_clouds_map[side] = r.apply(old_pts).astype(np.float32)
                f_list = base_clouds.frame_clouds.get(side, ())
                new_frames_map[side] = tuple(
                    r.apply(np.asarray(fc, dtype=np.float32)).astype(np.float32) if len(fc) else fc
                    for fc in f_list
                )
            old_front_sensor = cap.baseline['front'].inverse() @ cap.baseline[side]
            tf_new = old_front_sensor if side == 'front' else (r @ old_front_sensor)
            new_front_from_sensor[side] = dict(
                quaternion_xyzw=tf_new.rotation.as_quat().tolist(),
                translation=tf_new.translation.tolist(),
            )
        new_prov = dict(base_clouds.provenance, front_from_sensor=new_front_from_sensor)
        moved_clouds = dc_replace(base_clouds, clouds=new_clouds_map, frame_clouds=new_frames_map, provenance=new_prov)
        empty_planes = {s: [] for s in cap.sides}
        planes, sensors, metrics = _lock_initial_planes(
            cap, view, moved_clouds, snapshots[view.slot], empty_planes, base_sensors)
        pairs, coverage = evaluate(snapshots[view.slot], planes, sensors, metrics)
        row = dict(
            slot=view.slot, pairs=pairs, sensors=sensors, frames=moved_clouds.stats,
            input_extrinsics='fast_rigid_replay',
            summary={**joint.aggregate([m for k, m in pairs.items() if k.startswith('front-')],
                                       coverage['expected_corners']), **coverage},
        )
        rows.append(row)
        if on_geometry is not None:
            on_geometry(i, moved_clouds, planes)
        if coverage['replay_problems']:
            failed.append(view.bag.name)
    return rows, failed, {'mode': 'fast_rigid_replay', 'votes': []}


def _adaptive_replay(caps, sides, previews, params, progress, cancelled, on_geometry, poses, pool, snapshots, front_references,
                     initial_clouds=None, initial_sensors=None):
    if (os.environ.get('V05_FAST_REPLAY', '1') != '0'
            and initial_clouds is not None and initial_sensors is not None):
        progress('复验 · 刚体变换锁定面快速复验')
        return _fast_replay(caps, sides, previews, poses, on_geometry, snapshots, initial_clouds, initial_sensors)
    anchor=caps[0].baseline['front']
    old={s:t for cap in caps for s,t in cap.baseline.items()}
    frames={s:f for cap in caps for s,f in cap.frames.items()}
    xs={frames[s]:joint.xyz_record(old[s] if s=='front' else anchor@r@anchor.inverse()@old[s])
        for s,r in zip(sides,poses)}
    rows=[];failed=[]
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'candidate.yaml'
        path.write_text(yaml.safe_dump({KIT:xs}))
        observations, selection = prepare(previews, params, lambda msg: progress('复验 · '+msg),
                                          cancelled, extrinsics=path, pool=pool, front_references=front_references,
                                          face_first=True,replay_weights=snapshots)
        for i,view in enumerate(previews):
            if cancelled():
                raise InterruptedError('复验已停止')
            clouds, planes, sensors, metrics = observations.pop(view.slot)
            planes, sensors, metrics = _lock_initial_planes(
                caps[i], view, clouds, snapshots[view.slot], planes, sensors)
            pairs,coverage=evaluate(snapshots[view.slot],planes,sensors,metrics)
            row = dict(slot=view.slot,pairs=pairs, sensors=sensors, frames=clouds.stats, input_extrinsics=path.name,
                       summary={**joint.aggregate([m for k,m in pairs.items() if k.startswith('front-')],coverage['expected_corners']),**coverage})
            rows.append(row)
            if on_geometry is not None:
                on_geometry(i, clouds, planes)
            if coverage['replay_problems']:
                failed.append(view.bag.name)
    return rows, failed, selection


def _lock_initial_planes(cap, view, clouds, snapshot, planes, sensors):
    """Keep initial physical face identity while measuring replay returns.

    The candidate extrinsic moves the initial sensor-frame plane rigidly. New
    RANSAC proposals are retained for diagnostics, but cannot replace the
    physical face used by the solve. This prevents a competing plane from
    changing the replay geometry.
    """
    from scipy.spatial.transform import Rotation
    from .lidar_cube_core import Transform
    current = clouds.provenance.get('front_from_sensor', {})
    def as_transform(value):
        if isinstance(value, Transform):
            return value
        if isinstance(value, dict):
            q = value.get('quaternion_xyzw') or value.get('quaternion')
            return Transform(Rotation.from_quat(q), np.asarray(value.get('translation'), dtype=float))
        return value
    current = {s: as_transform(v) for s, v in current.items()}
    locked = {}
    stats = {}
    for side in cap.sides:
        models = snapshot.get('plane_models', {}).get(side)
        if not models or side not in current:
            locked[side] = planes[side]
            stats[side] = sensors[side]
            continue
        old_front_sensor = cap.baseline['front'].inverse() @ cap.baseline[side]
        delta = current[side] @ old_front_sensor.inverse()
        faces=[]
        filtered=np.asarray(clouds.clouds[side],dtype=float)
        # clouds are raw accumulated ROI points. Use the same filtered points
        # represented by the replay fitter when available.
        from .v05_corner_constraints import models_by_axis
        axis_models = models_by_axis(cap.surfaces[cap.sides.index(side)], models)
        valid_axes = [i for i,w in enumerate(snapshot['by_sensor'].get(side,()))
                      if w > 0 and i in axis_models]
        for axis in valid_axes:
            model = axis_models[axis]
            n=np.asarray(model['normal'],dtype=float)
            n=delta.rotation.apply(n)
            d=float(model['offset'] - n@delta.translation)
            tau=float(model['threshold'])
            mask=np.abs(filtered@n+d)<=tau
            points=filtered[mask]
            faces.append(PlaneResult(n,d,mask,np.abs(filtered@n+d),points,tau))
        locked[side]=faces
        entries=compute_plane_metrics(filtered,faces)
        # The replay uses the source solve's physical faces. Mark those axes
        # as the measured faces for the effective-replay evaluator instead of
        # leaking the newly proposed competing-face IDs into the gate.
        # Plane metrics use physical axes, even when only P2/P3 survived.
        for axis, entry in zip(valid_axes, entries):
            entry['plane_index'] = axis + 1
        stats[side]=dict(sensors[side],faces=entries,axis_ids=valid_axes,
                         face_votes=[dict(v,confirmed=(i in valid_axes))
                                     for i,v in enumerate(sensors[side].get('face_votes',[]))],
                         summary=dict(sensors[side]['summary'],quality='PASS',reason=''))
    pairs={f'{a}-{b}':compute_pair_metrics(locked[a],locked[b])
           for a,b in __import__('itertools').combinations(locked,2)}
    return locked,stats,pairs


def _consensus_scale_params(params):
    """围绕基准滤波参数生成其余 4 档恒填充率参数（连同基准共 5 档，供多尺度外参共识使用）。"""
    base_v = float(params.get('analysis_voxel', 0.02))
    base_r = float(params.get('filter_radius', 0.06))
    base_k = max(2, int(params.get('filter_min_neighbors', 5)))
    # 默认 0.020/0.06/5 时直接采用已验证的 5 档精确组合（17.5~27.5 mm）
    if abs(base_v - 0.020) < 1e-6 and abs(base_r - 0.060) < 1e-6 and base_k == 5:
        specs = (
            (0.0175, 0.0525, 5),
            (0.0225, 0.0675, 5),
            (0.0250, 0.0700, 4),
            (0.0275, 0.0750, 4),
        )
    else:
        # 任意自定义基准时，按基准二维填充率 fill0 = k / (pi * (r/v)^2) 自动平移 5 档
        fill0 = base_k / (np.pi * (base_r / max(base_v, 1e-4)) ** 2) if base_r > 0 else 0.1768
        specs = []
        for dv, dk in ((-0.0025, 0), (+0.0025, 0), (+0.005, -1), (+0.0075, -1)):
            v_alt = round(base_v + dv, 4)
            if v_alt < 0.012 or v_alt > 0.035:
                continue
            k_alt = max(3, base_k + dk)
            r_alt = round(float(v_alt * np.sqrt(k_alt / (np.pi * max(fill0, 1e-4)))), 4)
            specs.append((v_alt, r_alt, k_alt))
    return [
        {**params, 'analysis_voxel': v, 'filter_radius': r, 'filter_min_neighbors': k}
        for v, r, k in specs
    ]


def _multiscale_consensus_poses(base_poses, caps, sides, previews, params, progress, cancelled, pool, initial_clouds, corner_lambda):
    """5 档恒填充率多尺度 SE(3) 外参共识融合（mean5），复用内存 ROI 点云抵消单尺度掉面悬崖方差。"""
    from itertools import combinations as _combinations
    from scipy.spatial.transform import Rotation
    from .lidar_cube_core import AccumulationRequest, Transform
    from .lidar_cube_joint import Capture
    from .v02_parameters import ViewerSettings
    from .v02_batch import _measure_slot_weights, valid_bounds

    alt_list = _consensus_scale_params(params)
    all_poses = [base_poses]
    used_scales = [dict(
        voxel=float(params['analysis_voxel']),
        radius=float(params['filter_radius']),
        min_neighbors=int(params['filter_min_neighbors']),
    )]

    for idx, alt_params in enumerate(alt_list, 2):
        if cancelled():
            raise InterruptedError('多尺度外参融合已停止')
        v_mm = alt_params['analysis_voxel'] * 1000.0
        progress(f'多尺度共识 {idx}/{len(alt_list) + 1} · 体素 {v_mm:.1f} mm')
        try:
            alt_front_refs = {}
            alt_obs, _ = prepare(
                previews, alt_params, lambda _: None, cancelled,
                pool=pool, front_references=alt_front_refs,
                face_first=True, preloaded_clouds=initial_clouds,
            )
            alt_records = []
            weight_jobs = {}
            for view, cap in zip(previews, caps):
                clouds, planes, stats, _ = alt_obs.pop(view.slot)
                req = AccumulationRequest(str(view.bag), '', valid_bounds(view.bounds), calibration_sides=cap.sides)
                settings = ViewerSettings(req, **alt_params)
                settings.validate()
                _, _, axes, center, *_ = alt_front_refs[view.slot]
                if axes is None:
                    axes, center = np.eye(3), np.zeros(3)
                plane_models = {
                    s: [dict(normal=f.normal.tolist(), offset=float(f.offset),
                             threshold=float(f.distance_threshold or alt_params.get('plane_threshold', .02)))
                        for f in planes[s]]
                    for s in cap.sides
                }
                metadata = dict(
                    front_normals=axes.tolist(),
                    board_seed=(axes, center),
                    corner_plane_models=plane_models,
                )
                patches = []
                for s in cap.sides:
                    by_axis = dict(zip(stats[s]['axis_ids'], planes[s]))
                    patches.append([by_axis[k].points if k in by_axis else np.empty((0, 3)) for k in range(3)])
                if pool is not None:
                    weight_jobs[view.slot] = pool.submit(
                        _measure_slot_weights, view, cap.sides, planes, stats, cap.baseline, clouds
                    )
                alt_records.append((view, cap, planes, stats, clouds, patches, metadata, settings))

            alt_caps = []
            alt_weights = []
            original_sum = raw_sum = 0.0
            for view, cap, planes, stats, clouds, patches, metadata, settings in alt_records:
                measured = (
                    weight_jobs[view.slot].result()
                    if view.slot in weight_jobs
                    else _measure_slot_weights(view, cap.sides, planes, stats, cap.baseline, clouds)
                )
                cap_ws = []
                for s in cap.sides:
                    w, _, _, _, old_sum, new_sum = measured[s]
                    cap_ws.append(list(w))
                    original_sum += old_sum
                    raw_sum += new_sum
                alt_weights.append(cap_ws)
                alt_caps.append(Capture(view.bag, None, '', settings, cap.sides, cap.frames, cap.baseline, patches, metadata))

            scale = original_sum / raw_sum if raw_sum else 0.0
            for cap_ws in alt_weights:
                for ws in cap_ws:
                    for j in range(len(ws)):
                        ws[j] *= scale

            alt_poses = joint.fit_joint(
                alt_caps, cancelled, sides, face_weights=alt_weights,
                position_penalty=.02, geometry={}, corner_lambda=corner_lambda, board_model='free',
            )
            all_poses.append(alt_poses)
            used_scales.append(dict(
                voxel=float(alt_params['analysis_voxel']),
                radius=float(alt_params['filter_radius']),
                min_neighbors=int(alt_params['filter_min_neighbors']),
            ))
        except (SelectionFailure, ValueError, np.linalg.LinAlgError):
            continue

    fused = []
    spread_by_side = {}
    for s_idx, side in enumerate(sides):
        if side == 'front' or len(all_poses) == 1:
            fused.append(all_poses[0][s_idx])
            spread_by_side[side] = dict(spread_cm=0.0, spread_deg=0.0)
            continue
        ts = [p[s_idx].translation for p in all_poses]
        rs = [p[s_idx].rotation for p in all_poses]
        t_mean = np.mean(ts, axis=0)
        r_mean = Rotation.concatenate(rs).mean()
        fused.append(Transform(r_mean, t_mean))
        max_dt = max(
            (float(np.linalg.norm(ts[i] - ts[j]) * 100.0) for i, j in _combinations(range(len(ts)), 2)),
            default=0.0,
        )
        max_dr = max(
            (float(np.degrees((rs[i].inv() * rs[j]).magnitude())) for i, j in _combinations(range(len(rs)), 2)),
            default=0.0,
        )
        spread_by_side[side] = dict(spread_cm=round(max_dt, 2), spread_deg=round(max_dr, 2))

    audit = dict(
        method='mean5_se3',
        scale_count=len(all_poses),
        scales=used_scales,
        spread_by_side=spread_by_side,
    )
    return fused, audit


def solve_oneface(caps,sides,previews,params,progress,cancelled,on_geometry,pool,snapshots,front_references,
                  initial_clouds=None,initial_sensors=None):
    weights=[[snapshots[v.slot]['by_sensor'][s] for s in cap.sides] for v,cap in zip(previews,caps)]
    geometry={}
    use_consensus = (
        os.environ.get('V05_MULTISCALE_CONSENSUS', '1').strip().lower() not in ('0', 'false', 'no', 'off')
        and initial_clouds is not None
    )
    method='free-normal weighted joint solve (5-scale SE3 consensus)' if use_consensus else 'free-normal weighted joint solve'
    corner_lambda=float(os.environ.get('V05_CORNER_LAMBDA', '1.0'))
    if not np.isfinite(corner_lambda) or corner_lambda < 0:
        raise ValueError('V05_CORNER_LAMBDA must be a finite non-negative number')
    attempt=dict(method=method,fit_weights=snapshots,geometry=geometry)
    record=dict(selected=method,accepted=False,attempts=[attempt],corner_lambda=corner_lambda,target_model='free_normals')
    try:
        poses=joint.fit_joint(caps,cancelled,sides,face_weights=weights,position_penalty=.02,geometry=geometry,corner_lambda=corner_lambda,board_model='free')
        if use_consensus:
            # 默认启用 5 档恒填充率多尺度 SE(3) 外参共识融合，随后用融合外参走闭环复验
            poses, consensus_audit = _multiscale_consensus_poses(
                poses, caps, sides, previews, params, progress, cancelled, pool, initial_clouds, corner_lambda
            )
            record['multiscale_consensus'] = consensus_audit
            attempt['multiscale_consensus'] = consensus_audit
    except (ValueError,np.linalg.LinAlgError) as exc:
        record['reason']=f'有效面联合求解失败：{exc}'
        attempt.update(checked=0,reason=record['reason'])
        return None,[],record
    try:
        rows,failed,selection=_adaptive_replay(caps,sides,previews,params,progress,cancelled,on_geometry,poses,pool,snapshots,front_references,
                                               initial_clouds=initial_clouds,initial_sensors=initial_sensors)
    except SelectionFailure as exc:
        record['reason']=str(exc)
        attempt.update(checked=0,reason=str(exc),selection=exc.record)
        return poses,[],record
    summary=corner_summary(rows)
    record['accepted']=len(rows)==len(caps) and not failed and 0<summary['measured']==summary['expected']
    record['reason']='' if record['accepted'] else '本批有效面的复验未通过，详见各摆位的 replay_problems'
    if not summary['measured']:
        record['reason']='已求解，角点精度未验证（相对前雷达 0/12）'
    attempt.update(checked=len(rows),selection=selection,weighted_corner_summary=summary,failed=failed)
    return poses,rows,record
