"""Describe re-accumulated alignment using the exact face weights of the candidate solve."""
import numpy as np
from itertools import permutations
from .lidar_cube_processing import match_plane_directions, trihedral_corner


def snapshot(cap, weights):
    normals = cap.metadata.get('front_normals')
    if normals is None:
        normals = [np.linalg.svd(p - p.mean(0), full_matrices=False)[2][-1].tolist()
                   for p in cap.surfaces[cap.sides.index('front')]]
    return dict(front_normals=normals, by_sensor={s:list(w) for s,w in zip(cap.sides,weights)})


def _order(reference, target):
    mapping, reason = match_plane_directions(reference,target)
    if reason:
        raise ValueError(reason)
    return [b for a,b in mapping]


def active_mapping(snapshot_,axes):
    active=[k for k in range(3) if any(w[k]>0 for w in snapshot_['by_sensor'].values())]
    if not active:
        return [],''
    if len(active)==3:
        return match_plane_directions(snapshot_['front_normals'],axes)
    target=np.asarray(axes,dtype=float)
    if target.shape!=(3,3):
        return [],'缺少复验方向参考'
    ref=np.asarray(snapshot_['front_normals'])[active]
    dots=abs(ref@target.T)/(np.linalg.norm(ref,axis=1)[:,None]*np.linalg.norm(target,axis=1))
    feasible=[order for order in permutations(range(3),len(active))
              if all(dots[n,j]>=np.cos(np.deg2rad(25)) for n,j in enumerate(order))]
    return (list(zip(active,feasible[0])),'') if len(feasible)==1 else ([], '有效面方向无法唯一对应')


def _measure(snapshot_, planes, key, metric):
    a,b = key.split('-')
    if metric.get('matched_planes') != 3:
        raise ValueError(metric.get('reason') or '原始复验缺少完整三面对应')
    normals = {s:[f.normal for f in planes[s]] for s in {'front',a,b}}
    front = normals['front']
    # Face weights in the training Capture are always in initial front-face order.
    if snapshot_.get('axis_order'):
        indices = {s:_order(snapshot_['front_normals'],normals[s]) for s in (a,b)}
        front_mapping,front_error = match_plane_directions(snapshot_['front_normals'],front)
        ft = [] if front_error else [j for _,j in front_mapping]
        if any(min(snapshot_['by_sensor'][s]) <= 0 for s in (a,b)):
            raise ValueError('来源外参有未确认的面，无法给出同权重实测交点')
    else:
        ft = _order(snapshot_['front_normals'],front)
        order = {s:([0,1,2] if s=='front' else _order(front,normals[s])) for s in (a,b)}
        indices = {s:[order[s][j] for j in ft] for s in (a,b)}
    matched = {(m['plane_a_index']-1,m['plane_b_index']-1) for m in metric['matches']}
    if matched != set(zip(indices[a],indices[b])):
        raise ValueError('两雷达逐面对应与经前雷达的对应不闭合')

    residuals, mass, directions, face_w, angles = [], [], [], [], []
    for k,(ia,ib) in enumerate(zip(indices[a],indices[b])):
        pa,pb = planes[a][ia],planes[b][ib]
        wa,wb = (snapshot_['by_sensor'][s][k] for s in (a,b))
        face_w.append((wa+wb)/2)
        angles.append(np.degrees(np.arccos(np.clip(abs(pa.normal@pb.normal),0,1))))
        for side,idx,src,dst,w in ((a,ia,pa,pb,wa),(b,ib,pb,pa,wb)):
            points=np.asarray(src.points)
            if not len(points) or not np.isfinite(points).all():
                raise ValueError('复验内点缺失或无效')
            e=np.abs(points@dst.normal+dst.offset)
            residuals.append(e)
            mass.append(np.full(len(e),w/len(e)))
            directions.append(dict(training_front_face=k+1,source=side,replay_face=idx+1,
                                   target_replay_face=(ib if side==a else ia)+1,
                                   weight=w,points=len(e)))
    e, weights = np.concatenate(residuals), np.concatenate(mass)
    if weights.sum() <= 0:
        raise ValueError('该配对的来源面权重全部为零')
    ix=np.argsort(e)
    q95=e[ix[np.searchsorted(np.cumsum(weights[ix]), .95*weights.sum())]]
    ordered_normals=np.asarray(snapshot_['front_normals'],dtype=float)
    ordered_normals=ordered_normals/np.linalg.norm(ordered_normals,axis=1)[:,None]
    u,_,vt=np.linalg.svd(ordered_normals,full_matrices=False)
    ca,cb = trihedral_corner(planes[a]),trihedral_corner(planes[b])
    if ca is None or cb is None or not np.isfinite(e).all():
        raise ValueError('复验平面或交点无效')
    projection=(u@vt) @ (ca-cb)
    # Preserve the absolute solve weights; an all-ones equal solve recovers the Euclidean norm.
    return dict(available=True,directions=directions,
                replay_front_faces=[j+1 for j in ft],pair_face_weights=face_w,
                corner_components_m=projection.tolist(),
                derived_corner_distance_m=float(np.sqrt(np.dot(face_w,projection**2))),
                derived_normal_angle_deg=float(np.average(angles,weights=face_w)),
                point_to_plane_rms_m=float(np.sqrt(np.average(e**2,weights=weights))),
                point_to_plane_p95_m=float(q95))


def _partial_faces(snapshot_, planes, sensors, key):
    """Compare only confirmed corresponding patches, retaining each source weight."""
    mapping,reason = active_mapping(snapshot_,sensors['front'].get('reference_axes',[]))
    if reason:
        return []
    a,b = key.split('-')
    lookup = {s:dict(zip(sensors[s]['axis_ids'],planes[s])) for s in (a,b)}
    rows = []
    for i,j in mapping:
        if not all(j in lookup[s] and snapshot_['by_sensor'][s][i]>0 for s in (a,b)):
            continue
        pa,pb = lookup[a][j],lookup[b][j]
        if abs(pa.normal@pb.normal)<np.cos(np.deg2rad(25)):
            continue
        for s,src,dst in ((a,pa,pb),(b,pb,pa)):
            errors = src.points@dst.normal+dst.offset
            rows.append(dict(source=s,training_front_face=i+1,weight=snapshot_['by_sensor'][s][i],
                             rms_m=float(np.sqrt(np.mean(errors**2)))))
    return rows


def append_metrics(snapshot_, planes, pairs, sensors=None):
    for key,metric in pairs.items():
        try:
            result=_measure(snapshot_,planes,key,metric)
        except (ValueError,np.linalg.LinAlgError) as exc:
            result=dict(available=False,reason=str(exc))
            if sensors is not None and snapshot_.get('axis_order'):
                rows = _partial_faces(snapshot_,planes,sensors,key)
                if rows:
                    result['confirmed_face_residuals'] = rows
                    result['partial_rms_m'] = float(np.sqrt(np.average([r['rms_m']**2 for r in rows],
                                                                       weights=[r['weight'] for r in rows])))
        metric['solve_weighted']=result


def corner_summary(rows):
    pairs=[p for r in rows for k,p in r['pairs'].items()
           if r.get('summary',{}).get('corner_reference')!='front' or k.startswith('front-')]
    valid=[p for p in pairs if p['solve_weighted']['available']]
    raw=[p['corner_distance_m'] for p in pairs if p.get('corner_distance_m') is not None]
    expected=sum(p.get('expected_faces',3)==3 for p in pairs) if any('expected_faces' in p for p in pairs) else 18
    return dict(measured=len(valid),expected=expected,raw_measured=len(raw),
                raw_corner_cm=float(100*np.mean(raw)) if raw else None,
                raw_on_common_cm=float(100*np.mean([p['corner_distance_m'] for p in valid])) if valid else None,
                derived_corner_cm=float(100*np.mean([p['solve_weighted']['derived_corner_distance_m'] for p in valid])) if valid else None)


def describe(result):
    if not result['available']:
        detail = '同权重角点不可用：'+result['reason']
        if 'partial_rms_m' in result:
            detail += f"。共有 {len(result['confirmed_face_residuals'])//2} 个对应面，同权重点面 RMS {100*result['partial_rms_m']:.2f} cm"
        return detail
    label = (f"同权重双向点面 RMS {100*result['point_to_plane_rms_m']:.2f} cm，"
            f"P95 {100*result['point_to_plane_p95_m']:.2f} cm。派生方向加权角点 "
            f"{100*result['derived_corner_distance_m']:.2f} cm，法向夹角 "
            f"{result['derived_normal_angle_deg']:.2f}°。")
    sides={}
    for item in result.get('directions',[]):
        sides.setdefault(item['source'],[]).append(f"{item['weight']:.3f}")
    return label+''.join(f"\n{side} 权重（初始前雷达 P1/P2/P3）：{' / '.join(vals)}" for side,vals in sides.items())
