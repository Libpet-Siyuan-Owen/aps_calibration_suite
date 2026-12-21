"""Validate observations against the positive-weight axes of the source solve."""
from itertools import combinations

import numpy as np

from .lidar_cube_processing import _pair_plane_metrics
from .v03_selection import SelectionFailure
from .v03_weighted_replay import active_mapping, append_metrics


def _mapping(snapshot, axes):
    if not any(w>0 for weights in snapshot['by_sensor'].values() for w in weights):
        return []
    pairs,reason = active_mapping(snapshot,axes)
    if reason:
        raise ValueError('无法映射求解有效面的方向：'+reason)
    return pairs


def masked_references(refs, weights):
    result={}
    for slot,ref in refs.items():
        if slot not in weights:
            raise SelectionFailure(slot+' 缺少求解权重快照',{})
        key,target,axes,center,front,local_ids=ref
        snap=weights[slot]
        try:
            order=_mapping(snap,axes)
        except ValueError as exc:
            raise SelectionFailure(f'{slot} {exc}',{}) from exc
        allowed={s:[j for i,j in order if w[i]>0 and j in local_ids[s]]
                 for s,w in snap['by_sensor'].items()}
        locked=[(p,dict(v)) for p,v in front]
        for k,(_,v) in enumerate(locked):
            if k not in allowed['front']:
                v.update(confirmed=False,reasons=['不参与本次复验'])
        result[slot]=key,target if len(allowed['front'])==3 else None,axes,center,locked,allowed
    return result


def evaluate(snapshot,planes,sensors,raw_pairs):
    order=_mapping(snapshot,sensors['front'].get('reference_axes',[]))
    expected={}
    measured={}
    problems=[]
    for side,obs in sensors.items():
        expected[side]={j for i,j in order if snapshot['by_sensor'][side][i]>0}
        measured[side]=dict(zip(obs['axis_ids'],planes[side]))
        want=expected[side]
        got=want.intersection(measured[side])
        missing=sorted(want-got)
        summary=obs['summary']
        obs['replay_axes']=dict(expected=sorted(want),measured=sorted(got),missing=missing)
        if missing:
            detail='；'.join('P%d %s'%(k+1,'、'.join(obs['face_votes'][k]['reasons'])) for k in missing)
            summary.update(quality='FAIL',reason='求解有效面在复验时丢失：'+detail)
        elif not want:
            summary.update(quality='SKIP',reason='求解时无正权重面')
        elif len(want)<3:
            entries=[f for f in obs['faces'] if f['plane_index']-1 in want]
            summary.update(quality='WARNING' if any(f['quality']=='WARNING' for f in entries) else 'PASS',
                           reason=f'有效面 {len(got)}/{len(want)}，三面交点不适用',
                           max_plane_rms_m=max(f['rms_m'] for f in entries))
        if summary['quality']=='FAIL':
            problems.append(side+' '+summary['reason'])
    pairs={}
    for a,b in combinations(sensors,2):
        key=f'{a}-{b}'
        want=expected[a]&expected[b]
        got=sorted(want.intersection(measured[a],measured[b]))
        missing=sorted(want-set(got))
        if len(got)==3:
            m=raw_pairs[key].copy()
        else:
            matches=[]
            for k in got:
                r=_pair_plane_metrics(measured[a][k],measured[b][k])
                r.update(plane_a_index=k+1,plane_b_index=k+1)
                matches.append(r)
            errors=[f'P{k+1} 求解有效面在复验时丢失' for k in missing]
            for r in matches:
                if r['quality']=='FAIL':
                    errors.append(f"P{r['plane_a_index']} 法向 {r['normal_error_deg']:.2f}°，点面 RMS {r['point_to_plane_rms_m']*100:.2f} cm，P95 {r['point_to_plane_p95_m']*100:.2f} cm")
            quality=('FAIL' if errors else 'SKIP' if not want else
                     'WARNING' if any(r['quality']=='WARNING' for r in matches) else 'PASS')
            m=dict(matched_planes=len(got),matches=matches,quality=quality,corner_distance_m=None,
                   normal_error_deg=float(np.mean([r['normal_error_deg'] for r in matches])) if matches else None,
                   reason='；'.join(errors) or (f'有效对应面 {len(got)}/{len(want)}，三面交点不适用'
                                               if want else '求解时无共同有效面'))
        m['expected_faces']=len(want)
        m['expected_axes']=sorted(want)
        pairs[key]=m
        if 'front' in (a,b) and m['quality']=='FAIL':
            problems.append(key+' '+(m.get('reason') or m.get('failure_detail') or '逐面误差超限'))
    append_metrics(snapshot,planes,pairs,sensors)
    for key,m in pairs.items():
        if m['expected_faces']==3 and m['quality'] in ('PASS','WARNING') and not m['solve_weighted']['available']:
            m.update(quality='FAIL',reason=m['solve_weighted']['reason'])
            if key.startswith('front-'):
                problems.append(key+' '+m['reason'])
    summary=dict(expected_faces=sum(map(len,expected.values())),
                 measured_faces=sum(len(set(measured[s])&ids) for s,ids in expected.items()),
                 corner_reference='front',
                 expected_corners=sum(m['expected_faces']==3 for k,m in pairs.items() if k.startswith('front-')),
                 replay_problems=problems)
    return pairs,summary
