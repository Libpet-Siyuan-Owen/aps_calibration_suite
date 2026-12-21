"""Fit-time evidence for each individual V04 face observation."""
import os
import numpy as np
from scipy.spatial import cKDTree
from .lidar_cube_joint import face_weight
from .lidar_cube_processing import filter_points
from .v03_planes import support_width
from .experimental_oneface.votes import anchors,face_votes
from .experimental_oneface.channel import analyze,fetch,beam_check,plane

def measure(v,s,ordered,patches,fc,context,old,clouds):
    original_total=raw_total=0.
    info=[];rejected=[]
    normals=np.array([f['normal'] for f in ordered]);offset=np.array([f['offset_m'] for f in ordered])
    vrows=face_votes(filter_points(clouds.clouds[s],fc),normals,offset,patches,fc,context[v.slot,s])
    tf=old['front'].inverse()@old[s]
    bag_path = clouds.provenance.get('corrected_bag') or v.bag
    points,rings,fr,ts=fetch(bag_path,s,tf,v.bounds)
    rounded=points.astype(np.float32)
    if not np.array_equal(rounded,clouds.clouds[s]):raise ValueError(f'{v.slot}/{s} 原始通道点未与 ROI 对齐')
    tree=cKDTree(rounded.astype(float)); sw=[];details=[]
    channel_rows = list(analyze(points,rings,fr,ts,tf.translation,patches))
    for k,(p,vote) in enumerate(zip(patches,vrows)):
        ch = channel_rows[k] if k < len(channel_rows) else dict(measurable=False,reason='通道诊断未生成')
        dist,idx=tree.query(p)
        if dist.max()>0.08:raise ValueError(f'{v.slot}/{s}/P{k+1} 内点没有对应原始回波')
        coverage=float(support_width(p,plane(p)[0]))
        ub,nsplit,cells,beam=beam_check(p,rings[idx],vote['anchors_xyz'],detailed=True)
        reasons=[]
        if coverage<.08-1e-8:reasons.append('覆盖短边不足')
        if not vote['confirmed']:reasons.append('单面身份未确认')
        key=f'{v.slot}/{s}/{k}'
        if reasons:rejected.append([key,reasons])
        available=[u for u in (vote['u_seed_mm'],vote['u_ref_mm'],ub) if u is not None]
        u=max(available,default=None)
        coverage_factor = coverage_discount(nsplit, cells)
        w=0. if reasons else precision_weight(u) * coverage_factor
        sw.append(w);raw_total+=w;original_total+=face_weight(p)
        details.append(dict(physical_key=key,votes=vote['votes'],runnerup_votes=vote['runnerup_votes'],
            u_mm=u,u_seed_mm=vote['u_seed_mm'],u_ref_mm=vote['u_ref_mm'],u_beam_mm=ub,
            beam_normal_std_deg=beam['normal_std_deg'],
            beam_normal_p95_deg=beam['normal_p95_deg'],
            beam_offset_std_mm=beam['offset_std_mm'],
            beam_offset_p95_mm=beam['offset_p95_mm'],
            beam_changes=beam['changes'],
            usable_ring_splits=nsplit,coverage_m=coverage,cells=cells,coverage_factor=coverage_factor,
            inliers=len(p),reasons=reasons,channel=ch,raw_weight=w))
        info_entry = dict(physical_key=key, **vote)
        residual=np.abs(np.asarray(p) @ np.asarray(p.normal) + float(p.offset))
        info_entry.update(rms_mm=float(np.sqrt(np.mean(residual**2))*1000.),
                          p95_mm=float(np.percentile(residual,95)),coverage_m=coverage,
                          beam_normal_std_deg=beam['normal_std_deg'],
                          beam_offset_std_mm=beam['offset_std_mm'],channel=ch)
        info.append(info_entry)
    return sw,details,info,rejected,original_total,raw_total

def precision_weight(uncertainty_mm):
    return 1. / (1. + (uncertainty_mm / 10.)**2)


def measure_confirmed(view, side, faces, sensor, old, clouds):
    """Keep vote-based eligibility and the continuous precision estimate separate."""
    tf = old['front'].inverse() @ old[side]
    bag_path = clouds.provenance.get('corrected_bag') or view.bag
    points,rings,frames,times = fetch(bag_path,side,tf,view.bounds)
    raw = points.astype(np.float32)
    if not np.array_equal(raw,clouds.clouds[side]):
        raise ValueError(f'{view.slot}/{side} 原始通道点未与 ROI 对齐')
    by_axis = dict(zip(sensor['axis_ids'],faces))
    weights, details, info, rejected = [],[],[],[]
    original = 0.
    tree = cKDTree(raw) if len(raw) else None
    channel_rows = list(analyze(points,rings,frames,times,tf.translation,[f.points for f in faces])) if faces else []
    for axis,vote in enumerate(sensor['face_votes']):
        key = f'{view.slot}/{side}/{axis}'
        original += vote['original_support_weight']
        info_entry = dict(physical_key=key, **vote)
        info.append(info_entry)
        d = dict(physical_key=key,**vote,raw_weight=0.,inliers=0,u_mm=None)
        if vote['confirmed']:
            f = by_axis[axis]
            dist, idx = tree.query(f.points)
            if dist.max()>0.08:
                raise ValueError(f'{key} 内点没有对应原始回波')
            u_beam,n,cells,beam = beam_check(f.points,rings[idx],anchors(f.points,f.normal,f.offset),detailed=True)
            available = [x for x in (vote['u_seed_mm'],vote['u_ref_mm'],u_beam)
                         if x is not None]
            u = max(available, default=50.0)
            coverage_factor = coverage_discount(n, cells)
            channel_index = sum(1 for prior in sensor['face_votes'][:axis] if prior['confirmed'])
            residual=np.abs(np.asarray(f.points) @ np.asarray(f.normal) + float(f.offset))
            rms_mm = float(np.sqrt(np.mean(residual**2))*1000.)
            d.update(raw_weight=precision_weight(u) * coverage_factor,u_mm=u,u_beam_mm=u_beam,
                     usable_ring_splits=n,cells=cells,coverage_factor=coverage_factor,
                     inliers=len(f.points),coverage_m=support_width(f.points,f.normal),
                     channel=(channel_rows[channel_index] if channel_index < len(channel_rows)
                              else dict(measurable=False,reason='通道诊断未生成')),
                     beam_normal_std_deg=beam['normal_std_deg'],
                     beam_normal_p95_deg=beam['normal_p95_deg'],
                     beam_offset_std_mm=beam['offset_std_mm'],
                     beam_offset_p95_mm=beam['offset_p95_mm'],
                     beam_changes=beam['changes'])
            info_entry.update(rms_mm=rms_mm,
                              p95_mm=float(np.percentile(residual,95)),coverage_m=d['coverage_m'],
                              beam_normal_std_deg=beam['normal_std_deg'],
                              beam_offset_std_mm=beam['offset_std_mm'],
                              channel=d['channel'])
        else:
            rejected.append([key,vote['reasons']])
        weights.append(d['raw_weight'])
        details.append(d)
    return weights,details,info,rejected,original,sum(weights)


def coverage_discount(usable_ring_splits, cells, enabled=None):
    if enabled is None:
        enabled = os.environ.get('V05_WEIGHT_COVERAGE_GUARD') == '1'
    if not enabled:
        return 1.0
    try:
        splits = int(usable_ring_splits)
        occupied = int(cells)
    except (TypeError, ValueError):
        return .15
    ring_factor = 1.0 if splits >= 2 else .5 if splits == 1 else .25
    cell_factor = min(1.0, max(.1, occupied / 30.0))
    return float(np.clip(ring_factor * cell_factor, .1, 1.0))
