"""Decide face identity before applying a continuous measurement weight."""
from itertools import combinations
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from . import lidar_cube_processing as proc
from .lidar_cube_joint import face_weight
from .experimental_oneface.votes import anchors
from .v03_axis_planes import propose_faces
from .v03_consensus import Target
from .v03_guidance import annotate_faces
from .v03_planes import candidates
from .v03_regions import shared_anchor
from . import v03_selection as legacy


def _plane_stability(candidate):
    """Return repeatability diagnostics for one selected RANSAC face.

    The accumulated V05 cloud currently keeps XYZ only.  Therefore the
    leave-one-scanline and channel terms below use spatial tangent strips as
    a deterministic proxy.  The report records the method explicitly so the
    values are not mistaken for measurements from the sensor's ring field.
    """
    points = np.asarray(getattr(candidate, 'points', None), dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6:
        return dict(available=False, reason='候选面内点少于 6，无法计算稳定性')
    normal = np.asarray(candidate.normal, dtype=float)
    normal /= max(np.linalg.norm(normal), 1e-12)
    offset = float(candidate.offset) / max(np.linalg.norm(np.asarray(candidate.normal)), 1e-12)
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    tangent = vh[:2]
    uv = (points - center) @ tangent.T
    spans = np.ptp(uv, axis=0)
    distances = np.abs(points @ normal + offset)

    def fit_without(mask):
        kept = points[mask]
        if len(kept) < 6:
            return None
        try:
            fitted = proc.fit_plane(kept, getattr(candidate, 'distance_threshold', None) or .02)
        except (ValueError, np.linalg.LinAlgError):
            return None
        nn = np.asarray(fitted.normal, dtype=float)
        dd = float(fitted.offset)
        if float(nn @ normal) < 0:
            nn, dd = -nn, -dd
        angle = float(np.degrees(np.arccos(np.clip(nn @ normal, -1., 1.))))
        # Offset is evaluated at the measured patch centre; this avoids
        # turning a small tilt into a misleading global d difference.
        shift = float(center @ (nn - normal) + dd - offset) * 1000.
        return angle, shift

    def strip_variation(axis):
        if spans[axis] <= 1e-6:
            return [], []
        # Equal-count strips keep a dense scan stripe from dominating the
        # leave-one-out calculation.
        edges = np.quantile(uv[:, axis], np.linspace(0., 1., 9))
        values = []
        for i in range(8):
            if i == 7:
                removed = (uv[:, axis] >= edges[i]) & (uv[:, axis] <= edges[i + 1])
            else:
                removed = (uv[:, axis] >= edges[i]) & (uv[:, axis] < edges[i + 1])
            if removed.sum() < max(3, len(points) // 80):
                continue
            result = fit_without(~removed)
            if result is not None:
                values.append(result)
        return [v[0] for v in values], [v[1] for v in values]

    normal_changes = []
    offset_changes = []
    for axis in (0, 1):
        nvals, dvals = strip_variation(axis)
        normal_changes.extend(nvals)
        offset_changes.extend(dvals)

    # With no ring/channel field in the accumulated representation, use four
    # tangent bands as a channel-pattern proxy.  This is deliberately kept
    # separate from the true channel diagnostic used by offline audits.
    channel_normals = []
    channel_offsets = []
    edges = np.quantile(uv[:, 1], np.linspace(0., 1., 5))
    for i in range(4):
        sel = ((uv[:, 1] >= edges[i]) & (uv[:, 1] <= edges[i + 1])) if i == 3 else ((uv[:, 1] >= edges[i]) & (uv[:, 1] < edges[i + 1]))
        if sel.sum() < max(6, len(points) // 25):
            continue
        result = fit_without(~sel)
        if result is not None:
            channel_normals.append(result[0]); channel_offsets.append(result[1])

    def std(values):
        return float(np.std(values, ddof=1)) if len(values) >= 2 else None

    seed_n = getattr(candidate, '_seed_normal_std_deg', None)
    seed_d = getattr(candidate, '_seed_offset_std_mm', None)
    score_terms = [x for x in (
        seed_n / 1.0 if seed_n is not None else None,
        seed_d / 10.0 if seed_d is not None else None,
        std(normal_changes) / 1.0 if len(normal_changes) >= 2 else None,
        std(offset_changes) / 10.0 if len(offset_changes) >= 2 else None,
        std(channel_normals) / 1.0 if len(channel_normals) >= 2 else None,
        std(channel_offsets) / 10.0 if len(channel_offsets) >= 2 else None,
    ) if x is not None]
    score = float(1.0 / (1.0 + np.mean(score_terms))) if score_terms else None
    return dict(
        available=True,
        method='空间条带代理（累计点云未保留 ring/channel 字段）',
        seed_normal_std_deg=seed_n,
        seed_offset_std_mm=seed_d,
        leave_one_scanline_normal_std_deg=std(normal_changes),
        leave_one_scanline_offset_std_mm=std(offset_changes),
        leave_one_scanline_normal_max_deg=max(normal_changes, default=None),
        leave_one_scanline_offset_max_mm=max((abs(x) for x in offset_changes), default=None),
        channel_plane_normal_std_deg=std(channel_normals),
        channel_plane_offset_std_mm=std(channel_offsets),
        channel_plane_normal_max_deg=max(channel_normals, default=None),
        channel_plane_offset_max_mm=max((abs(x) for x in channel_offsets), default=None),
        coverage_u_m=float(spans[0]), coverage_v_m=float(spans[1]),
        coverage_short_m=float(min(spans)), coverage_long_m=float(max(spans)),
        rms_mm=float(np.sqrt(np.mean(distances ** 2)) * 1000.),
        p95_mm=float(np.percentile(distances, 95) * 1000.),
        stability_score=score,
    )


def compatible_subset(indices, compatible, priority):
    """Prefer the most supported compatible set; omit unresolved ties."""
    for size in range(len(indices), 0, -1):
        groups = [g for g in combinations(indices, size) if compatible(g)]
        if groups:
            peak = max(priority(g) for g in groups)
            return set.intersection(*(set(g) for g in groups if priority(g) == peak))
    return set()


def identity(candidates_by_seed, preferred=None):
    seeds = sorted(candidates_by_seed)
    info = dict(votes=0, runnerup_votes=0, winning_seeds=[], confirmed=False,
                u_seed_mm=None, u_ref_mm=None, reasons=[])
    if not seeds:
        info['reasons'].append('十个种子均缺少覆盖合格的候选面')
        return None, info
    cells = {i: anchors(p.points, p.normal, p.offset) for i,p in candidates_by_seed.items()}
    distances = {}
    for i,j in combinations(seeds, 2):
        p,q = candidates_by_seed[i], candidates_by_seed[j]
        dot = p.normal @ q.normal
        x = np.vstack((cells[i], cells[j]))
        delta = x @ (p.normal - np.sign(dot)*q.normal) + p.offset - np.sign(dot)*q.offset
        angle = np.rad2deg(np.arccos(np.clip(abs(dot), 0, 1)))
        distances[i,j] = max(angle/5, np.quantile(abs(delta), .75)/.025)

    def distance(i,j):
        return 0. if i == j else distances[min(i,j),max(i,j)]

    def cluster(ids):
        for size in range(len(ids),0,-1):
            groups = [g for g in combinations(ids,size)
                      if all(distance(i,j) <= 1 for i,j in combinations(g,2))]
            if groups:
                return min(groups,key=lambda g:sum(distance(i,j) for i,j in combinations(g,2)))
        return ()

    winners = cluster(seeds)
    runner = cluster([i for i in seeds if i not in winners])
    medoid = min(winners,key=lambda i:sum(distance(i,j) for j in winners))
    p = candidates_by_seed[medoid]
    confirmed = len(winners)>=2 and len(winners)>len(runner)
    info.update(votes=len(winners),runnerup_votes=len(runner),winning_seeds=list(winners),confirmed=confirmed)
    if not confirmed:
        info['reasons'].append(f'身份未确认：最高 {len(winners)} 票，竞争 {len(runner)} 票')
    if confirmed and preferred is not None:
        # Keep the cross-placement representative only within the winning mode.
        x = anchors(preferred.points,preferred.normal,preferred.offset)
        def agrees(i):
            q = candidates_by_seed[i]
            dot = preferred.normal @ q.normal
            coords = np.vstack((x,cells[i]))
            delta = coords@(preferred.normal-np.sign(dot)*q.normal)+preferred.offset-np.sign(dot)*q.offset
            return abs(dot)>=np.cos(np.deg2rad(5)) and np.quantile(abs(delta),.75)<=.025
        if all(agrees(i) for i in winners):
            p = preferred
    x = anchors(p.points,p.normal,p.offset)
    heights = np.array([-(x@candidates_by_seed[i].normal+candidates_by_seed[i].offset) /
                        (p.normal@candidates_by_seed[i].normal) for i in winners])
    info['u_seed_mm'] = float(1000*np.quantile(abs(heights-np.median(heights,axis=0)),.75))
    info['u_ref_mm'] = float(1000*np.quantile(abs(heights + (x@p.normal+p.offset)),.75))
    # Keep the full ten-seed repeatability separate from the winning-mode
    # uncertainty used by the existing weight.  Candidate normals can flip
    # sign, so align every candidate to the selected representative first.
    all_angles=[]; all_offsets=[]; winner_angles=[]; winner_offsets=[]
    for i in seeds:
        q=candidates_by_seed[i]
        sign=1. if q.normal@p.normal>=0 else -1.
        qn=sign*q.normal; qd=sign*q.offset
        angle=float(np.degrees(np.arccos(np.clip(qn@p.normal,-1.,1.))))
        shift=-(x@qn+qd)/(p.normal@qn)
        all_angles.append(angle); all_offsets.append(float(np.median(shift)*1000.))
        if i in winners:
            winner_angles.append(angle); winner_offsets.append(float(np.median(shift)*1000.))
    def spread(values):
        return float(np.std(values,ddof=1)) if len(values)>=2 else None
    info.update(
        seed_count=len(all_angles),
        seed_normal_std_deg=spread(all_angles),
        seed_offset_std_mm=spread(all_offsets),
        seed_normal_p95_deg=float(np.percentile(all_angles,95)) if all_angles else None,
        seed_offset_p95_mm=float(np.percentile(np.abs(np.asarray(all_offsets)-np.median(all_offsets)),95)) if all_offsets else None,
        winning_normal_std_deg=spread(winner_angles),
        winning_offset_std_mm=spread(winner_offsets),
        seed_normal_angles_deg=all_angles,
        seed_offset_shifts_mm=all_offsets,
    )
    # Attach the seed spread before calculating the remaining geometric
    # stability terms.  PlaneResult is intentionally mutable and the attached
    # fields are only diagnostic; the fitted plane itself is unchanged.
    p._seed_normal_std_deg = info['seed_normal_std_deg']
    p._seed_offset_std_mm = info['seed_offset_std_mm']
    info['stability'] = _plane_stability(p)
    info['stability']['seed_normal_std_deg'] = info['seed_normal_std_deg']
    info['stability']['seed_offset_std_mm'] = info['seed_offset_std_mm']
    return p,info


def axis_reference(points, groups, preferred, voxel):
    # A proposed orientation only labels directions. It casts no votes.
    for s in points:
        ref = preferred.get(s) or shared_anchor(groups[s])
        if ref is not None:
            return ref.normals, ref.corner
    # Two measured directions suffice to label a missing third direction.
    for cloud in points.values():
        first,_ = candidates(cloud,[],80,np.random.default_rng(0),voxel)
        for _,p,_,_ in first:
            other,_ = candidates(cloud[~p.inlier_mask],[p.normal],80,np.random.default_rng(173),voxel)
            if other:
                n = other[0][1].normal
                third = np.cross(p.normal,n)
                return np.array([p.normal,n,third/np.linalg.norm(third)]),cloud.mean(0)
    return None,None


def sensor_vote(points, axes, voxel, cancelled, prior, seed_targets, active_axes=(0,1,2)):
    choices = [{} for _ in range(3)]
    if len(points)>=20 and axes is not None:
        _, ids = np.unique(np.floor(points/.04).astype(int),axis=0,return_inverse=True)
        count = int(ids.max())+1
        directions = SimpleNamespace(normals=axes)
        checks = [SimpleNamespace(supported=False)]*3
        for seed in legacy.SEEDS:
            legacy.checkpoint(cancelled)
            if seed in seed_targets:
                target = seed_targets[seed]
                matches,reason = proc.match_plane_directions(axes,target.normals)
                if not reason:
                    for axis,j in matches:
                        if axis in active_axes:
                            choices[axis][seed] = target.planes[j]
                    continue
            rng = np.random.default_rng(seed+19003)
            take = np.zeros(count,bool)
            take[rng.choice(count,int(np.ceil(.85*count)),replace=False)] = True
            pools = propose_faces(points[take[ids]],voxel,seed,directions,checks,use_score=False,active_axes=active_axes)
            for axis,pool in enumerate(pools):
                if pool:
                    pool[0].plane.distance_threshold = pool[0].threshold
                    choices[axis][seed] = pool[0].plane
    representatives = [None]*3
    if axes is not None and prior is not None:
        matches,reason = proc.match_plane_directions(axes,prior.normals)
        if not reason:
            representatives = [prior.planes[j] for _,j in matches]
    return [identity(c,p) for c,p in zip(choices,representatives)]


def exclude(items, keep, reason):
    for i,(_,v) in enumerate(items):
        if v['confirmed'] and i not in keep:
            v['confirmed'] = False
            v['reasons'].append(reason)


def confirm_geometry(items):
    def compatible(group):
        planes = [items[i][0] for i in group]
        if any(abs(p.normal@q.normal)>np.cos(np.deg2rad(80)) for p,q in combinations(planes,2)):
            return False
        if len(planes)==3:
            c = proc.trihedral_corner(planes)
            return c is not None and all(np.linalg.norm(p.points-c,axis=1).min()<=.4*np.sqrt(2)+.025 for p in planes)
        return True
    keep = compatible_subset([i for i,(_,v) in enumerate(items) if v['confirmed']], compatible,
                             lambda g:sum(items[i][1]['votes'] for i in g))
    exclude(items,keep,'单面组合未通过夹角或靶面范围检查')


def resolve(points, groups, preferred, seed_targets, voxel, fixed, cancelled):
    if fixed is None:
        axes,center = axis_reference(points,groups,preferred,voxel)
    else:
        axes,center = fixed[2:4]
    by_side = {}
    for side,cloud in points.items():
        if fixed is not None and side=='front':
            by_side[side] = fixed[4]
        else:
            allowed = fixed[5][side] if fixed is not None else (0,1,2)
            items = sensor_vote(cloud,axes,voxel,cancelled,preferred.get(side),seed_targets.get(side,{}),allowed)
            for axis,item in enumerate(items):
                if axis not in allowed:
                    item[1].update(confirmed=False,reasons=['不参与本次复验'])
            confirm_geometry(items)
            by_side[side] = items
    for axis in range(3):
        sides = list(by_side)
        items = [by_side[s][axis] for s in sides]
        valid = [i for i,(_,v) in enumerate(items) if v['confirmed']]
        def consistent(g):
            if fixed is not None and 0 in valid and 0 not in g:
                return False
            return all(abs(items[i][0].normal@items[j][0].normal)>=np.cos(np.deg2rad(25))
                       for i,j in combinations(g,2))
        keep = compatible_subset(valid,consistent,lambda g:sum(items[i][1]['votes'] for i in g))
        exclude(items,keep,'跨雷达面方向不一致')
    return axes,center,by_side


def worker(*args):
    return resolve(*args,legacy._worker_stop.is_set)


def front_target(planes):
    if len(planes)!=3:
        return None
    corner = proc.trihedral_corner(planes)
    if corner is None:
        return None
    signs = []
    for i,face in enumerate(planes):
        distances = np.concatenate([(p.points-corner)@face.normal for j,p in enumerate(planes) if j!=i])
        lo,hi = np.quantile(distances,[.15,.85])
        signs.append(1 if lo>-.02 and hi>.08 else -1 if hi<.02 and lo<-.08 else 0)
    return Target(planes,corner,1.,80,np.array([f.normal for f in planes]),np.array(signs),True)


def _sensor_quality_gate(cloud_raw, pts, items, min_raw_ratio):
    """逐面质量与原始回波占比门禁：剔除 FAIL 面及原始内点数不足同雷达最大面 min_raw_ratio（默认 8%）的极弱面。"""
    ids = [k for k, (_, vote) in enumerate(items) if vote['confirmed']]
    faces = [items[k][0] for k in ids]
    proc.count_raw_inliers(cloud_raw, faces, nearest=True)
    entries = proc.compute_plane_metrics(pts, faces)
    max_raw = max((int(e.get('raw_inlier_count') or 0) for e in entries), default=0)
    for k, entry in zip(ids, entries):
        if entry['quality'] == 'FAIL':
            items[k][1].update(confirmed=False, reasons=['单面质量 FAIL'])
        elif max_raw > 0 and min_raw_ratio > 0:
            rc = int(entry.get('raw_inlier_count') or 0)
            if rc / max_raw < min_raw_ratio:
                items[k][1].update(
                    confirmed=False,
                    reasons=[f'原始回波占比不足（{rc}/{max_raw}={rc*100.0/max_raw:.1f}% < {min_raw_ratio*100:.0f}%）'],
                )
    ids = [k for k in ids if items[k][1]['confirmed']]
    return ids, [items[k][0] for k in ids]


def finish(previews,requests,fc,initial,filtered,pools,preferred,seed_targets,references,extrinsics,log,progress,cancelled,pool):
    min_raw_ratio = float(os.environ.get('V05_MIN_RAW_INLIER_RATIO', '0.08'))
    args = []
    futures = []
    for i,v in enumerate(previews):
        args.append((filtered[v.slot],pools[i],preferred[i] if preferred else {},seed_targets[v.slot],fc.voxel_size,
                     references[v.slot] if extrinsics is not None else None))
        if pool is not None:
            futures.append(pool.submit(worker,*args[-1]))
    log['proposal_votes'] = log['votes']
    log['votes'] = []
    out = {}
    for i,v in enumerate(previews):
        legacy.checkpoint(cancelled)
        progress(v.slot+' · 逐面计票、几何确认')
        axes,center,sides = futures[i].result() if futures else resolve(*args[i],cancelled)
        cloud = initial[v.slot]
        planes,stats = {},{}
        for s,items in sides.items():
            pts = filtered[v.slot][s]
            ids, faces = _sensor_quality_gate(cloud.clouds[s], pts, items, min_raw_ratio)
            faces = planes[s] = [items[k][0] for k in ids]
            refinement = []
            pre_ortho_dev = None
            fit_mode = os.environ.get('V05_PLANE_FIT_MODE', 'ortho3')
            if extrinsics is None and len(faces) == 3 and fit_mode == 'raw_core':
                from .v05_advanced_filter import refine_plane_set
                raw_frames = cloud.frame_clouds.get(s, ())
                raw = (np.concatenate(raw_frames) if raw_frames
                       else np.empty((0, 3), dtype=np.float32))
                faces, refinement = refine_plane_set(raw, faces)
                planes[s] = faces
            elif extrinsics is None and len(faces) == 3 and fit_mode == 'grid_irls':
                from .v05_advanced_filter import refine_grid_irls
                from .experimental_oneface.channel import fetch
                from .lidar_cube_core import Bag, static_edges, sensor_mounts
                request = requests[v.slot]
                mounts = sensor_mounts(
                    static_edges(Bag(request.bag)),
                    cloud.provenance['sensor_frames'], request)
                raw, rings, _, _ = fetch(request.bag, s, mounts[s], request.bounds)
                faces, refinement = refine_grid_irls(raw, faces, rings)
                planes[s] = faces
            elif len(faces) == 3 and fit_mode == 'ortho3':
                # 满 3 面时执行等权正交三面联合精修（默认使用 1 cm 精细质心点云 + 剥离 2.5 cm 棱边，与前端粗滤波解耦）
                from .v05_advanced_filter import extract_fine_face_points, refine_ortho_trihedral
                saved_pre = [items[k][1].get('pre_ortho_right_angle_deviation_deg') for k in ids]
                if extrinsics is not None and s == 'front' and any(x is not None for x in saved_pre):
                    pre_ortho_dev = next(x for x in saved_pre if x is not None)
                else:
                    pre_ortho_dev = max(
                        abs(90.0 - float(np.degrees(np.arccos(np.clip(abs(float(a.normal @ b.normal)), 0.0, 1.0)))))
                        for a, b in combinations(faces, 2)
                    )
                fit_pts = None
                if os.environ.get('V05_ORTHO3_FINE_CLOUD', '1').strip().lower() in ('1', 'true', 'yes', 'on'):
                    fine_vox = float(os.environ.get('V05_ORTHO3_FINE_VOXEL', '0.01'))
                    edge_margin = float(os.environ.get('V05_ORTHO3_EDGE_MARGIN', '0.025'))
                    fit_pts = extract_fine_face_points(
                        cloud.clouds[s], faces, fine_voxel=fine_vox, edge_margin=edge_margin
                    )
                faces, refinement = refine_ortho_trihedral(faces, fit_points=fit_pts)
                planes[s] = faces
                for k, face in zip(ids, faces):
                    vote = dict(items[k][1], pre_ortho_right_angle_deviation_deg=float(pre_ortho_dev))
                    items[k] = (face, vote)
            proc.count_raw_inliers(cloud.clouds[s], faces, nearest=True)
            entries = proc.compute_plane_metrics(pts,faces)
            annotate_faces(entries,faces,np.asarray(v.bounds),cloud.clouds[s],fc.voxel_size,True)
            for k,entry in zip(ids,entries):
                entry['plane_index'] = k+1
            summary = proc.summarize_plane_fit(s,entries)
            if pre_ortho_dev is not None:
                summary['pre_ortho_right_angle_deviation_deg'] = float(pre_ortho_dev)
            votes = [vote for _,vote in items]
            for face,vote in items:
                vote['original_support_weight'] = 0. if face is None else face_weight(face.points)
            if len(ids)<3:
                summary['reason'] = '；'.join(f'P{k+1} '+ '、'.join(d['reasons']) for k,d in enumerate(votes) if not d['confirmed'])+'。缺少实测三面交点'
            stats[s] = dict(summary=summary,faces=entries,axis_ids=ids,face_votes=votes,
                            filtered_points=len(pts), plane_fit_method=(
                                'grid_irls' if fit_mode == 'grid_irls' and refinement else
                                'raw_core_all_frames' if fit_mode == 'raw_core' and refinement else
                                'ortho3' if fit_mode == 'ortho3' and refinement else
                                'coarse_filtered'),
                            plane_refinement=refinement)
            for k, entry in zip(ids, entries):
                stability = votes[k].get('stability')
                if stability is not None:
                    entry['stability'] = stability
            rejected = [(k,p) for k,(p,_) in enumerate(items) if k not in ids and p is not None]
            counts = {k:(entry['raw_inlier_count'],entry['inlier_count']) for k,entry in zip(ids,entries)}
            if rejected:
                # Count only unclaimed raw returns for the rejected candidates.
                # Copies protect the counts and support used by calibration.
                audit_faces = [replace(f) for f in faces]+[replace(p) for _,p in rejected]
                proc.count_raw_inliers(cloud.clouds[s],audit_faces)
                for (k,p),copy in zip(rejected,audit_faces[len(faces):]):
                    counts[k]=(copy.raw_inlier_count,len(p.points))
            stats[s]['display_counts']=[
                dict(plane_index=k+1,valid=k in ids,raw_inlier_count=counts.get(k,(None,None))[0],
                     inlier_count=counts.get(k,(None,None))[1]) for k in range(3)]
            if s=='front' and axes is not None:
                stats[s]['reference_axes'] = axes.tolist()
            log['votes'].append(dict(slot=v.slot,sensor=s,strongest=min(d['votes'] for d in votes),faces=votes))
        if extrinsics is None and references is not None:
            references[v.slot] = (legacy._front_key(requests[v.slot],fc,cloud.clouds['front']),
                                  front_target(planes['front']),axes,center,sides['front'],
                                  {s:d['axis_ids'] for s,d in stats.items()})
        pairs = {f'{a}-{b}':proc.compute_pair_metrics(planes[a],planes[b]) for a,b in combinations(planes,2)}
        out[v.slot] = cloud,planes,stats,pairs
    return out,log
