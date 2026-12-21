"""Ten deterministic seeds, two proposal paths, one vote per confirmed seed."""
from dataclasses import replace
from concurrent.futures import wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from hashlib import sha256
import os
from itertools import combinations
import numpy as np
from . import lidar_cube_processing as proc
from .lidar_cube_core import AccumulationRequest, accumulate, Bag, static_edges, sensor_mounts
from .v03_consensus import face_distance, hypotheses, options_for_slot, select_shared
from .v03_regions import shared_anchor, regions, measure, score_pool
from .v03_planes import support_width
from .v03_axis_planes import propose
from .v03_guidance import annotate_faces, selection_action, with_action
from .v04_peer_confirmation import confirm_competitors, compare_group

SEEDS = tuple(range(10))

class SelectionFailure(ValueError):
    def __init__(self, reason, record):
        super().__init__(reason)
        self.record = record


def checkpoint(cancelled):
    if cancelled():
        raise InterruptedError('标定已停止')


def distinct(items, distance, limit=None):
    kept = []
    for item in items:
        if all(face_distance(item, other) > distance for other in kept):
            kept.append(item)
            if limit is not None and len(kept) == limit:
                break
    return kept


def propose_slot(clouds, voxel, progress, cancelled, fixed_front=None, peer_audit=None, models=None):
    original = {}
    for side, points in clouds.items():
        if side=='front' and fixed_front is not None:
            original[side]=[[fixed_front] for _ in SEEDS]
            continue
        original[side] = []
        for seed in SEEDS:
            checkpoint(cancelled)
            options = hypotheses(points, voxel, seed)
            original[side].append([h for h in options if all(
                support_width(p.points, p.normal) >= .08 for p in h.planes)])
    anchor = shared_anchor(original['top'])
    if anchor is None:
        progress('顶雷达缺少稳定参考，使用覆盖合格的候选')
        if peer_audit is not None:
            pools={s:list(groups) for s,groups in original.items()}
            peer_audit.update(confirm_competitors(pools,original,fixed_front,models))
            return pools,False
        return original, False

    pools = {}
    for side, points in clouds.items():
        if side=='front' and fixed_front is not None:
            pools[side]=original[side]
            continue
        checks, _ = regions(points, clouds['top'], anchor)
        groups = []
        for seed, original_group in zip(SEEDS, original[side]):
            checkpoint(cancelled)
            axis_group = propose(points, voxel, seed, anchor, checks)
            group = []
            for h in original_group + axis_group:
                offsets = np.array([p.offset for p in h.planes])
                distances = np.min(abs(points @ h.normals.T + offsets), axis=1)
                support = float(np.maximum(0., 1 - (distances/.018)**2).mean())
                group.append(replace(h, score=support))
            groups.append(group)
        all_candidates = [h for group in groups for h in group]
        weighted = score_pool(all_candidates, [measure(h, anchor, checks) for h in all_candidates])
        scores = {id(h): row[0] for h, row in zip(all_candidates, weighted)}
        pools[side] = []
        for group in groups:
            ranked = sorted((scores[id(h)] for h in group if scores[id(h)] is not None),
                            key=lambda h: -h.score)
            pools[side].append(distinct(ranked, .20, limit=4))
    if peer_audit is not None:
        peer_audit.update(confirm_competitors(pools,original,fixed_front,models))
    return pools, True


def _front_key(req,fc,points):
    return (str(Path(req.bag).resolve()),np.asarray(req.bounds).tolist(),fc,
            points.shape,points.dtype.str,sha256(np.ascontiguousarray(points)).hexdigest())


def _prepare_slot(slot, req, fc, progress, cancelled, reference=None, preloaded_clouds=None):
    """单摆位点云累计、传感器本地系滤波与十种子提面；支持复用已累计点云（多尺度共识免重读 .db3）。"""
    checkpoint(cancelled)
    if preloaded_clouds is not None:
        clouds = preloaded_clouds
    else:
        try:
            clouds = accumulate(req, cancelled=cancelled)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            raise ValueError(with_action(f'{slot} / {Path(req.bag).name} 点云累计失败：{exc}',
                                         '核对这个摆位选中的 bag、三个雷达的话题和 /tf_static；若包内缺少有效消息，重录该摆位。')) from exc
    # Keep voxel phase and neighborhood geometry in each sensor's static frame.
    # Replaying with a corrected mount must not move the voxel grid and change
    # which raw returns survive the filter.
    frames = clouds.provenance['sensor_frames']
    mounts = sensor_mounts(static_edges(Bag(req.bag)), frames, req)
    points = {}
    for side in req.active_sides():
        current = mounts[side]
        native = current.inverse().apply(clouds.clouds[side])
        filtered_native = proc.filter_points(native, fc)
        points[side] = current.apply(filtered_native).astype(np.float32)
    progress(f'{slot} · 双路径十种子提面')
    fixed_front=None
    if reference is not None:
        key,fixed_front=reference[:2]
        if key!=_front_key(req,fc,clouds.clouds['front']):
            raise ValueError(f'{slot} 前雷达 ROI 点云或配置发生变化，请重新执行初始拟合')
        if len(reference)>5 and any(len(ids)<3 for ids in reference[5].values()):
            # Trihedron proposals would let an excluded third face steer the other two.
            return clouds,points,{s:[[] for _ in SEEDS] for s in points},False,None,{}
    audit={} if fixed_front is not None and os.environ.get('V04_FRONT_ONLY')!='1' else None
    models={}
    choices, scored = propose_slot(points, fc.voxel_size, progress, cancelled, fixed_front, audit, models)
    return clouds, points, choices, scored, audit, models


def _prepare_in_worker(slot, req, fc, reference=None, preloaded_clouds=None):
    return _prepare_slot(slot, req, fc, lambda _: None, _worker_stop.is_set, reference, preloaded_clouds)


def init_worker(stop):
    global _worker_stop
    _worker_stop = stop


def vote(obs, seeds):
    distances = np.array([[face_distance(a, b) for b in obs] for a in obs])
    counts = (distances <= 1).sum(axis=1)
    peak = int(counts.max())
    tied = np.flatnonzero(counts == peak)
    ranked = sorted(tied, key=lambda i: (distances[i, distances[i] <= 1].mean(), -obs[i].score, i))
    return distinct([obs[i] for i in ranked], 1), dict(
        strongest=peak, support_by_seed=dict(zip(seeds, map(int, counts))))


def prepare(previews, params, progress, cancelled, *, extrinsics=None, pool=None, on_votes=None, front_references=None, face_first=False, replay_weights=None, preloaded_clouds=None):
    fc = proc.FilterConfig(voxel_size=params['analysis_voxel'], neighbor_radius=params['filter_radius'],
                           min_neighbors=params['filter_min_neighbors'])
    initial, filtered, pools = {}, {}, []
    jobs, results, requests = {}, {}, {}
    peer_models={}
    log = dict(seeds=list(SEEDS), confirmed_seeds=[], seed_failures={}, votes=[], unscored_slots=[])
    if extrinsics is not None:
        if front_references is None:
            front_references={}
            progress('重建本次目标采集的初始前雷达参考面')
            prepare(previews,params,progress,cancelled,pool=pool,front_references=front_references,face_first=face_first)
        log['fixed_front_slots']=[v.slot for v in previews]
        if replay_weights is not None:
            from .v04_effective_replay import masked_references
            front_references=masked_references(front_references,replay_weights)
    for index, view in enumerate(previews, 1):
        checkpoint(cancelled)
        sides = ('front', 'left' if view.slot.startswith('FLT_') else 'right', 'top')
        progress(f'{index}/6 · {view.slot} · 准备累计和滤波')
        req = AccumulationRequest(str(view.bag), '', view.bounds, calibration_sides=sides)
        if extrinsics is not None:
            req = replace(req, extrinsics_source='yaml', extrinsics=str(extrinsics))
        requests[view.slot] = req
        if pool is not None:
            try:
                jobs[pool.submit(_prepare_in_worker, view.slot, req, fc,
                                 front_references[view.slot] if extrinsics is not None else None,
                                 preloaded_clouds.get(view.slot) if preloaded_clouds is not None else None)] = view.slot
            except (OSError, BrokenProcessPool):
                progress('并行工作进程不可用，剩余摆位将逐包处理')
                pool = None
    if jobs:
        progress('六包并行累计、滤波和十种子提面')
    while jobs:
        checkpoint(cancelled)
        done, _ = wait(jobs, timeout=.2, return_when=FIRST_COMPLETED)
        for job in done:
            slot = jobs.pop(job)
            try:
                results[slot] = job.result()
            except BrokenProcessPool:
                progress(f'{slot} 工作进程中断，将逐包重试')
                continue
            progress(f'{len(results)}/6 · {slot} 提面完成')
    # Preserve acquisition order for voting, tie breaking and reports.
    for view in previews:
        if view.slot not in results:
            progress(f'{view.slot} · 累计和滤波')
            results[view.slot] = _prepare_slot(view.slot, requests[view.slot], fc, progress, cancelled,
                                               front_references[view.slot] if extrinsics is not None else None,
                                               preloaded_clouds.get(view.slot) if preloaded_clouds is not None else None)
        initial[view.slot], filtered[view.slot], choices, scored, audit, models = results.pop(view.slot)
        if audit is not None:
            peer_models[view.slot]=models
            log.setdefault('peer_confirmation',{})[view.slot]=audit
        if not scored:
            log['unscored_slots'].append(view.slot)
            if pool is not None:
                progress(f'{view.slot} 顶雷达缺少稳定参考，使用覆盖合格的候选')
        pools.append(choices)

    seed_targets = {v.slot:{} for v in previews}
    def remember(slot,side,seeds,items):
        seed_targets[slot][side] = dict(zip(seeds,items))
        if on_votes is not None:
            on_votes(slot,side,seeds,items)
    if face_first and extrinsics is not None and any(
            any(len(ids)<3 for ids in front_references[v.slot][5].values()) for v in previews):
        # Keep independent full-slot proposals where all faces participated.
        # A partially observed placement uses only its eligible directions in finish().
        for v,choices in zip(previews,pools):
            for seed in SEEDS:
                group={s:items[seed] for s,items in choices.items()}
                if not all(group.values()):
                    continue
                try:
                    best=options_for_slot(group)[0]
                except ValueError:
                    continue
                for (s,items),idx in zip(group.items(),best.ids):
                    seed_targets[v.slot].setdefault(s,{})[seed]=items[idx]
        from .v04_face_selection import finish
        return finish(previews,requests,fc,initial,filtered,pools,[],seed_targets,front_references,
                      extrinsics,log,progress,cancelled,pool)
    try:
        shortlisted,picks = _rank_triples(previews,pools,peer_models,log,extrinsics,front_references,remember,
                                          progress,cancelled,filtered,initial,fc)
    except SelectionFailure as exc:
        if not face_first:
            raise
        log['triple_proposal_failure'] = str(exc)
        shortlisted,picks = [],[]
    if face_first:
        from .v04_face_selection import finish
        preferred = [{s:g[s][j] for s,j in zip(g,o.ids)} for g,o in zip(shortlisted,picks)]
        return finish(previews,requests,fc,initial,filtered,pools,preferred,seed_targets,front_references,
                      extrinsics,log,progress,cancelled,pool)
    observations = {}
    for view, group, pick in zip(previews, shortlisted, picks):
        planes = {}
        stats = {}
        for s, index in zip(group, pick.ids):
            target = group[s][index]
            if s=='front' and extrinsics is None and front_references is not None:
                front_references[view.slot]=(_front_key(requests[view.slot],fc,initial[view.slot].clouds[s]),target)
            faces = planes[s] = target.planes
            pts = filtered[view.slot][s]
            proc.count_raw_inliers(initial[view.slot].clouds[s], faces, nearest=target.nearest_assignment)
            entries = proc.compute_plane_metrics(pts, faces)
            annotate_faces(entries, faces, np.asarray(view.bounds), initial[view.slot].clouds[s],
                           fc.voxel_size, target.nearest_assignment)
            stats[s] = dict(summary=proc.summarize_plane_fit(s,entries), faces=entries, filtered_points=len(pts))
        pairs = {f'{a}-{b}':proc.compute_pair_metrics(planes[a],planes[b]) for a,b in combinations(planes,2)}
        observations[view.slot] = initial[view.slot], planes, stats, pairs
    return observations, log

def _rank_triples(previews,pools,peer_models,log,extrinsics,front_references,on_votes,
                  progress,cancelled,filtered,initial,fc):
    confirmed = []
    for seed in SEEDS:
        checkpoint(cancelled)
        progress(f'跨雷达、跨摆位确认 · {seed+1}/10')
        groups = [{s:items[seed] for s,items in group.items()} for group in pools]
        try:
            slot_options = []
            for view, group in zip(previews, groups):
                missing = [s for s, items in group.items() if not items]
                if missing:
                    raise ValueError(f'{view.slot} 的 {", ".join(missing)} 缺少覆盖合格的三面')
                try:
                    slot_options.append(options_for_slot(group))
                except ValueError as exc:
                    raise ValueError(f'{view.slot}：{exc}') from exc
            picks, _ = select_shared(slot_options)
        except ValueError as exc:
            log['seed_failures'][seed] = str(exc)
            continue
        confirmed.append([{s:g[s][i] for s,i in zip(g,o.ids)} for g,o in zip(groups,picks)])
        log['confirmed_seeds'].append(seed)
    if not confirmed:
        reason = '十个种子均未完成跨雷达确认。' + '；'.join(dict.fromkeys(log['seed_failures'].values()))
        log['recommended_action'] = selection_action(previews, pools, filtered, initial, fc, reason)
        raise SelectionFailure(with_action(reason, log['recommended_action']), log)

    shortlisted = []
    for i,view in enumerate(previews):
        group = {}
        for side in pools[i]:
            if extrinsics is not None and side=='front' and front_references[view.slot][1] is not None:
                group[side]=[front_references[view.slot][1]]
                continue
            items = [c[i][side] for c in confirmed]
            group[side], stats = vote(items, log['confirmed_seeds'])
            if view.slot in peer_models:
                # A rival can occur in another seed even if each seed yields only one mode.
                original=group[side]
                counts=stats['support_by_seed']
                rivals=[h for h,k in zip(items,log['confirmed_seeds']) if counts[k]>=stats['strongest']-1]
                modes=distinct(original+rivals,1)
                survivors,events=compare_group(modes,front_references[view.slot][1],peer_models[view.slot][side])
                live={id(h) for h in survivors}
                group[side]=[h for h in original if id(h) in live] or survivors
                log['peer_confirmation'][view.slot][side].extend(dict(stage='跨种子',**e) for e in events)
            if on_votes is not None:
                on_votes(view.slot, side, log['confirmed_seeds'], items)
            log['votes'].append(dict(slot=view.slot, sensor=side, **stats))
        shortlisted.append(group)
    try:
        picks, log['score'] = select_shared([options_for_slot(g) for g in shortlisted])
    except ValueError as exc:
        weakest = min(log['votes'], key=lambda v:v['strongest'])
        reason = f'投票后未能确认六包的三面组合。{exc}'
        slot = weakest['slot']
        log['recommended_action'] = selection_action(previews, pools, filtered, initial, fc, slot, weakest['sensor'])
        raise SelectionFailure(with_action(reason, log['recommended_action']), log) from exc
    return shortlisted,picks
