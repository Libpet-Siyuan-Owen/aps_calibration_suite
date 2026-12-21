"""V02 six-bag placement recognition and batch calibration."""
from dataclasses import dataclass
from datetime import datetime
from itertools import product, combinations
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
import json
import os
import re
import numpy as np
import yaml
from scipy.spatial import cKDTree
from .lidar_cube_core import (Bag, BASE, FRONT, KIT, MAPPING_SIDES, AccumulationRequest, Transform,
    static_edges, lookup, Timeline, stamp_ns, read_xyz, thin,
    find_chain, compose_chain)
from .lidar_cube_joint import Capture, correspondence, xyz_record
from .v03_solver import solve_oneface
from .v04_weights import measure_confirmed
from .lidar_cube_processing import FilterConfig
from .v03_selection import prepare, init_worker
from .v03_weighted_replay import describe as describe_weighted_replay
from .v03_guidance import face_action, with_action
from .v02_parameters import ViewerSettings
from .v02_parameters import PARAMS
from .v02_scene import Scene, pack_edges, transform_key

SLOTS = tuple(f'{group}_{pose}' for group in ('FLT','FRT') for pose in ('F3d','0.3L','0.3R'))
ROI_FILE = 'V04_ROI.yaml'
MACHINE_FILE = 'V04_machine.yaml'


def sides_for(slot):
    return ('front', 'left' if slot.startswith('FLT_') else 'right', 'top')


RADAR_KEYWORD = re.compile(r'front|left|right|top', re.IGNORECASE)
PLACEMENT = {'F': 'F3d', 'L': '0.3L', 'R': '0.3R'}


def slot_from_name(name):
    radars = {radar.lower() for radar in RADAR_KEYWORD.findall(name)}
    if radars == {'front', 'left', 'top'}:
        group = 'FLT'
    elif radars == {'front', 'right', 'top'}:
        group = 'FRT'
    else:
        return None

    # Exclude radar names themselves (e.g. FRONT) and uppercase words like FLT.
    remaining = RADAR_KEYWORD.sub(' ', name)
    directions = set(re.findall(r'[A-Z]+', remaining)).intersection(PLACEMENT)
    if len(directions) != 1:
        return None
    return f'{group}_{PLACEMENT[directions.pop()]}'


def discover(root):
    found = {slot: [] for slot in SLOTS}
    for bag in sorted(root.iterdir()):
        if bag.is_dir() and next(bag.glob('*.db3'), None):
            slot = slot_from_name(bag.name)
            if slot:
                found[slot].append(bag)
    return found


def box(points):
    return np.stack((points.min(0), points.max(0)), axis=1)


def corners(bounds):
    return np.array(list(product(*bounds)))


def valid_bounds(value):
    value = np.asarray(value, float)
    if value.shape != (3,2) or not np.isfinite(value).all() or (value[:,0]>=value[:,1]).any():
        raise ValueError('ROI 每个方向需要有效的最小值和最大值')
    return value


def write_yaml(path, data):
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        yaml.safe_dump(data,stream,allow_unicode=True,sort_keys=False)
    Path(stream.name).replace(path)


def preview_pose(bag, edges, timestamps):
    dynamic = {}
    if '/tf' in bag.topics:
        from rclpy.serialization import deserialize_message
        from tf2_msgs.msg import TFMessage

        for raw in bag.records('/tf'):
            for tf in deserialize_message(raw,TFMessage).transforms:
                t = Transform.from_ros(tf.transform)
                dynamic.setdefault((tf.header.frame_id,tf.child_frame_id),{})[stamp_ns(tf.header.stamp)] = t
    edges = dict(edges)
    for key,data in dynamic.items():
        if len(data)>1:
            edges[key]=Timeline([[ts,*v.translation,*v.rotation.as_quat()] for ts,v in data.items()])
    chain=find_chain(edges,'map',FRONT)
    for ts in timestamps:
        pose=compose_chain(edges,chain,ts)
        if pose is not None:
            return pose
    raise ValueError('预览帧没有对应的 map 变换')


def locate(points, faces):
    # Translation-only search: the support fixes the orientation. Score all three faces separately.
    if len(points)<24:
        return None
    tree=cKDTree(points); ref=faces.reshape(-1,3); origin=ref.mean(0)
    seeds=np.unique(np.round((points-origin)/.09).astype(int),axis=0)*.09
    seeds=np.vstack(([0.,0.,0.],seeds)); rough=ref[::8]; scores=[]
    for start in range(0,len(seeds),180):
        batch=seeds[start:start+180]; dist=tree.query(rough[None,:,:]+batch[:,None,:])[0]
        scores.extend(np.mean(np.minimum(dist,.14),axis=1))
    candidates=[]
    for idx in np.argsort(scores):
        delta=seeds[idx].copy()
        if any(np.linalg.norm(delta-prev)<.09 for _,prev in candidates):continue
        for _ in range(16):
            dist,near=tree.query(ref+delta);mask=dist<.12
            if mask.sum()<20:break
            step=np.median(points[near[mask]]-(ref[mask]+delta),axis=0);delta+=step
            if np.linalg.norm(step)<.001:break
        dist=tree.query(ref+delta)[0].reshape(3,-1)
        score=float(np.max(np.mean(np.minimum(dist,.15),axis=1)))
        candidates.append((score,delta))
        if len(candidates)==12:break
    candidates.sort(key=lambda row:row[0]);best,shift=candidates[0]
    if best>.045 or any(q<best+.008 and np.linalg.norm(v-shift)>.16 for q,v in candidates[1:]):return None
    return shift


@dataclass
class Preview:
    bag: Path
    slot: str
    pose: Transform  # display <- front
    points: np.ndarray
    search: np.ndarray
    bounds: np.ndarray  # evaluation uses front-aligned ROI
    manual: bool
    note: str


def preview_all(items, use_map=True, max_workers=6):
    """Parallel preview for a list of (path, slot) pairs, preserving input order."""
    items = list(items)
    if len(items) <= 1:
        return [preview(path, slot, use_map=use_map) for path, slot in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        futs = [ex.submit(preview, path, slot, use_map) for path, slot in items]
        return [f.result() for f in futs]


def _measure_slot_weights(p, sides, planes, stats, old, clouds):
    """Measure per-face uncertainties for all 3 sensors of a single placement."""
    results = {}
    for s in sides:
        results[s] = measure_confirmed(p, s, planes[s], stats[s], old, clouds)
    return results


def preview(path,slot,use_map=True):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    bag=Bag(path);edges=static_edges(bag); topics=bag.lidar_topics()
    issues = [f'缺少{RADAR_NAMES[side]}雷达点云话题' for side in sides_for(slot) if side not in topics]
    points = []
    timestamps = []
    frame_count = 0
    if 'front' in topics:
        for raw in bag.records(topics['front']):
            frame_count += 1
            msg = deserialize_message(raw, PointCloud2)
            if msg.header.frame_id != FRONT:
                issues.append(f'前雷达 frame 应为 {FRONT}，实际为 {msg.header.frame_id}')
                break
            xyz = read_xyz(msg)
            if len(xyz):
                points.append(xyz)
                timestamps.append(stamp_ns(msg.header.stamp))
                if len(points) == 8:
                    break
        else:
            if not points:
                issues.append(f'前雷达有 {frame_count} 帧，但无有效 XYZ 点' if frame_count else '前雷达话题未录到消息')
    if issues:
        raise ValueError('；'.join(issues))

    base = lookup(edges, BASE, FRONT)
    world=True
    try:pose=preview_pose(bag,edges,timestamps)
    except ValueError:pose=base;world=False
    maps=sorted(bag.directory.glob('map[0-9]*/front_map.npy'),reverse=True) if use_map else []
    pts=np.load(maps[0],allow_pickle=False,mmap_mode='r') if maps else thin(np.concatenate(points),.015)
    with np.load(Path(__file__).with_name('aps_templates.npz')) as template:
        bound=box(base.inverse().apply(template[slot+'_box']));faces=base.inverse().apply(template[slot+'_faces'].reshape(-1,3)).reshape(3,-1,3)
    search=box(pose.apply(corners(bound)))+np.array([.8,.8,.5])[:,None]*[-1,1]
    pts=pose.apply(pts); keep=np.all((pts>=search[:,0]-.3)&(pts<=search[:,1]+.3),axis=1);pts=pts[keep]
    inside=pts[np.all((pts>=search[:,0])&(pts<=search[:,1]),axis=1)]
    delta=locate(pose.inverse().apply(inside),faces) if world else None
    if delta is not None:
        # Include returns from the side and top sensors near the template boundaries.
        bound = bound + delta[:,None] + np.array([-.025,.025])
    manual=delta is None;note=('地图坐标缺失，按设备坐标人工确认' if not world else '请人工确认模板框' if manual else '已定位')
    saved=bag.directory/ROI_FILE
    if not saved.is_file():saved=bag.directory/'V03_ROI.yaml'
    if not saved.is_file():saved=bag.directory/'V02_ROI.yaml'
    if saved.is_file():
        try:
            state = yaml.safe_load(saved.read_text())
            if not isinstance(state, dict):
                raise ValueError('ROI 配置为空或格式错误')
            if state['slot'] == slot and state['bag'] == bag.directory.name:
                bound = valid_bounds(state['bounds'])
                manual = False
                note = '已恢复 ROI' if world else '已恢复 ROI · 设备坐标'
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            manual = True
            note = '已保存的 ROI 无法读取，请重新确认范围'
    return Preview(bag.directory,slot,pose,pts,search,bound,manual,note)


RADAR_NAMES = {'front': '前', 'left': '左', 'right': '右', 'top': '顶'}


def initial_selection_rows(stats, pairs):
    """Describe the constraints entering the solve, also for saved face-vote reports."""
    stats, pairs = dict(stats), dict(pairs)
    for side,sensor in stats.items():
        axes = sensor.get('axis_ids')
        if axes is None or 'face_votes' not in sensor or len(axes)==3:
            continue
        fit = dict(sensor['summary'])
        fit.update(quality='PARTIAL' if axes else 'SKIP',
                   max_plane_rms_m=max((f['rms_m'] for f in sensor['faces']),default=None))
        stats[side] = dict(sensor,summary=fit)
    for key,m in pairs.items():
        a,b = (stats[s] for s in key.split('-'))
        if (not all('face_votes' in s and 'axis_ids' in s for s in (a,b)) or
                min(len(a['axis_ids']),len(b['axis_ids']))==3 or m.get('matches')):
            continue
        common = sorted(set(a['axis_ids']) & set(b['axis_ids']))
        pairs[key] = dict(m,quality='PARTIAL' if common else 'SKIP',initial_common_axes=common,
                          reason=f'初始共有 {len(common)} 个有效面，三面交点不适用')
    return stats,pairs


def log_bag_result(log, slot, stage, stats, pairs):
    for side, sensor in stats.items():
        summary = sensor['summary']
        pre_angle = summary.get('pre_ortho_right_angle_deviation_deg')
        angle = pre_angle if pre_angle is not None else summary['max_right_angle_deviation_deg']
        rms = summary['max_plane_rms_m']
        details = []
        if angle is not None:
            label = '正交前直角偏差' if pre_angle is not None else '最大直角偏差'
            details.append(f'{label} {angle:.2f}°')
        if rms is not None:
            details.append(f'最大单面 RMS {1000*rms:.1f} mm')
        # The plane fit table remains compact; keep repeatability evidence in
        # the running report so an operator can distinguish a low-RMS plane
        # from a plane that is unstable across the ten RANSAC seeds.
        votes = [v for v in sensor.get('face_votes', []) if v.get('confirmed')]
        nstd = [v.get('seed_normal_std_deg') for v in votes
                if v.get('seed_normal_std_deg') is not None]
        dstd = [v.get('seed_offset_std_mm') for v in votes
                if v.get('seed_offset_std_mm') is not None]
        np95 = [v.get('seed_normal_p95_deg') for v in votes
                if v.get('seed_normal_p95_deg') is not None]
        dp95 = [v.get('seed_offset_p95_mm') for v in votes
                if v.get('seed_offset_p95_mm') is not None]
        if nstd or dstd:
            details.append('种子重复性法向σ '+
                           (f'{max(nstd):.2f}°' if nstd else '—')+
                           '，偏移σ '+
                           (f'{max(dstd):.2f} mm' if dstd else '—'))
            sensor['stability'] = dict(confirmed_faces=len(votes),
                                       seed_normal_std_max_deg=max(nstd) if nstd else None,
                                       seed_offset_std_max_mm=max(dstd) if dstd else None,
                                       seed_normal_p95_max_deg=max(np95) if np95 else None,
                                       seed_offset_p95_max_mm=max(dp95) if dp95 else None)
        if summary.get('reason'):
            details.append(summary['reason'])
        log(f"{slot} · {stage} · {RADAR_NAMES[side]}雷达 · 滤波后 {sensor['filtered_points']} 点，"
            f"拟合 {summary['plane_count']} 面，{summary['quality']}　" + '，'.join(details))
    for pair, metric in pairs.items():
        name = '–'.join(RADAR_NAMES[k] for k in pair.split('-'))
        corner, normal = metric.get('corner_distance_m'), metric.get('normal_error_deg')
        details = (f'交点距离 {corner*100:.2f} cm，平均法向夹角 {normal:.2f}°'
                   if corner is not None and normal is not None else metric.get('reason') or '配对不完整')
        reason = metric.get('reason') or metric.get('failure_detail')
        if reason and reason not in details:
            details += '。' + reason
        if 'solve_weighted' in metric:
            details += '。' + describe_weighted_replay(metric['solve_weighted'])
        log(f"{slot} · {stage} · {name} {metric['quality']}　{details}")


def placement_workers(count):
    import os
    available = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    workers = min(count, max(1, available - 1))
    # Reserve space for the viewer, accumulated clouds and completed candidates.
    try:
        memory = next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        free_mib = int(memory.split()[1]) // 1024
        workers = min(workers, max(1, (free_mib - 768) // 512))
    except (OSError, ValueError, StopIteration):
        pass
    return workers


def calibrate(previews,params,parent,progress,cancelled,log=None,on_result=None, *, parallel=False):
    # The GUI entry point is spawn-safe; library callers may opt in from a guarded main.
    if ((os.environ.get('V05_CHANNEL_BIAS_YAML') or os.environ.get('V05_MOD4_DESAWTOOTH') == '1')
            and not os.environ.get('V05_CORRECTED_BAG_DIR')):
        os.environ['V05_CORRECTED_BAG_DIR'] = str(Path(parent).resolve() / 'corrected_bags')
    if parallel:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        workers = placement_workers(len(previews))
        if workers > 1:
            ctx = multiprocessing.get_context('spawn')
            try:
                stop = ctx.Event()
                executor = ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker, initargs=(stop,))
            except OSError:
                progress('系统无法创建并行工作进程，使用逐包标定')
            else:
                try:
                    return _calibrate(previews,params,parent,progress,cancelled,log,on_result,executor)
                finally:
                    stop.set()
                    executor.shutdown(wait=True, cancel_futures=True)
    return _calibrate(previews,params,parent,progress,cancelled,log,on_result,None)


def _calibrate(previews,params,parent,progress,cancelled,log,on_result,pool):
    if ((os.environ.get('V05_CHANNEL_BIAS_YAML') or os.environ.get('V05_MOD4_DESAWTOOTH') == '1')
            and not os.environ.get('V05_CORRECTED_BAG_DIR')):
        os.environ['V05_CORRECTED_BAG_DIR'] = str(Path(parent).resolve() / 'corrected_bags')
    params = {**PARAMS, **params}
    if log is None:
        log = progress
    scenes = {}
    sources = {}
    changes = {}
    caps=[]; frames={};baseline={};initial=[]
    if [p.slot for p in previews]!=list(SLOTS) or len({p.bag for p in previews})!=6:raise ValueError('需要六个不同摆位的数据包')
    front_references={}
    observations,vote_record=prepare(previews,params,progress,cancelled,pool=pool,
                                     front_references=front_references,face_first=True)
    snapshots={};face_votes_log=[];excluded=[];original_sum=raw_sum=0.

    weakest=min(vote_record['votes'],key=lambda v:v['strongest'])
    vote_note=f"最弱观测 {weakest['slot']} {RADAR_NAMES[weakest['sensor']]} {weakest['strongest']}/10 票"
    progress(vote_note)
    if on_result:on_result('vote',vote_note)
    initial_clouds={}; initial_sensors={}; slot_records=[]
    weight_jobs={}
    for p in previews:
        progress(p.slot+' · 初始提面'); sides=sides_for(p.slot)
        try:
            req=AccumulationRequest(str(p.bag),'',valid_bounds(p.bounds),calibration_sides=sides)
            settings=ViewerSettings(req, **params);settings.validate()
            clouds,planes,stats,pairs=observations.pop(p.slot)
            if os.environ.get('V05_ADVANCED_FILTER') == 'mad_mls':
                from .v05_advanced_filter import refine_plane
                from .lidar_cube_processing import compute_plane_metrics, summarize_plane_fit, compute_pair_metrics
                for side in sides:
                    planes[side] = [refine_plane(face) for face in planes[side]]
                    stats[side]['faces'] = compute_plane_metrics(clouds.clouds[side], planes[side])
                    stats[side]['summary'] = summarize_plane_fit(side, stats[side]['faces'])
                pairs = {f'{a}-{b}': compute_pair_metrics(planes[a], planes[b]) for a,b in combinations(planes,2)}
            stats,pairs=initial_selection_rows(stats,pairs)
            counts = '，'.join(f"{RADAR_NAMES[side]} {x['used_frames']} 帧/{x['roi_points']} 点"
                              for side, x in clouds.stats.items())
            log(f'{p.slot} · ROI 累计完成　{counts}')
            log_bag_result(log, p.slot, '初始匹配', stats, pairs)
            if on_result:
                on_result('bag', (p.slot, '初始', stats, pairs))
            fr=clouds.provenance['sensor_frames'];edges=static_edges(Bag(p.bag));old={s:lookup(edges,KIT,fr[s]) for s in sides}
            for s in sides:
                if s in baseline:
                    diff=baseline[s].inverse()@old[s]
                    if frames[s]!=fr[s] or np.linalg.norm(diff.translation)>1e-6 or diff.rotation.magnitude()>1e-6:raise ValueError(f'{s} 安装基准不一致')
                frames[s],baseline[s]=fr[s],old[s]
            scenes[p.slot] = Scene.capture(clouds, planes)
            sources[p.slot] = dict(frames=fr, edges=pack_edges(edges),
                faces={'initial':scenes[p.slot].metadata['faces']},
                initial=transform_key({s: old['front'].inverse() @ old[s] for s in sides}),
                channel_bias={
                    'yaml': clouds.provenance.get('channel_bias_yaml'),
                    'applied': bool(clouds.provenance.get('channel_bias_applied')),
                    'corrected_bag': clouds.provenance.get('corrected_bag'),
                })
            _,_,axes,center,*_ = front_references[p.slot]
            if axes is None:
                axes,center=np.eye(3),np.zeros(3)  # Empty placement has no residuals.
            metadata = dict(front_normals=axes.tolist(),board_seed=(axes,center))
            snap=dict(front_normals=metadata['front_normals'],by_sensor={},faces={},axis_order=True)
            snap['plane_models'] = {s: [dict(normal=f.normal.tolist(), offset=float(f.offset),
                                             threshold=float(f.distance_threshold or params.get('plane_threshold', .02)))
                                      for f in planes[s]] for s in sides}
            metadata['corner_plane_models'] = snap['plane_models']
            patches=[]
            for s in sides:
                by_axis=dict(zip(stats[s]['axis_ids'],planes[s]))
                patches.append([by_axis[k].points if k in by_axis else np.empty((0,3)) for k in range(3)])
            if pool is not None:
                weight_jobs[p.slot] = pool.submit(_measure_slot_weights, p, sides, planes, stats, old, clouds)
            initial_clouds[p.slot] = clouds
            initial_sensors[p.slot] = stats
            slot_records.append((p, sides, planes, stats, old, snap, fr, patches, metadata, pairs, settings))
        except Exception as exc:raise ValueError(f'{p.slot} / {p.bag.name}：{exc}') from exc

    if weight_jobs:
        progress('六包并行测量已确认面的不确定度')
    for p, sides, planes, stats, old, snap, fr, patches, metadata, pairs, settings in slot_records:
        if cancelled():raise InterruptedError('逐面标定已停止')
        try:
            measured = weight_jobs[p.slot].result() if p.slot in weight_jobs else _measure_slot_weights(
                p, sides, planes, stats, old, initial_clouds[p.slot])
            for s in sides:
                w,details,vi,bad,old_sum,new_sum = measured[s]
                snap['by_sensor'][s]=w;snap['faces'][s]=details
                face_votes_log.extend(vi);excluded.extend(bad);original_sum+=old_sum;raw_sum+=new_sum
            snapshots[p.slot]=snap
            caps.append(Capture(p.bag,None,'',settings,sides,fr,old,patches,metadata))
            initial.append(dict(slot=p.slot,sensors=stats,pairs=pairs,frames=initial_clouds[p.slot].stats))
        except Exception as exc:raise ValueError(f'{p.slot} / {p.bag.name}：{exc}') from exc
    scale=original_sum/raw_sum if raw_sum else 0.
    for snap in snapshots.values():
        for s,w in snap['by_sensor'].items():
            for i in range(len(w)):
                w[i]*=scale
                snap['faces'][s][i]['weight']=w[i]
    identity=dict(used_faces=54-len(excluded),rejected=excluded,scale=scale,sigma0_mm=10,vote_rule='identity_only',weight_rule='scale / (1 + (u_mm / 10)^2)')
    if on_result:on_result('vote',f"有效面 {identity['used_faces']}/54 · "+vote_note)
    progress('六包四雷达自由三面联合拟合')
    checked_scenes = {}
    def remember(index, clouds, planes):
        checked_scenes[previews[index].slot] = Scene.capture(clouds, planes)
    try:
        poses, checked_rows, solver = solve_oneface(
            caps, MAPPING_SIDES, previews, params, progress, cancelled, remember, pool, snapshots, front_references,
            initial_clouds=initial_clouds, initial_sensors=initial_sensors)
        initial_clouds.clear()
        if on_result:on_result('method',solver['selected'])
    except (ValueError, np.linalg.LinAlgError) as exc:
        slot, side = weakest['slot'], weakest['sensor']
        faces = next(row['sensors'][side]['faces'] for row in initial if row['slot']==slot)
        advice = (f"先核对六包的摆位和三面对应。初始选面最低支持为 {weakest['strongest']}/10 票，"
                  + face_action(slot,side,faces))
        raise ValueError(with_action(f'六包四雷达联合拟合失败。{exc}',advice)) from exc
    front=baseline['front']; mounts={}
    if poses is not None:log('六包联合求解完成，前雷达锁定')
    if checked_rows:
        from .v04_front_metrics import summarize
        solver['front_reference']=summarize(checked_rows,initial)
        for side,stats in solver['front_reference']['by_sensor'].items():
            log(f"前–{RADAR_NAMES[side]}角点覆盖 {stats['measured']}/{stats['possible']} · "+
                (f"平均 {stats['corner_cm']:.2f} cm / {stats['normal_deg']:.2f}°" if stats['measured'] else '角点未验证'))
        from .v03_weighted_replay import corner_summary
        weighted_summary = corner_summary(checked_rows)
        if weighted_summary['measured']:
            log(f"同权重角点复验 · 可比 {weighted_summary['measured']}/{weighted_summary['expected']} 对 · "
                f"欧氏均值 {weighted_summary['raw_on_common_cm']:.2f} cm · "
                f"派生方向加权均值 {weighted_summary['derived_corner_cm']:.2f} cm")
    for side,correction in zip(MAPPING_SIDES,poses if poses is not None else ()):
        new=baseline[side] if side=='front' else front@correction@front.inverse()@baseline[side]
        mounts[frames[side]]=xyz_record(new)
        old = baseline[side]
        displacement_cm = 100 * np.linalg.norm(new.translation-old.translation)
        angle_deg = np.rad2deg((old.rotation.inv()*new.rotation).magnitude())
        changes[side] = [(100*(new.translation-old.translation)).tolist(), float(angle_deg)]
        if on_result:
            on_result('mount', (side, 100*(new.translation-old.translation), angle_deg))
        log(f'{RADAR_NAMES[side]}雷达 · 相对 /tf_static 安装修正 {displacement_cm:.2f} cm，{angle_deg:.2f}°')
    with TemporaryDirectory(dir=parent,prefix='.v02_') as tmp:
        stage=Path(tmp)/'result';stage.mkdir();candidate=stage/'candidate.yaml';rows=[];failures=[]
        if mounts:write_yaml(candidate,{KIT:mounts})
        for p in previews:
            scenes[p.slot].save(stage/'clouds_3d'/p.slot/'initial.npz')
        if len(checked_rows) != len(previews):
            reason = solver.get('reason', '六包自适应复验记录不完整')
            failures.append(reason)
            if on_result:
                on_result('issue', reason)
        for p,row in zip(previews,checked_rows):
            try:
                folder = stage/'clouds_3d'/p.slot
                scene = checked_scenes[p.slot]
                scene.save(folder/'joint.npz')
                sources[p.slot]['faces']['joint'] = scene.metadata['faces']
                from scipy.spatial.transform import Rotation
                mounts_used = {s: Transform(Rotation.from_quat(t['quaternion_xyzw']), np.array(t['translation']))
                               for s,t in scene.metadata['mounts'].items()}
                sources[p.slot]['joint'] = transform_key(mounts_used)
            except Exception as exc:
                raise RuntimeError(f'{p.slot} / {p.bag.name} 复验失败：{exc}') from exc
            rows.append(row)
            log_bag_result(log, p.slot, '最终复验', row['sensors'], row['pairs'])
            if on_result:
                on_result('bag', (p.slot, '复验', row['sensors'], row['pairs']))
            failures.extend(f'{p.slot} · {reason}' for reason in row['summary']['replay_problems'])
        inputs=[dict(slot=p.slot,bag=p.bag.name,bounds=p.bounds.tolist()) for p in previews]
        channel_bias = {
            'yaml': os.environ.get('V05_CHANNEL_BIAS_YAML') or None,
            'corrected_bag_dir': os.environ.get('V05_CORRECTED_BAG_DIR') or None,
            'enabled': bool(os.environ.get('V05_CHANNEL_BIAS_YAML')),
        }
        write_yaml(stage/'batch_config.yaml',dict(
            params=params, cases=inputs, channel_bias=channel_bias))
        if not solver['accepted'] and not failures:
            failures.append(solver['reason'])
            if on_result:on_result('issue',solver['reason'])
        for name,value in [('identity',identity),('weights',snapshots),('face_votes',face_votes_log)]:
            (stage/(name+'.json')).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False))
        (stage/'validation.json').write_text(json.dumps(dict(
            version='V05', accepted=solver['accepted'] and not failures,
            method='v04_oneface', cross_validation='待同机独立采集验收',
            identity=identity, validation_method='adaptive_ten_seed',
            selection=vote_record, cases=inputs, params=params, solver=solver,
            initial=initial, validation=rows, failures=failures,
            scene_sources=sources, mount_changes=changes, channel_bias=channel_bias),
            ensure_ascii=False, indent=2, allow_nan=False));
        if solver['accepted'] and not failures:candidate.rename(stage/'suggested_extrinsics.yaml')
        out=parent/('FLRT_V05_result_report_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));stage.rename(out)
    return out,failures
