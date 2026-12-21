"""Operator diagnostics in the common front-LiDAR frame. Never used for grading."""
import numpy as np
from scipy.spatial import cKDTree
from dataclasses import replace
from .lidar_cube_processing import count_raw_inliers, voxel_downsample
from .v03_regions import shared_anchor

RADAR = {'front':'前', 'left':'左', 'right':'右', 'top':'顶'}
ACTION = '推荐动作'


def describe_faces(planes, bounds, voxel):
    """Name measured patches by their median support location, with ambiguous axes left unnamed."""
    labels = [''] * len(planes)
    if len(planes) == 3:
        centers = np.array([np.median(p.points, axis=0) for p in planes])
        order = np.argsort(centers[:, 0])
        if np.diff(centers[order[-2:], 0])[0] > voxel:
            labels[order[-1]] = '上面'
            left, right = sorted(order[:2], key=lambda i: centers[i, 1])
            if np.all(centers[right, 1:] - centers[left, 1:] > voxel):
                labels[left], labels[right] = '左面', '右面'
    details = []
    for i, p in enumerate(planes):
        lo, hi = np.quantile(p.points, [.05,.95], axis=0)
        margins = np.column_stack((lo-bounds[:,0],bounds[:,1]-hi))
        axis, end = np.unravel_index(margins.argmin(), margins.shape)
        edge = 'XYZ'[axis] + (' 下界',' 上界')[end] if margins[axis,end] <= voxel else ''
        details.append(dict(face_name=labels[i], roi_edge=edge))
    return details


def weak_count(count, counts):
    return count < 20 or count < .45 * np.median(counts)


def annotate_faces(entries, planes, bounds, raw, voxel, nearest):
    for entry, info in zip(entries,describe_faces(planes,bounds,voxel)):
        entry.update(info)
    counts = [f['inlier_count'] for f in entries]
    if counts and weak_count(min(counts),counts):
        sampled = voxel_downsample(raw,voxel)
        copies = [replace(p) for p in planes]
        count_raw_inliers(sampled,copies,nearest=nearest)
        for f,p in zip(entries,copies):
            f['voxel_inlier_count'] = p.raw_inlier_count


def face_action(slot, side, faces, index=None):
    prefix = f'{slot} · {RADAR[side]}雷达'
    if not faces:
        return prefix+'：先检查 ROI 是否完整包住靶标三面；若原始点云始终缺面，调整角度让该雷达看到面内部，重录这个摆位。'
    weakest = min(faces, key=lambda f:f['inlier_count'])
    f = next((f for f in faces if f['plane_index']==index),weakest)
    label = f.get('face_name') or '方位未确认'
    n = f['inlier_count']
    raw = f.get('raw_inlier_count')
    evidence = f"{prefix} P{f['plane_index']}（{label}），滤波前/后内点 {raw if raw is not None else '—'} / {n}。"
    if f.get('roi_edge'):
        return evidence+f"面内点靠近前雷达坐标 {f['roi_edge']}，先只向这一侧扩大或平移 ROI，保留完整靶面。"
    if max(f.get('span_m', [0])) > 1.2:
        return evidence+'面片跨度过大，检查支架、地面或墙面是否入框；向内收紧对应侧 ROI，保留靶面边缘。若收框后仍有孤立杂点，可小幅增加邻域最少点数，再检查弱面是否保留。'
    if weak_count(n,[x['inlier_count'] for x in faces]):
        sampled = f.get('voxel_inlier_count')
        if sampled and n < .5 * sampled:
            return evidence+f'体素降采样后还有 {sampled} 点，邻域滤波又去掉过半。先降低邻域最少点数，或适当增大邻域半径，再检查该面。'
        if sampled and raw and sampled < .5 * raw:
            return evidence+f'体素降采样后剩 {sampled} 点。先减小体素尺寸重跑；若原始回波集中在棱边，调整靶标朝向再重录该摆位。'
        return evidence+'该面支持点偏少。检查原始靶面覆盖；若原始覆盖完整，先减小降采样体素，仍有稀疏线被滤掉时再降低邻域最少点数。若原始回波只沿棱边，调整靶标朝向后重录这个摆位。'
    return evidence+'先核对三面是否同属一个靶角、ROI 是否含支架；看见背景面时收紧 ROI。若面内点只铺在一条线上，改变靶标朝向后重录这个摆位。'


def selection_action(views, pools, filtered, clouds, fc, reason, focus_sensor=None):
    # Prioritize named failing slots, then sensors with few seeds yielding valid triples.
    choices = []
    for view, group in zip(views, pools):
        for side, seeds in group.items():
            if focus_sensor and side != focus_sensor:
                continue
            choices.append((view.slot not in reason, sum(bool(x) for x in seeds), view.slot, side, group))
    _, votes, slot, side, group = min(choices, key=lambda x:x[:4])
    if not focus_sensor and votes == 10:
        named = '、'.join(v.slot for v in views if v.slot in reason)
        return (named or '六个摆位')+'均有三面候选，但对应关系未确认。先核对摆位标签、初始外参和各 ROI 中的靶角；目前无法指定某个面缺点或某个包必须重录。'
    raw, pts = clouds[slot].clouds[side], filtered[slot][side]
    prefix = f'优先检查 {slot} · {RADAR[side]}雷达（{votes}/10 个种子找到候选三面，ROI {len(raw)} 点，滤波后 {len(pts)} 点）。'
    if not len(raw):
        if not clouds[slot].stats[side]['used_frames']:
            return prefix+'没有可用帧，先核对该雷达话题能收到点云及其坐标系，再重录这个摆位。'
        return prefix+'先核对该雷达话题有有效点，再移动或扩大 ROI 包住靶标；若原包缺回波，重录该摆位。'
    if len(pts) < 20:
        sampled = voxel_downsample(raw, fc.voxel_size)
        if len(raw) < 20:
            return prefix+'原始 ROI 点太少。先移动或扩大 ROI 对准靶标，仍缺回波就重录该摆位。'
        action = '减小体素尺寸' if len(sampled)<20 else '降低邻域最少点数，或适当增大滤波邻域半径'
        return prefix+f'体素降采样后 {len(sampled)} 点。先{action}，再检查三面覆盖。'
    other = [s for s in group if s!=side]
    for ref in sorted(other,key=lambda s:-sum(bool(x) for x in group[s])):
        target = shared_anchor(group[ref])
        if target is None:
            continue
        # Proximity to finite observed patches; exclusive ownership in edge overlaps.
        # These are local comparison counts, not fitted inliers for the missing plane.
        trees = [cKDTree(p.points) for p in target.planes]
        def counts(points):
            d = np.column_stack([t.query(points)[0] for t in trees])
            return np.bincount(d.argmin(1)[d.min(1)<=.05],minlength=3)
        before, after = counts(raw), counts(pts)
        k = int(after.argmin())
        if np.median(after)<20 or after[k]>=.45*np.median(after):
            continue
        view = next(v for v in views if v.slot==slot)
        labels = describe_faces(target.planes,np.asarray(view.bounds),fc.voxel_size)
        name = labels[k]['face_name'] or f'{RADAR[ref]}雷达参考面 P{k+1}（方位未确认）'
        hint = f'以{RADAR[ref]}雷达为参考，{name}附近 5 cm 的点最少（滤波前/后 {before[k]}/{after[k]}，仅作定位估计）。'
        if labels[k]['roi_edge']:
            return prefix+hint+'先沿前雷达坐标 '+labels[k]['roi_edge']+' 向外扩 ROI，检查该面。'
        return prefix+hint+'先核对外参投影与原始回波；若原始面完整，减小体素或降低邻域最少点数。若原始面被遮挡，调整迎面角并重录该摆位。'
    return prefix+'尚不能可靠定位缺少的物理面。检查三面是否完整入框；若含支架或墙面就收紧 ROI，若靶面被截断就向该侧扩大。原始点云仍缺面时重录该摆位。'


def with_action(reason, advice=None):
    if ACTION in reason:
        return reason
    if advice is None:
        if any(s in reason for s in ('话题','topic','frame','外参','YAML','基准')):
            advice = '核对所选包的点云话题、frame_id、/tf_static 和外参文件。若原包缺少必要消息，请重录该包。'
        elif any(s in reason for s in ('秩','步长','迭代','约束','求解')):
            advice = '核对六个包与摆位是否一一对应，以及各 ROI 是否只含一个完整靶角。优先重录三面覆盖差或与其他摆位过于相似的包。'
        elif any(s in reason for s in ('ROI','平面','匹配','三面','角点')):
            advice = '检查对应摆位的 ROI：靶面被截断时扩大，支架或背景入框时收紧。确认原始点云确实覆盖三个面。'
        else:
            advice = '按上方原因核对数据目录、配置和文件读写权限；保留完整错误文本以便排查。'
    return reason+'\n推荐动作：'+advice
