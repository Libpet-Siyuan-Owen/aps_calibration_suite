"""Portable per-report ROI clouds and their measured plane footprints."""
import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from .lidar_cube_core import (AccumulationRequest, Bag, Transform, accumulate,
                             load_calibration, sensor_mounts, static_edges)
from .v02_parameters import PARAMS
from .lidar_cube_joint import aggregate, evaluate_request
from .v02_parameters import ViewerSettings
from .v04_front_metrics import summarize


EXTERNAL_EVALUATION_VERSION = 'V05_EXTERNAL_EVAL_V2'


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default)
        temporary = Path(stream.name)
    temporary.replace(path)


def _unpack_edges(rows):
    return {(parent, child): Transform(Rotation.from_quat(quaternion), np.asarray(translation, dtype=float))
            for parent, child, translation, quaternion in rows}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def hull(plane):
    n = np.asarray(plane.normal)
    points = np.asarray(plane.points)
    # Parameters are already represented in the common front frame.
    projected = points - (points @ n + plane.offset)[:, None] * n / (n @ n)
    axis = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(n, axis)
    try:
        boundary = ConvexHull(np.column_stack((projected @ u, projected @ np.cross(n, u))))
        vertices = projected[boundary.vertices].tolist()
    except QhullError:
        vertices = []
    return dict(normal=n.tolist(), offset=float(plane.offset), count=len(points), vertices=vertices)


@dataclass
class Scene:
    points: dict
    metadata: dict

    @classmethod
    def capture(cls, clouds, planes):
        fields = clouds.provenance
        return cls(clouds.clouds, dict(frame=clouds.frame, frames=fields['sensor_frames'],
                   bounds=clouds.request.bounds.tolist(), mounts=fields['front_from_sensor'],
                   faces={s: [hull(p) for p in group] for s, group in planes.items()}))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
        try:
            fields = dict(metadata=json.dumps(self.metadata), **self.points)
            with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for name, array in fields.items():
                    with archive.open(f'{name}.npy', 'w', force_zip64=True) as file:
                        np.lib.format.write_array(file, np.asanyarray(array))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def read(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['metadata']))
            return cls({s: data[s] for s in meta['frames']}, meta)


def pack_edges(edges):
    return [[p, c, t.translation.tolist(), t.rotation.as_quat().tolist()] for (p, c), t in edges.items()]


def transform_key(mounts):
    values = []
    for side, mount in sorted(mounts.items()):
        vector = np.r_[mount.translation, mount.rotation.as_matrix().ravel()].round(11)
        values.append([side, np.where(vector == 0, 0., vector).tolist()])
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def successful_scene_row(slot, sides, row):
    pairs = row.get('pairs', {})
    expected_keys = {f'{sides[i]}-{sides[j]}' for i,j in ((0,1),(0,2),(1,2))}
    if row.get('slot',slot)!=slot or set(pairs)!=expected_keys:
        return False
    summary = row['summary']
    if summary.get('corner_reference')=='front':
        pairs={k:m for k,m in pairs.items() if k.startswith('front-')}
    if 'expected_corners' in summary:
        if (summary.get('replay_problems')!=[] or summary.get('expected_faces') is None or
                summary.get('measured_faces')!=summary['expected_faces']):
            return False
        for pair in pairs.values():
            count = pair.get('expected_faces')
            if count not in (0,1,2,3) or pair.get('matched_planes')!=count:
                return False
            if pair.get('quality') not in (('PASS','WARNING') if count else ('SKIP',)):
                return False
            if count==3 and not pair.get('solve_weighted',{}).get('available'):
                return False
        corners = sum(p['expected_faces']==3 for p in pairs.values())
        return summary.get('valid')==summary['expected_corners']==corners
    return summary.get('valid')==3 and all(
        p.get('quality') in ('PASS','WARNING') and p.get('matched_planes')==3 for p in pairs.values())


class SceneReport:
    def __init__(self, directory):
        from .v02_batch import SLOTS, sides_for, valid_bounds
        self.path = Path(directory).resolve()
        self.data = json.loads((self.path/'validation.json').read_text())
        self.final = self.path/'suggested_extrinsics.yaml'
        cases = self.data['cases']
        if (not self.final.is_file() or self.data.get('accepted') is False or self.data['failures'] or [c['slot'] for c in cases] != list(SLOTS)
                or len(self.data['validation']) != 6):
            raise ValueError('请选择已成功导出四雷达外参的六包结果目录')
        self.cases = {}
        for case, row in zip(cases, self.data['validation']):
            slot = case['slot']
            if (not case['bag'] or Path(case['bag']).name != case['bag'] or case['bag'] in ('.','..')
                    or not successful_scene_row(slot,sides_for(slot),row)):
                raise ValueError(f'{slot} 缺少完整的成功复验记录')
            self.cases[slot] = (case['bag'], valid_bounds(case['bounds']), sides_for(slot))

    def _source_info(self, slot, bag_path, sides):
        info = self.data.get('scene_sources', {}).get(slot)
        if info:
            return info
        # An old report has no transform snapshot. Restore it once from its bag.
        folder = self.path/'clouds_3d'/slot
        path = folder/'source.json'
        if path.is_file():
            return json.loads(path.read_text())
        if not bag_path.is_dir():
            raise FileNotFoundError(f'此旧报告需要原始包 {bag_path} 来恢复外参')
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import PointCloud2

        bag = Bag(bag_path)
        edges = static_edges(bag)
        topics = bag.lidar_topics()
        frames = {s: deserialize_message(bag.first_or_last(topics[s])[1], PointCloud2).header.frame_id for s in sides}
        bounds = self.cases[slot][1]
        info = dict(frames=frames, edges=pack_edges(edges))
        for stage in ('initial', 'joint'):
            req = AccumulationRequest(str(bag_path), '', bounds, calibration_sides=sides,
                        **({'extrinsics_source':'yaml','extrinsics':str(self.final)} if stage == 'joint' else {}))
            info[stage] = transform_key(sensor_mounts(edges, frames, req))
        folder.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(mode='w', dir=folder, delete=False) as stream:
            json.dump(info, stream)
        Path(stream.name).replace(path)
        return info

    def external_evaluations(self):
        """Return saved external evaluations, newest first."""
        root = self.path / 'external_evaluations'
        if not root.is_dir():
            return []
        entries = []
        for path in sorted(root.glob('*/evaluation.json'), reverse=True):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                if data.get('version') != EXTERNAL_EVALUATION_VERSION:
                    continue
                yaml_name = data.get('evaluation_yaml', 'extrinsics.yaml')
                yaml_path = path.parent / yaml_name
                if not yaml_path.is_file():
                    continue
                data['_directory'] = str(path.parent)
                data['_yaml_path'] = str(yaml_path)
                data['_label'] = data.get('source', {}).get('file_name') or yaml_path.name
                entries.append(data)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return entries

    def _external_cache_key(self, source, digest, stat):
        cases = []
        for slot, (name, bounds, sides) in self.cases.items():
            cases.append(dict(slot=slot, bag=name, bounds=np.asarray(bounds).tolist(), sides=list(sides)))
        identity = dict(version=EXTERNAL_EVALUATION_VERSION,
                        report=str(self.path),
                        source=str(Path(source).resolve()),
                        sha256=digest,
                        size=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        params=self.data.get('params', {}),
                        cases=cases)
        return hashlib.sha256(json.dumps(identity, sort_keys=True, default=_json_default).encode()).hexdigest()

    @staticmethod
    def _mount_changes(edges, frames, bounds, sides, extrinsics):
        baseline_request = AccumulationRequest('', '', np.asarray(bounds, dtype=float).copy(),
                                               calibration_sides=sides)
        external_request = AccumulationRequest('', '', np.asarray(bounds, dtype=float).copy(),
                                               extrinsics_source='yaml', extrinsics=str(extrinsics),
                                               calibration_sides=sides)
        baseline = sensor_mounts(edges, frames, baseline_request)
        updated = sensor_mounts(edges, frames, external_request)
        changes = {}
        for side in sides:
            delta = 100 * (updated[side].translation - baseline[side].translation)
            angle = float(np.rad2deg((baseline[side].rotation.inv() * updated[side].rotation).magnitude()))
            changes[side] = [delta.tolist(), angle]
        return changes

    def _resolve_bag_path(self, name):
        """解析摆位原始 bag 路径：优先报告父目录，若报告位于评估子目录则向上查找一级。"""
        for base in (self.path.parent, self.path.parent.parent):
            candidate = base / name
            if candidate.is_dir():
                return candidate
        return self.path.parent / name

    def evaluate_external(self, source, progress=None, cancelled=None):
        """使用用户指定的第三方外参 YAML 重放六包并持久化评价指标。"""
        from .v02_batch import SLOTS

        source = Path(source).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f'外参 YAML 不存在：{source}')
        digest = _sha256(source)
        stat = source.stat()
        cache_key = self._external_cache_key(source, digest, stat)
        for entry in self.external_evaluations():
            if entry.get('cache_key') == cache_key:
                return entry

        cancelled = cancelled or (lambda: False)
        progress = progress or (lambda _: None)
        root = self.path / 'external_evaluations'
        root.mkdir(parents=True, exist_ok=True)
        reuse_joint_rows = None
        final_path = getattr(self, 'final', None)
        if final_path is not None and final_path.is_file() and _sha256(final_path) == digest:
            load_calibration(source)
            reuse_joint_rows = {
                row['slot']: json.loads(json.dumps(row))
                for row in self.data['validation']
            }
        rows = []
        mount_changes = {}
        for slot in SLOTS:
            if cancelled():
                raise InterruptedError('外部外参评价已取消')
            if slot not in self.cases:
                continue
            name, bounds, sides = self.cases[slot]
            bag_path = self._resolve_bag_path(name)
            if not bag_path.is_dir():
                raise FileNotFoundError(f'{slot} 原始包不存在：{bag_path}')
            progress(f'{slot} · 外部外参评价')
            if reuse_joint_rows is not None:
                row = reuse_joint_rows[slot]
                row['input_extrinsics'] = source.name
                rows.append(row)
            else:
                request = AccumulationRequest(str(bag_path), '', np.asarray(bounds, dtype=float).copy(),
                                              extrinsics_source='yaml', extrinsics=str(source),
                                              calibration_sides=sides)
                settings = ViewerSettings(request, **{**PARAMS, **self.data['params']})
                settings.validate()
                clouds, _, sensors, pairs = evaluate_request(request, settings, progress, cancelled)
                rows.append(dict(slot=slot, sensors=sensors, pairs=pairs, frames=clouds.stats,
                                 summary=aggregate(pairs.values(), 3)))
            info = self._source_info(slot, bag_path, sides)
            mount_changes[slot] = self._mount_changes(
                _unpack_edges(info['edges']), info['frames'], bounds, sides, source)

        summary = summarize(rows, self.data['initial'])
        created = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        target = root / f'{created}_{digest[:8]}'
        with TemporaryDirectory(dir=root, prefix='.external_') as temporary:
            stage = Path(temporary)
            shutil.copyfile(source, stage / 'extrinsics.yaml')
            for row in rows:
                _write_json(stage / f"slot_{row['slot']}.json", row)
            result = dict(
                version=EXTERNAL_EVALUATION_VERSION,
                cache_key=cache_key,
                created_at=datetime.now().isoformat(timespec='seconds'),
                report_path=str(self.path),
                evaluation_yaml='extrinsics.yaml',
                source=dict(path=str(source), file_name=source.name, sha256=digest,
                            size=stat.st_size, mtime_ns=stat.st_mtime_ns),
                params=self.data.get('params', {}),
                cases=[dict(slot=slot, bag=name, bounds=np.asarray(bounds).tolist(), sides=list(sides))
                       for slot, (name, bounds, sides) in self.cases.items()],
                rows=rows,
                summary=summary,
                mount_changes=mount_changes,
                error=None,
            )
            _write_json(stage / 'evaluation.json', result)
            stage.replace(target)
        result['_directory'] = str(target)
        result['_yaml_path'] = str(target / 'extrinsics.yaml')
        result['_label'] = source.name
        return result

    def load(self, slot, source, cancelled):
        name, bounds, sides = self.cases[slot]
        folder = self.path/'clouds_3d'/slot
        bag_path = self._resolve_bag_path(name)
        standard = source in ('initial', 'joint')
        stored_stage = source if standard else None
        if standard:
            path = folder/(source+'.npz')
            if path.is_file():
                return Scene.read(path)
        yaml_path = self.final if source == 'joint' else None if source == 'initial' else Path(source)
        req = AccumulationRequest(str(bag_path), '', bounds.copy(), calibration_sides=sides,
                                  **({'extrinsics_source':'yaml', 'extrinsics':str(yaml_path)} if yaml_path else {}))
        info = self._source_info(slot, bag_path, sides)
        if not standard:
            edges = {(p,c): Transform(Rotation.from_quat(q), np.array(x)) for p,c,x,q in info['edges']}
            key = transform_key(sensor_mounts(edges, info['frames'], req))
            path = folder/(key+'.npz')
            for stage in ('initial','joint'):
                if key == info[stage]:
                    stored_stage = stage
                    path = folder/(stage+'.npz')
                    break
            if path.is_file():
                return Scene.read(path)
        if not bag_path.is_dir():
            raise FileNotFoundError(f'此视图尚无缓存，需要原始包 {bag_path}')
        saved_faces = info.get('faces', {}).get(stored_stage)
        if saved_faces is not None:
            clouds = accumulate(req, cancelled=cancelled)
            scene = Scene.capture(clouds, {})
            scene.metadata['faces'] = saved_faces
        else:
            settings = ViewerSettings(req, **{**PARAMS, **self.data['params']})
            clouds, planes, _, _ = evaluate_request(req, settings, lambda _: None, cancelled)
            scene = Scene.capture(clouds, planes)
        if cancelled():
            raise InterruptedError()
        if not standard or saved_faces is not None:
            actual = {s: Transform(Rotation.from_quat(t['quaternion_xyzw']), np.array(t['translation']))
                      for s,t in scene.metadata['mounts'].items()}
            expected = info[stored_stage] if stored_stage is not None else key
            if transform_key(actual) != expected:
                raise ValueError('累计时使用的外参与所选快照不一致，请核对原包和 YAML')
        scene.save(path)
        return scene
