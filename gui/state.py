"""Read calibration artifacts and build shared GUI and offline report tables."""
import json
from html import escape
from math import degrees, isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
import zlib

import numpy as np

import yaml
from scipy.spatial.transform import Rotation

from calib._calibration_runtime import output_lock, writable_output
from calib.channel_bias import AIRY_SENSORS, format_mod4_summary
from calib.target_eval import WEAK_FACE_MIN_INLIERS, observation_pairs, target_coverage
from v05.lidar_cube_processing import PAIR_WARNING_LIMITS

KIT = "sensor_kit_base_link"
SENSORS = ("front", "left", "right", "top")
MODES = ("locked_native_planes", "free_reextract")
SCHEMES = ("calibrated", "tf_static", "suggested")
ROI_FIELDS = tuple(f"{axis}_{limit}" for axis in "xyz" for limit in ("min", "max"))
OPTIONAL_GATES = {
    "sensor_health": "Airy 传感器健康度",
    "per_lidar_consistency": "分雷达一致性",
    "holdout_regression": "盲测分方向退化",
}
GATES = {
    "zero_leakage": "零泄漏",
    "four_lidars_convergence": "四雷达收敛",
    "four_lidars_condition": "四雷达 18×18 条件数",
    **OPTIONAL_GATES,
    "static_self_check": "静止自检",
    "base_link_keyframes": "base_link 关键帧",
    "target_eval": "V05 靶标复验",
}

WEAK_FACE_GUIDANCE = ("可能存在遮挡或弱面退化", "角点偏差不能单独判定标定异常", "建议优先参考视角完整的静止段")

GATE_COLUMNS = (("gate", "门禁"), ("status", "状态"), ("details", "详情"))
CORRECTION_COLUMNS = (("sensor", "雷达"), *((f"d{a}_mm", f"d{a} (mm)") for a in "xyz"),
                      *((f"d{a}_deg", f"d{a} (°)") for a in ("roll", "pitch", "yaw")),
                      ("rotation_deg", "3D 转角 (°)"))
STATIC_COLUMNS = (("scope", "静止范围"), ("scheme", "外参"),
                  ("overall_rms_mm", "总体 RMS (mm)"), ("ground_rms_mm", "地面 RMS (mm)"),
                  ("structure_rms_mm", "立面 RMS (mm)"), ("z_span_rms_cm", "z_span RMS (cm)"),
                  ("matches", "匹配点"))
POSE_COLUMNS = (*((f"{a}_m", f"{a} (m)") for a in "xyz"),
                *((f"{a}_deg", f"{a} (°)") for a in ("roll", "pitch", "yaw")))
KEYFRAME_COLUMNS = (("total", "总数"), ("straight", "直行"), ("left_turn", "左转"), ("right_turn", "右转"))
WHEEL_COLUMNS = (("s_omega", "s_omega"), ("b_v", "b_v (rad/m)"), ("s_v", "s_v"), ("wheel_offset_s", "lag (s)"))
MOTION_COLUMNS = (("scope", "数据"), ("model", "轮速模型"), ("group", "运动"),
                  ("n", "样本数"), ("translation_rms_cm", "平移 RMS (cm)"), ("yaw_rms_deg", "偏航 RMS (°)"),
                  ("lateral_residual_rms_mps", "横向残差 RMS (m/s)"))
GROUND_COLUMNS = (("scope", "数据"), ("sensor", "雷达"), ("count", "样本数"),
                  ("median_z_cm", "z 中位数 (cm)"),
                  ("median_tilt_deg", "倾角中位数 (°)"))
TARGET_COLUMNS = (("segment_id", "靶标段"), ("pair", "雷达对"), ("scheme", "外参"), ("mode", "口径"),
                  ("corner_distance_cm", "角点距离 (cm)"), *((f"d{a}_cm", f"d{a} (cm)") for a in "xyz"),
                  ("point_to_plane_rms_cm", "双向点面 RMS (cm)"),
                  ("reference_to_source_rms_cm", "参考→源 RMS (cm)"),
                  ("source_to_reference_rms_cm", "源→参考 RMS (cm)"),
                  ("mean_normal_error_deg", "平均法向夹角 (°)"),
                  ("chamfer_distance_cm", "Chamfer (cm)"), ("status", "判定"))


def _find(parent, *names, directory=False):
    for name in names:
        if name:
            path = parent / Path(name).expanduser()
            exists = path.is_dir() if directory else path.is_file()
            if exists:
                return path.resolve()
    return None


def _find_calibrated_tf_static(parent, artifacts):
    suffix = "_calibrated_tf_static.yaml"
    for key in ("calibrated_tf_static", "bag_calibrated_tf_static"):
        recorded = artifacts.get(key)
        if recorded and Path(recorded).name.endswith(suffix):
            path = _find(parent, Path(recorded).name, recorded)
            if path and path.name.endswith(suffix):
                return path
    # Reports created before this artifact was introduced can be backfilled in place.
    candidates = [path for path in parent.glob(f"*{suffix}") if path.is_file()]
    return candidates[0] if len(candidates) == 1 else None


def load_report(report_path) -> dict:
    """Load schema v1 and resolve available artifacts relative to its location.

    A copied JSON remains useful when optional review artifacts are absent.
    Resolved paths and the delivery YAML snapshot live in private GUI metadata.
    """
    path = Path(report_path).expanduser().resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError("需要 schema_version=1 的 calibration_report.json")
    if report.get("overall_status") not in ("PASS", "WARN", "FAIL"):
        raise ValueError("报告缺少有效的 overall_status")
    for section in ("gates", "artifacts", "four_lidars", "base_link", "target_eval"):
        if not isinstance(report.get(section), dict):
            raise ValueError(f"报告缺少有效的 {section}")
    if any(not isinstance(gate, dict) or ("status" not in gate and key not in DIAGNOSTICS)
           for key, gate in report["gates"].items()):
        raise ValueError("报告包含无效的门禁记录")

    parent = path.parent
    artifacts = report["artifacts"]
    lidars = report["four_lidars"]
    lidar_files = {**artifacts.get("four_lidars", {}), **lidars.get("artifacts", {})}
    target = report["target_eval"]
    target_files = {**artifacts.get("target_eval", {}), **target.get("artifacts", {})}
    target_path = _find(parent, "target_eval/target_eval_report.json", "target_eval_report.json",
                        target_files.get("target_eval_report"))
    if "segments" not in target and target_path:
        target = json.loads(target_path.read_text(encoding="utf-8"))
    segments = target.get("segments", [])
    if not isinstance(segments, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("segment_id"), (int, str))
            or not isinstance(row.get("candidates", {}), dict) for row in segments):
        raise ValueError("报告包含无效的靶标段")
    scenes = {}
    for row in segments:
        name = str(row["segment_id"])
        if not name or Path(name).name != name or name in (".", "..") or name in scenes:
            raise ValueError(f"无效或重复的靶标段编号 {name!r}")
        recorded = target_files.get("scenes", {}).get(name, {})
        scene = _find(target_path.parent if target_path else parent / "target_eval",
                      f"scenes/{name}", directory=True)
        if not scene or not (scene / "clouds.npz").is_file():
            scene = _find(parent, f"target_eval/scenes/{name}", f"scenes/{name}",
                          row.get("artifacts", {}).get("scene_dir"), recorded.get("scene_dir"), directory=True)
        if scene and (scene / "clouds.npz").is_file():
            scenes[name] = scene

    delivery = _find(parent, "sensor_kit_calibration.yaml", artifacts.get("sensor_kit_calibration"))
    calibrated_tf_static = _find_calibrated_tf_static(parent, artifacts)
    report["_gui"] = dict(
        report_path=path, sensor_kit_calibration=delivery,
        calibration_yaml=delivery.read_bytes() if delivery else None,
        calibrated_tf_static=calibrated_tf_static,
        calibrated_tf_static_yaml=calibrated_tf_static.read_bytes() if calibrated_tf_static else None,
        calibrated_extrinsics=_find(parent, "calibrated_extrinsics.yaml", "results/calibrated_extrinsics.yaml",
                                    lidars.get("calibrated_extrinsics_yaml"),
                                    lidar_files.get("results/calibrated_extrinsics.yaml")),
        tf_static=_find(parent, "tf_static.npz", "tracks/tf_static.npz", lidar_files.get("tracks/tf_static.npz")),
        target_eval_dir=target_path.parent if target_path else _find(parent, "target_eval", directory=True),
        target_eval=target, scenes=scenes)
    report["_gui"]["base_link_viz"] = build_base_link_viz_data(report)
    return report


def _rviz_bookmarks(segments):
    if not isinstance(segments, dict):
        return []
    targets = segments.get("target_static")
    rows = [("起点", segments.get("start_static"))]
    if isinstance(targets, list):
        rows.extend(("靶标", row) for row in targets)
    rows.append(("终点", segments.get("end_static")))
    marks = []
    for label, row in rows:
        if not isinstance(row, dict):
            continue
        start, end = row.get("start_ns"), row.get("end_ns")
        origin = segments.get("origin_ns")
        if start is None and end is None and type(origin) is int:
            try:
                start, end = (origin + round(float(row[k]) * 1e9)
                              for k in ("start_offset_s", "end_offset_s"))
            except (ValueError, KeyError, TypeError, OverflowError):
                continue
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            continue
        ident = row.get("id")
        if label == "靶标" and ident is not None:
            label += f" {ident}"
        marks.append(dict(label=label, id=ident, mid_ns=(start + end) // 2))
    return marks


def build_rviz_context(report):
    """Return independent training/holdout sources and absolute timestamps."""
    report = report or {}
    gui = report.get("_gui") or {}
    params = report.get("parameters") or {}
    four = report.get("four_lidars") or {}
    base = report.get("base_link") or {}
    holdout = four.get("holdout") or {}
    artifacts = report.get("artifacts") or {}
    report_path = gui.get("report_path") or artifacts.get("calibration_report")
    parent = Path(report_path).parent if report_path else None

    def path(value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            return None
        candidate = Path(value).expanduser()
        return parent / candidate if parent else candidate

    bag = path(params.get("bag") or four.get("bag") or base.get("bag"))
    test = path(params.get("holdout_bag") or holdout.get("bag") or four.get("holdout_bag")
                or base.get("holdout_bag"))
    new = path(gui.get("calibrated_tf_static"))
    if not (new and new.name.endswith("_calibrated_tf_static.yaml") and new.is_file()):
        new = _find_calibrated_tf_static(parent, artifacts) if parent else None
    if not new and not parent and bag and bag.is_dir():
        new = _find_calibrated_tf_static(bag, artifacts)

    def marks(section, files):
        result = _rviz_bookmarks(section.get("segments"))
        if result:
            return result
        for file in files:
            if file:
                try:
                    result = _rviz_bookmarks(json.loads(file.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
                if result:
                    return result
        return []

    train_files = [path(four.get("segments_path")),
                   path((four.get("artifacts") or {}).get("segments.json")),
                   path((artifacts.get("four_lidars") or {}).get("segments.json"))]
    name = params.get("artifacts_name") or "lidar_calib_artifacts"
    if parent:
        train_files.append(parent / name / "segments.json")
        if parent.name == "delivery":
            train_files.append(parent.parent / "segments.json")
    if bag:
        train_files.append((bag.parent if bag.is_file() else bag) / name / "segments.json")
    test_files = [path(holdout.get("segments_path")),
                  path((holdout.get("artifacts") or {}).get("segments.json")),
                  path((artifacts.get("four_lidars_holdout") or {}).get("segments.json"))]
    test_files.extend(f.parent / "holdout/segments.json" for f in train_files if f)
    return dict(bag=bag, holdout_bag=test, new_yaml=new,
                bookmarks=marks(four, train_files) if bag else [],
                holdout_bookmarks=marks(holdout, test_files) if test else [])


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _static_gate_details(gate):
    issues = set(gate.get("issues", ()))
    messages = []
    if "Missing a sampled start or end stationary interval" in issues:
        messages.append("缺少起始或结束静止段的采样")
        issues.remove("Missing a sampled start or end stationary interval")

    for scope, label in (("start_end", "起止静止"), ("all", "全部静止")):
        metrics = gate.get("metrics", {}).get(scope, {})
        factory, fitted = (metrics.get(key, {}) for key in ("tf_static", "calibrated"))
        rms_key, span_key = "point_to_plane_rms_mm", "z_span_rms_cm"
        rms0, rms1 = factory.get(rms_key), fitted.get(rms_key)
        span0, span1 = factory.get(span_key), fitted.get(span_key)
        pairs = fitted.get("supported_pairs")
        rms = f"{rms0:.1f} → {rms1:.1f} mm" if rms0 is not None and rms1 is not None else None
        span = f"{span0:.2f} → {span1:.2f} cm" if span0 is not None and span1 is not None else None
        if gate.get("status") == "PASS":
            summary = []
            if pairs is not None:
                summary.append(f"{pairs} 对共视")
            if rms:
                summary.append(f"点面 RMS {rms}")
            if span:
                summary.append(f"共地面 z_span {span}")
            if summary:
                messages.append(f"{label} " + " · ".join(summary))
            continue

        too_few = f"仅 {pairs} 对共视（至少需要 5 对）" if pairs is not None else "共视雷达对数不足（至少需要 5 对）"
        rms_increase = f"（{rms}）" if rms else ""
        span_increase = f"（{span}）" if span else ""
        if rms and rms1 < rms0:
            span_increase += f"，但点面 RMS 已由 {rms0:.1f} 降至 {rms1:.1f} mm"
        translations = {
            "fewer than five LiDAR pairs have shared point-to-plane matches": too_few,
            "supported LiDAR pairs do not connect all four sensors": "共视雷达对未连通全部四颗雷达",
            f"missing {rms_key}": "缺少点面 RMS 数据",
            f"missing {span_key}": "缺少共地面高度差 z_span 数据",
            f"{rms_key} increased from factory TF": f"点面 RMS 较原厂增大{rms_increase}",
            f"{span_key} increased from factory TF": f"共地面高度差 z_span 高于原厂{span_increase}",
        }
        for issue, message in translations.items():
            key = f"{scope}: {issue}"
            if key in issues:
                messages.append(f"{label}{message}")
                issues.remove(key)

    for alert in gate.get("pair_alerts", ()):
        scope = "起止静止" if alert["scope"] == "start_end" else "全部静止"
        details = []
        if alert["above_limit"]:
            details.append(f"RMS {alert['rms_mm']:.2f} mm 超过 65 mm")
        if alert["regressed"]:
            metric = "绝对中位数" if alert["metric"] == "median_abs_mm" else "RMS"
            details.append(f"{metric} {alert['before_mm']:.2f} → {alert['after_mm']:.2f} mm")
        messages.append(f"{scope} {alert['pair']} " + " · ".join(details))
    if issues or (not messages and gate.get("status") in ("WARN", "FAIL")):
        messages.append("请核查四雷达标定页的静止自检指标")
    return "；".join(messages)


def _quality(metrics):
    value = metrics.get("status", metrics.get("quality"))
    return "WARN" if value == "WARNING" else value


def _target_cm(value):
    # Avoid rounding a marginal excess back down to the displayed limit.
    digits = 3 if any(value > limit and round(value, 2) == limit for limit in (5, 8, 10)) else 2
    return f"{value:.{digits}f}"


def _target_issue(pair, faces):
    checks = pair.get("checks", {})
    if checks:
        return "、".join(f"{label} {_target_cm(100 * pair[key])} cm {checks[key]}"
                        for key, label in (("corner_distance_m", "角点距离"),
                                           ("worst_direction_rms_m", "最差单向点面 RMS")) if key in checks)
    for key, label, scale, limit, unit in (
            ("point_to_plane_rms_m", "点面 RMS", 100, .05, "cm"),
            ("point_to_plane_p95_m", "点面 P95", 100, .10, "cm"),
            ("max_normal_error_deg", "法向夹角", 1, 15, "°")):
        values = [pair.get(key), *(face.get(key.replace("max_", "")) for face in faces)]
        value = max((v for v in values if v is not None and isfinite(v)), default=0)
        if value > limit:
            shown = _target_cm(value * scale) if unit == "cm" else f"{value:.2f}"
            return f"{label} {shown} {unit}（超 {limit * scale:.1f} {unit}）"
    return "未匹配三面" if pair.get("matched_planes") == 0 else _quality(pair)


def _target_summary(report):
    target = report.get("_gui", {}).get("target_eval", report.get("target_eval")) or {}
    statuses, issues = [], []
    passed_faces = total_faces = 0
    complete = True
    for segment in target.get("segments", []):
        pairs = observation_pairs(segment)
        if not pairs and segment.get("status") == "SKIPPED":
            issues.append(f"段 {segment.get('segment_id', '—')} 无有效雷达对")
        for name, pair in pairs.items():
            status = _quality(pair)
            statuses.append(status)
            faces = pair.get("plane_metrics") or pair.get("matches") or []
            if isinstance(faces, dict):
                faces = list(faces.values())
            count = pair.get("matched_planes", len(faces))
            if count != len(faces) or not faces or any(not _quality(f) for f in faces):
                complete = False
            total_faces += len(faces)
            passed_faces += sum(_quality(face) == "PASS" for face in faces)
            if status in ("WARN", "FAIL"):
                issues.append(f"段 {segment.get('segment_id', '—')} {name} {_target_issue(pair, faces)}")

    if statuses:
        status = "PASS" if not issues and all(s == "PASS" for s in statuses) else "WARN"
        if "FAIL" in statuses:
            status = "FAIL"
    else:
        status = _quality(target) or report.get("gates", {}).get("target_eval", {}).get("status")
        if status not in ("PASS", "WARN", "FAIL"):
            status = "SKIPPED"
    coverage = target_coverage(target.get("segments", []))
    passed, total = coverage["passed_observations"], coverage["total_observations"]
    text = f"靶标复验 {status}"
    if total:
        text += (f" ({passed}/{total} 次观测通过，唯一覆盖 "
                 f"{coverage['unique_pairs']}/{coverage['possible_pairs']} 对)")
    return dict(status=status, text=text, **coverage,
                passed_planes=passed_faces if complete and total_faces else None,
                total_planes=total_faces if complete and total_faces else None, issues=issues)


def _convergence_summary(report, skipped):
    def fmt(value, digits=2):
        return f"{value:.{digits}f}" if value is not None and isfinite(value) else "—"

    lidar = build_four_lidars_rows(report)
    rows = {row["scheme"]: row for row in lidar["static"] if row["scope"] == "起止静止"}

    def change(key):
        return " → ".join(fmt(rows.get(s, {}).get(key)) for s in ("tf_static", "calibrated"))

    first = (f"四雷达起止静止（原厂 → 标定）  点面 RMS {change('overall_rms_mm')} mm"
             f" · 共地面 z_span {change('z_span_rms_cm')} cm"
             f" · 18×18 条件数 {fmt(lidar['summary']['condition_number'])}")
    if skipped:
        return first + "\nbase_link 已跳过"
    check = (report.get("base_link") or {}).get("self_check") or {}
    motion = check.get("motion", {}).get("adapted", {}).get("all", {})
    ground = check.get("ground", {})
    height = _max_ground_height(ground)
    return (first + f"\nbase_link（adapted 全工况）  滑窗平移 RMS {fmt(motion.get('translation_rms_cm'))} cm"
            f" · 横向残差 RMS {fmt(motion.get('lateral_residual_rms_mps'), 4)} m/s"
            f" · 地面 z 中位数最大绝对值 {fmt(height)} cm")


def summarize_delivery_status(report):
    """Summarize the two review scopes without changing the stored overall decision."""
    gates = report.get("gates", {})
    skipped = gates.get("base_link_keyframes", {}).get("status") == "SKIPPED"
    core = [gates.get(key, {}).get("status") for key in GATES
            if key != "target_eval" and not (skipped and key == "base_link_keyframes")
            and not (key in OPTIONAL_GATES and gates.get(key, {}).get("status") in (None, "SKIPPED"))]
    dynamic = "PASS" if all(s == "PASS" for s in core) else "WARN"
    if "FAIL" in core:
        dynamic = "FAIL"
    return dict(dynamic_status=dynamic, dynamic_text=f"动态标定 {dynamic}",
                target=_target_summary(report), convergence=_convergence_summary(report, skipped))


def _health_details(gate):
    def angle(value):
        return "缺测" if value is None else f"{value:.4f}°"

    messages = []
    for key, label in (("train", "训练"), ("holdout", "盲测")):
        group = gate.get(key)
        if not group:
            continue
        if group.get("hint") and group["hint"] not in messages:
            messages.append(group["hint"])
        if group.get("status") == "SKIPPED":
            messages.append(f"{label}缺少有效起始静止扫描，已跳过")
            continue
        rows = group.get("sensors", {}).items()
        for sensor, row in sorted(rows, key=lambda item: not item[1].get("issues")):
            flag = "异常 " if row.get("issues") else ""
            messages.append(f"{label} {sensor} {flag}俯仰偏差 {angle(row.get('pitch_delta_deg'))} · "
                            f"间距标准差 {angle(row.get('spacing_std_deg'))} · "
                            f"地面弯曲 {angle(row.get('ground_bend_deg'))}")
    return "；".join(messages) or "无传感器健康度数据"


def _consistency_details(gate, *, multiples=False):
    source = {"holdout": "盲测", "training": "训练", "all": "全部静止", "start_end": "起止静止"}
    if not gate.get("sensors"):
        return "分对残差不足，已跳过"
    parts = [source.get(gate.get("source"), "") + "分对残差比"]
    for sensor, row in gate["sensors"].items():
        level = "高危 " if row.get("high_risk") else "异常 " if sensor in gate.get("alerts", ()) else ""
        ratio = f"{row['ratio']:.4f} 倍" if multiples else f"S={row['ratio']:.4f}"
        parts.append(f"{level}{sensor} {ratio}")
    return " · ".join(parts)


def _regression_details(gate):
    if not gate.get("checked"):
        return "无可比盲测数据，已跳过"
    labels = {"overall": "总体", "ground": "地面", "structure": "立面"}
    items = [f"已检查 {gate['checked']}/36 项"]
    for item in gate.get("alerts", ()):
        name = item["direction"].replace("<-", "←")
        text = (f"{name} {labels[item['surface']]} RMS "
                f"{item['before_mm']:.2f} → {item['after_mm']:.2f} mm")
        if item.get("median_before_mm") is not None and item.get("median_after_mm") is not None:
            text += f"（绝对中位数 {item['median_before_mm']:.2f} → {item['median_after_mm']:.2f} mm）"
        items.append(text)
    return "；".join(items)


def _gate_details(key, gate, report):
    status = gate.get("status")
    if key == "zero_leakage":
        counts = gate.get("leak_counts")
        if counts and all(isinstance(n, int) for n in counts.values()):
            count = sum(counts.values())
            if count:
                return f"检测到 {count} 帧数据泄漏"
            if status == "PASS":
                return "训练帧及盲测帧零泄漏（0 帧）" if "holdout" in counts else "训练帧零泄漏（0 帧）"
    elif key == "four_lidars_convergence":
        iterations = gate.get("iterations")
        if iterations is not None:
            return f"{iterations} 轮迭代收敛" if status == "PASS" else f"未收敛（{iterations} 轮）"
    elif key == "four_lidars_condition":
        rank, number, limit = (gate.get(field) for field in ("rank", "condition_number", "warn_above"))
        if rank is not None:
            details = f"满秩 {rank}/18" if rank == 18 else f"秩不足 {rank}/18"
            details += f" · 条件数 {number:.2f}" if number is not None else " · 条件数不可用"
            if limit is not None:
                details += f"（阈值 ≤ {limit:g}）"
            return details
    elif key == "sensor_health":
        return _health_details(gate)
    elif key == "per_lidar_consistency":
        return _consistency_details(gate)
    elif key == "holdout_regression":
        return _regression_details(gate)
    elif key == "static_self_check":
        return _static_gate_details(gate) or "暂无静止自检数据"
    elif key == "base_link_keyframes":
        if status == "SKIPPED":
            return "已跳过 base_link 标定"
        counts = gate.get("counts", {})
        if counts:
            directions = KEYFRAME_COLUMNS[1:]
            distribution = " · ".join(f"{label} {display(counts.get(name))}" for name, label in directions)
            details = f"共 {display(counts.get('total'))} 组（{distribution}）"
            missing = "、".join(label for name, label in directions if name in gate.get("missing_directions", ()))
            if missing:
                return f"{details}，缺少{missing}激励，建议采集左右转均衡的 8 字路线"
            return f"{details}，各方向激励均衡" if status == "PASS" else details
    elif key == "target_eval":
        target = report.get("_gui", {}).get("target_eval", report.get("target_eval", {}))
        segments = target.get("segments", ())
        count = target.get("summary", {}).get("segment_count", len(segments))
        summary = _target_summary(report)
        extra = []
        if summary["total_observations"]:
            extra.append(f"唯一覆盖 {summary['unique_pairs']}/{summary['possible_pairs']} 对")
            if summary["missing_pairs"]:
                extra.append("未直接覆盖 " + "、".join(summary["missing_pairs"]))
        if warning := _target_weak_face_summary(segments):
            extra.append(warning)
        suffix = "；" + "；".join(extra) if extra else ""
        if status == "PASS":
            mod4 = (target.get("mod4_desawtooth") or {}).get("enabled")
            details = f"{count} 段靶标全部通过" if count else "靶标复验全部通过"
            return details + ("（已启用 Mod-4 去锯齿）" if mod4 else "") + suffix
        if status == "SKIPPED":
            if count:
                return "已有靶标段，但未获得有效复验结果，请在 3D 复验页核查"
            return "无中间靶标静止段（已跳过）" if "segments" in target else "已跳过靶标复验"
        if status == "PENDING":
            return "靶标复验待运行"
        if status in ("WARN", "FAIL"):
            if summary["total_observations"]:
                text = f"{summary['passed_observations']}/{summary['total_observations']} 次观测通过"
                if summary["total_planes"]:
                    text += f"（{summary['passed_planes']}/{summary['total_planes']} 面）"
                if summary["issues"]:
                    text += ("，仅" if len(summary["issues"]) == 1 else "，") + "、".join(summary["issues"])
                return text + "，请在 3D 复验页核查" + suffix
            return "靶标复验存在警告或失败，请在 3D 复验页核查" + suffix
    return "暂无门禁详情"


def build_gate_rows(report):
    gates = report.get("gates", {})
    return [dict(gate=label, status=gates.get(key, {}).get("status", "—"),
                 details=_gate_details(key, gates.get(key, {}), report))
            for key, label in GATES.items() if key not in OPTIONAL_GATES or key in gates]


def _pooled_rms(pairs, scheme, group):
    stats = [pair.get(scheme, {}).get(group, {}) for pair in pairs.values()]
    measured = [(row["count"], row["rms_mm"]) for row in stats if row.get("count") and row.get("rms_mm") is not None]
    count = sum(n for n, _ in measured)
    return (sqrt(sum(n * rms**2 for n, rms in measured) / count) if count else None, count)


def _flat_ground_summary(constraint):
    if not constraint:
        return "平地共面约束：未记录"
    if not constraint["enabled"]:
        return "平地共面约束：已关闭"
    if not constraint["applied"]:
        return "平地共面约束：已跳过（平地帧不足）"
    return (f"平地共面约束：{constraint['reference']} 参考 λ={constraint['requested_weight']:g}"
            f"（已启用，{constraint['interval_count']} 段）")


def build_four_lidars_rows(report) -> dict:
    lidars = report.get("four_lidars", {})
    gates = report.get("gates", {})
    training = lidars.get("training", {})
    info = training.get("information", {})
    condition_gate = gates.get("four_lidars_condition", {})
    leak_gate = gates.get("zero_leakage", {})
    isolation = lidars.get("zero_leakage", {})
    summary = dict(condition_number=info.get("condition_number", condition_gate.get("condition_number")),
                   rank=info.get("rank", condition_gate.get("rank")),
                   iterations=training.get("iterations", gates.get("four_lidars_convergence", {}).get("iterations")),
                   convergence_status=gates.get("four_lidars_convergence", {}).get("status"),
                   flat_ground_constraint=_flat_ground_summary(training.get("flat_ground_constraint")),
                   zero_leakage=leak_gate.get("status", {True: "PASS", False: "FAIL"}.get(isolation.get("zero_leakage"))),
                   leak_counts=leak_gate.get("leak_counts", {"train": isolation["leak_count"]}
                                             if "leak_count" in isolation else {}))
    deltas = training.get("correction_from_tf_static", {})
    corrections = []
    for sensor in SENSORS:
        # Front is the fixed reference in the 18-DoF fit.
        delta = deltas.get(sensor, {}) if sensor != "front" else deltas.get(sensor, dict.fromkeys(
            [*(f"delta_{a}_cm" for a in "xyz"), *(f"delta_{a}_deg" for a in ("roll", "pitch", "yaw"))], 0))
        angles = [delta.get(f"delta_{a}_deg") for a in ("roll", "pitch", "yaw")]
        rotation = degrees(Rotation.from_euler("xyz", angles, degrees=True).magnitude()) if None not in angles else None
        row = {"sensor": sensor, "rotation_deg": rotation}
        row.update(zip(("droll_deg", "dpitch_deg", "dyaw_deg"), angles))
        row.update({f"d{a}_mm": _scaled(delta.get(f"delta_{a}_cm"), 10) for a in "xyz"})
        corrections.append(row)

    return dict(summary=summary, corrections=corrections, static=_static_rows(report))


def _static_rows(report):
    lidars = report.get("four_lidars", {})
    gates = report.get("gates", {})
    static = []
    gate_metrics = gates.get("static_self_check", {}).get("metrics", {})
    for scope, label in (("start_end", "起止静止"), ("all", "全部静止")):
        score = lidars.get("static_self_check", {}).get(scope, {})
        pairs = score.get("point_to_plane", {}).get("pairs", {})
        gate = gate_metrics.get(scope, {})
        for scheme in ("tf_static", "calibrated", "suggested"):
            span = score.get("z_span_rms_cm", {})
            if scheme not in span and scheme not in gate and not any(scheme in pair for pair in pairs.values()):
                continue
            metrics = gate.get(scheme, {})
            overall, count = _pooled_rms(pairs, scheme, "overall")
            static.append(dict(scope=label, scheme=scheme,
                               overall_rms_mm=metrics.get("point_to_plane_rms_mm", overall),
                               ground_rms_mm=_pooled_rms(pairs, scheme, "ground")[0],
                               structure_rms_mm=_pooled_rms(pairs, scheme, "structure")[0],
                               z_span_rms_cm=span.get(scheme, metrics.get("z_span_rms_cm")),
                               matches=metrics.get("matches", count)))
    return static


def build_base_link_rows(report) -> dict:
    from calib import DEFAULT_IMU_FRAME

    base = report.get("base_link", {})
    pose = base.get("candidate")
    if pose is None and report.get("_gui", {}).get("calibration_yaml"):
        yaml_data = yaml.safe_load(report["_gui"]["calibration_yaml"])
        pose = (yaml_data or {}).get("base_link", {}).get(KIT)
    extrinsics = {f"{a}_m": pose.get(a) for a in "xyz"} if pose else {}
    if pose:
        extrinsics.update({f"{a}_deg": degrees(pose[a]) if pose.get(a) is not None else None
                           for a in ("roll", "pitch", "yaw")})
    motion, ground = [], []
    for key, label in (("self_check", "自检"), ("holdout_scores", "跨包盲测")):
        score = base.get(key) or {}
        motion.extend(dict(stats, scope=label, model=model, group=group)
                      for model, groups in score.get("motion", {}).items() for group, stats in groups.items())
        ground.extend(dict(stats, scope=label, sensor=sensor) for sensor, stats in score.get("ground", {}).items())
    return dict(extrinsics=extrinsics, imu_frame=base.get("imu_frame", DEFAULT_IMU_FRAME),
                keyframes=base.get("keyframes", {}),
                wheel_intrinsics=base.get("wheel_intrinsics", {}), motion=motion, ground=ground,
                source=report.get("transform_sources", {}).get("imu_and_base"))


_BASE_ARCHIVE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, EOFError,
                        BadZipFile, zlib.error, np.linalg.LinAlgError)


def _base_link_archive(parent, artifacts, key):
    from calib.calibrate_base import load_run

    for name in (f"base_link/{key}.npz", artifacts.get(key)):
        try:
            path = _find(parent, name)
            if path is not None:
                return path, load_run(path)
        except _BASE_ARCHIVE_ERRORS:
            continue
    return None, None


def _factory_score(run, lag, heading):
    from calib.base_link import _score
    from calib.calibrate_flat_ground import ground_report

    if run is None:
        return None
    try:
        return _score(run, lag, run["old"], heading, 1.0)
    except _BASE_ARCHIVE_ERRORS:
        # Ground planes are independent of wheel timing and window coverage.
        try:
            return dict(ground=ground_report({k: v for k, v in run["planes"].items() if len(v)},
                                             run["old"], run["old"]))
        except _BASE_ARCHIVE_ERRORS:
            return None


def _keyframe_segments(run, selection, lag):
    from calib.adaptive_wheel_calibration import yaw_regressors

    times = run["track"][:, 0]
    wheels = run.get("wheels")
    segments = []
    for window in selection.get("selected_in_greedy_order", []):
        start, end = window.get("start_s"), window.get("end_s")
        if start is None or end is None or not times[0] <= start < end <= times[-1]:
            continue
        i, j = times.searchsorted((start, end))
        if window.get("is_straight"):
            direction = "straight"
        elif wheels is not None and wheels.ndim == 2 and len(wheels) >= 2 and wheels.shape[1] >= 4:
            # Match the fitter's raw wheel direction, with its training lag.
            interval = np.array([[start + lag, end + lag]])
            rate = yaw_regressors(wheels, interval, np.array([end - start]))[0, 0]
            direction = "left" if rate > .05 else "right" if rate < -.05 else "straight"
        else:
            forward = run["poses"][[i, j], :2, 0]
            cross = forward[0, 0] * forward[1, 1] - forward[0, 1] * forward[1, 0]
            direction = "left" if cross > 0 else "right"
        segments.append((direction, slice(i, j + 1)))
    return segments


# Advisory review bands. The RMS bands use cm-scale displacement and
# cm/s-scale slip over the score's ~1 s windows. Height and tilt bands
# allow floor roughness and normal body motion. They are not pipeline gates.
BASE_ENDPOINT_CM = (2., 5.)
BASE_LATERAL_MPS = (.01, .03)
BASE_GROUND_HEIGHT_CM = (2., 5.)
BASE_WINDOW_DZ_CM = (5., 15.)


def _max_ground_height(ground):
    return max((abs(z) for sensor in SENSORS
                if (z := ground.get(sensor, {}).get("median_z_cm")) is not None and isfinite(z)), default=None)


ACCEPTANCE_COLUMNS = (("item", "检查项目"), ("status", "状态"), ("result", "检查结果"), ("advice", "处理建议"))
ACCEPTANCE_LABELS = {"FAIL": "失败", "WARN": "警告", "REVIEW": "关注", "PASS": "通过", "SKIPPED": "未检测"}
DIAGNOSTICS = {
    "zero_leakage": ("检查停车分段，隔离静止帧后重新标定", ("leak_counts",)),
    "four_lidars_convergence": ("补采转弯和建筑立面后重新标定", ("iterations",)),
    "four_lidars_condition": ("在多方向立面场地补采 8 字路线", ("rank", "condition_number")),
}
VISIBLE_PAIRS = ("front-top", "front-left", "front-right", "left-top", "right-top")
LIDAR_NAMES = dict(front="前雷达", left="左雷达", right="右雷达", top="顶雷达")


def has_holdout(report):
    base = report.get("base_link", {})
    return bool(report.get("parameters", {}).get("holdout_bag") or base.get("holdout_bag")
                or base.get("holdout_scores") or report.get("four_lidars", {}).get("holdout")
                or report.get("gates", {}).get("holdout_regression", {}).get("checked"))


def _acceptance(item, status, result, advice="", detail="", *, kind="gate", page="four", high=False):
    if status not in ACCEPTANCE_LABELS:
        status = "SKIPPED"
    return dict(item=item, status=status, result=result, advice=advice or "—", kind=kind, page=page,
                label=ACCEPTANCE_LABELS[status],
                details="\n".join(filter(None, (result, advice, detail))))


def _health_row(gates):
    health = gates.get("sensor_health", {})
    consistency = gates.get("per_lidar_consistency", {})
    statuses = (health.get("status"), consistency.get("status"))
    status = next((s for s in ("FAIL", "WARN", "PASS") if s in statuses), "SKIPPED")
    problems = {}
    for scope in ("train", "holdout"):
        for name, sensor in health.get(scope, {}).get("sensors", {}).items():
            if not sensor.get("issues") or name in problems:
                continue
            problems[name] = [f"{label} {sensor[key]:.2f}°" for key, label in (
                ("pitch_delta_deg", "俯仰"), ("ground_bend_deg", "弯曲")) if sensor.get(key) is not None]
    high = False
    for name, sensor in consistency.get("sensors", {}).items():
        if sensor.get("high_risk") or name in consistency.get("alerts", ()):
            high |= bool(sensor.get("high_risk"))
            problems.setdefault(name, []).append(f"误差偏高 {sensor['ratio']:.2f} 倍")
    names = "、".join(LIDAR_NAMES.get(name, name) for name in problems)
    if problems:
        result = "；".join(LIDAR_NAMES.get(k, k) + " " + " · ".join(v) for k, v in problems.items())
    elif status in ("FAIL", "WARN"):
        result = "雷达通道或分对残差异常"
    elif status == "SKIPPED":
        result = "报告无雷达健康度数据"
    else:
        result = ("前、左、右雷达正常" if statuses[0] == "PASS" else "通道未检测")
        result += "，" + ("误差均衡" if statuses[1] == "PASS" else "分对残差未检测")
    advice = f"检查{names or '雷达'}固件、角度表及安装" if status in ("FAIL", "WARN") else ""
    detail = _health_details(health) + "\n" + _consistency_details(consistency, multiples=True)
    return _acceptance("各雷达健康度", status, result, advice, detail, high=high)


def _measure(value, digits=2):
    return f"{value:.{digits}f}" if value is not None and isfinite(value) else "—"


def _review(value, limits):
    if value is None or not isfinite(value):
        return "SKIPPED"
    return "WARN" if abs(value) > limits[1] else "REVIEW" if abs(value) > limits[0] else "PASS"


def _ground_row(report, static):
    gate = report.get("gates", {}).get("static_self_check", {})
    span = static.get("z_span_rms_cm")
    ground = (report.get("base_link", {}).get("self_check") or {}).get("ground", {})
    height = _max_ground_height(ground)
    status = _review(height, BASE_GROUND_HEIGHT_CM)
    if span is None and status == "PASS":
        status = "SKIPPED"
    span_issue = any("z_span" in issue for issue in gate.get("issues", ()))
    if span_issue:
        status = gate.get("status")
    result = f"雷达间差 {_measure(span, 1)} cm · 贴地偏差 {_measure(height)} cm"
    detail = f"{static.get('scope', '静止')}地面高度差 z_span RMS {_measure(span)} cm。"
    detail += "贴地偏差取自检各雷达地面 z 中位数绝对值的最大值，超过 2 cm 关注，超过 5 cm 警告。"
    if span_issue:
        detail += "\n" + _static_gate_details(gate)
    detail += "\n" + " · ".join(f"{LIDAR_NAMES[k]} {_measure(v.get('median_z_cm'))} cm"
                                for k, v in ground.items() if k in LIDAR_NAMES)
    advice = "检查停车地面平整度及安装高度" if status in ("REVIEW", "WARN", "FAIL") else ""
    return _acceptance("地面高度与贴地", status, result, advice, detail, kind="advisory", page="base")


def _base_row(report):
    gate = report.get("gates", {}).get("base_link_keyframes", {})
    base = report.get("base_link", {})
    counts = gate.get("counts") or base.get("keyframes", {})
    directions = " ".join(f"{label}{counts.get(key, '—')}" for key, label in KEYFRAME_COLUMNS[1:])
    status = gate.get("status", "SKIPPED")
    if status == "SKIPPED" and not counts:
        return _acceptance("base_link 质量", status, "未进行 base_link 自检", page="base")
    checks = []
    for key, label in (("holdout_scores", "盲测"), ("self_check", "自检")):
        motion = (base.get(key) or {}).get("motion", {}).get("adapted", {}).get("all", {})
        if motion:
            checks.append((label, motion.get("translation_rms_cm"), motion.get("lateral_residual_rms_mps")))
    label, translation, lateral = checks[0] if checks else ("自检", None, None)
    result = (f"{label}平移 {_measure(translation)} cm · 横向 {_measure(_scaled(lateral, 100))} cm/s"
              f" · {counts.get('total', '—')}组 {directions}")
    advice = []
    if status in ("WARN", "FAIL") or gate.get("missing_directions"):
        advice.append("补采左右转均衡的 8 字路线")
    bands = (_review(translation, BASE_ENDPOINT_CM), _review(lateral, BASE_LATERAL_MPS))
    if "WARN" in bands or "REVIEW" in bands:
        advice.append("检查轮速与打滑")
        if status not in ("FAIL", "WARN"):
            status = "WARN" if "WARN" in bands else "REVIEW"
    detail = [_gate_details("base_link_keyframes", gate, report)]
    detail.extend(f"{scope}滑窗平移 RMS {_measure(t)} cm · 横向速度残差 RMS {_measure(_scaled(v, 100))} cm/s"
                  for scope, t, v in checks)
    detail.append("辅助复核参考值为平移 2 / 5 cm、横向速度残差 1 / 3 cm/s。")
    return _acceptance("base_link 质量", status, result, "，".join(advice), "\n".join(detail), page="base")


def _static_row(gate, static):
    result = f"点面 RMS {_measure(static.get('overall_rms_mm'), 1)} mm"
    alerts = gate.get("pair_alerts", ())
    if alerts:
        pairs = set(a["pair"] for a in alerts)
        worst = max(alerts, key=lambda a: a.get("rms_mm") or 0)
        result += f" · {len(pairs)} 对超限或退化，{worst['pair']} {_measure(worst.get('rms_mm'), 1)} mm"
    status = gate.get("status")
    advice = "检查雷达安装、遮挡及停车环境" if status in ("FAIL", "WARN") else ""
    return _acceptance("静止点云重合度", status, result, advice, _static_gate_details(gate))


def _target_row(report):
    gate = report.get("gates", {}).get("target_eval", {})
    target = report.get("_gui", {}).get("target_eval", report.get("target_eval", {}))
    segments = target.get("segments", [])
    summary = _target_summary(report) if segments else target.get("summary") or gate.get("summary", {})
    status = gate.get("status", _quality(target))
    if status not in ("PASS", "WARN", "FAIL"):
        return _acceptance("静态靶标复验", status, "暂无有效靶标复验数据", page="target")
    issues = summary.get("issues", [])
    result = "报告无分对数据"
    details = []
    if "covered_pairs" in summary:
        missing = [pair for pair in VISIBLE_PAIRS if pair not in summary["covered_pairs"]]
        total = len(VISIBLE_PAIRS)
        result = f"{total - len(missing)}/{total} 可共视对"
        if missing:
            details.append("缺少 " + "、".join(missing))
            if status == "PASS":
                status = "REVIEW"
        if issues:
            first = issues[0].replace("最差单向点面 RMS", "单向 RMS")
            result += " · " + first.removesuffix(" WARN").removesuffix(" FAIL")
        elif missing:
            result += " · " + details[0]
        if summary.get("total_observations"):
            details.append(f"{summary['passed_observations']}/{summary['total_observations']} 次观测通过")
    details.extend(issues)
    details.append(_target_weak_face_summary(segments))
    advice = "查看静态靶标 3D 复验，适当收缩ROI" if status != "PASS" else ""
    return _acceptance("静态靶标复验", status, result, advice, "\n".join(filter(None, details)), page="target")


def build_acceptance_rows(report):
    """Stable order within each severity. Keep the source report and its gates intact."""
    gates = report.get("gates", {})
    rows = []
    for key, (advice, fields) in DIAGNOSTICS.items():
        gate = gates.get(key, {})
        status = gate.get("status")
        incomplete = any(gate.get(field) is None for field in fields)
        if key == "zero_leakage":
            incomplete = (gate.get("leak_counts") or {}).get("train") is None
        if status == "PASS" and not incomplete:
            continue
        result = _gate_details(key, gate, report) if status else "缺少门禁状态"
        if incomplete:
            result = "缺少关键诊断数据 · " + result
        rows.append(_acceptance(GATES[key], "FAIL" if status == "FAIL" else "WARN",
                                result, advice, kind="diagnostic"))
    static = next((row for row in _static_rows(report) if row["scheme"] == "calibrated"), {})
    rows.extend((_health_row(gates), _ground_row(report, static), _base_row(report),
                 _static_row(gates.get("static_self_check", {}), static), _target_row(report)))
    if has_holdout(report):
        gate = gates.get("holdout_regression", {})
        checked = gate.get("checked", 0)
        result = f"检查 {checked} 项 · {len(gate.get('alerts', ()))} 项退化" if checked else "报告无分方向盲测数据"
        advice = "核查退化方向及两包采集环境" if gate.get("status") in ("WARN", "FAIL") else ""
        rows.append(_acceptance("跨包盲测", gate.get("status"), result, advice, _regression_details(gate)))
    return sorted(rows, key=lambda row: tuple(ACCEPTANCE_LABELS).index(row["status"]))


def delivery_decision(report, rows):
    statuses = {gate.get("status") for gate in report.get("gates", {}).values()}
    statuses.add(report.get("overall_status"))
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses or any(row["status"] in ("WARN", "REVIEW", "FAIL") for row in rows):
        return "WARN"
    return "PASS"


def base_link_conclusions(metrics, motion, ground):
    def status(*bands):
        return ("PASS", "WARN", "FAIL")[max(sum(abs(value) > limit for limit in limits)
                                             for value, limits in bands)]

    rows = []
    if (end := metrics.get("endpoint_mean")) is not None:
        tag = status((end, BASE_ENDPOINT_CM))
        wording = {"PASS": "雷达与里程计在关键帧内吻合良好", "WARN": "关键帧内有轻微偏差",
                   "FAIL": "关键帧内的轨迹偏差较大"}
        rows.append((tag, f"{wording[tag]}，平均 3D 终点偏差 {end:.2f} cm。"))
    if (lateral := motion.get("all", {}).get("lateral_residual_rms_mps")) is not None:
        tag = status((lateral, BASE_LATERAL_MPS))
        wording = {"PASS": "与车辆运动方向一致", "WARN": "有轻微横向偏差",
                   "FAIL": "请检查外参与轮速对齐"}
        rows.append((tag, f"横向残差 {lateral:.4f} m/s，{wording[tag]}。"))
    bands, evidence = [], []
    height = _max_ground_height(ground)
    if height is not None:
        bands.append((height, BASE_GROUND_HEIGHT_CM))
        evidence.append(f"地面 z 中位数最大绝对值 {height:.2f} cm")
    if (dz := metrics.get("window_dz_max")) is not None:
        bands.append((dz, BASE_WINDOW_DZ_CM))
        evidence.append(f"窗口最大高度差 {dz:.2f} cm")
    if bands:
        tag = status(*bands)
        wording = {"PASS": "车体基本贴地", "WARN": "局部高度有轻微偏差",
                   "FAIL": "局部高度偏差较大"}
        rows.append((tag, f"{wording[tag]}，{'，'.join(evidence)}。"))
    return rows


def build_base_link_viz_data(report) -> dict:
    """Prepare both schemes for each data scope in the report-loading worker."""
    from calib.calibrate_flat_ground import mat_to_pose, pose_to_mat
    from .base_link_tracks import ground_plane, holdout_selection, track_view

    base = report.get("base_link", {})
    if base.get("status") == "skipped" or report.get("parameters", {}).get("skip_base_link"):
        return dict(skipped=True)
    wheels = base.get("wheel_intrinsics") or {}
    fit = base.get("fit") or {}
    selection = fit.get("keyframe_selection") or {}
    lag = wheels.get("wheel_offset_s", base.get("timing", {}).get("wheel_offset_s", 0.0))
    heading = fit.get("stage_one", {}).get("models", {}).get("affine") or {}
    fitted = {**heading, **wheels}
    calibrated = dict(s_omega=fitted.get("s_omega", 1.), b_v=fitted.get("b_v", 0.),
                      s_v=fitted.get("s_v", 1.), wheel_offset_s=lag)
    raw = dict(s_omega=1., b_v=0., s_v=1., wheel_offset_s=lag)
    pose = base.get("candidate")
    if pose is None and report.get("_gui", {}).get("calibration_yaml"):
        delivered = yaml.safe_load(report["_gui"]["calibration_yaml"]) or {}
        pose = delivered.get("base_link", {}).get(KIT)
    data = dict(skipped=False, scopes={"self_check": base.get("self_check") or {}},
                factory_scores={"self_check": base.get("factory_self_check")},
                pose=pose, factory_pose=base.get("factory_pose"),
                models=dict(tf_static=raw, calibrated=calibrated),
                keyframes=base.get("keyframes") or {}, views={}, archives={})
    if base.get("holdout_scores") or base.get("factory_holdout_scores"):
        data["scopes"]["holdout"] = base.get("holdout_scores") or {}
        data["factory_scores"]["holdout"] = base.get("factory_holdout_scores")

    report_path = report.get("_gui", {}).get("report_path")
    if report_path is None:
        return data
    parent = Path(report_path).parent
    files = {**report.get("artifacts", {}).get("base_link", {}), **base.get("artifacts", {})}
    for scope, archive in (("self_check", "corrected_lio"), ("holdout", "holdout_lo")):
        path, run = _base_link_archive(parent, files, archive)
        if run is None:
            continue
        data["scopes"].setdefault(scope, {})
        data["factory_scores"].setdefault(scope, None)
        data["archives"][scope] = path
        if data["factory_scores"][scope] is None:
            data["factory_scores"][scope] = _factory_score(run, lag, calibrated)
        try:
            times = run["track"][:, 0]
            wheel_times = run["wheels"][:, 0]
            old = run["old"]
            if (len(times) < 2 or not np.isfinite(run["poses"]).all() or
                    not np.all(np.diff(times) > 0) or old.shape != (4, 4) or
                    not np.isfinite(old).all()):
                continue
            data.setdefault("factory_poses", {})[scope] = mat_to_pose(old)
            if data["factory_pose"] is None:
                data["factory_pose"] = data["factory_poses"][scope]
            if (len(wheel_times) < 2 or run["wheels"].shape[1] < 4 or
                    not np.isfinite(run["wheels"]).all() or not np.all(np.diff(wheel_times) > 0)):
                continue
            ground = ground_plane(run)
            windows = selection if scope == "self_check" else holdout_selection(run, lag)
            segments = _keyframe_segments(run, windows, lag)
        except _BASE_ARCHIVE_ERRORS:
            continue
        views = data["views"][scope] = {}
        for scheme, extrinsic in (("tf_static", old), ("calibrated", pose)):
            try:
                if scheme == "calibrated":
                    extrinsic = pose_to_mat(extrinsic)
                if np.isfinite(extrinsic).all():
                    views[scheme] = track_view(run, extrinsic, data["models"][scheme], ground, segments)
            except _BASE_ARCHIVE_ERRORS:
                continue
    return data


def _scaled(value, factor):
    return None if value is None else value * factor


def _weak_face_minima(*sensor_sets):
    minima = {}
    for sensors in sensor_sets:
        for sensor, info in sensors.items():
            minimum = info.get("min_plane_inliers")
            if minimum is None:
                minimum = min(info.get("plane_inliers", ()), default=None)
            if minimum is None:
                continue
            # Older reports carry the plane counts without the diagnostic flag.
            count = info.get("plane_count", len(info.get("plane_inliers", ())))
            weak = info.get("weak_face", count == 3 and minimum < WEAK_FACE_MIN_INLIERS)
            if weak:
                minima[sensor] = min(minima.get(sensor, minimum), minimum)
    return minima


def target_weak_face_rows(segment_id, *sensor_sets):
    minima = _weak_face_minima(*sensor_sets)
    return [(f"段 {segment_id} {sensor}", f"最小面仅 {minimum} 点") for sensor, minimum in minima.items()]


def _target_weak_face_summary(segments):
    affected = []
    for segment in segments:
        reference = segment.get("reference_extrinsics", "calibrated")
        candidate = segment.get("candidates", {}).get(reference, {})
        sensor_sets = [candidate.get(mode, {}).get("sensors", {}) for mode in MODES]
        affected.extend(f"{label} {value}"
                        for label, value in target_weak_face_rows(segment.get("segment_id"), *sensor_sets))
    return "；".join(("、".join(affected), *WEAK_FACE_GUIDANCE)) if affected else ""


def build_target_rows(report_or_target_eval) -> list[dict]:
    target = report_or_target_eval
    target = target.get("_gui", {}).get("target_eval", target.get("target_eval", target))
    segments = [target] if "segment_id" in target else target.get("segments", [])
    rows = []
    for segment in segments:
        for scheme in SCHEMES:
            for mode in MODES:
                pairs = segment.get("candidates", {}).get(scheme, {}).get(mode, {}).get("pairs", {})
                for pair, stats in pairs.items():
                    baseline = segment["candidates"].get("tf_static", {}).get(mode, {}).get("pairs", {}).get(pair)
                    row = dict(segment_id=segment["segment_id"], scheme=scheme, mode=mode, pair=pair,
                               status=_quality(stats) or "—",
                               matched_planes=stats.get("matched_planes", 3),
                               weak_face_involved=stats.get("weak_face_involved", False),
                               corner_distance_cm=stats.get("corner_distance_cm",
                                                            _scaled(stats.get("corner_distance_m"), 100)),
                               mean_normal_error_deg=stats.get("mean_normal_error_deg"))
                    row.update({f"d{a}_cm": _scaled(stats.get(f"d{a}"), 100) for a in "xyz"})
                    for field in ("point_to_plane_rms", "chamfer_distance"):
                        row[f"{field}_cm"] = _scaled(stats.get(f"{field}_m"), 100)
                    for field in ("reference_to_source", "source_to_reference"):
                        row[f"{field}_rms_cm"] = _scaled(stats.get(f"{field}_point_to_plane_rms_m"), 100)
                    if stats.get("worst_direction_rms_m") is not None:
                        row["worst_direction_rms_cm"] = 100 * stats["worst_direction_rms_m"]
                    if scheme != "tf_static" and baseline:
                        row["factory_corner_distance_cm"] = baseline.get(
                            "corner_distance_cm", _scaled(baseline.get("corner_distance_m"), 100))
                        row["factory_point_to_plane_rms_cm"] = _scaled(baseline.get("point_to_plane_rms_m"), 100)
                    if stats.get("unconstrained_rms_m") is not None:
                        row["unconstrained_rms_cm"] = 100 * stats["unconstrained_rms_m"]
                        row["unconstrained_mean_normal_error_deg"] = stats.get("unconstrained_mean_normal_error_deg")
                    rows.append(row)
    return rows


# Use V05's per-face angle bands for the mean-angle hint only.
TARGET_NORMAL_DEG = (15., PAIR_WARNING_LIMITS[0])


def mod4_status(mod4):
    if mod4.get("enabled") is False:
        return "已关闭"
    estimates = mod4.get("sensors") or {}
    if mod4.get("any_applied", any(info.get("applied") for info in estimates.values())):
        return "已补偿"
    return "已开启，未补偿" if estimates else "未估计"


def target_3d_conclusions(rows, sensors=None, mod4=None):
    """Summarize one segment, scheme and mode using the displayed units."""
    sensors = sensors or {}
    weak = _weak_face_minima(sensors)
    if not rows and not weak:
        return []

    def finite(value):
        return value is not None and isfinite(value)

    def cm(value):
        return f"{value:.2f} cm" if finite(value) else "暂无数据"

    notes = []
    issues = [row for row in rows if row["status"] in ("WARN", "FAIL")]
    corners = [row.get("corner_distance_cm") for row in rows]
    if issues:
        tag = "FAIL" if any(row["status"] == "FAIL" for row in issues) else "WARN"
        if len(issues) == 1:
            row = issues[0]
            message = (f"{row['pair']} 角点距离 {cm(row.get('corner_distance_cm'))}，"
                       f"点面 RMS {cm(row.get('point_to_plane_rms_cm'))}，请复核。")
        else:
            values = "，".join(f"{row['pair']} {row['status']} {cm(row.get('corner_distance_cm'))}"
                              f" / {cm(row.get('point_to_plane_rms_cm'))}" for row in issues)
            message = f"请复核角点距离 / 点面 RMS，{values}。"
        for row in issues:
            worst = row.get("worst_direction_rms_cm")
            if finite(worst) and worst > 5:
                message += f" {row['pair']} 最差单向点面 RMS {worst:.3f} cm。"
        notes.append((tag, message))
    elif rows and all(map(finite, corners)) and all(
            row["status"] == "PASS" and finite(row.get("point_to_plane_rms_cm")) for row in rows):
        notes.append(("PASS", f"{len(rows)} 对共视雷达点面重合良好，最大角点偏差 {cm(max(corners))}。"))
    elif rows:
        notes.append(("", "角点或点面指标不完整，暂无法判断重合情况。"))

    angles = [(angle, row["pair"]) for row in rows if finite(angle := row.get("mean_normal_error_deg"))]
    if angles:
        angle, pair = max(angles)
        level = sum(angle > limit for limit in TARGET_NORMAL_DEG)
        tag, message = (("PASS", "平面方向一致"), ("WARN", "平面方向有偏差"), ("FAIL", "平面方向偏差较大"))[level]
        notes.append((tag, f"{message}，最大平均法向夹角 {angle:.2f}°（{pair}）。"))

    if weak:
        affected = "、".join(f"{sensor}（{n} 点）" for sensor, n in weak.items())
        notes.append(("WARN", f"{affected} 存在弱面，少于 {WEAK_FACE_MIN_INLIERS} 点，角点可能不稳。"))
    else:
        empty = {name for name, info in sensors.items() if info.get("roi_point_count", info.get("point_count")) == 0}
        visible = set()
        for row in rows:
            pair = row["pair"].split("-")
            if row.get("matched_planes", 3) == 3 and empty.isdisjoint(pair):
                visible.update(pair)
        count = len(visible)
        tag, coverage = ("PASS", f"{count} 台雷达有效共视") if count >= 2 else ("WARN", "有效共视不足")
        notes.append((tag, f"{coverage}，Mod-4 去锯齿{mod4_status(mod4 or {})}。"))
    improved, averages = [], []
    for key, label in (("corner_distance_cm", "角点距离"), ("point_to_plane_rms_cm", "点面 RMS")):
        changes = [row[key] - row["factory_" + key] for row in rows
                   if finite(row.get(key)) and finite(row.get("factory_" + key))]
        if changes and len(changes) == len(rows) and max(changes) < 0:
            improved.append(label)
        elif len(changes) == len(rows) and sum(v < 0 for v in changes) > len(rows) / 2 and sum(changes) < 0:
            averages.append(f"{label}平均降低 {cm(-sum(changes) / len(changes))}")
    if improved:
        notes.append(("", f"相对原厂，全部 {len(rows)} 对的{'和'.join(improved)}均降低。"))
    if averages:
        notes.append(("", "相对原厂，" + "，".join(averages) + "。"))
    comparisons = []
    for row in issues:
        main, independent = row.get("point_to_plane_rms_cm"), row.get("unconstrained_rms_cm")
        if finite(main) and finite(independent) and main >= independent + .3:
            comparisons.append((main - independent, row["pair"], independent))
    if comparisons:
        difference, pair, rms = max(comparisons)
        notes.append(("", f"{pair} 独立拟合 RMS {cm(rms)}，比正交拟合低 {cm(difference)}，正交约束可能放大偏差。"))
    return notes


def build_mod4_info(report) -> dict:
    target = report.get("_gui", {}).get("target_eval", report.get("target_eval", {})) if isinstance(report, dict) else {}
    mod4 = target.get("mod4_desawtooth") if isinstance(target, dict) else None
    if not isinstance(mod4, dict):
        return dict(enabled=bool(report.get("parameters", {}).get("enable_mod4_desawtooth", True)) if isinstance(report, dict) else True,
                    any_applied=False, sensors={}, summary="Mod-4 去锯齿：未估计", rows=[])
    enabled = bool(mod4.get("enabled", True))
    sensors = mod4.get("sensors", {})
    rows = []
    for sensor in AIRY_SENSORS:
        info = sensors.get(sensor)
        if not info:
            continue
        applied = bool(info.get("applied"))
        status_text = ("已补偿" if enabled else "已关闭") if applied else "clean <6 mm"
        rows.append(dict(
            sensor=sensor,
            ptp_mm=info.get("ptp_mm"),
            n_blocks=info.get("n_blocks"),
            mod4_mm=", ".join(f"{float(v):+.2f}" for v in info.get("mod4_mm", ())),
            status=status_text,
        ))
    return dict(
        enabled=enabled,
        any_applied=bool(mod4.get("any_applied", False)),
        sensors=sensors,
        summary=mod4.get("summary") or format_mod4_summary(mod4, enabled=enabled),
        rows=rows,
    )


def _html_table(title, columns, rows):
    header = "".join(f'<th scope="col">{escape(label)}</th>' for _, label in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = escape(display(row.get(key)))
            cells.append(f'<td class="status {value}">{value}</td>' if key == "status" else f"<td>{value}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    content = ('<div class="scroll"><table><thead><tr>' + header + "</tr></thead><tbody>"
               + "".join(body) + "</tbody></table></div>") if body else "<p>无数据</p>"
    return f"<h3>{escape(title)}</h3>{content}"


def _html_report(report):
    lidar = build_four_lidars_rows(report)
    base = build_base_link_rows(report)
    mod4 = build_mod4_info(report)
    summary = summarize_delivery_status(report)
    target = summary["target"]
    convergence = escape(summary["convergence"]).replace("\n", "<br>")
    bag = escape(display(report.get("parameters", {}).get("bag")))
    mod4_columns = (("sensor", "Airy 雷达"), ("ptp_mm", "锯齿峰峰值 (mm)"), ("n_blocks", "有效块数"),
                    ("mod4_mm", "4 相位偏置 (mm)"), ("status", "补偿状态"))
    sections = (
        ("质量门禁", GATE_COLUMNS, build_gate_rows(report)),
        ("四雷达标定诊断", (("condition_number", "18×18 条件数"), ("rank", "秩"), ("iterations", "迭代"),
                              ("convergence_status", "收敛"), ("zero_leakage", "零泄漏"),
                              ("leak_counts", "泄漏计数")), [lidar["summary"]]),
        ("四雷达相对 /tf_static 修正量", CORRECTION_COLUMNS, lidar["corrections"]),
        ("起止与全部静止自检", STATIC_COLUMNS, lidar["static"]),
        ("base_link ← sensor_kit_base_link 外参", POSE_COLUMNS, [base["extrinsics"]] if base["extrinsics"] else []),
        ("base_link 关键帧", KEYFRAME_COLUMNS, [base["keyframes"]] if base["keyframes"] else []),
        ("base_link 轮速内参", WHEEL_COLUMNS, [base["wheel_intrinsics"]] if base["wheel_intrinsics"] else []),
        ("base_link 运动残差", MOTION_COLUMNS, base["motion"]),
        ("base_link 地面残差", GROUND_COLUMNS, base["ground"]),
        ("Airy 四通道去锯齿（Mod-4）", mod4_columns, mod4["rows"]),
        ("V05 靶标双口径对比", TARGET_COLUMNS, build_target_rows(report)),
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>APS 标定验收报告</title><style>
body{{font:15px system-ui,sans-serif;color:#1d2f40;background:#f3f6f8;margin:0}}
main{{max-width:1440px;margin:auto;padding:28px}}header{{padding:20px 24px;background:#163349;color:#fff;border-radius:8px}}
h1{{margin:0}}h3{{margin:28px 0 8px}}p{{overflow-wrap:anywhere}}
.scroll{{overflow-x:auto;border:1px solid #d7e1e8;border-radius:6px}}
table{{width:100%;border-collapse:collapse;background:#fff;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #e2eaf0}}th{{background:#e7eef4}}
tr:nth-child(even) td:not(.status){{background:#f7f9fb}}td{{white-space:nowrap}}td:last-child{{white-space:normal}}
.status{{font-weight:700}}.PASS{{color:#075b38;background:#e1f4e9}}.WARN{{color:#794b07;background:#fff0cd}}
.FAIL{{color:#972a2a;background:#ffe4e4}}.badge{{border-radius:4px;padding:3px 10px;font-size:.62em}}
</style></head><body><main><header><h1>APS 标定验收报告 <span class="badge status {summary['dynamic_status']}">{summary['dynamic_text']}</span>
<span class="badge status {target['status']}">{target['text']}</span></h1>
<p>录包 {bag}</p><strong>核心收敛指标速览</strong><p>{convergence}</p></header>{''.join(_html_table(*section) for section in sections)}</main></body></html>
"""


def _publish_files(export_dir, payloads):
    directory = writable_output(export_dir)
    paths = {name: directory / name for name in payloads}
    with output_lock(directory), TemporaryDirectory(dir=directory) as staging:
        for name in paths:
            (Path(staging) / name).write_bytes(payloads[name])
        for name, path in paths.items():
            (Path(staging) / name).replace(path)
    return paths


def export_diagnostics(report, export_dir):
    raw = {key: value for key, value in report.items() if key != "_gui"}
    paths = _publish_files(export_dir, {
        "diagnostic_report.json": json.dumps(raw, ensure_ascii=False, indent=2, allow_nan=False).encode(),
        "diagnostic_report.html": _html_report(report).encode(),
    })
    return dict(calibration_report_html=paths["diagnostic_report.html"])


def export_delivery_bundle(report, export_dir) -> dict:
    """Publish the delivery YAMLs, source report JSON, and a self-contained HTML review."""
    raw = {key: value for key, value in report.items() if key != "_gui"}
    gui = report.get("_gui", {})
    delivery = gui.get("calibration_yaml")
    if delivery is None:
        path = report.get("artifacts", {}).get("sensor_kit_calibration")
        if not path:
            raise FileNotFoundError("报告未关联 sensor_kit_calibration.yaml")
        delivery = Path(path).read_bytes()
    payloads = {
        "sensor_kit_calibration.yaml": delivery,
        "calibration_report.json": (json.dumps(raw, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
        "calibration_report.html": _html_report(report).encode(),
    }
    tf_static = gui.get("calibrated_tf_static")
    tf_yaml = gui.get("calibrated_tf_static_yaml")
    if tf_static is None:
        artifacts = report.get("artifacts", {})
        source = gui.get("report_path") or artifacts.get("calibration_report")
        parent = Path(source).parent if source else Path.cwd()
        tf_static = _find_calibrated_tf_static(parent, artifacts)
        if tf_static:
            tf_yaml = tf_static.read_bytes()
    if tf_static is not None:
        payloads[tf_static.name] = tf_yaml
    paths = _publish_files(export_dir, payloads)
    exported = dict(sensor_kit_calibration=paths["sensor_kit_calibration.yaml"],
                    calibration_report=paths["calibration_report.json"],
                    calibration_report_html=paths["calibration_report.html"])
    if tf_static is not None:
        exported["calibrated_tf_static"] = paths[tf_static.name]
    return exported


export_calibration_bundle = export_delivery_bundle
