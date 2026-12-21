"""Calibration report, worker protocol, CLI, and real Tk integration tests."""
from copy import deepcopy
import gc
import json
from math import pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from time import monotonic, sleep
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from calib._calibration_runtime import CalibrationCancelled, ReadOnlySourceError, default_workers
from calib.target_eval import evaluate_segment_target, load_roi_overrides
from gui import state
from gui.jobs import BackgroundJob
from scripts.launch_gui import parse_args
from test_base_link_pipeline import motion_fixture
from test_target_eval import fixture


ROOT = Path(__file__).resolve().parents[1]
REGRESSION_REPORT = ROOT / "outputs/regression_135517/calibration_report.json"
DELIVERY_YAML = b"base_link:\n  sensor_kit_base_link: {x: 0, y: 0, z: 1, roll: 0, pitch: 0, yaw: 0}\n"


def make_report(directory, *, scenes=False):
    (directory / "sensor_kit_calibration.yaml").write_bytes(DELIVERY_YAML)
    (directory / "calibrated_extrinsics.yaml").write_text("{}", encoding="utf-8")
    (directory / "tracks").mkdir()
    np.savez(directory / "tracks/tf_static.npz", front=np.eye(4))

    def stats(count, rms):
        return {group: dict(count=count, rms_mm=rms) for group in ("overall", "ground", "structure")}

    static = dict(z_span_rms_cm=dict(tf_static=1.5, calibrated=1.0), point_to_plane=dict(pairs={
        "left-top": dict(tf_static=stats(3, 12), calibrated=stats(3, 4)),
        "right-top": dict(tf_static=stats(1, 16), calibrated=stats(1, 8)),
    }))
    metrics = dict(corner_distance_m=.05, dx=.03, dy=-.04, dz=0, mean_normal_error_deg=1.2,
                   point_to_plane_rms_m=.013, reference_to_source_point_to_plane_rms_m=.011,
                   source_to_reference_point_to_plane_rms_m=.013, chamfer_distance_m=.008, quality="WARNING")
    modes = {mode: dict(pairs={"left-top": metrics}) for mode in state.MODES}
    segments = [dict(segment_id=2, candidates={scheme: modes for scheme in state.SCHEMES})]
    mod4 = dict(enabled=True, any_applied=True, sensors={"left": dict(ptp_mm=12.34, applied=True)})
    if scenes:
        clouds, mounts = fixture()
        mounts["suggested"] = mounts["calibrated"]
        segments = [
            evaluate_segment_target(clouds, mounts, segment_id=segment,
                                    output_dir=directory / "target_eval/scenes" / str(segment),
                                    mod4_desawtooth=mod4)
            for segment in (2, 3)
        ]
    score = dict(motion=dict(adapted=dict(all=dict(n=7, translation_rms_cm=.3, yaw_rms_deg=.2))),
                 ground=dict(top=dict(count=4, median_abs_z_cm=.7)))
    static_metrics = {
        name: dict(tf_static=dict(point_to_plane_rms_mm=137.4, z_span_rms_cm=2.2, supported_pairs=5),
                   calibrated=dict(point_to_plane_rms_mm=27.3, z_span_rms_cm=1.35, supported_pairs=5))
        for name in ("start_end", "all")
    }
    keys = dict(total=20, straight=4, left_turn=8, right_turn=8)
    gates = dict(
        zero_leakage=dict(status="PASS", leak_counts=dict(train=0)),
        four_lidars_convergence=dict(status="PASS", iterations=14),
        four_lidars_condition=dict(status="PASS", rank=18, condition_number=660.44, warn_above=100000),
        static_self_check=dict(status="PASS", metrics=static_metrics, issues=[]),
        base_link_keyframes=dict(status="PASS", counts=keys, missing_directions=[]),
        target_eval=dict(status="PASS"),
    )
    report = dict(
        schema_version=1, overall_status="PASS", gates=gates,
        artifacts=dict(sensor_kit_calibration="/old/path/sensor_kit_calibration.yaml",
                       four_lidars={"tracks/tf_static.npz": "/old/path/tf_static.npz"}),
        parameters=dict(bag="<test&bag>"),
        transform_sources=dict(imu_and_base="calibrated"),
        four_lidars=dict(
            training=dict(information=dict(condition_number=660.44, rank=18), iterations=14,
                          flat_ground_constraint=dict(enabled=True, applied=True, reference="top",
                                                      requested_weight=.6, interval_count=2),
                          correction_from_tf_static=dict(left=dict(delta_roll_deg=3, delta_pitch_deg=4,
                                                                   delta_yaw_deg=0, delta_x_cm=2,
                                                                   delta_y_cm=-1, delta_z_cm=.25))),
            zero_leakage=dict(leak_count=0, zero_leakage=True), static_self_check=dict(start_end=static, all=static)),
        base_link=dict(candidate=dict(x=1, y=2, z=3, roll=pi / 2, pitch=0, yaw=-pi / 4),
                       keyframes=keys,
                       wheel_intrinsics=dict(s_omega=1.05, b_v=-.01, s_v=1.01, wheel_offset_s=.03),
                       self_check=score, holdout_scores=score),
        target_eval=dict(status="PASS", segments=segments, mod4_desawtooth=mod4))
    path = directory / "calibration_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def until(condition, *, step=lambda: None, timeout=8):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        step()
        if condition():
            return
        sleep(.01)
    raise AssertionError("后台任务超时")


class GUIReportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = make_report(self.root)
        self.report = state.load_report(self.path)

    def test_acceptance_order_coverage_and_scope(self):
        report = self.report
        gates = report["gates"]
        gates.update(sensor_health=dict(status="PASS"), per_lidar_consistency=dict(status="PASS"),
                     holdout_regression=dict(status="PASS", checked=36))
        report["base_link"]["self_check"]["ground"]["top"]["median_z_cm"] = .3
        segments = report["target_eval"]["segments"]
        pairs = segments[0]["candidates"]["calibrated"]["locked_native_planes"]["pairs"]
        pairs.update({k: dict(status="PASS") for k in
                      ("front-top", "left-front", "front-right", "left-top", "right-top")})
        segments.append(deepcopy(segments[0]))
        names = ["各雷达健康度", "地面高度与贴地", "base_link 质量", "静止点云重合度", "静态靶标复验", "跨包盲测"]
        rows = state.build_acceptance_rows(report)
        self.assertEqual([r["item"] for r in rows], names)
        self.assertEqual(rows[0]["result"], "前、左、右雷达正常，误差均衡")
        self.assertEqual(rows[4]["result"], "5/5 可共视对")
        self.assertIn("10/10 次观测通过", rows[4]["details"])
        for noise in ("left-right", "原厂外参修正量", "V05", "S="):
            self.assertNotIn(noise, str(rows))
        report["base_link"]["holdout_scores"] = None
        gates["holdout_regression"] = dict(status="SKIPPED", checked=0)
        self.assertEqual([r["item"] for r in state.build_acceptance_rows(report)], names[:-1])
        segments.pop()
        del pairs["right-top"]
        target = state.build_acceptance_rows(report)[0]
        self.assertEqual(target["status"], "REVIEW")
        self.assertIn("4/5 可共视对", target["result"])
        self.assertIn("缺少 right-top", target["details"])
        self.assertNotIn("left-right", target["details"])

    def test_acceptance_diagnostic_bubbling_and_complete_decision(self):
        report = self.report
        gates = report["gates"]
        self.assertFalse(any(r["kind"] == "diagnostic" for r in state.build_acceptance_rows(report)))
        gates["four_lidars_condition"].update(status="FAIL", condition_number=None)
        gates["zero_leakage"].update(status="WARN", leak_counts=dict(train=1))
        del gates["four_lidars_convergence"]["iterations"]
        rows = state.build_acceptance_rows(report)
        self.assertEqual([r["item"] for r in rows[:3]], ["四雷达 18×18 条件数", "零泄漏", "四雷达收敛"])
        self.assertTrue(all(r["kind"] == "diagnostic" and r["advice"] != "—" for r in rows[:3]))
        self.assertIn("缺少", rows[2]["result"])
        self.assertEqual(state.delivery_decision(report, rows), "FAIL")
        del gates["zero_leakage"]
        self.assertEqual(state.build_acceptance_rows(report)[1]["item"], "零泄漏")

    def test_acceptance_incomplete_legacy_diagnostics(self):
        raw = json.loads(self.path.read_text())
        del raw["gates"]["four_lidars_convergence"]["status"]
        raw["gates"]["zero_leakage"]["leak_counts"]["train"] = None
        del raw["gates"]["four_lidars_condition"]["rank"]
        self.path.write_text(json.dumps(raw))
        report = state.load_report(self.path)
        rows = state.build_acceptance_rows(report)
        self.assertEqual([r["status"] for r in rows[:3]], ["WARN"] * 3)
        self.assertTrue(all(r["kind"] == "diagnostic" for r in rows[:3]))
        self.assertEqual(state.delivery_decision(report, rows), "WARN")
        self.assertEqual(raw["gates"], report["gates"])

    def test_acceptance_target_marginal_excess(self):
        self.report["gates"]["target_eval"]["status"] = "WARN"
        pairs = self.report["target_eval"]["segments"][0]["candidates"]["calibrated"]["locked_native_planes"]["pairs"]
        pairs.update({k: dict(status="PASS") for k in state.VISIBLE_PAIRS})
        for value, expected in ((.05004, "5.004 cm"), (.056, "5.60 cm")):
            pairs["front-left"].update(status="WARN", worst_direction_rms_m=value,
                                      checks=dict(worst_direction_rms_m="WARN"))
            row = state.build_acceptance_rows(self.report)[0]
            self.assertIn("5/5 可共视对", row["result"])
            self.assertIn(expected, row["result"])
            self.assertNotIn("left-right", row["details"])
            self.assertEqual(row["advice"], "查看静态靶标 3D 复验，适当收缩ROI")

    def test_acceptance_ground_motion_and_directions(self):
        report = self.report
        base = report["base_link"]
        base["self_check"]["ground"] = dict(top=dict(median_z_cm=.2), left=dict(median_z_cm=-.35))
        base["holdout_scores"]["motion"]["adapted"]["all"].update(translation_rms_cm=.56,
                                                                   lateral_residual_rms_mps=.0031)
        def row(item):
            return next(r for r in state.build_acceptance_rows(report) if r["item"] == item)

        self.assertEqual(row("地面高度与贴地")["result"], "雷达间差 1.0 cm · 贴地偏差 0.35 cm")
        for height, status in [(2., "PASS"), (-2.01, "REVIEW"), (5., "REVIEW"), (-5.01, "WARN")]:
            base["self_check"]["ground"]["left"]["median_z_cm"] = height
            self.assertEqual(row("地面高度与贴地")["status"], status)
        self.assertEqual(report["overall_status"], "PASS")
        for term in ("盲测平移 0.56 cm", "0.31 cm/s", "20组", "直行4", "左转8", "右转8"):
            self.assertIn(term, row("base_link 质量")["result"])
        base["holdout_scores"]["motion"]["adapted"]["all"]["lateral_residual_rms_mps"] = .04
        report["gates"]["base_link_keyframes"].update(status="WARN", missing_directions=["left_turn"])
        self.assertIn("8 字路线", row("base_link 质量")["advice"])
        self.assertIn("检查轮速与打滑", row("base_link 质量")["advice"])

    def test_delivery_scopes_and_primary_faces(self):
        report = self.report
        gates = report["gates"]
        report["overall_status"] = gates["target_eval"]["status"] = "WARN"
        segment = report["target_eval"]["segments"][0]
        locked = segment["candidates"]["calibrated"]["locked_native_planes"]["pairs"]
        locked["left-top"].update(point_to_plane_rms_m=.0603, matched_planes=3,
                                  matches=[dict(quality=s) for s in ("PASS", "PASS", "WARNING")])
        locked["front-top"] = dict(status="PASS", plane_metrics=[dict(status="PASS")] * 3)
        summary = state.summarize_delivery_status(report)
        self.assertEqual(summary["dynamic_text"], "动态标定 PASS")
        self.assertEqual(summary["target"]["text"], "靶标复验 WARN (1/2 次观测通过，唯一覆盖 2/6 对)")
        self.assertEqual(report["overall_status"], "WARN")
        detail = state.build_gate_rows(report)[-1]["details"]
        self.assertIn("1/2 次观测通过（5/6 面），仅段 2 left-top 点面 RMS 6.03 cm（超 5.0 cm）", detail)
        self.assertIn("18×18 条件数 660.44", summary["convergence"])
        locked.pop("left-top")
        report["overall_status"] = gates["target_eval"]["status"] = "PASS"
        self.assertEqual(state.summarize_delivery_status(report)["target"]["text"], "靶标复验 PASS (1/1 次观测通过，唯一覆盖 1/6 对)")
        gates["base_link_keyframes"]["status"] = "SKIPPED"
        summary = state.summarize_delivery_status(report)
        self.assertEqual(summary["dynamic_status"], "PASS")
        self.assertIn("base_link 已跳过", summary["convergence"])
        gates["static_self_check"]["status"] = "WARN"
        self.assertEqual(state.summarize_delivery_status(report)["dynamic_status"], "WARN")
        gates["zero_leakage"]["status"] = "FAIL"
        self.assertEqual(state.summarize_delivery_status(report)["dynamic_status"], "FAIL")

    def test_legacy_delivery_without_faces_or_gates(self):
        summary = state.summarize_delivery_status({"overall_status": "PASS"})
        self.assertEqual(summary["target"]["text"], "靶标复验 SKIPPED")
        self.assertEqual(summary["dynamic_status"], "WARN")
        self.assertIn("—", summary["convergence"])
        segment = self.report["target_eval"]["segments"][0]
        segment["candidates"]["calibrated"].pop("locked_native_planes")
        self.report["gates"]["target_eval"]["status"] = "WARN"
        summary = state.summarize_delivery_status(self.report)
        self.assertEqual(summary["target"]["text"], "靶标复验 WARN (0/1 次观测通过，唯一覆盖 1/6 对)")
        self.assertIsNone(summary["target"]["total_planes"])
        self.assertIn("0/1 次观测通过，", state.build_gate_rows(self.report)[-1]["details"])

    def test_comparison_uses_same_mode_and_scheme(self):
        segment = self.report["target_eval"]["segments"][0]
        segment["candidates"]["tf_static"]["locked_native_planes"]["pairs"]["left-top"].update(
            corner_distance_m=.08, point_to_plane_rms_m=.04)
        for row in state.build_target_rows(self.report):
            if row["scheme"] == "tf_static":
                self.assertNotIn("factory_corner_distance_cm", row)
            elif row["mode"] == "locked_native_planes":
                self.assertEqual(row["factory_corner_distance_cm"], 8)
                self.assertEqual(row["factory_point_to_plane_rms_cm"], 4)
            else:
                self.assertEqual(row["factory_corner_distance_cm"], 5)
            self.assertNotIn("unconstrained_rms_cm", row)

    def test_load_and_four_lidars_units_and_pooled_rms(self):
        paths = self.report["_gui"]
        self.assertEqual(paths["sensor_kit_calibration"], self.root / "sensor_kit_calibration.yaml")
        self.assertEqual(paths["calibrated_extrinsics"], self.root / "calibrated_extrinsics.yaml")
        self.assertEqual(paths["tf_static"], self.root / "tracks/tf_static.npz")
        result = state.build_four_lidars_rows(self.report)
        self.assertEqual(result["summary"]["condition_number"], 660.44)
        self.assertEqual(result["summary"]["iterations"], 14)
        self.assertEqual(result["summary"]["zero_leakage"], "PASS")
        self.assertEqual(result["summary"]["leak_counts"], {"train": 0})
        self.assertEqual(result["corrections"][0]["rotation_deg"], 0)
        left = result["corrections"][1]
        self.assertEqual((left["dx_mm"], left["dy_mm"], left["dz_mm"]), (20, -10, 2.5))
        self.assertAlmostEqual(left["rotation_deg"], 4.999634, places=5)
        self.assertEqual(len(result["static"]), 4)
        self.assertAlmostEqual(result["static"][0]["ground_rms_mm"], sqrt((3 * 12**2 + 16**2) / 4))
        self.assertEqual(result["static"][-1]["z_span_rms_cm"], 1)

    def test_flat_ground_summary(self):
        training = self.report["four_lidars"]["training"]
        for diagnostic, expected in (
                (dict(enabled=True, applied=True, reference="top", requested_weight=.6, interval_count=2),
                 "top 参考 λ=0.6（已启用，2 段）"),
                (dict(enabled=False, applied=False), "已关闭"),
                (dict(enabled=True, applied=False), "已跳过（平地帧不足）"),
                (None, "未记录")):
            with self.subTest(diagnostic=diagnostic):
                training["flat_ground_constraint"] = diagnostic
                summary = state.build_four_lidars_rows(self.report)["summary"]
                self.assertEqual(summary["flat_ground_constraint"], f"平地共面约束：{expected}")

    def test_base_link_ground_conclusion_uses_local_height_and_report(self):
        ground = {sensor: dict(median_z_cm=.7) for sensor in state.SENSORS}
        metrics = dict(z_median=12., z_max=22., window_dz_max=3.2)
        [(status, text)] = state.base_link_conclusions(metrics, {}, ground)
        self.assertEqual(status, "PASS")
        self.assertIn("0.70 cm", text)
        self.assertIn("3.20 cm", text)
        self.assertEqual(state.base_link_conclusions({}, {}, ground)[0][0], "PASS")
        self.assertEqual(state.base_link_conclusions(metrics, {}, {})[0][0], "PASS")
        self.assertEqual(state.base_link_conclusions(dict(metrics, window_dz_max=6.), {}, ground)[0][0],
                         "WARN")
        self.assertEqual(state.base_link_conclusions(metrics, {}, {"front": dict(median_z_cm=-6.)})[0][0],
                         "FAIL")
        self.assertEqual(state.base_link_conclusions(dict(z_median=12., z_max=22.), {}, {}), [])

    def test_base_link_pose_wheels_keyframes_and_residuals(self):
        base = state.build_base_link_rows(self.report)
        self.assertEqual(base["extrinsics"], dict(x_m=1, y_m=2, z_m=3, roll_deg=90, pitch_deg=0, yaw_deg=-45))
        self.assertEqual(list(base["keyframes"].values()), [20, 4, 8, 8])
        self.assertEqual(base["wheel_intrinsics"]["wheel_offset_s"], .03)
        self.assertEqual({row["scope"] for row in base["motion"]}, {"自检", "跨包盲测"})
        self.assertEqual(base["ground"][1]["median_abs_z_cm"], .7)
        skipped = deepcopy(self.report)
        skipped["base_link"] = {"status": "skipped"}
        self.assertEqual(state.build_base_link_rows(skipped)["extrinsics"]["z_m"], 1)

    def test_target_both_modes_schemes_and_units(self):
        rows = state.build_target_rows(self.report)
        self.assertEqual(rows, state.build_target_rows(self.report["target_eval"]))
        self.assertEqual({(row["scheme"], row["mode"]) for row in rows},
                         {(scheme, mode) for scheme in state.SCHEMES for mode in state.MODES})
        row = rows[0]
        self.assertEqual((row["segment_id"], row["pair"], row["status"]), (2, "left-top", "WARN"))
        self.assertEqual([row[key] for key in ("dx_cm", "dy_cm", "dz_cm", "corner_distance_cm")], [3, -4, 0, 5])
        self.assertEqual(row["mean_normal_error_deg"], 1.2)
        self.assertAlmostEqual(row["point_to_plane_rms_cm"], 1.3)
        self.assertAlmostEqual(row["source_to_reference_rms_cm"], 1.3)
        self.assertAlmostEqual(row["reference_to_source_rms_cm"], 1.1)
        self.assertAlmostEqual(row["chamfer_distance_cm"], .8)

    def test_target_conclusions_pass_angles_and_mod4(self):
        first = dict(state.build_target_rows(self.report)[0], status="PASS")
        second = dict(first, pair="front-top", corner_distance_cm=2.5)
        sensors = dict(front=dict(plane_inliers=[100, 101, 200]), right=dict(point_count=2000))
        for angle, expected in ((15., "PASS"), (15.01, "WARN"), (25., "WARN"), (25.01, "FAIL")):
            with self.subTest(angle=angle):
                rows = [first, dict(second, mean_normal_error_deg=angle)]
                overlap, normal, coverage = state.target_3d_conclusions(rows, sensors, dict(any_applied=True))
                self.assertEqual((overlap[0], normal[0], coverage[0]), ("PASS", expected, "PASS"))
                self.assertIn("2 对", overlap[1])
                self.assertIn("5.00 cm", overlap[1])
                self.assertIn("front-top", normal[1])
                self.assertIn(f"{angle:.2f}°", normal[1])
                self.assertIn("3 台", coverage[1])
                self.assertIn("已补偿", coverage[1])
        for mod4, label in ((None, "未估计"), (dict(enabled=False, any_applied=True), "已关闭"),
                            (dict(enabled=True, sensors={"left": dict(applied=False)}), "未补偿")):
            self.assertIn(label, state.target_3d_conclusions([first], sensors, mod4)[-1][1])

    def test_target_conclusions_fail_warn_and_weak_faces(self):
        warn = state.build_target_rows(self.report)[0]
        fail = dict(warn, pair="right-top", status="FAIL", point_to_plane_rms_cm=9.32)
        sensors = dict(left=dict(plane_inliers=[100, 99, 101]), right=dict(weak_face=True, min_plane_inliers=48))
        overlap, normal, weak = state.target_3d_conclusions([warn], sensors)
        self.assertEqual((overlap[0], normal[0], weak[0]), ("WARN", "PASS", "WARN"))
        for token in ("left-top", "5.00 cm", "点面 RMS 1.30 cm"):
            self.assertIn(token, overlap[1])
        for token in ("left", "99", "right", "48", "弱面"):
            self.assertIn(token, weak[1])
        worst = state.target_3d_conclusions([warn, fail])[0]
        self.assertEqual(worst[0], "FAIL")
        self.assertIn("left-top", worst[1])
        self.assertIn("right-top", worst[1])
        self.assertIn("9.32 cm", worst[1])
        self.assertEqual(state.target_3d_conclusions([], sensors), [weak])

    def test_target_conclusions_empty_or_missing_measurements(self):
        self.assertEqual(state.target_3d_conclusions([]), [])
        row = dict(pair="left-top", status="FAIL", mean_normal_error_deg=float("nan"),
                   corner_distance_cm=None, point_to_plane_rms_cm=float("inf"), matched_planes=0)
        issue, coverage = state.target_3d_conclusions([row])
        self.assertIn("暂无数据", issue[1])
        self.assertEqual(coverage[0], "WARN")
        incomplete, coverage = state.target_3d_conclusions(
            [dict(row, status="—", matched_planes=3)], dict(left=dict(point_count=0)))
        self.assertIn("不完整", incomplete[1])
        self.assertEqual(coverage[0], "WARN")

    def test_gate_details_are_localized(self):
        def details():
            return {row["gate"]: row["details"] for row in state.build_gate_rows(self.report)}

        self.assertEqual(details(), {
            "零泄漏": "训练帧零泄漏（0 帧）",
            "四雷达收敛": "14 轮迭代收敛",
            "四雷达 18×18 条件数": "满秩 18/18 · 条件数 660.44（阈值 ≤ 100000）",
            "静止自检": "起止静止 5 对共视 · 点面 RMS 137.4 → 27.3 mm · 共地面 z_span 2.20 → 1.35 cm；"
                       "全部静止 5 对共视 · 点面 RMS 137.4 → 27.3 mm · 共地面 z_span 2.20 → 1.35 cm",
            "base_link 关键帧": "共 20 组（直行 4 · 左转 8 · 右转 8），各方向激励均衡",
            "V05 靶标复验": "1 段靶标全部通过（已启用 Mod-4 去锯齿）；唯一覆盖 1/6 对；"
                            "未直接覆盖 front-left、front-right、front-top、left-right、right-top",
        })

        gates = self.report["gates"]
        gates["zero_leakage"].update(status="FAIL", leak_counts=dict(train=2, holdout=1))
        gates["four_lidars_convergence"].update(status="FAIL")
        gates["four_lidars_condition"].update(status="FAIL", rank=16, condition_number=None)
        gates["base_link_keyframes"].update(status="WARN", missing_directions=["right_turn"],
                                            counts=dict(total=14, straight=6, left_turn=7, right_turn=0))
        gates["static_self_check"].update(status="WARN", issues=[
            "start_end: z_span_rms_cm increased from factory TF",
            "all: fewer than five LiDAR pairs have shared point-to-plane matches",
            "all: point_to_plane_rms_mm increased from factory TF",
            "all: supported LiDAR pairs do not connect all four sensors",
            "Missing a sampled start or end stationary interval",
        ])
        scope = gates["static_self_check"]["metrics"]
        scope["start_end"]["tf_static"].update(z_span_rms_cm=1.04, point_to_plane_rms_mm=100.8)
        scope["start_end"]["calibrated"].update(z_span_rms_cm=1.62, point_to_plane_rms_mm=33.9)
        scope["all"]["calibrated"].update(supported_pairs=3, point_to_plane_rms_mm=146.2)
        gates["target_eval"].update(status="WARN")
        localized = details()
        self.assertEqual(localized["零泄漏"], "检测到 3 帧数据泄漏")
        self.assertEqual(localized["四雷达收敛"], "未收敛（14 轮）")
        self.assertIn("秩不足 16/18 · 条件数不可用", localized["四雷达 18×18 条件数"])
        self.assertEqual(localized["base_link 关键帧"],
                         "共 14 组（直行 6 · 左转 7 · 右转 0），缺少右转激励，建议采集左右转均衡的 8 字路线")
        self.assertIn("请在 3D 复验页核查", localized["V05 靶标复验"])
        for expected in (
            "起止静止共地面高度差 z_span 高于原厂（1.04 → 1.62 cm），但点面 RMS 已由 100.8 降至 33.9 mm",
            "全部静止仅 3 对共视（至少需要 5 对）", "全部静止点面 RMS 较原厂增大（137.4 → 146.2 mm）",
            "共视雷达对未连通全部四颗雷达", "缺少起始或结束静止段的采样",
        ):
            self.assertIn(expected, localized["静止自检"])
        self.assertNotIn("increased from factory TF", localized["静止自检"])
        target = self.report["_gui"]["target_eval"]
        gates["target_eval"].update(status="PASS")
        target.update(segments=[{}, {}], mod4_desawtooth=dict(enabled=False))
        self.assertEqual(details()["V05 靶标复验"], "2 段靶标全部通过")
        gates["target_eval"].update(status="SKIPPED")
        target.update(segments=[])
        self.assertEqual(details()["V05 靶标复验"], "无中间靶标静止段（已跳过）")

    def test_target_gate_explains_weak_face_for_current_and_legacy_reports(self):
        report = self.report
        report["gates"]["target_eval"]["status"] = "FAIL"
        target = report["_gui"]["target_eval"]
        weak_sensor = dict(plane_count=3, plane_inliers=[404, 198, 69])
        target["segments"] = [dict(segment_id=3, candidates=dict(calibrated={
            mode: dict(sensors={"left": weak_sensor}) for mode in state.MODES
        }))]
        for fields in ({}, dict(weak_face=True, min_plane_inliers=69, vote_fallback=True)):
            weak_sensor.update(fields)
            row = next(row for row in state.build_gate_rows(report) if row["gate"] == "V05 靶标复验")
            self.assertEqual(row["status"], "FAIL")
            self.assertEqual(row["details"].count("段 3 left 最小面仅 69 点"), 1)
            for text in ("遮挡", "弱面退化", "角点偏差不能单独判定标定异常", "优先参考视角完整的静止段"):
                self.assertIn(text, row["details"])

    def test_offline_bundle_and_html_escaping(self):
        exported = state.export_calibration_bundle(self.report, self.root / "bundle")
        self.assertEqual(exported["sensor_kit_calibration"].read_bytes(), DELIVERY_YAML)
        self.assertEqual(json.loads(exported["calibration_report"].read_text(encoding="utf-8")),
                         json.loads(self.path.read_text(encoding="utf-8")))
        html = exported["calibration_report_html"].read_text(encoding="utf-8")
        for text in (*(state.GATES[key] for key in self.report["gates"]), "locked_native_planes", "free_reextract", "left-top",
                     "base_link", "18×18", "训练帧零泄漏（0 帧）", "14 轮迭代收敛", 'badge status PASS', '动态标定 PASS', '靶标复验 WARN (0/1 次观测通过，唯一覆盖 1/6 对)',
                     '核心收敛指标速览', '137.40 → 27.30 mm', '滑窗平移 RMS 0.30 cm', "&lt;test&amp;bag&gt;", "<style>"):
            self.assertIn(text, html)
        self.assertNotIn("<script", html)
        self.assertNotIn("<link", html)
        self.assertNotIn("<test&bag>", html)

    def test_export_delivery_bundle_includes_whole_vehicle_static_tf_yaml(self):
        name = "aps_005test_calibrated_tf_static.yaml"
        tf_static = self.root / name
        payload = b"# Autoware /tf_static\n" + DELIVERY_YAML
        tf_static.write_bytes(payload)
        # Backfilled legacy report has no artifact entry.
        report = state.load_report(self.path)
        self.assertEqual(report["_gui"]["calibrated_tf_static"], tf_static)
        exported = state.export_delivery_bundle(report, self.root / "bundle")
        self.assertEqual(exported["calibrated_tf_static"].name, name)
        self.assertEqual(exported["calibrated_tf_static"].read_bytes(), payload)

        # The recorded basename disambiguates a relocated delivery.
        raw = json.loads(self.path.read_text())
        raw["artifacts"]["calibrated_tf_static"] = f"/old/delivery/{name}"
        (self.root / "other_calibrated_tf_static.yaml").write_text("{}")
        self.path.write_text(json.dumps(raw))
        report = state.load_report(self.path)
        self.assertEqual(report["_gui"]["calibrated_tf_static"], tf_static)

    def test_invalid_report_and_missing_delivery(self):
        bad = self.root / "bad.json"
        bad.write_text('{"schema_version":1,"overall_status":"PASS"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "gates"):
            state.load_report(bad)
        (self.root / "sensor_kit_calibration.yaml").unlink()
        report = state.load_report(self.path)
        self.assertIsNone(report["_gui"]["sensor_kit_calibration"])
        with self.assertRaises(FileNotFoundError):
            state.export_calibration_bundle(report, self.root / "bundle")
        self.assertFalse((self.root / "bundle").exists())

    @unittest.skipUnless(REGRESSION_REPORT.exists(), "本机无 135517 回归产物，使用合成报告覆盖解析")
    def test_real_report(self):
        report = state.load_report(REGRESSION_REPORT)
        self.assertEqual(set(report["_gui"]["scenes"]), {"2", "3"})
        lidar = state.build_four_lidars_rows(report)
        self.assertEqual(lidar["summary"]["rank"], 18)
        self.assertAlmostEqual(lidar["static"][1]["overall_rms_mm"], 27.305925, places=5)
        rows = state.build_target_rows(report)
        self.assertEqual(len(rows), 8)
        self.assertEqual({row["pair"] for row in rows}, {"left-top", "right-top"})
        self.assertEqual(state.build_base_link_rows(report)["keyframes"]["total"], 20)


class GUIControllerTests(unittest.TestCase):
    def setUp(self):
        # Run after root.destroy (LIFO), before a later worker can finalize Tk objects.
        self.addCleanup(gc.collect)

    def test_launch_cli_parses_paths(self):
        args = parse_args(["--bag", "bag with spaces", "--report", "report.json"])
        self.assertEqual(vars(args), dict(bag=Path("bag with spaces"), report=Path("report.json")))
        self.assertEqual(vars(parse_args([])), dict(bag=None, report=None))

    def test_background_job_is_non_blocking_and_cancels_at_checkpoint(self):
        job = BackgroundJob()
        started = Event()
        owner = get_ident()

        def work(progress, cancelled):
            self.assertNotEqual(get_ident(), owner)
            progress("unit", .25, "working")
            started.set()
            until(cancelled)
            raise CalibrationCancelled()

        job.start(work)
        self.assertTrue(started.wait(2))
        self.assertTrue(job.busy)
        self.assertEqual(list(job.poll()), [("progress", ("unit", .25, "working"))])
        with self.assertRaises(RuntimeError):
            job.start(work)
        job.cancel()
        events = []
        until(lambda: not job.busy, step=lambda: events.extend(job.poll()))
        self.assertEqual(events[0][0], "error")
        self.assertIsInstance(events[0][1], CalibrationCancelled)
        job.start(lambda _progress, cancelled: cancelled())
        until(lambda: not job.busy, step=lambda: events.extend(job.poll()))
        self.assertEqual(events[-1], ("result", False))

    def test_base_link_chart_font_prefers_local_font_with_full_coverage(self):
        from gui.base_link_panel import CHART_TEXT, _chart_font

        noto = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        local = "/usr/share/fonts/truetype/local/cjk.ttf"
        windows = "/mnt/c/Windows/Fonts/msyh.ttc"
        coverage = {ord(char) for label, _ in CHART_TEXT.values()
                    for char in label + "×−" if ord(char) > 127}
        manager = SimpleNamespace(ttflist=[
            SimpleNamespace(name="Microsoft YaHei", fname=windows),
            SimpleNamespace(name="WenQuanYi", fname=local),
        ], addfont=lambda _: None)
        self.addCleanup(_chart_font.cache_clear)

        for expected, supported in ((noto, {noto, local, windows}),
                                    (local, {local, windows}), (windows, {windows}), (None, set())):
            with self.subTest(expected=expected):
                _chart_font.cache_clear()
                with patch("gui.base_link_panel.font_manager.fontManager", manager), \
                     patch("gui.base_link_panel.Path.is_file", lambda path: str(path) in (noto, local, windows)), \
                     patch("gui.base_link_panel.ft2font.FT2Font", side_effect=lambda path: SimpleNamespace(
                         get_charmap=lambda: coverage if path in supported else coverage - {ord("×")})):
                    font = _chart_font()
                self.assertEqual(font.get_file() if font else None, expected)

    def test_tk_base_link_viz_archives_json_and_skip(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"Tk 不可用 ({exc})")
        except tk.TclError as exc:
            self.skipTest(f"Tk 显示不可用 ({exc})")
        self.addCleanup(root.destroy)
        from matplotlib.backends.backend_agg import RendererAgg
        from matplotlib.backend_bases import MouseButton, MouseEvent
        from matplotlib.text import Text
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
        from gui.base_link_panel import BaseLinkVizPanel

        root.geometry("1050x640")
        errors = []
        root.report_callback_exception = lambda *exc: errors.append(exc)
        with TemporaryDirectory() as temp, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            directory = Path(temp)
            path = make_report(directory)
            report = json.loads(path.read_text())
            base = report["base_link"]
            base["self_check"] = deepcopy(base["self_check"])
            base["self_check"]["motion"]["raw"] = dict(all={
                "translation_rms_cm": .4, "lateral_residual_rms_mps": .03, "yaw_rms_deg": .6})
            base["self_check"]["motion"]["adapted"]["all"]["yaw_rms_deg"] = .3
            base["self_check"]["ground"] = {
                k: dict(median_z_cm=.5, median_tilt_deg=.25) for k in state.SENSORS}
            base["holdout_scores"]["motion"]["adapted"]["all"]["yaw_rms_deg"] = .9
            base["fit"] = dict(keyframe_selection=dict(
                eligible_coverage=dict(straight=8, left=12, right=14),
                selected_in_greedy_order=[
                    dict(start_s=1., end_s=2., is_straight=True),
                    dict(start_s=6., end_s=7., is_straight=False),
                    dict(start_s=13., end_s=14., is_straight=False)]))
            local = directory / "base_link"
            local.mkdir()
            # The valid but obsolete absolute paths must lose to colocated archives.
            stale = directory / "stale.npz"
            motion, truth = motion_fixture()
            np.savez(stale, **dict(motion, old=np.eye(4)))
            base["artifacts"] = dict(corrected_lio=str(stale), holdout_lo=str(stale))
            train, holdout = local / "corrected_lio.npz", local / "holdout_lo.npz"
            np.savez(train, **motion)
            blind_track = motion["track"].copy()
            blind_track[:, 4] += 3.0  # World X translation preserves body-frame scores.
            np.savez(holdout, **dict(motion, track=blind_track))

            def load():
                path.write_text(json.dumps(report), encoding="utf-8")
                return state.load_report(path)["_gui"]["base_link_viz"]

            data = load()
            self.assertEqual(data["archives"], dict(self_check=train, holdout=holdout))
            self.assertEqual(data["factory_pose"]["z"], truth[2, 3])
            for group, row in data["factory_scores"]["self_check"]["motion"]["raw"].items():
                blind = data["factory_scores"]["holdout"]["motion"]["raw"][group]
                self.assertEqual(row["n"], blind["n"])
                self.assertAlmostEqual(row.get("translation_rms_cm", 0.), blind.get("translation_rms_cm", 0.))
            self.assertIn("all", data["factory_scores"]["self_check"]["motion"]["raw"])
            view = data["views"]["self_check"]["calibrated"]
            self.assertEqual(view["blue"].shape, (len(motion["track"]), 4, 4))
            self.assertEqual([path["direction"] for path in view["paths"]], ["straight", "left", "right"])
            self.assertNotIn("factory_pose", json.loads(path.read_text())["base_link"])

            panel = BaseLinkVizPanel(root)
            panel.pack(fill="both", expand=True)
            panel.set_data(data)
            root.update()
            panel.canvas.draw()
            self.assertEqual(panel.ax.name, "3d")
            self.assertEqual(panel.height.get(), "1×")
            self.assertEqual(tuple(panel.height["values"]), ("1×", "自动", "5×", "10×", "50×"))
            z_lo, z_hi = panel.ax.get_zlim()
            heights = view["blue"][:, 2, 3]
            span = max(0., heights.max()) - min(0., heights.min())
            self.assertAlmostEqual(z_hi - z_lo, span + 2 * max(.05, .15 * max(span, .05)))
            x, y, z = panel.ax.get_box_aspect()
            self.assertGreaterEqual(z + 1e-12, .18 * max(x, y))
            surface, = panel.artists["ground_surface"]
            grid, = panel.artists["ground"]
            self.assertIsInstance(surface, Poly3DCollection)
            self.assertEqual(len(surface.get_facecolors()), 1)
            self.assertIsInstance(grid, Line3DCollection)
            self.assertLessEqual(len(grid._segments3d), 16)
            for layer in ("lidar", "wheel"):
                collection, = panel.artists[layer]
                self.assertIsInstance(collection, Line3DCollection)
                self.assertEqual(len(collection._segments3d), 3)
            self.assertEqual(len(panel.artists["attitude"]), 3)
            for collection in panel.artists["attitude"]:
                self.assertIsInstance(collection, Line3DCollection)
                self.assertLessEqual(len(collection._segments3d), 40)

            self.assertAlmostEqual(panel.views.sashpos(0) / panel.views.winfo_width(), .7, places=2)

            def values():
                def walk(node):
                    yield tuple(panel.details.tree.item(node, "values"))
                    for child in panel.details.tree.get_children(node):
                        yield from walk(child)
                return {value for node in panel.details.tree.get_children() for value in walk(node)}

            def switch(box, index):
                box.current(index)
                box.event_generate("<<ComboboxSelected>>")
                root.update()

            self.assertIn(("0.3000",), values())
            before = [np.concatenate(panel.artists[layer][0]._segments3d) for layer in ("lidar", "wheel")]
            start = np.array(panel.artists["endpoints"][0].get_data_3d())
            with patch("gui.base_link_tracks.track_view", side_effect=AssertionError("switch recomputed tracks")):
                switch(panel.scheme, 0)
                self.assertNotIn(("0.3000",), values())
                for previous, layer in zip(before, ("lidar", "wheel")):
                    self.assertFalse(np.allclose(previous, np.concatenate(panel.artists[layer][0]._segments3d)))
                switch(panel.scheme, 1)
                switch(panel.scope, 1)
            self.assertFalse(np.allclose(start, panel.artists["endpoints"][0].get_data_3d()))
            self.assertIn(("0.9000",), values())
            self.assertTrue(panel.artists["lidar"])

            for key, artist_layer in (("lidar", "lidar"), ("wheel", "wheel"), ("keyframes", "keyframes"),
                                      ("attitude", "attitude"), ("ground", "ground")):
                self.assertTrue(panel.artists[artist_layer])
                panel.layers[key].set(False)
                panel._update_layers()
                self.assertTrue(all(not artist.get_visible() for artist in panel.artists[artist_layer]))
                panel.layers[key].set(True)
                panel._update_layers()
                self.assertTrue(all(artist.get_visible() for artist in panel.artists[artist_layer]))
            def mouse(name, button, point, *, step=0):
                event = MouseEvent(name, panel.canvas, *point, button=button, step=step)
                panel.canvas.callbacks.process(name, event)

            def drain_frame():
                until(lambda: panel._frame_timer is None, step=root.update)

            drain_frame()
            panel.canvas.draw()
            label = panel.artists["keyframes"][0]
            renderer = panel.canvas.get_renderer()
            layout = label._get_layout(renderer)
            panel.ax.view_init(28, -75)
            panel.canvas.draw()
            self.assertIs(label._get_layout(renderer), layout)
            for label, box in zip(panel.artists["keyframes"], label.occupied):
                np.testing.assert_allclose(Text.get_window_extent(label, renderer).bounds, box.bounds)
            label = panel.artists["keyframes"][0]
            original_text = label.get_text()
            label.set_text("11111")
            longer = label._get_layout(renderer)
            self.assertGreater(longer[0].width, layout[0].width)
            label.set_text(original_text)
            label.set_fontsize(12)
            larger = label._get_layout(renderer)
            self.assertGreater(larger[0].width, layout[0].width)
            self.assertGreater(label._get_layout(RendererAgg(20, 20, 180))[0].width, larger[0].width)
            label.set_fontsize(8)

            center = panel.ax.bbox.get_points().mean(axis=0)
            heavy = [artist for layer in ("keyframes", "attitude", "captions", "endpoint_labels", "ground_surface")
                     for artist in panel.artists[layer]] + [panel.ax.get_legend()]
            grid, = panel.artists["ground"]
            for button in (MouseButton.LEFT, MouseButton.MIDDLE, MouseButton.RIGHT):
                angle = panel.ax.azim
                limits = np.asarray(panel.ax.get_w_lims())
                with patch.object(panel.canvas, "draw_idle", wraps=panel.canvas.draw_idle) as idle:
                    mouse("button_press_event", button, center)
                    self.assertTrue(all(not artist.get_visible() for artist in heavy))
                    self.assertFalse(panel.ax._axis3don)
                    self.assertTrue(grid.get_visible())
                    self.assertTrue(all(panel.artists[key][0].get_visible() for key in ("lidar", "wheel")))
                    frame = panel._frame_timer
                    self.assertIsNotNone(frame)
                    mouse("motion_notify_event", button, center + [12, 5])
                    mouse("motion_notify_event", button, center + [24, 10])
                    self.assertEqual(panel._frame_timer, frame)
                    self.assertEqual(panel.ax.azim, angle)
                    np.testing.assert_array_equal(panel.ax.get_w_lims(), limits)
                    drain_frame()
                    idle.assert_not_called()
                    new_limits = np.asarray(panel.ax.get_w_lims())
                    if button == MouseButton.LEFT:
                        self.assertNotEqual(panel.ax.azim, angle)
                        np.testing.assert_array_equal(new_limits, limits)
                    elif button == MouseButton.MIDDLE:
                        self.assertFalse(np.allclose(new_limits, limits))
                        np.testing.assert_allclose(new_limits[1::2] - new_limits[::2], limits[1::2] - limits[::2])
                    else:
                        self.assertTrue(np.all(new_limits[1::2] - new_limits[::2] > limits[1::2] - limits[::2]))
                    # Releasing outside the axes still restores the layers.
                    mouse("button_release_event", button, (1, 1))
                    self.assertTrue(all(artist.get_visible() for artist in heavy))
                    self.assertTrue(panel.ax._axis3don)
                    self.assertIsNotNone(panel._frame_timer)
                drain_frame()

            mouse("button_press_event", MouseButton.LEFT, center)
            mouse("motion_notify_event", MouseButton.LEFT, center + [12, 0])
            angle = panel.ax.azim
            mouse("button_release_event", MouseButton.LEFT, (1, 1))
            self.assertNotEqual(panel.ax.azim, angle)
            drain_frame()

            x0 = np.diff(panel.ax.get_xlim())[0]
            mouse("scroll_event", "up", center, step=1)
            timer, frame = panel._restore_timer, panel._frame_timer
            self.assertIsNotNone(timer)
            self.assertFalse(any(artist.get_visible() for artist in heavy))
            self.assertTrue(grid.get_visible())
            mouse("scroll_event", "up", center, step=2)
            wheel_at = monotonic()
            self.assertNotEqual(timer, panel._restore_timer)
            self.assertEqual(frame, panel._frame_timer)
            self.assertAlmostEqual(np.diff(panel.ax.get_xlim())[0], x0)
            drain_frame()
            self.assertAlmostEqual(np.diff(panel.ax.get_xlim())[0], x0 * .87 ** 3)
            until(lambda: panel._restore_timer is None and panel._frame_timer is None, step=root.update)
            self.assertGreaterEqual(monotonic() - wheel_at, .095)
            self.assertTrue(all(artist.get_visible() for artist in heavy))

            widget = panel.canvas.get_tk_widget()
            panel.layers["attitude"].set(False)
            panel.layers["ground"].set(False)
            panel._update_layers()
            mouse("scroll_event", "down", center, step=-1)
            mouse("button_press_event", MouseButton.MIDDLE, center)
            self.assertIsNone(panel._restore_timer)
            self.assertTrue(panel._lightweight)
            widget.event_generate("<FocusOut>")
            self.assertIsNone(panel._drag_button)
            self.assertIsNone(panel._restore_timer)
            self.assertFalse(panel._lightweight)
            self.assertTrue(all(artist.get_visible() for artist in panel.artists["keyframes"]))
            self.assertTrue(all(not artist.get_visible() for artist in panel.artists["attitude"]))
            self.assertFalse(grid.get_visible())
            self.assertFalse(panel.artists["ground_surface"][0].get_visible())
            drain_frame()
            panel.layers["attitude"].set(True)
            panel.layers["ground"].set(True)
            panel._update_layers()

            mouse("scroll_event", "up", center, step=1)
            widget.event_generate("<FocusOut>")
            self.assertIsNone(panel._restore_timer)
            drain_frame()
            self.assertTrue(all(artist.get_visible() for artist in panel.artists["ground_surface"]))

            mouse("scroll_event", "up", center, step=1)
            panel.pack_forget()
            root.update()
            self.assertIsNone(panel._restore_timer)
            self.assertIsNone(panel._frame_timer)
            self.assertFalse(panel._lightweight)
            self.assertTrue(all(artist.get_visible() for artist in panel.artists["ground_surface"]))
            panel.pack(fill="both", expand=True)
            root.update()
            drain_frame()

            switch(panel.height, 4)
            self.assertTrue(any("50×" in item.get_text() for item in panel.ax.texts))
            panel.ax.view_init(45, 90)
            panel._reset_camera()
            self.assertNotEqual(panel.ax.azim, 90)

            del base["holdout_scores"]
            holdout.unlink()
            del base["artifacts"]["holdout_lo"]
            no_holdout = load()
            panel.set_data(no_holdout)
            root.update()
            self.assertEqual(tuple(panel.scope["values"]), ("自检",))
            self.assertTrue(panel.artists["lidar"])

            # A broken local archive and absent fallback retain the JSON metrics.
            train.write_bytes(b"broken archive")
            del base["artifacts"]
            json_only = load()
            self.assertFalse(json_only["views"])
            self.assertIsNone(json_only["factory_scores"]["self_check"])
            panel.set_data(json_only)
            root.update()
            self.assertIn(("0.3000",), values())
            self.assertTrue(any("corrected_lio.npz" in label.get_text() for label in panel.ax.texts))

            with patch("gui.base_link_panel._chart_font", return_value=None):
                fallback = BaseLinkVizPanel(root)
            fallback.pack(fill="both", expand=True)
            panel.pack_forget()
            fallback.set_data(data)
            root.update()
            fallback.canvas.draw()
            self.assertIn("LiDAR base_link", [item.get_text() for item in fallback.ax.get_legend().get_texts()])
            wheel = MouseEvent("scroll_event", fallback.canvas,
                               *fallback.ax.bbox.get_points().mean(axis=0), button="up", step=1)
            fallback.canvas.callbacks.process("scroll_event", wheel)
            timers = (fallback._frame_timer, fallback._restore_timer)
            self.assertTrue(all(timers))
            fallback.destroy()
            self.assertFalse(fallback._lightweight)
            self.assertIsNone(fallback._frame_timer)
            self.assertIsNone(fallback._restore_timer)
            for timer in timers:
                with self.assertRaises(tk.TclError):
                    root.tk.call("after", "info", timer)

            report["parameters"]["skip_base_link"] = True
            panel.pack(fill="both", expand=True)
            panel.set_data(load())
            root.update()
            self.assertEqual(panel.details.notes[0].cget("text"), "已跳过 base_link 标定")
            self.assertTrue(panel.scope.instate(["disabled"]))
            report["parameters"].pop("skip_base_link")
            base.update(factory_pose=data["factory_pose"], factory_self_check=data["factory_scores"]["self_check"])
            panel.set_data(load())
            root.update()
            switch(panel.scheme, 0)
            self.assertIn((f'{data["factory_scores"]["self_check"]["motion"]["raw"]["all"]["yaw_rms_deg"]:.4f}',),
                          values())
            self.assertFalse(errors)
            self.assertFalse([str(w.message) for w in caught if "Glyph" in str(w.message)])

    def test_tk_phase10_gates_and_legacy_reload(self):
        import tkinter as tk
        from gui.dynamic_view import DynamicView

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk 显示不可用 ({exc})")
        self.addCleanup(root.destroy)
        root.geometry("1050x710")
        view = DynamicView(root)
        view.pack(fill="both", expand=True)
        with TemporaryDirectory() as temp:
            path = make_report(Path(temp))
            report = state.load_report(path)
            gates = report["gates"]
            health = dict(status="WARN", hint="疑似固件或通道角度表异常", sensors=dict(left=dict(
                pitch_delta_deg=.73, spacing_std_deg=.011, ground_bend_deg=1.12, issues=["pitch"])))
            gates.update(sensor_health=dict(status="WARN", train=health),
                per_lidar_consistency=dict(status="WARN", source="holdout",
                                           sensors=dict(left=dict(ratio=1.85, high_risk=True))),
                holdout_regression=dict(status="WARN", checked=36, alerts=[dict(
                    direction="top<-left", surface="ground", before_mm=55., after_mm=63.)]))
            gates["static_self_check"].update(status="WARN", pair_alerts=[dict(
                scope="all", pair="left-top", above_limit=True, regressed=False, rms_mm=79.1)])
            gates["target_eval"]["status"] = "WARN"
            pair = report["target_eval"]["segments"][0]["candidates"]["calibrated"][
                "locked_native_planes"]["pairs"]["left-top"]
            pair.update(status="WARN", worst_direction_rms_m=.05004, checks=dict(worst_direction_rms_m="WARN"))
            view._display_report(report)
            root.update()
            tree = view.gates.tree
            self.assertEqual(len(tree.get_children()), 6)
            self.assertEqual(view.badge["text"], "需人工复核")
            self.assertEqual(view.scope["text"], "双包盲测")
            self.assertEqual([tree.heading(k, "text") for k in tree["columns"]],
                             ["检查项目", "状态", "检查结果", "处理建议"])
            self.assertEqual(tree.xview(), (0., 1.))
            self.assertFalse(tree.cget("xscrollcommand"))
            self.assertEqual(tree.selection(), ("0",))
            self.assertEqual(tree.set("0", "item"), "各雷达健康度")
            self.assertEqual(tree.set("0", "status"), "警告")
            self.assertIn("误差偏高 1.85 倍", tree.set("0", "result"))
            self.assertEqual(tree.set("0", "advice"), "检查左雷达固件、角度表及安装")
            self.assertIn("0.7300°", view.detail.get("1.0", "end"))
            html = state._html_report(report)
            details = " ".join(r["details"] for r in view.gates.rows)
            for label in ("固件", "left 异常", "0.7300°", "top←left 地面 RMS 55.00 → 63.00",
                          "left-top RMS 79.10", "最差单向点面 RMS 5.004 cm"):
                self.assertIn(label, details)
                self.assertIn(label, html)
            self.assertNotIn("left-right", details)
            self.assertNotIn("S=", details)
            self.assertIn("高危 left S=1.8500", html)
            self.assertIn("未直接覆盖", html)
            for seq, (item, page) in enumerate((("静止点云重合度", 2), ("base_link 质量", 3), ("静态靶标复验", 1))):
                iid = next(i for i in tree.get_children() if tree.set(i, "item") == item)
                x, y, _, height = tree.bbox(iid, "item")
                for n in range(2):
                    for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
                        tree.event_generate(event, x=x + 8, y=y + height // 2, time=1000 * (seq + 1) + 50 * n)
                    root.update()
                    if n == 0:
                        self.assertIn(view.gates.rows[int(iid)]["details"], view.detail.get("1.0", "end"))
                self.assertEqual(view.results.index("current"), page)
                view.results.select(0)
                root.update()
            self.assertEqual(tree.set(iid, "advice"), "查看静态靶标 3D 复验，适当收缩ROI")
            with patch.object(view, "_help_dialog") as dialog:
                view.diagnostics.invoke()
                self.assertIn("零泄漏", str(dialog.call_args))
                self.assertNotIn("left-right", str(dialog.call_args))
            view._display_report(state.load_report(path))
            root.update()
            self.assertEqual(len(tree.get_children()), 6)
            self.assertIn("报告无雷达健康度数据", str(view.gates.rows))
            self.assertNotIn("0.7300°", view.detail.get("1.0", "end"))

    def test_export_confirm_warn_and_fail_diagnostic_only(self):
        from gui.dynamic_view import DynamicView
        with TemporaryDirectory() as temp:
            report = state.load_report(make_report(Path(temp)))
            destination = Path(temp) / "delivery"
            def run(operation, work, message):
                work(None, None)

            view = SimpleNamespace(report=report, _run=run)
            with patch("gui.dynamic_view.messagebox.askyesno") as confirm:
                confirm.return_value = False
                report["overall_status"] = "WARN"
                report["gates"]["static_self_check"]["status"] = "WARN"
                DynamicView.export_bundle(view, destination)
                self.assertIn("静止点云重合度", confirm.call_args.args[1])
                self.assertFalse(destination.exists())
                confirm.return_value = True
                DynamicView.export_bundle(view, destination)
                self.assertTrue((destination / "sensor_kit_calibration.yaml").exists())
                report["gates"]["zero_leakage"]["status"] = "FAIL"
                diagnostic = Path(temp) / "diagnostic"
                with patch("gui.state.export_calibration_bundle") as bundle:
                    DynamicView.export_bundle(view, diagnostic)
                    bundle.assert_not_called()
                self.assertIn("仅导出诊断报告", confirm.call_args.args[1])
                self.assertEqual({p.name for p in diagnostic.glob("*.*") if not p.name.startswith(".")},
                                 {"diagnostic_report.json", "diagnostic_report.html"})
                confirm.return_value = False
                DynamicView.export_bundle(view, Path(temp) / "cancel")
                self.assertFalse((Path(temp) / "cancel").exists())

    def test_tk_metric_help_windows_and_empty_target(self):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText
        from gui.dynamic_view import DynamicView

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk 显示不可用 ({exc})")
        self.addCleanup(root.destroy)
        root.geometry("1050x710")
        view = DynamicView(root)
        view.pack(fill="both", expand=True)
        metrics = view.target.metrics
        self.assertIn("加载报告", metrics.notes[0]["text"])
        view.target.set_report({})
        self.assertIn("暂无", metrics.notes[0]["text"])
        self.assertEqual(len(metrics.conclusions.pack_slaves()), 1)

        def dialogs():
            return [w for w in view.winfo_children() if isinstance(w, tk.Toplevel)]

        for index, terms in (
            (2, ("18×18", "条件数", "秩", "零泄漏", "平地共面约束", "λ", "/tf_static", "六轴", "front",
                 "固定锚点", "起止静止", "全部静止", "点面 RMS", "总体", "地面", "立面", "z_span RMS", "极差")),
            (4, ("base_link ← sensor_kit_base_link", "差速轮中心", "前进方向", "z=0", "roll", "pitch",
                 "s_omega", "b_v", "s_v", "lag", "关键帧分布", "20 组", "1 秒", "平移 RMS", "偏航 RMS",
                 "raw", "adapted", "横向残差 RMS", "z 中位数", "倾角中位数")),
        ):
            view.results.select(index)
            root.update()
            tab = root.nametowidget(view.results.select())
            button, = [w for w in tab.winfo_children() if isinstance(w, ttk.Button) and w["text"] == "关键指标解读"]
            self.assertTrue(button.winfo_ismapped())
            self.assertGreater(button.winfo_y(), .8 * tab.winfo_height())
            self.assertGreater(button.winfo_x(), .8 * tab.winfo_width())
            canvas, = [w for w in tab.winfo_children() if isinstance(w, tk.Canvas)]
            canvas.yview_moveto(1)
            root.update()
            self.assertEqual(canvas.yview()[1], 1.)
            last = view.static if index == 2 else view.ground
            self.assertEqual(last.tree.winfo_height(), last.tree.winfo_reqheight())
            button.invoke()
            root.update()
            window, = dialogs()
            self.assertIn(view.results.tab(index, "text"), window.title())
            self.assertIn("关键指标解读", window.title())
            text, = [w for frame in window.winfo_children() for w in frame.winfo_children()
                     if isinstance(w, ScrolledText)]
            self.assertEqual(text.cget("state"), "disabled")
            content = text.get("1.0", "end")
            for term in terms:
                self.assertIn(term, content)
            self.assertNotIn("偏航率 RMS", content)
            self.assertNotIn("|z| 中位数", content)
            window.withdraw()
            button.invoke()
            root.update()
            self.assertEqual(dialogs(), [window])
            self.assertTrue(window.winfo_viewable())
            until(lambda: root.focus_get() is window, step=root.update)
            window.event_generate("<Escape>")
            root.update()
            self.assertFalse(dialogs())
            button.invoke()
            root.update()
            reopened, = dialogs()
            close, = [w for w in reopened.winfo_children() if isinstance(w, ttk.Button) and w["text"] == "关闭"]
            close.invoke()
            self.assertFalse(dialogs())

    def test_tk_views_switch_recompute_export_and_cancel(self):
        try:
            import tkinter as tk
            from tkinter import font, ttk
            root = tk.Tk()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"Tk 不可用；已运行无窗口后台控制测试 ({exc})")
        except tk.TclError as exc:
            self.skipTest(f"Tk 显示不可用；已运行无窗口后台控制测试 ({exc})")
        from gui.app import APSCalibrationApp
        from gui.dynamic_view import DynamicView

        def destroy():
            try:
                root.destroy()
            except tk.TclError:
                pass

        self.addCleanup(destroy)
        errors = []
        root.report_callback_exception = lambda *exc: errors.append(exc)
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            report_path = make_report(directory, scenes=True)
            bag = directory / "mcap"
            bag.mkdir()
            (bag / "metadata.yaml").touch()
            # Finalize cycles from earlier Tk windows before starting background jobs.
            gc.collect()
            app = APSCalibrationApp(root, bag=bag, report=report_path)
            view = app.dynamic
            panel = view.target
            until(lambda: view.report is not None and panel.scene is not None, step=root.update)
            self.assertIsInstance(view, DynamicView)
            self.assertGreaterEqual(int(view.workers.get()), 1)
            self.assertEqual(int(view.workers.get()), default_workers())
            self.assertEqual(root.winfo_children(), [view])
            self.assertEqual(view.pack_info()["fill"], "both")
            self.assertTrue(view.pack_info()["expand"])
            result_tabs = [view.results.tab(tab, "text") for tab in view.results.tabs()]
            self.assertEqual(result_tabs, ["总览与门禁", "静态靶标 3D 复验", "四雷达标定",
                                           "base_link 指标可视化", "base_link 标定"])
            self.assertEqual(view.badge["text"], "需人工复核")
            self.assertEqual(view.scope["text"], "双包盲测")
            self.assertIn("1/5 可共视对", view.detail.get("1.0", "end"))
            self.assertIn("2/2 次观测通过", view.detail.get("1.0", "end"))
            ground_checkbox = next(widget for frame in view.winfo_children() if isinstance(frame, ttk.LabelFrame)
                                   for row in frame.winfo_children() for widget in row.winfo_children()
                                   if isinstance(widget, ttk.Checkbutton) and widget["text"] == "平地共面约束（top 参考）")
            self.assertTrue(ground_checkbox.instate(("selected",)))
            self.assertIn("平地共面约束：top 参考 λ=0.6（已启用，2 段）", view.lidar_summary.get())
            gate_tree = view.gates.tree
            self.assertEqual(len(gate_tree.get_children()), 6)
            self.assertEqual(gate_tree.xview(), (0., 1.))
            tree_font = font.Font(root=root, font=ttk.Style(root).lookup("Treeview", "font") or "TkDefaultFont")
            for key in gate_tree["columns"]:
                self.assertGreater(gate_tree.column(key, "width"),
                                   max(tree_font.measure(gate_tree.set(row, key)) for row in gate_tree.get_children()))
            view.results.select(panel)
            root.update()
            self.assertEqual(str(panel.views.cget("orient")), "horizontal")
            left, right = panel.views.panes()
            self.assertEqual(right, str(panel.metrics))
            self.assertEqual([panel.views.pane(pane, "weight") for pane in (left, right)], [7, 3])
            self.assertAlmostEqual(panel.views.sashpos(0) / panel.views.winfo_width(), .70, delta=.035)
            self.assertEqual(panel.metrics.tree["columns"], ("value",))
            self.assertEqual(panel.metrics.tree.xview(), (0.0, 1.0))
            from gui.widgets import STATUS_COLORS
            notes = panel.metrics.notes
            self.assertEqual(panel.metrics.conclusions["text"], "结论")
            self.assertEqual(notes[0]["bg"], STATUS_COLORS["PASS"][1])
            self.assertIn("已补偿", notes[2]["text"])
            initial = notes[0]["text"]
            wrap = int(notes[0]["wraplength"])
            root.geometry("1050x710")
            root.update()
            self.assertEqual(panel.metrics.tree.xview(), (0.0, 1.0))

            self.assertLess(int(notes[0]["wraplength"]), wrap)
            panel.scheme_box.set("tf_static")
            panel.scheme_box.event_generate("<<ComboboxSelected>>")
            root.update()
            self.assertNotEqual(notes[0]["text"], initial)
            factory = panel.scene.metadata["corners"]["top"]
            panel.scheme_box.set("calibrated")
            panel.scheme_box.event_generate("<<ComboboxSelected>>")
            root.update()
            self.assertFalse(np.allclose(factory, panel.scene.metadata["corners"]["top"]))
            tree = panel.metrics.tree
            groups = {tree.item(group, "text"): group for group in tree.get_children()}

            def section(name):
                return {tree.item(item, "text"): tree.set(item, "value")
                        for item in tree.get_children(groups[name])}

            self.assertEqual(section("复验设置"), {
                "靶标段": "2", "外参方案": "动态标定解", "评价口径": "锁定原生面", "提面方式": "十种子 + ortho3",
                "left 三面得票": "10/10/10", "top 三面得票": "10/10/10",
            })
            self.assertEqual(section("Airy Mod-4 去锯齿")["left 峰峰值 (mm)"], "12.34")
            self.assertGreater(int(section("雷达点数")["left ROI 点数"].replace(",", "")), 0)
            self.assertEqual(len(section("雷达点数")["left 面内点数"].split(" / ")), 3)
            self.assertEqual(tree.item(groups["left-top"], "tags"), ("PASS",))
            pair = section("left-top")
            self.assertEqual(set(pair), {
                "角点距离 (cm)", "dx (cm)", "dy (cm)", "dz (cm)", "双向点面 RMS (cm)",
                "参考→源 RMS (cm)", "源→参考 RMS (cm)", "平均法向夹角 (°)", "Chamfer (cm)",
                "相对原厂角点变化", "相对原厂点面 RMS 变化", "独立拟合点面 RMS (cm)", "独立拟合平均法向 (°)",
            })
            self.assertIn("→ 0.00 cm (-", pair["相对原厂角点变化"])
            self.assertIn("比正交", pair["独立拟合点面 RMS (cm)"])
            self.assertIn("相对原厂", notes[3]["text"])
            panel.segment_box.set("Segment 3")
            panel.segment_box.event_generate("<<ComboboxSelected>>")
            until(lambda: panel.scene is not None and panel.result["segment_id"] == 3, step=root.update)
            selected = panel.result["candidates"]["calibrated"][panel.mode.get()]
            selected["sensors"]["left"].update(plane_inliers=[404, 198, 69], min_plane_inliers=69,
                                               weak_face=True, vote_fallback=True)
            selected["pairs"]["left-top"].update(weak_face_involved=True, status="FAIL",
                                                 point_to_plane_rms_m=.0603, unconstrained_rms_m=.0529)
            selected["status"] = "FAIL"
            panel.refresh()
            self.assertIn("FAIL", panel.status.get())
            self.assertTrue(any("独立拟合 RMS 5.29 cm" in label["text"] and "低 0.74 cm" in label["text"]
                                for label in panel.metrics.conclusions.pack_slaves()))
            self.assertEqual(notes[0]["bg"], STATUS_COLORS["FAIL"][1])
            self.assertIn("left-top", notes[0]["text"])
            self.assertEqual(notes[2]["fg"], STATUS_COLORS["WARN"][0])
            self.assertIn("69 点", notes[2]["text"])
            for box, choices in ((panel.mode_box, ("free_reextract", "locked_native_planes")),
                                 (panel.segment_box, ("Segment 2", "Segment 3"))):
                for index, choice in enumerate(choices):
                    box.set(choice)
                    box.event_generate("<<ComboboxSelected>>")
                    root.update()
                    self.assertEqual("69 点" in notes[2]["text"], bool(index))
            self.assertIn("段 3 left 最小面仅 69 点", panel.status.get())
            self.assertIn("优先参考视角完整的静止段", panel.status.get())
            groups = {tree.item(group, "text"): group for group in tree.get_children()}
            self.assertEqual(section("弱面退化提示")["段 3 left"], "最小面仅 69 点")
            self.assertEqual(section("弱面退化提示")["角点偏差"], "不能单独定性")
            self.assertEqual(section("弱面退化提示")["建议优先参考"], "视角完整的静止段")
            self.assertEqual(section("left-top")["弱面退化"], "涉及弱面")
            self.assertEqual(tree.item(groups["left-top"], "tags"), ("FAIL",))

            invalid = panel.roi["x_max"].get()
            panel.roi["x_max"].set("nan")
            panel.recompute_button.invoke()
            self.assertFalse(panel.job.busy)
            self.assertIn("有限", panel.status.get())
            panel.roi["x_max"].set(invalid)
            automatic = {key: panel.result["roi"][key] for key in panel.roi}
            manual_roi = dict(automatic, z_min=automatic["z_min"] + .08)
            panel.roi["z_min"].set(str(manual_roi["z_min"]))
            panel.recompute_button.invoke()
            self.assertTrue(panel.job.busy)
            until(lambda: not panel.job.busy, step=root.update)
            self.assertIn("已保存，下次自动使用", panel.status.get())
            self.assertNotIn("69 点", notes[2]["text"])
            self.assertNotEqual(notes[0]["bg"], STATUS_COLORS["FAIL"][1])
            for expected in ("已关闭", "已补偿"):
                panel.mod4_check.invoke()
                self.assertIn("重算", notes[0]["text"])
                until(lambda: not panel.job.busy, step=root.update)
                self.assertIn(expected, notes[2]["text"])
            target_dir = directory / "target_eval"
            self.assertEqual(load_roi_overrides(target_dir), {"3": manual_roi})
            self.assertIsNotNone(panel.scene)

            def reload_segment():
                view.load_report(report_path)
                until(lambda: not view.job.busy and not panel.job.busy, step=root.update)
                self.assertEqual(panel.result["segment_id"], 2)
                self.assertEqual(panel.result["roi"]["source"], "auto")
                panel.segment_box.set("Segment 3")
                panel.segment_box.event_generate("<<ComboboxSelected>>")
                until(lambda: not panel.job.busy, step=root.update)

            reload_segment()
            self.assertEqual(panel.result["roi"]["source"], "manual")
            self.assertEqual({key: float(value.get()) for key, value in panel.roi.items()}, manual_roi)
            np.testing.assert_array_equal(panel.scene.metadata["bounds"], [
                [manual_roi[f"{axis}_min"], manual_roi[f"{axis}_max"]] for axis in "xyz"
            ])

            with patch("calib.target_eval.writable_output", side_effect=ReadOnlySourceError("read only")):
                panel.roi["z_min"].set(str(manual_roi["z_min"] + .04))
                panel.recompute_button.invoke()
                until(lambda: not panel.job.busy, step=root.update)
                self.assertAlmostEqual(panel.result["roi"]["z_min"], manual_roi["z_min"] + .04)
                self.assertIn("只读目录无法保存 ROI，仅本次生效", panel.status.get())
                self.assertEqual(load_roi_overrides(target_dir), {"3": manual_roi})

                panel.reset_button.invoke()
                until(lambda: not panel.job.busy, step=root.update)
                self.assertEqual(panel.result["roi"]["source"], "auto")
                self.assertIn("只读目录无法清除已保存的 ROI", panel.status.get())
                self.assertEqual(load_roi_overrides(target_dir), {"3": manual_roi})

            panel.reset_button.invoke()
            until(lambda: not panel.job.busy, step=root.update)
            self.assertEqual(load_roi_overrides(target_dir), {})
            reload_segment()
            self.assertEqual(panel.result["roi"]["source"], "auto")
            self.assertEqual({key: float(value.get()) for key, value in panel.roi.items()}, automatic)

            with patch("gui.dynamic_view.messagebox.askyesno", return_value=True):
                view.export_bundle(directory / "delivery")
            until(lambda: not view.job.busy, step=root.update)
            self.assertTrue((directory / "delivery/calibration_report.html").is_file())

            def fake_pipeline(*, progress_cb, cancel_check, **options):
                self.assertEqual(options["bag"], bag)
                progress_cb("segmentation", .2, "test progress")
                until(cancel_check)
                raise CalibrationCancelled()

            with patch("calib.pipeline.run_calibration_pipeline", side_effect=fake_pipeline) as run:
                for weight in (.6, 0.):
                    view.start_button.invoke()
                    until(lambda: float(view.progress["value"]) == 20, step=root.update)
                    self.assertEqual(run.call_args.kwargs["flat_ground_weight"], weight)
                    view.cancel_button.invoke()
                    until(lambda: not view.job.busy, step=root.update)
                    ground_checkbox.invoke()
            self.assertEqual(view.stage.get(), "标定已取消")
            self.assertIn("test progress", view.log.get("1.0", "end"))
            self.assertEqual(errors, [])

        # Complete shutdown through the same poll loop as the window manager.
        app.close()
        root.mainloop()
