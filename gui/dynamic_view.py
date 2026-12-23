"""Dynamic calibration setup, background progress, and result notebook."""
from functools import partial
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from calib._calibration_runtime import CalibrationCancelled, default_workers
from calib.calibrate_four_lidars_joint import DEFAULT_FLAT_GROUND_WEIGHT

from . import state
from .base_link_panel import BaseLinkVizPanel
from .jobs import BackgroundJob
from .rviz_panel import RvizPanel
from .target_3d_panel import Target3DPanel
from .widgets import STATUS_COLORS, AcceptanceTable, Table

STAGES = {
    "pipeline": "启动标定",
    "pipeline_finalize": "交付标定结果",
    "four_lidars_tracks": "准备四雷达轨迹",
    "segmentation": "识别并隔离静止段",
    "four_lidars_patches": "准备四雷达面片",
    "four_lidars_maps": "构建动态局部地图",
    "four_lidars_optimization": "四雷达 18 维闭环优化",
    "four_lidars_holdout": "四雷达跨包盲测",
    "four_lidars_finalize": "保存四雷达外参",
    "base_link_lo": "准备激光里程计",
    "base_link_lo_holdout": "准备盲测激光里程计",
    "base_link_imu": "标定 IMU",
    "base_link_lio": "生成校正 LIO",
    "base_link_keyframes": "拟合轮速内参与自适应关键帧",
    "base_link_finalize": "保存 base_link 外参",
    "base_link_skipped": "采用 /tf_static 的 base_link 外参",
    "four_lidars_static": "静止点面与共地面自检",
    "target_eval": "V05 靶标复验",
}
FLAGS = {
    "rebuild_tracks": "重建轨迹", "rebuild_patches": "重建面片", "rebuild_motion": "重建运动",
    "skip_base_link": "跳过 base_link", "skip_target_eval": "跳过靶标复验",
}


FOUR_HELP = (
    ("18×18 条件数与秩", "三台待标雷达各有 6 个自由度。秩为 18 表示这些方向都有约束。"
     "条件数越大，解越容易受噪声影响。结合收敛状态和迭代次数判断求解是否稳定。"),
    ("零泄漏", "检查静止复验段是否混入动态训练的查询帧、局部地图或插值端点。各包泄漏计数应为 0。"),
    ("平地共面约束（λ）", "用起止静止段的同步地面，以 top 为参考对齐高度和法向。"
     "λ 是约束权重，默认 0.6。同步数据不足时只用动态数据求解。"),
    ("相对 /tf_static 六轴修正量", "front 是固定锚点。dx、dy、dz 表示相对原厂的平移变化（mm），"
     "droll、dpitch、dyaw 表示角度变化（°）。3D 转角表示合成旋转的大小。"),
    ("起止静止与全部静止", "起止只看开头和结尾，全部还包括中途停车。请在同一范围内对比各套外参，"
     "同时留意匹配点数是否充足。"),
    ("点面 RMS（mm）", "点到另一台雷达对应平面的距离取均方根。总体反映整体重合度，"
     "地面和立面分别反映两类表面的重合度，越小越好。"),
    ("z_span RMS（cm）", "每个同步时刻取四雷达地面高度的极差（最高减最低），"
     "再对各时刻的极差取均方根。越小表示四台雷达测得的地面高度越一致。"),
)

BASE_HELP = (
    ("base_link ← sensor_kit_base_link 外参", "把传感器套件坐标转换到车体坐标。"
     "x、y 以差速轮中心为基准，yaw 以前进方向为基准。z 以地面 z=0 为基准，"
     "roll、pitch 使地面法向与竖直轴对齐。"),
    ("轮速内参", "s_omega 修正转动快慢，b_v 补偿每前进一米引入的偏航（rad/m），"
     "s_v 修正前进速度的比例，lag 是轮速与雷达的时间偏移（s）。"),
    ("关键帧分布", "最多选 20 组约 1 秒的稳态窗。查看直行、左转和右转的数量，"
     "若某类运动缺失，对应方向的标定就缺少依据。"),
    ("自检与跨包盲测", "自检用标定包，盲测用另一包验证。比较同一运动分组时也要看样本数。"
     "以下 RMS 为均方根，越小表示雷达与轮速越吻合。"),
    ("平移 RMS（cm）与偏航 RMS（°）", "分别衡量每个运动窗内平面位移与转向角的差异。"
     "raw 使用原始轮速，adapted 使用内参修正后的轮速。对比两行可判断修正是否改善一致性。"),
    ("横向残差 RMS（m/s）", "雷达推算的车体侧向速度与轮速模型给出的侧向速度之差。"
     "偏大时可检查车体朝向和时间对齐。"),
    ("地面残差", "逐台查看地面 z 中位数（cm）和倾角中位数（°）。"
     "前者为正表示测得的地面高于 z=0，为负表示偏低。后者表示偏离水平的程度，两者都应接近 0。"),
)


class DynamicView(ttk.Frame):
    def __init__(self, parent, *, bag=None):
        super().__init__(parent, padding=10)
        self.job = BackgroundJob()
        self.operation = None
        self.report = None
        self.stage = tk.StringVar(self, value="等待选择动态录包或报告")
        self.inputs = {key: tk.StringVar(self) for key in ("bag", "holdout_bag", "suggested", "output_dir")}
        if bag is not None:
            self.inputs["bag"].set(str(bag))
        self.workers = tk.StringVar(self, value=str(default_workers()))
        self.flags = {key: tk.BooleanVar(self) for key in FLAGS}
        self.enable_mod4_desawtooth = tk.BooleanVar(self, value=True)
        self.enable_flat_ground_constraint = tk.BooleanVar(self, value=True)

        config = ttk.LabelFrame(self, text="标定输入", padding=8)
        config.pack(fill="x")
        for index, (key, label) in enumerate((
                ("bag", "动态 MCAP 录包目录"), ("holdout_bag", "盲测录包目录（可选）"),
                ("suggested", "对照 YAML（可选）"), ("output_dir", "输出目录（可选）"))):
            col = 3 * (index % 2)
            row = index // 2
            ttk.Label(config, text=label).grid(row=row, column=col, padx=(4, 6), sticky="w")
            ttk.Entry(config, textvariable=self.inputs[key]).grid(row=row, column=col + 1, sticky="ew", pady=2)
            ttk.Button(config, text="浏览…", command=partial(self.browse, key)).grid(
                row=row, column=col + 2, padx=(4, 10))
            config.columnconfigure(col + 1, weight=1)
        options = ttk.Frame(config)
        options.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(5, 2))
        ttk.Label(options, text="Workers").pack(side="left", padx=(4, 5))
        ttk.Spinbox(options, from_=1, to=64, textvariable=self.workers, width=5).pack(side="left", padx=(0, 12))
        for key, label in FLAGS.items():
            ttk.Checkbutton(options, text=label, variable=self.flags[key]).pack(side="left", padx=6)
        compensation = ttk.Frame(config)
        compensation.grid(row=3, column=0, columnspan=6, sticky="w")
        ttk.Checkbutton(compensation, text="Airy 四通道去锯齿（Mod-4）",
                        variable=self.enable_mod4_desawtooth).pack(side="left", padx=6)
        ttk.Checkbutton(compensation, text="平地共面约束（top 参考）",
                        variable=self.enable_flat_ground_constraint).pack(side="left", padx=6)

        commands = ttk.Frame(self)
        commands.pack(fill="x", pady=(8, 4))
        self.start_button = ttk.Button(commands, text="开始动态标定", command=self.start_calibration)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(commands, text="取消标定", command=self.cancel_calibration)
        self.cancel_button.pack(side="left", padx=5)
        self.load_button = ttk.Button(commands, text="加载已有报告…", command=self.choose_report)
        self.load_button.pack(side="left")
        self.rviz = None
        self.rviz_button = ttk.Button(commands, text="RViz 点云对比…", command=self.open_rviz)
        self.rviz_button.pack(side="left", padx=5)
        ttk.Label(commands, textvariable=self.stage).pack(side="left", padx=12)
        self.progress = ttk.Progressbar(self, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(0, 4))
        self.log = ScrolledText(self, height=4, wrap="word", state="disabled", takefocus=False)
        self.log.pack(fill="x")

        self.results = ttk.Notebook(self)
        self.results.pack(fill="both", expand=True, pady=(8, 0))
        overview = self._tab("总览与门禁")
        self.target = Target3DPanel(self.results)
        self.results.add(self.target, text="静态靶标 3D 复验")
        four = self._tab("四雷达标定")
        self.base_link_viz = BaseLinkVizPanel(self.results)
        self.results.add(self.base_link_viz, text="base_link 指标可视化")
        base = self._tab("base_link 标定")

        header = ttk.Frame(overview)
        header.pack(fill="x", pady=(2, 8))
        self.badge = tk.Label(header, text="等待报告", background="#e9eef2", foreground="#2d4355",
                              font=("TkDefaultFont", 15, "bold"), padx=14, pady=5)
        self.badge.pack(side="left", padx=(0, 10))
        self.scope = ttk.Label(header, font="TkHeadingFont")
        self.scope.pack(side="left", padx=(0, 12))
        self.export_button = ttk.Button(header, text="导出标定交付包…", command=self.choose_export)
        self.export_button.pack(side="right")
        self.diagnostics = ttk.Button(header, text="完整诊断", command=self._show_diagnostics, state="disabled")
        self.diagnostics.pack(side="right", padx=8)
        self.overview_rviz = ttk.Button(header, text="RViz 点云对比…", command=self.open_rviz)
        self.overview_rviz.pack(side="right")
        self.pages = dict(four=four, target=self.target, base=self.base_link_viz)
        detail = ttk.LabelFrame(overview, text="检查详情 · 单击查看详情，双击打开专项页", padding=3)
        detail.pack(side="bottom", fill="x", pady=(4, 0))
        self.detail = ScrolledText(detail, height=4, width=1, wrap="char", font="TkDefaultFont",
                                   state="disabled", relief="flat", padx=8, pady=3)
        self.detail.pack(fill="both", expand=True)
        section = ttk.LabelFrame(overview, text="标定验收检查", padding=3)
        section.pack(fill="both", expand=True)
        self.gates = AcceptanceTable(section)
        self.gates.pack(fill="both", expand=True)
        self.gates.tree.bind("<<TreeviewSelect>>", self._show_detail)
        self.gates.tree.bind("<Double-1>", self._open_page)

        four = self._metric_page(four, FOUR_HELP)
        base = self._metric_page(base, BASE_HELP)
        self.lidar_summary = tk.StringVar(self)
        ttk.Label(four, textvariable=self.lidar_summary, wraplength=1100).pack(fill="x", pady=(2, 5))
        self.corrections = self._table(four, "相对 /tf_static 六轴修正量", state.CORRECTION_COLUMNS)
        self.static = self._table(four, "起止与全部静止自检", state.STATIC_COLUMNS, height=6)
        self.pose_source = tk.StringVar(self)
        ttk.Label(base, textvariable=self.pose_source).pack(anchor="w")
        self.pose = self._table(base, "base_link ← sensor_kit_base_link 外参", state.POSE_COLUMNS, height=1)
        compact = ttk.Frame(base)
        compact.pack(fill="x")
        self.wheel = self._table(compact, "轮速内参", state.WHEEL_COLUMNS, height=1, side="left")
        self.keyframes = self._table(compact, "关键帧分布", state.KEYFRAME_COLUMNS, height=1, side="left")
        self.motion = self._table(base, "自检与跨包运动残差", state.MOTION_COLUMNS, height=3)
        self.ground = self._table(base, "自检与跨包地面残差", state.GROUND_COLUMNS, height=3)
        self._set_controls()

    def open_rviz(self):
        if self.rviz is None or not self.rviz.winfo_exists():
            self.rviz = RvizPanel(self)
        if not self.rviz.closing:
            self.rviz.sync(self.report or {"parameters": {k: v.get() for k, v in self.inputs.items()}})
            self.rviz.deiconify()
            self.rviz.lift()
            self.rviz.focus_set()

    def close_rviz(self):
        self.rviz_button.configure(state="disabled")
        self.overview_rviz.configure(state="disabled")
        if self.rviz is not None and self.rviz.winfo_exists():
            self.rviz.close()

    def _tab(self, title):
        tab = ttk.Frame(self.results, padding=8)
        self.results.add(tab, text=title)
        return tab

    def _metric_page(self, tab, sections):
        title = self.results.tab(tab, "text") + " · 关键指标解读"
        dialog = None

        def show_help():
            nonlocal dialog
            if dialog is None or not dialog.winfo_exists():
                dialog = self._help_dialog(title, sections)
            dialog.deiconify()
            dialog.lift()
            dialog.focus_force()

        ttk.Button(tab, text="关键指标解读", command=show_help).pack(side="bottom", anchor="e", pady=(4, 0))
        # Preserve the requested row counts even at the minimum window height.
        canvas = tk.Canvas(tab, highlightthickness=0, height=1, width=1)
        bar = ttk.Scrollbar(tab, command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(fill="both", expand=True)
        body = ttk.Frame(canvas)
        item = canvas.create_window(0, 0, window=body, anchor="nw")

        def layout(_event):
            width, height = canvas.winfo_width(), body.winfo_reqheight()
            canvas.itemconfigure(item, width=width)
            canvas.configure(scrollregion=(0, 0, width, height))
            if height > canvas.winfo_height():
                bar.pack(side="right", fill="y", before=canvas)
            else:
                bar.pack_forget()

        canvas.bind("<Configure>", layout)
        body.bind("<Configure>", layout)
        return body

    def _help_dialog(self, title, sections):
        dialog = tk.Toplevel(self)
        dialog.title(title)
        dialog.transient(self.winfo_toplevel())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        ttk.Button(dialog, text="关闭", command=dialog.destroy).pack(side="bottom", pady=(0, 10))
        text = ScrolledText(dialog, width=72, height=26, wrap="char", font="TkDefaultFont",
                            padx=14, pady=8, spacing2=3, relief="flat")
        text.pack(fill="both", expand=True, padx=10, pady=10)
        text.tag_configure("heading", font="TkHeadingFont", foreground="#203349", spacing1=8, spacing3=3)
        for heading, explanation in sections:
            text.insert("end", heading + "\n", "heading")
            text.insert("end", explanation + "\n")
        text.configure(state="disabled")
        return dialog

    @staticmethod
    def _table(parent, title, columns, *, height=4, widths=None, side="top"):
        section = ttk.LabelFrame(parent, text=title, padding=3)
        section.pack(side=side, fill="x", expand=side == "left", padx=(0, 4), pady=(0, 4))
        table = Table(section, columns, height=height, widths=widths)
        table.pack(fill="both", expand=True)
        return table

    def browse(self, key):
        if key == "suggested":
            path = filedialog.askopenfilename(parent=self, title="选择对照外参",
                                              filetypes=[("YAML", "*.yaml *.yml"), ("所有文件", "*")])
        else:
            path = filedialog.askdirectory(parent=self, title="选择目录", mustexist=key != "output_dir")
        if path:
            self.inputs[key].set(path)

    def _write_log(self, message):
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_controls(self):
        enabled = "normal" if not self.job.busy else "disabled"
        self.start_button.configure(state=enabled)
        self.load_button.configure(state=enabled)
        self.export_button.configure(state=enabled if self.report is not None else "disabled")
        can_cancel = self.job.busy and self.operation == "calibrate" and not self.job.cancelled.is_set()
        self.cancel_button.configure(state="normal" if can_cancel else "disabled")

    def _run(self, operation, work, message):
        if self.job.busy:
            return
        self.operation = operation
        self.stage.set(message)
        self._write_log(message)
        self.job.start(work)
        self._set_controls()

    def start_calibration(self):
        options = {key: Path(value.get().strip()).expanduser() if value.get().strip() else None
                   for key, value in self.inputs.items()}
        try:
            for field in ("bag", "holdout_bag"):
                path = options[field]
                if path and path.is_file() and path.suffix.lower() == ".mcap":
                    path = options[field] = path.parent
                if (path is not None or field == "bag") and (not path or not (path / "metadata.yaml").is_file()):
                    raise ValueError("请选择包含 metadata.yaml 的 ROS 2 动态录包目录")
            if options["suggested"] and not options["suggested"].is_file():
                raise ValueError("对照 YAML 文件不存在")
            try:
                workers = int(self.workers.get())
                if workers < 1:
                    raise ValueError
            except ValueError:
                raise ValueError("Workers 必须为正整数") from None
        except ValueError as exc:
            self.stage.set(str(exc))
            self._write_log(str(exc))
            return
        options.update(
            workers=workers,
            enable_mod4_desawtooth=self.enable_mod4_desawtooth.get(),
            flat_ground_weight=DEFAULT_FLAT_GROUND_WEIGHT if self.enable_flat_ground_constraint.get() else 0.0,
            **{key: value.get() for key, value in self.flags.items()},
        )

        def work(progress, cancelled):
            from calib.pipeline import run_calibration_pipeline

            report = run_calibration_pipeline(**options, progress_cb=progress, cancel_check=cancelled)
            return state.load_report(report["artifacts"]["calibration_report"])

        self.progress.configure(value=0)
        self._run("calibrate", work, "正在启动动态标定…")

    def cancel_calibration(self):
        if self.operation == "calibrate" and self.job.busy and not self.job.cancelled.is_set():
            self.job.cancel()
            self.stage.set("正在取消，等待当前计算到达安全检查点…")
            self._write_log(self.stage.get())
            self._set_controls()

    def choose_report(self):
        path = filedialog.askopenfilename(parent=self, title="加载标定报告",
                                          filetypes=[("标定报告", "*.json"), ("所有文件", "*")])
        if path:
            self.load_report(path)

    def load_report(self, path):
        self._run("load", lambda _progress, _cancelled: state.load_report(path), f"加载报告 {path}")

    def _show_detail(self, event=None):
        selected = self.gates.tree.selection()
        if not selected:
            return
        row = self.gates.rows[int(selected[0])]
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", f"{row['item']} · {row['label']}    {row['details']}")
        self.detail.configure(state="disabled")
        self.detail.yview_moveto(0)

    def _open_page(self, event):
        iid = self.gates.tree.identify_row(event.y)
        if iid and self.gates.tree.identify_region(event.x, event.y) == "cell":
            self.results.select(self.pages[self.gates.rows[int(iid)]["page"]])
            return "break"

    def _show_diagnostics(self):
        report = self.report
        gates = report["gates"]
        statuses = " · ".join(f"{state.GATES[key]} {gate.get('status', '缺失')}"
                              for key, gate in gates.items() if key in state.GATES and key != "target_eval")
        statuses += " · 静态靶标复验 " + gates.get("target_eval", {}).get("status", "未检测")
        sections = [(f"完整门禁 · {report['overall_status']}", statuses),
                    ("报告", str(report["_gui"]["report_path"])),
                    ("Airy 四通道去锯齿（Mod-4）", state.build_mod4_info(report)["summary"])]
        sections.extend((f"{row['item']} · {row['label']}", row["details"]) for row in self.gates.rows)
        visible = {row["item"] for row in self.gates.rows}
        hidden = {state.GATES[key] for key in state.DIAGNOSTICS} - visible
        sections.extend((row["gate"], row["details"]) for row in state.build_gate_rows(report)
                        if row["gate"] in hidden)
        self._help_dialog("完整诊断", sections)

    def choose_export(self):
        self.export_bundle()

    def export_bundle(self, directory=None):
        report = self.report
        if report is None:
            return
        rows = state.build_acceptance_rows(report)
        decision = state.delivery_decision(report, rows)
        summary = "\n".join(f"{r['item']} · {r['label']}　{r['result']}" for r in rows
                            if r["status"] in ("WARN", "FAIL", "REVIEW"))
        if decision == "FAIL":
            if not messagebox.askyesno("不建议交付", f"正式门禁失败，已禁止导出交付包。\n{summary}\n仅导出诊断报告？",
                                       parent=self, default="no"):
                return
        elif decision == "WARN":
            if not messagebox.askyesno("需人工复核", f"{summary or '报告存在警告'}\n已复核并确认导出交付包？",
                                       parent=self, default="no"):
                return
        diagnostic = decision == "FAIL"
        if directory is None:
            directory = filedialog.askdirectory(parent=self, title="选择诊断目录" if diagnostic else "选择交付包目录")
        if directory:
            export = state.export_diagnostics if diagnostic else state.export_calibration_bundle
            self._run("diagnostic" if diagnostic else "export", lambda _progress, _cancelled: export(report, directory),
                      f"正在导出至 {directory}")

    def _display_report(self, report):
        lidar = state.build_four_lidars_rows(report)
        base = state.build_base_link_rows(report)
        rows = state.build_acceptance_rows(report)
        self.report = report
        if self.rviz is not None and self.rviz.winfo_exists():
            self.rviz.sync(report)
        decision = state.delivery_decision(report, rows)
        fg, bg = STATUS_COLORS[decision]
        label = {"PASS": "建议交付", "WARN": "需人工复核", "FAIL": "不建议交付"}[decision]
        self.badge.configure(text=label, foreground=fg, background=bg)
        self.scope.configure(text="双包盲测" if state.has_holdout(report) else "单包自检")
        self.export_button.configure(text="导出诊断报告…" if decision == "FAIL" else "导出标定交付包…")
        self.diagnostics.configure(state="normal")
        self.enable_mod4_desawtooth.set(state.build_mod4_info(report)["enabled"])
        self.gates.replace(rows)
        self._show_detail()
        summary = {k: state.display(v) for k, v in lidar["summary"].items()}
        self.lidar_summary.set(("18×18 条件数 {condition_number} · 秩 {rank}/18 · 收敛 {convergence_status}"
                                " · 迭代 {iterations} · 零泄漏 {zero_leakage} {leak_counts}"
                                "\n{flat_ground_constraint}").format(**summary))
        self.corrections.replace(lidar["corrections"])
        self.static.replace(lidar["static"])
        self.pose_source.set(f"外参来源 {state.display(base['source'])}")
        for table, key in ((self.pose, "extrinsics"), (self.keyframes, "keyframes"), (self.wheel, "wheel_intrinsics")):
            table.replace([base[key]] if base[key] else [])
        self.motion.replace(base["motion"])
        self.ground.replace(base["ground"])
        self.base_link_viz.set_data(report["_gui"]["base_link_viz"])
        self.target.set_report(report)

    def poll(self):
        for kind, value in self.job.poll():
            if kind == "progress":
                stage, fraction, message = value
                self.progress.configure(value=max(float(self.progress["value"]), min(100, max(0, 100 * fraction))))
                if not self.job.cancelled.is_set():
                    self.stage.set(STAGES.get(stage, stage))
                self._write_log(f"[{fraction:6.1%}] {stage} | {message}")
                continue
            if kind == "error":
                message = "标定已取消" if isinstance(value, CalibrationCancelled) else f"任务失败：{value}"
            elif self.operation in ("export", "diagnostic"):
                message = "已导出 YAML、JSON 和 HTML" if self.operation == "export" else "已导出诊断 JSON 和 HTML"
                self._write_log(str(value["calibration_report_html"]))
            else:
                try:
                    self._display_report(value)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    message = f"无法显示报告：{exc}"
                else:
                    message = f"报告已加载 · {value['overall_status']}"
                    if self.operation == "calibrate":
                        self.progress.configure(value=100)
            self.operation = None
            self.stage.set(message)
            self._write_log(message)
            self._set_controls()
        self.target.poll()
