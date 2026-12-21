"""V05 target overlays and asynchronous ROI re-evaluation."""
from itertools import combinations, product
from math import isfinite
import tkinter as tk
from tkinter import font, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from calib._calibration_runtime import ReadOnlySourceError
from calib.channel_bias import AIRY_SENSORS, format_mod4_summary
from calib.target_eval import clear_roi_override, reload_and_reevaluate_scene, scene_roi_directory
from v05.lidar_cube_core import COLORS

from .jobs import BackgroundJob
from .state import (
    MODES, ROI_FIELDS, SCHEMES, SENSORS, TARGET_COLUMNS, WEAK_FACE_GUIDANCE,
    build_target_rows, display, mod4_status, target_3d_conclusions, target_weak_face_rows,
)
from .widgets import STATUS_COLORS

BOX_EDGES = [(i, j) for i, j in combinations(range(8), 2) if (i ^ j) in (1, 2, 4)]
SCHEME_LABELS = {"calibrated": "动态标定解", "tf_static": "原厂 /tf_static", "suggested": "建议外参"}
MODE_LABELS = {"locked_native_planes": "锁定原生面", "free_reextract": "自由重提面"}
FIT_LABELS = {
    "vote10+ortho3": "十种子 + ortho3",
    "vote10": "十种子投票",
    "ortho3": "ortho3 正交精修",
}
PAIR_METRICS = tuple((key, label) for key, label in TARGET_COLUMNS[4:] if key != "status")


class TargetDetails(ttk.Frame):
    def __init__(self, parent, *, title="当前靶标指标与参数详情"):
        super().__init__(parent)
        self.conclusions = ttk.LabelFrame(self, text="结论", padding=(5, 3))
        self.conclusions.pack(fill="x", pady=(0, 5))
        self.notes = []
        self.conclusions.bind("<Configure>", self._wrap)

        details = ttk.LabelFrame(self, text=title, padding=4)
        details.pack(fill="both", expand=True)
        style = ttk.Style(self)
        self.metric_font = font.Font(root=self, font=style.lookup("Treeview", "font") or "TkDefaultFont")
        self.normal_size = self.metric_font.cget("size")
        style.configure("Target.Treeview", indent=10, font=self.metric_font)
        self.tree = ttk.Treeview(details, columns=("value",), show="tree headings", selectmode="none",
                                 style="Target.Treeview")
        self.tree.heading("#0", text="指标项", anchor="w")
        self.tree.heading("value", text="实测值", anchor="w")
        self.tree.column("#0", width=193, minwidth=0, stretch=False, anchor="w")
        self.tree.column("value", width=163, minwidth=0, stretch=False, anchor="w")
        self.tree.bind("<Configure>", self._resize_columns)
        scrollbar = ttk.Scrollbar(details, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        for status, (fg, bg) in STATUS_COLORS.items():
            self.tree.tag_configure(status, foreground=fg, background=bg)

    def _wrap(self, event):
        size = self.normal_size if event.width >= 365 else max(8, self.normal_size - 2)
        if size != self.metric_font.cget("size"):
            self.metric_font.configure(size=size)
        for label in self.notes:
            label.configure(wraplength=max(60, event.width - 23))

    def show_notes(self, rows):
        while len(self.notes) < len(rows):
            width = self.conclusions.winfo_width()
            self.notes.append(tk.Label(self.conclusions, justify="left", anchor="w", font=self.metric_font,
                                       wraplength=width - 23 if width > 80 else 330, padx=5, pady=2))
        for label in self.notes:
            label.pack_forget()
        for label, (status, message) in zip(self.notes, rows):
            fg, bg = STATUS_COLORS.get(status, ("#52677d", "#f3f6f8"))
            label.configure(text=message, fg=fg, bg=bg)
            label.pack(fill="x", pady=1)

    def _resize_columns(self, event):
        width = max(0, event.width - 4)
        # Reserve room for the signed factory delta even in a narrow pane.
        label_width = round(width * .51)
        self.tree.column("#0", width=label_width)
        self.tree.column("value", width=width - label_width)

    def _group(self, label, rows, *, value="", status=""):
        group = self.tree.insert("", "end", text=label, values=(value,), tags=(status,), open=True)
        for name, measured in rows:
            self.tree.insert(group, "end", text=name, values=(display(measured),))

    def replace(self, rows, *, segment=None, scheme="", mode="", sensors=None, mod4=None, weak_faces=()):
        notes = target_3d_conclusions(rows, sensors, mod4)
        self.show_notes(notes or [("", "暂无共视雷达对指标。")])
        self.tree.delete(*self.tree.get_children())
        if weak_faces:
            self._group("弱面退化提示", (
                *weak_faces,
                ("可能原因", "遮挡或弱面退化"),
                ("角点偏差", "不能单独定性"),
                ("建议优先参考", "视角完整的静止段"),
            ), status="WARN")
        if segment is not None:
            methods = {
                sensor: FIT_LABELS.get(info.get("plane_fit_method"), "V05 提面")
                for sensor, info in (sensors or {}).items()
                if info.get("plane_count")
            }
            distinct_methods = set(methods.values())
            method = next(iter(distinct_methods), "V05 提面" if sensors else None)
            fit_rows = []
            if len(distinct_methods) > 1:
                method = "按雷达显示"
                fit_rows.extend((f"{sensor} 提面方式", label) for sensor, label in methods.items())
            for sensor, info in (sensors or {}).items():
                votes = info.get("face_votes")
                if votes:
                    fit_rows.append((f"{sensor} 三面得票", "/".join(str(n) for n in votes)))
            self._group("复验设置", (
                ("靶标段", segment),
                ("外参方案", SCHEME_LABELS.get(scheme)),
                ("评价口径", MODE_LABELS.get(mode)),
                ("提面方式", method),
                *fit_rows,
            ))
        for row in rows:
            metrics = [(label, row.get(key)) for key, label in PAIR_METRICS]
            for key, label in (("corner_distance_cm", "相对原厂角点变化"),
                               ("point_to_plane_rms_cm", "相对原厂点面 RMS 变化")):
                old, new = row.get("factory_" + key), row.get(key)
                if old is not None and new is not None and isfinite(old) and isfinite(new):
                    metrics.append((label, f"{old:.2f} → {new:.2f} cm ({new-old:+.2f})"))
            for key, main, label in (
                    ("unconstrained_rms_cm", "point_to_plane_rms_cm", "独立拟合点面 RMS (cm)"),
                    ("unconstrained_mean_normal_error_deg", "mean_normal_error_deg", "独立拟合平均法向 (°)")):
                value = row.get(key)
                if value is not None and isfinite(value):
                    text = f"{value:.2f}"
                    if row.get(main) is not None and isfinite(row[main]):
                        text += f" (比正交 {value-row[main]:+.2f})"
                    metrics.append((label, text))
            if row["weak_face_involved"]:
                metrics.append(("弱面退化", "涉及弱面"))
            self._group(row["pair"], metrics, value=row["status"], status=row["status"])
        if mod4 is not None:
            estimates = mod4.get("sensors", {})
            status = mod4_status(mod4)
            mod4_rows = []
            for sensor in AIRY_SENSORS:
                info = estimates.get(sensor, {})
                ptp = info.get("ptp_mm")
                mod4_rows.append((f"{sensor} 峰峰值 (mm)", None if ptp is None else f"{ptp:.2f}"))
            self._group("Airy Mod-4 去锯齿", mod4_rows, value=status)
        if sensors:
            sensor_rows = []
            for sensor in SENSORS:
                info = sensors.get(sensor, {})
                roi_count = info.get("roi_point_count", info.get("point_count"))
                inliers = " / ".join(f"{n:,}" for n in info.get("plane_inliers", ()))
                sensor_rows.extend((
                    (f"{sensor} ROI 点数", None if roi_count is None else f"{roi_count:,}"),
                    (f"{sensor} 面内点数", inliers or "—"),
                ))
            self._group("雷达点数", sensor_rows)


def parse_roi(values):
    try:
        bounds = {key: float(values[key]) for key in ROI_FIELDS}
    except ValueError:
        raise ValueError("ROI 六个边界必须为数值") from None
    if (not all(map(isfinite, bounds.values())) or
            any(bounds[f"{a}_min"] >= bounds[f"{a}_max"] for a in "xyz")):
        raise ValueError("ROI 边界须为有限数值，每轴最小值须小于最大值")
    return bounds


class Target3DPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=8)
        self.job = BackgroundJob()
        self.segments = {}
        self.scenes = {}
        self.cache = {}
        self.result = None
        self.pending = False
        self._last_scene = None
        self.segment = tk.StringVar(self)
        self.scheme = tk.StringVar(self, value=SCHEMES[0])
        self.mode = tk.StringVar(self, value=MODES[0])
        self.show_faces = tk.BooleanVar(self, value=True)
        self.show_corners = tk.BooleanVar(self, value=True)
        self.mod4_desawtooth = tk.BooleanVar(self, value=True)
        self._report_mod4 = {}
        self.roi = {key: tk.StringVar(self) for key in ROI_FIELDS}
        self.mod4_status = tk.StringVar(self, value="")
        self.status = tk.StringVar(self, value="加载标定报告后可查看靶标")
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.segment_box = self._choice(bar, "靶标段", self.segment, (), 12, self.select_segment)
        self.scheme_box = self._choice(bar, "外参", self.scheme, (), 14, self.refresh)
        self.mode_box = self._choice(bar, "口径", self.mode, MODES, 21, self.refresh)
        ttk.Checkbutton(bar, text="拟合平面", variable=self.show_faces, command=self.draw).pack(side="left", padx=4)
        ttk.Checkbutton(bar, text="角点", variable=self.show_corners, command=self.draw).pack(side="left", padx=4)
        self.mod4_check = ttk.Checkbutton(
            bar, text="Airy 四通道去锯齿（Mod-4）",
            variable=self.mod4_desawtooth, command=self.toggle_mod4,
        )
        self.mod4_check.pack(side="left", padx=6)

        roi_bar = ttk.Frame(self)
        roi_bar.pack(fill="x", pady=4)
        ttk.Label(roi_bar, text="ROI (m)").pack(side="left", padx=(0, 6))
        self.roi_inputs = []
        for key, value in self.roi.items():
            ttk.Label(roi_bar, text=key).pack(side="left")
            field = ttk.Spinbox(roi_bar, from_=-1000, to=1000, increment=.01, textvariable=value, width=8)
            field.pack(side="left", padx=(2, 5))
            self.roi_inputs.append(field)
        self.recompute_button = ttk.Button(roi_bar, text="按当前 ROI 重算指标", command=self.recompute)
        self.recompute_button.pack(side="left", padx=3)
        self.reset_button = ttk.Button(roi_bar, text="恢复自动 ROI", command=self.reset_roi)
        self.reset_button.pack(side="left", padx=3)

        ttk.Label(self, textvariable=self.status, wraplength=1000).pack(anchor="w", pady=(0, 4))
        self.views = ttk.Panedwindow(self, orient="horizontal")
        self.views.pack(fill="both", expand=True)
        viewport = ttk.Frame(self.views)
        self.figure = Figure(figsize=(9.7, 6), dpi=90, facecolor="#f3f6f8")
        self.figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.ax = self.figure.add_subplot(projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=viewport)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("scroll_event", self.zoom)
        self.metrics = TargetDetails(self.views)
        self.metrics.show_notes([("", "加载报告后查看靶标结论。")])
        self.views.add(viewport, weight=7)
        self.views.add(self.metrics, weight=3)
        self._config_controls()

    @staticmethod
    def _choice(bar, label, variable, values, width, command):
        ttk.Label(bar, text=label).pack(side="left", padx=(4, 2))
        box = ttk.Combobox(bar, textvariable=variable, values=values, width=width, state="readonly")
        box.pack(side="left", padx=(0, 6))
        box.bind("<<ComboboxSelected>>", lambda _event: command())
        return box

    def _config_controls(self):
        active_scene = self.scenes.get(self.segment.get()) is not None and not self.job.busy
        self.segment_box.configure(state="readonly" if self.segments and not self.job.busy else "disabled")
        self.scheme_box.configure(state="readonly" if self.scheme_box["values"] and not self.job.busy else "disabled")
        self.mode_box.configure(state="readonly" if self.scheme_box["values"] and not self.job.busy else "disabled")
        for widget in (*self.roi_inputs, self.recompute_button, self.reset_button, self.mod4_check):
            widget.configure(state="normal" if active_scene else "disabled")

    def set_report(self, report):
        gui = report.get("_gui", {})
        target = gui.get("target_eval", report.get("target_eval", {}))
        self.segments = {f"Segment {row['segment_id']}": row for row in target.get("segments", [])}
        self.scenes = {f"Segment {key}": path for key, path in gui.get("scenes", {}).items()}
        mod4 = target.get("mod4_desawtooth")
        if isinstance(mod4, dict):
            self.mod4_desawtooth.set(bool(mod4.get("enabled", True)))
            self.mod4_status.set("Airy Mod-4：" + (mod4.get("summary") or format_mod4_summary(mod4, enabled=self.mod4_desawtooth.get())))
        else:
            self.mod4_desawtooth.set(bool(report.get("parameters", {}).get("enable_mod4_desawtooth", True)))
            self.mod4_status.set("")
        self._report_mod4 = mod4 if isinstance(mod4, dict) else dict(enabled=self.mod4_desawtooth.get())
        self.cache.clear()
        self.pending = self.job.busy
        self.segment_box.configure(values=tuple(self.segments))
        self.segment.set(next(iter(self.segments), ""))
        self.select_segment()

    def select_segment(self):
        name = self.segment.get()
        self.result = self.cache.get(name, self.segments.get(name))
        self._apply_result()
        if name in self.scenes and name not in self.cache:
            if self.job.busy:
                self.pending = True
            else:
                self._load(None)
        self._config_controls()

    def _apply_result(self):
        result = self.result or {}
        schemes = tuple(key for key in SCHEMES if key in result.get("candidates", {}))
        self.scheme_box.configure(values=schemes)
        if self.scheme.get() not in schemes:
            self.scheme.set(next(iter(schemes), ""))
        for key, value in self.roi.items():
            roi = result.get("roi") or {}
            value.set(str(roi[key]) if key in roi else "")
        mod4 = result.get("mod4_desawtooth") or self._report_mod4
        self.mod4_status.set(format_mod4_summary(mod4, enabled=bool(mod4.get("enabled", True))))
        self.refresh(reset_camera=True)

    def _load(self, override, *, persist_roi=False, clear_saved_roi=False, enable_mod4=None):
        name = self.segment.get()
        path = self.scenes[name]
        mod4_flag = self.mod4_desawtooth.get() if enable_mod4 is None else bool(enable_mod4)
        previous_notice = None
        reset_auto = clear_saved_roi
        if enable_mod4 is not None:
            # Keep this session's ROI when toggling Mod-4 after a read-only edit
            # or after restoring automatic ROI in a manually cropped report.
            current = self.result or {}
            previous_notice = current.get("roi_notice")
            roi = current.get("roi") or {}
            if previous_notice and roi.get("source") == "manual":
                override = roi
            reported_roi = self.segments[name].get("roi") or {}
            reset_auto = override is None and roi.get("source") != "manual" and (
                previous_notice is not None or reported_roi.get("source") == "manual")

        def work(_progress, cancelled):
            options = dict(roi_override=override, enable_mod4_desawtooth=mod4_flag,
                           cancel_check=cancelled, use_saved_roi=not reset_auto, reset_auto_roi=reset_auto)
            notice = previous_notice
            try:
                result = reload_and_reevaluate_scene(path, persist_roi=persist_roi, **options)
            except ReadOnlySourceError:
                result = reload_and_reevaluate_scene(path, **options)
                notice = "只读目录无法保存 ROI，仅本次生效"
            if clear_saved_roi:
                try:
                    clear_roi_override(scene_roi_directory(path), result["segment_id"])
                except ReadOnlySourceError:
                    notice = "只读目录无法清除已保存的 ROI，自动 ROI 仅本次生效"
            if notice:
                result["roi_notice"] = notice
            return name, result

        self.job.start(work)
        if override is not None or enable_mod4 is not None or clear_saved_roi:
            self.metrics.show_notes([("", "正在重算靶标指标…")])
        if override is not None:
            self.status.set("正在按 ROI 与去锯齿设置重算靶标…")
        elif enable_mod4 is not None:
            self.status.set("正在切换 Mod-4 去锯齿并重算靶标…")
        else:
            self.status.set("正在读取 V05 场景…")
        self._config_controls()

    def toggle_mod4(self):
        if self.job.busy or self.segment.get() not in self.scenes:
            return
        self.cache.clear()
        self._load(None, enable_mod4=self.mod4_desawtooth.get())

    def poll(self):
        for kind, value in self.job.poll():
            if self.pending:
                self.pending = False
                self.select_segment()
            elif kind == "result":
                name, self.result = value
                self.cache[name] = self.result
                self._apply_result()
            elif kind == "error":
                self.metrics.show_notes([("", "处理失败，请重新加载或重算。")])
                self.status.set(f"靶标场景处理失败：{value}")
            self._config_controls()

    def recompute(self):
        if self.job.busy or self.segment.get() not in self.scenes:
            return
        try:
            bounds = parse_roi({key: item.get() for key, item in self.roi.items()})
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self._load(bounds, persist_roi=True)

    def reset_roi(self):
        if not self.job.busy and self.segment.get() in self.scenes:
            self._load(None, clear_saved_roi=True)

    def refresh(self, *, reset_camera=False):
        result = self.result or {}
        scheme, mode = self.scheme.get(), self.mode.get()
        rows = [row for row in build_target_rows(result) if row["scheme"] == scheme and row["mode"] == mode]
        selected = result.get("candidates", {}).get(scheme, {}).get(mode, {})
        mod4 = (result.get("mod4_desawtooth") or self._report_mod4) if result else None
        sensors = selected.get("sensors", {})
        segment_id = result.get("segment_id")
        weak_faces = target_weak_face_rows(segment_id, sensors)
        self.metrics.replace(rows, segment=segment_id, scheme=scheme, mode=mode,
                             sensors=sensors, mod4=mod4, weak_faces=weak_faces)
        message = None
        if not self.segments:
            message = "本报告无靶标复验段"
        elif self.segment.get() not in self.scenes:
            message = "场景点云不可用，显示报告中的指标"
        elif self.job.busy:
            pass
        elif self.scene is None:
            message = "当前段没有可显示的拟合场景"
        else:
            counts = " · ".join(f"{sensor} {len(points):,} 点" for sensor, points in self.scene.points.items())
            roi = result["roi"]
            if roi.get("override_store"):
                prefix = "手动 ROI（已保存，下次自动使用）"
            elif roi["source"] == "manual":
                prefix = "手动 ROI · 本次复验"
            else:
                prefix = "自动 ROI"
            status = result["candidates"][scheme][mode]["status"]
            message = f"{prefix} · {status} · {counts}"
        if message is not None:
            if result.get("roi_notice"):
                message = f"{result['roi_notice']} · {message}"
            if weak_faces:
                affected = "、".join(f"{label} {value}" for label, value in weak_faces)
                message += "\n" + "；".join((affected, *WEAK_FACE_GUIDANCE))
            self.status.set(message)
        self.draw(reset_camera=reset_camera)

    @property
    def scene(self):
        return (self.result or {}).get("views", {}).get(self.scheme.get(), {}).get(self.mode.get())

    def draw(self, *, reset_camera=False):
        ax = self.ax
        previous = tuple(getattr(ax, f"get_{a}lim")() for a in "xyz")
        elev, azim = ax.elev, ax.azim
        ax.clear()
        scene = self.scene
        if scene is None:
            self._last_scene = None
            ax.set_axis_off()
            self.canvas.draw_idle()
            return
        ax.set_axis_on()
        for sensor, points in scene.points.items():
            if not len(points):
                continue
            color = COLORS[sensor]
            ax.scatter(*points.T, s=2, c=color, alpha=.68, depthshade=False, label=sensor)
            if self.show_faces.get():
                faces = [face["vertices"] for face in scene.metadata["faces"][sensor] if face["vertices"]]
                if faces:
                    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors=color, alpha=.24))
            corner = scene.metadata.get("corners", {}).get(sensor)
            if self.show_corners.get() and corner is not None:
                ax.scatter(*corner, s=52, c=color, marker="X", edgecolors="#142d3d", linewidths=.7, depthshade=False)
        bounds = np.asarray(scene.metadata["bounds"])
        vertices = np.asarray(list(product(*bounds)))
        for i, j in BOX_EDGES:
            ax.plot(*vertices[[i, j]].T, color="#758494", alpha=.55, linewidth=.8, linestyle="--")
        if any(len(points) for points in scene.points.values()):
            ax.legend(loc="upper left", markerscale=4)
        same_view = not reset_camera and self._last_scene
        center = bounds.mean(axis=1)
        radius = np.ptp(bounds, axis=1).max() * .63
        # Identical limits across extrinsics and modes make the overlay comparable.
        limits = previous if same_view else np.column_stack((center - radius, center + radius))
        for axis, limit in zip("xyz", limits):
            getattr(ax, f"set_{axis}lim")(*limit)
            getattr(ax, f"set_{axis}label")(f"{axis.upper()} (m)")
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        self._last_scene = scene
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes is not self.ax or self.scene is None:
            return
        ratio = .85 if event.step > 0 else 1 / .85
        for axis in "xyz":
            low, high = getattr(self.ax, f"get_{axis}lim")()
            center = (low + high) / 2
            radius = (high - low) / 2 * ratio
            getattr(self.ax, f"set_{axis}lim")(center - radius, center + radius)
        self.canvas.draw_idle()
