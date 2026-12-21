"""Tk 3D review panel for base_link calibration."""
from functools import lru_cache
from math import ceil, degrees, exp, log
from pathlib import Path
from time import monotonic
import tkinter as tk
from tkinter import ttk

from matplotlib import font_manager, ft2font
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from .state import SENSORS, WHEEL_COLUMNS, base_link_conclusions
from .target_3d_panel import TargetDetails

SCOPES = {"self_check": "自检", "holdout": "跨包盲测"}
DIRECTIONS = {"all": "全部", "straight": "直行", "left": "左转", "right": "右转"}
INK, MUTED = "#203349", "#52677d"
BLUE, ORANGE, TRACK = "#1763a5", "#e28230", "#8c9fb4"
LAYERS = dict(lidar="雷达轨迹", wheel="里程计轨迹", keyframes="关键帧",
              attitude="姿态标记", ground="地平面网格")
ATTITUDE_BUDGET = 40
HEIGHT_OPTIONS = ("1×", "自动", "5×", "10×", "50×")
VIEW_ANGLE = (24, -48)
FRAME_INTERVAL = 1 / 60
WHEEL_SETTLE_MS = 100
CHART_TEXT = {
    "dashed": ("雷达轨迹（非关键帧）", "LiDAR (outside windows)"),
    "lidar": ("雷达 base_link 轨迹", "LiDAR base_link"),
    "wheel": ("轮速里程计 base_link 轨迹", "Wheel odometry base_link"),
    "attitude": ("姿态轴 X 红 · Y 绿 · Z 蓝", "Attitude axes X red · Y green · Z blue"),
    "start": ("起点", "Start"),
    "end": ("终点", "End"),
    "straight": ("直", "S"),
    "left": ("左", "L"),
    "right": ("右", "R"),
    "scale": ("高度放大", "Height scale"),
    "empty": ("等待加载标定报告", "Load a calibration report"),
    "skipped": ("已跳过 base_link 标定", "base_link calibration skipped"),
    "missing": ("缺少 corrected_lio.npz，无法绘制 3D 轨迹", "Missing corrected_lio.npz. No 3D trajectory."),
    "missing_holdout": ("缺少 holdout_lo.npz，无法绘制 3D 轨迹", "Missing holdout_lo.npz. No 3D trajectory."),
    "invalid": ("轨迹归档或外参不可用，无法绘制 3D 轨迹", "Track archive or extrinsics unavailable."),
    "no_ground": ("没有可用地面观测", "Ground observations unavailable"),
    "height": ("Z (m，实测)", "Z (m, actual)"),
}


@lru_cache(maxsize=1)
def _chart_font():
    """Use a registered CJK face when it covers every localized chart label."""
    labels = [zh for zh, _ in CHART_TEXT.values()]
    chars = {ord(c) for c in "".join(labels) + "×−" if ord(c) > 127}
    cjk_names = ("cjk sc", "noto sans sc", "source han sans", "microsoft yahei",
                 "simhei", "wenquanyi", "pingfang sc", "droid sans fallback", "cjk")
    manager = font_manager.fontManager
    registered = list(dict.fromkeys(
        entry.fname for name in cjk_names for entry in manager.ttflist if name in entry.name.lower()))
    local = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
              "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    windows = ("/mnt/c/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/simhei.ttf")
    native = [filename for filename in registered if not filename.startswith("/mnt/")]
    for filename in dict.fromkeys((*local, *native, *registered, *windows)):
        try:
            if Path(filename).is_file() and chars.issubset(ft2font.FT2Font(filename).get_charmap()):
                if filename not in registered:
                    manager.addfont(filename)
                return font_manager.FontProperties(fname=filename)
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def _value(value, digits=2, *, signed=False):
    return "—" if value is None else f"{value:{'+' if signed else ''}.{digits}f}"


def _sample(items, count):
    if len(items) <= count:
        return items
    return [items[i] for i in np.linspace(0, len(items) - 1, count, dtype=int)]


class KeyframeLabel(Annotation):
    """Place a projected window label in the first free slot near its anchor."""
    offsets = ((3, 4), (3, -11), (-20, 4), (-20, -11), (3, 14), (-20, 14),
               (3, -21), (-20, -21), (13, 4), (13, -11), (-30, 4), (-30, -11))

    def __init__(self, text, point, font, occupied, first):
        super().__init__(text, (0, 0), xytext=(0, 0), textcoords="offset points",
                         annotation_clip=False, color=INK, fontsize=8, fontproperties=font,
                         bbox=dict(facecolor="#f8fafc", edgecolor="none", alpha=.83, pad=.65),
                         arrowprops=dict(arrowstyle="-", color="#9baab8", lw=.55, shrinkB=1),
                         zorder=9)
        self.point = point
        self.occupied = occupied
        self.first = first
        self._layout_key = self._layout = None

    def _get_layout(self, renderer):
        # Text layout is relative to the anchor, so camera motion and slot changes can reuse it.
        font = self.get_fontproperties()
        key = (self.get_text(), font, type(renderer), renderer.points_to_pixels(72),
               self.get_horizontalalignment(), self.get_verticalalignment(), self.get_rotation(),
               self.get_rotation_mode(), self.get_usetex())
        if self._layout_key != key:
            self._layout = super()._get_layout(renderer)
            self._layout_key = (key[0], font.copy(), *key[2:])
        return self._layout

    def draw(self, renderer):
        if not self.get_visible():
            return
        if self.first:
            self.occupied.clear()
        self.xy = proj3d.proj_transform(*self.point, self.axes.M)[:2]
        anchor_x, anchor_y = self.axes.transData.transform(self.xy)
        extent, _, _ = self._get_layout(renderer)
        pixels_per_point = renderer.points_to_pixels(1)
        for x, y in self.offsets:
            box = extent.translated(anchor_x + x * pixels_per_point, anchor_y + y * pixels_per_point)
            if not box.expanded(1.08, 1.1).count_overlaps(self.occupied):
                break
        self.set_position((x, y))
        self.occupied.append(box)
        super().draw(renderer)


class BaseLinkDetails(TargetDetails):
    def __init__(self, parent):
        super().__init__(parent, title="base_link 指标")

    def show(self, data, scope, scheme, view):
        position = self.tree.yview()[0]
        self.tree.delete(*self.tree.get_children())
        score = (data["factory_scores"].get(scope) if scheme == "tf_static" else data["scopes"][scope]) or {}
        motion = score.get("motion", {}).get("raw" if scheme == "tf_static" else "adapted") or view.get("motion", {})
        metrics = view.get("metrics", {})
        ground = score.get("ground") or {}
        conclusions = base_link_conclusions(metrics, motion, ground) or [("", "当前数据不足，无法自动解读。")]
        self.show_notes(conclusions)

        self._group("轨迹吻合度", [
            ("平均 3D 终点偏差 (cm)", _value(metrics.get("endpoint_mean"))),
            ("最大 3D 终点偏差 (cm)", _value(metrics.get("endpoint_max"))),
            ("窗口平均高度差 (cm)", _value(metrics.get("window_dz_mean"))),
            ("窗口最大高度差 (cm)", _value(metrics.get("window_dz_max"))),
            ("平均航向差 (°)", _value(metrics.get("yaw_mean"))),
            ("最大航向差 (°)", _value(metrics.get("yaw_max"))),
            ("窗口总里程 (m)", _value(metrics.get("distance"))),
            ("roll 平均偏差 (°)", _value(metrics.get("roll"))),
            ("pitch 平均偏差 (°)", _value(metrics.get("pitch"))),
            ("全程终点漂移 (cm)", _value(metrics.get("drift"))),
        ])
        self._group("全局轨迹（含 LIO 漂移）", [
            ("z 中位数 (cm)", _value(metrics.get("z_median"), signed=True)),
            ("最大 |z| (cm)", _value(metrics.get("z_max"))),
        ])

        group = self.tree.insert("", "end", text="运动残差（滑窗）", open=True)
        for key, label in DIRECTIONS.items():
            stats = motion.get(key, {})
            row = self.tree.insert(group, "end", text=label, open=(key == "all"))
            for name, title, digits, explanation in (
                ("translation_rms_cm", "平移 RMS (cm)", 4, ("轮速与雷达位移差", "关联 x/y 与 s_v")),
                ("lateral_residual_rms_mps", "横向 RMS (m/s)", 5, ("车体系侧向速度差", "不侧滑应近零")),
                ("yaw_rms_deg", "偏航 RMS (°)", 4, ("航向变化差", "主要反映轮速模型")),
            ):
                item = self.tree.insert(row, "end", text=title, values=(_value(stats.get(name), digits),), open=True)
                self.tree.insert(item, "end", text=explanation[0], values=(explanation[1],))
                if name == "lateral_residual_rms_mps":
                    self.tree.insert(item, "end", text="主要关联外参", values=("yaw / x / y",))
            self.tree.insert(row, "end", text="雷达侧向速度", values=(_value(stats.get("lateral_rms_mps"), 5),))

        factory = data.get("factory_poses", {}).get(scope) or data["factory_pose"] or {}
        pose = factory if scheme == "tf_static" else data["pose"] or {}
        self._group("外参（括号为原厂差值）", [
            (f"{key} ({'m' if key in 'xyz' else '°'})", self._pose_value(key, pose, factory))
            for key in ("x", "y", "z", "roll", "pitch", "yaw")])
        self._group("四雷达地面（z / 倾角）", [
            (sensor, f"{_value(ground.get(sensor, {}).get('median_z_cm'), signed=True)} cm / "
                     f"{_value(ground.get(sensor, {}).get('median_tilt_deg'))}°") for sensor in SENSORS])

        counts = (data["keyframes"] if scope == "self_check" else view.get("counts", {}))
        model = data["models"][scheme]
        missing = " / ".join(label for key, label in (("straight", "直行"), ("left_turn", "左转"),
                                                        ("right_turn", "右转")) if counts.get(key) == 0)
        self._group("关键帧与轮速内参" if scope == "self_check" else "盲测窗口与轮速内参", [
            ("总数", counts.get("total", "—")),
            ("直行 / 左转 / 右转", " / ".join(str(counts.get(key, "—"))
                                            for key in ("straight", "left_turn", "right_turn"))),
            ("缺失方向", missing or ("无" if counts else "—")),
            *((label, _value(model.get(key), 5)) for key, label in WHEEL_COLUMNS),
        ])
        fitted = view.get("ground")
        self._group("怎么看", [
            ("蓝 / 橙 / 灰虚线", "雷达 / 轮速 / 窗外"),
            ("红 X · 绿 Y · 蓝 Z", "雷达实 / 轮速虚"),
            ("地面网格", "世界地面拟合"),
        ])
        if fitted:
            self._group("地面拟合诊断", [
                ("平面残差 RMS (cm)", _value(fitted["rms_cm"])),
                ("距离绝对值中位 (cm)", _value(fitted["median_abs_cm"])),
                ("法向夹角中位 (°)", _value(fitted["tilt_median"])),
                ("同步观测数", str(fitted["used"])),
            ])
        self.tree.yview_moveto(position)

    @staticmethod
    def _pose_value(key, pose, factory):
        value, original = pose.get(key), factory.get(key)
        if value is None:
            return "—"
        delta = value - original if original is not None else None
        if key not in "xyz":
            value = degrees(value)
            if delta is not None:
                delta = degrees(np.arctan2(np.sin(delta), np.cos(delta)))
        return f"{_value(value, 3)} ({_value(delta, 3, signed=True)})"

    def empty(self, message):
        self.tree.delete(*self.tree.get_children())
        self.show_notes([("", message)])


class _ViewportCanvas(FigureCanvasTkAgg):
    def __init__(self, figure, master, request_frame):
        self._request_frame = request_frame
        super().__init__(figure, master=master)

    def draw_idle(self):
        self._request_frame()


class BaseLinkVizPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=(8, 5))
        self.data = None
        self.chart_font = _chart_font()
        self.layers = {}
        self.artists = {}
        self._drag_button = None
        self._drag_origin = self._drag_point = None
        self._wheel_steps = self._log_zoom = 0.
        self._lightweight = False
        self._frame_timer = self._restore_timer = self._split_idle = None
        self._last_frame_start = 0.
        self._closed = False

        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(0, 2))
        self.scheme = self._choice(toolbar, "外参", ("tf_static", "calibrated"), 11, self._refresh)
        self.scheme.set("calibrated")
        self.scope = self._choice(toolbar, "数据范围", (), 9, self._refresh)
        self.height = self._choice(toolbar, "高度放大", HEIGHT_OPTIONS, 5, self._draw)
        self.height.current(0)
        ttk.Button(toolbar, text="重置视角", command=self._reset_camera).pack(side="left", padx=4)
        for key, label in LAYERS.items():
            var = self.layers[key] = tk.BooleanVar(self, True)
            ttk.Checkbutton(toolbar, text=label, variable=var,
                            command=self._update_layers).pack(side="left", padx=2)

        self.views = ttk.Panedwindow(self, orient="horizontal")
        self.views.pack(fill="both", expand=True)
        viewport = ttk.Frame(self.views)
        self.figure = Figure(figsize=(6.5, 5), dpi=90, facecolor="#f8fafc")
        self.figure.subplots_adjust(left=.01, right=.97, bottom=.01, top=.98)
        self.ax = self.figure.add_subplot(projection="3d", computed_zorder=False)
        self.canvas = _ViewportCanvas(self.figure, viewport, self._request_frame)
        widget = self.canvas.get_tk_widget()
        widget.pack(fill="both", expand=True)
        for signal, default, callback in (
            ("button_press_event", self.ax._button_press, self._press),
            ("motion_notify_event", self.ax._on_move, self._motion),
            ("button_release_event", self.ax._button_release, self._release),
        ):
            # The callback registry returns the existing connection for a bound method.
            self.canvas.mpl_disconnect(self.canvas.mpl_connect(signal, default))
            self.canvas.mpl_connect(signal, callback)
        self.canvas.mpl_connect("scroll_event", self._zoom)
        widget.bind("<FocusOut>", self._abort_interaction, add="+")
        widget.bind("<Unmap>", self._abort_interaction, add="+")
        widget.bind("<Map>", lambda _event: self._request_frame(), add="+")
        widget.bind("<Destroy>", self._close_viewport, add="+")
        self.bind("<Unmap>", self._abort_interaction, add="+")
        self.details = BaseLinkDetails(self.views)
        self.views.add(viewport, weight=7)
        self.views.add(self.details, weight=3)
        self.views.bind("<Map>", self._initial_split)
        self._set_controls(False)
        self._draw()

    def _initial_split(self, _event):
        def place():
            self._split_idle = None
            self.views.sashpos(0, round(.7 * self.views.winfo_width()))
        self._split_idle = self.after_idle(place)
        self.views.unbind("<Map>")

    @staticmethod
    def _choice(parent, label, values, width, command):
        ttk.Label(parent, text=label).pack(side="left", padx=(4, 3))
        box = ttk.Combobox(parent, values=values, state="readonly", width=width)
        box.pack(side="left", padx=(0, 12))
        box.bind("<<ComboboxSelected>>", command)
        return box

    def _set_controls(self, enabled):
        for box in (self.scheme, self.scope, self.height):
            box.state(["!disabled" if enabled else "disabled"])

    def set_data(self, data):
        self.data = data
        self._set_controls(not data["skipped"])
        self.scope.configure(values=[SCOPES[key] for key in data.get("scopes", {})])
        self.scope.set(SCOPES["self_check"] if not data["skipped"] else "")
        self.ax.view_init(*VIEW_ANGLE)
        self._refresh()

    def _text(self, key):
        return CHART_TEXT[key][0 if self.chart_font else 1]

    def _selected(self):
        if not self.data or self.data["skipped"]:
            return None, {}
        scope = tuple(self.data["scopes"])[self.scope.current()]
        return scope, self.data["views"].get(scope, {}).get(self.scheme.get(), {})

    def _refresh(self, _event=None):
        scope, view = self._selected()
        if scope:
            self.details.show(self.data, scope, self.scheme.get(), view)
        else:
            self.details.empty("已跳过 base_link 标定")
        self._draw()

    def _reset_camera(self):
        self.ax.view_init(*VIEW_ANGLE)
        self._draw()

    def _request_frame(self):
        if self._closed or self._frame_timer is not None:
            return
        remaining = self._last_frame_start + FRAME_INTERVAL - monotonic()
        self._frame_timer = self.after(max(0, ceil(1000 * remaining)), self._render_frame)

    def _render_frame(self):
        self._frame_timer = None
        if not self.canvas.get_tk_widget().winfo_ismapped():
            return
        self._last_frame_start = monotonic()
        self._apply_camera_input()
        self.canvas.draw()

    def _apply_camera_input(self):
        ax = self.ax
        zoom = log(.87) * self._wheel_steps
        self._wheel_steps = 0.
        if self._drag_origin != self._drag_point:
            x0, y0 = self._drag_origin
            x1, y1 = self._drag_point
            self._drag_origin = self._drag_point
            dx = (x1 - x0) / max(1., ax.bbox.width)
            dy = (y1 - y0) / max(1., ax.bbox.height)
            if self._drag_button == MouseButton.LEFT:
                ax.view_init((ax.elev - 180 * dy + 180) % 360 - 180,
                             (ax.azim - 180 * dx + 180) % 360 - 180)
            elif self._drag_button == MouseButton.MIDDLE:
                elev, azim = np.deg2rad([ax.elev, ax.azim])
                sin_e, cos_e = np.sin(elev), np.cos(elev)
                sin_a, cos_a = np.sin(azim), np.cos(azim)
                offsets = (dy * sin_e * cos_a + dx * sin_a,
                           dy * sin_e * sin_a - dx * cos_a, -dy * cos_e)
                for offset, (low, high), setter in zip(
                        offsets, (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()),
                        (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                    shift = offset * (high - low)
                    setter(low + shift, high + shift)
            else:
                zoom += 2 * dy
        if zoom:
            # Bound cumulative scale so a large wheel burst cannot collapse or overflow the limits.
            new_zoom = float(np.clip(self._log_zoom + zoom, -log(100), log(100)))
            factor = exp(new_zoom - self._log_zoom)
            self._log_zoom = new_zoom
            for (low, high), setter in zip((ax.get_xlim(), ax.get_ylim(), ax.get_zlim()),
                                           (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                center = (low + high) / 2
                half = (high - low) * factor / 2
                setter(center - half, center + half)

    def _set_lightweight(self, enabled):
        if self._lightweight != enabled:
            self._lightweight = enabled
            self._update_detail_visibility()

    def _cancel_restore(self):
        if self._restore_timer is not None:
            self.after_cancel(self._restore_timer)
            self._restore_timer = None

    def _zoom(self, event):
        if event.inaxes is not self.ax or not event.step or not any(self.artists.values()):
            return
        self.canvas.get_tk_widget().focus_set()
        self._cancel_restore()
        self._set_lightweight(True)
        self._wheel_steps += event.step
        self._request_frame()
        if self._drag_button is None:
            self._restore_timer = self.after(WHEEL_SETTLE_MS, self._restore_wheel)

    def _restore_wheel(self):
        self._restore_timer = None
        self._set_lightweight(False)
        self._request_frame()

    def _press(self, event):
        if (event.inaxes is self.ax and self._drag_button is None
                and event.button in (MouseButton.LEFT, MouseButton.MIDDLE, MouseButton.RIGHT)
                and any(self.artists.values())):
            self.canvas.get_tk_widget().focus_set()
            self._cancel_restore()
            self._drag_button = event.button
            self._drag_origin = self._drag_point = (event.x, event.y)
            self._set_lightweight(True)
            self._request_frame()

    def _motion(self, event):
        if self._drag_button is not None:
            self._drag_point = (event.x, event.y)
            self._request_frame()

    def _release(self, event):
        if self._drag_button is not None and event.button == self._drag_button:
            self._apply_camera_input()
            self._end_interaction()
            self._request_frame()

    def _end_interaction(self):
        self._cancel_restore()
        self._drag_button = None
        self._drag_origin = self._drag_point = None
        self._wheel_steps = 0.
        self._set_lightweight(False)

    def _cancel_frame(self):
        if self._frame_timer is not None:
            self.after_cancel(self._frame_timer)
            self._frame_timer = None

    def _abort_interaction(self, event):
        if self._lightweight:
            self._apply_camera_input()
            self._end_interaction()
            if event.type == tk.EventType.FocusOut:
                self._request_frame()
        if event.type == tk.EventType.Unmap:
            self._cancel_frame()

    def _close_viewport(self, _event):
        self._closed = True
        self._end_interaction()
        self._cancel_frame()
        if self._split_idle is not None:
            self.after_cancel(self._split_idle)
            self._split_idle = None

    def _update_detail_visibility(self):
        lidar, wheel = self._attitude_layers()
        visibility = dict(keyframes=self.layers["keyframes"].get(), attitude=lidar or wheel,
                          captions=True, endpoint_labels=self.layers["lidar"].get(),
                          ground_surface=self.layers["ground"].get())
        for key, visible in visibility.items():
            for artist in self.artists[key]:
                artist.set_visible(visible and not self._lightweight)
        legend = self.ax.get_legend()
        if legend:
            legend.set_visible(not self._lightweight)
        if any(self.artists.values()):
            if self._lightweight:
                self.ax.set_axis_off()
            else:
                self.ax.set_axis_on()

    def _attitude_layers(self):
        enabled = self.layers["attitude"].get()
        return (enabled and self.layers["lidar"].get(),
                enabled and self.layers["wheel"].get() and self.layers["keyframes"].get())

    def _draw(self, _event=None):
        self._end_interaction()
        self._log_zoom = 0.
        scope, view = self._selected()
        ax = self.ax
        camera = ax.elev, ax.azim
        ax.clear()
        ax.view_init(*camera)
        self.artists = {key: [] for key in ("outside", "full", "lidar", "wheel", "keyframes",
                                            "endpoints", "endpoint_labels", "captions", "attitude",
                                            "ground", "ground_surface")}
        self.attitude_lidar = self.attitude_wheel = np.empty((0, 3, 2, 3))
        if not view:
            ax.set_axis_off()
            if scope:
                message = ("invalid" if scope in self.data["archives"] else
                           "missing" if scope == "self_check" else "missing_holdout")
            else:
                message = "skipped" if self.data else "empty"
            ax.text2D(.5, .5, self._text(message), ha="center", va="center",
                      transform=ax.transAxes, fontproperties=self.chart_font, color=MUTED)
            self.canvas.draw_idle()
            return
        ax.set_axis_on()
        blue = view["blue"][:, :3, 3]
        xy_lo, xy_hi = blue[:, :2].min(axis=0) - 1, blue[:, :2].max(axis=0) + 1
        span = max(xy_hi - xy_lo)
        z_lo, z_hi = blue[:, 2].min(), blue[:, 2].max()
        if view["ground"]:
            z_lo, z_hi = min(0., z_lo), max(0., z_hi)
        # Aim for a quarter of the longest horizontal span at automatic scale.
        height = self.height.get()
        scale = (int(np.clip(round(.25 * span / max(z_hi - z_lo, .005)), 1, 50))
                 if height == "自动" else int(height[:-1]))
        stretch = np.array([1., 1., scale])
        self._caption(.97, f"{self._text('scale')} {scale}×")
        if view["ground"]:
            self._draw_ground(xy_lo, xy_hi)
        else:
            self._caption(.90, self._text("no_ground"))

        points = blue * stretch
        gaps = np.ones(len(blue) - 1, dtype=bool)
        blue_paths, orange_paths = [], []
        labels = []
        for path in view["paths"]:
            segment = path["segment"]
            gaps[segment.start:segment.stop - 1] = False
            if path["orange"] is not None:
                orange_paths.append(path["orange"][:, :3, 3] * stretch)
            blue_paths.append(points[segment])
            mark = KeyframeLabel(f"{path['number']}{self._text(path['direction'])}",
                                 points[segment.start], self.chart_font, labels, not self.artists["keyframes"])
            ax.add_artist(mark)
            self.artists["keyframes"].append(mark)
        for key, paths, color, width, order in (("wheel", orange_paths, ORANGE, 2.6, 4),
                                                ("lidar", blue_paths, BLUE, 2.1, 5)):
            if paths:
                self._lines(key, paths, colors=color, linewidths=width, zorder=order)
        # Use NaN separators to omit every edge inside a keyframe window.
        cuts = np.flatnonzero(~gaps) + 1
        dash = np.insert(points, cuts, np.nan, axis=0)
        self._line("full", points, color=TRACK, linestyle="--", lw=1.25, zorder=3)
        self._line("outside", dash, color=TRACK, linestyle="--", lw=1.25, zorder=3)
        for key, point, marker, color in (("start", points[0], "o", "#006952"),
                                           ("end", points[-1], "s", "#804f88")):
            self._line("endpoints", [point], marker=marker, color=color, markersize=4, zorder=7)
            self.artists["endpoint_labels"].append(ax.text(
                *point, f"  {self._text(key)}", color=color,
                fontproperties=self.chart_font, fontsize=8, zorder=8))

        z_visual_ratio = self._limits(orange_paths, xy_lo, xy_hi, z_lo * scale, z_hi * scale, scale)
        self._draw_attitude(view, stretch, z_visual_ratio)
        ax.set(xlabel="X (m)", ylabel="Y (m)")
        ax.set_zlabel(self._text("height"), fontproperties=self.chart_font, fontsize=8)
        ax.zaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / scale:.3g}"))
        ax.tick_params(labelsize=8, colors=MUTED, pad=1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
            axis.pane.set_facecolor("#f8fafc")
        ax.grid(False)
        self._update_layers()

    def _caption(self, y, text):
        self.artists["captions"].append(self.ax.text2D(
            .98, y, text, ha="right", va="top", color=MUTED, transform=self.figure.transFigure,
            fontproperties=self.chart_font, fontsize=9))

    def _line(self, key, points, **style):
        artist, = self.ax.plot(*np.asarray(points).T, **style)
        self.artists[key].append(artist)

    def _lines(self, key, segments, **style):
        collection = Line3DCollection(segments, **style)
        self.ax.add_collection3d(collection)
        self.artists[key].append(collection)

    def _draw_ground(self, low, high):
        x, y = np.meshgrid([low[0], high[0]], [low[1], high[1]])
        surface = self.ax.plot_surface(x, y, np.zeros_like(x), color="#dce4eb", alpha=.30,
                                       shade=False, linewidth=0, zorder=0)
        self.artists["ground_surface"].append(surface)
        spacing = max(2., max(high - low) / 7)
        xs, ys = (np.linspace(lo, hi, max(2, round((hi - lo) / spacing) + 1))
                  for lo, hi in zip(low, high))
        grid = [[(x, low[1], 0.), (x, high[1], 0.)] for x in xs]
        grid.extend([(low[0], y, 0.), (high[0], y, 0.)] for y in ys)
        self._lines("ground", grid, colors="#a3b4c3", alpha=.42, linewidths=.55, zorder=1)

    def _draw_attitude(self, view, stretch, z_visual_ratio=1.):
        times = view["times"]
        bounds, orange = set(), []
        for path in sorted(view["paths"], key=lambda path: path["segment"].start):
            segment = path["segment"]
            bounds.update((segment.start, segment.stop - 1))
            if path["orange"] is not None:
                orange.extend(path["orange"][[0, -1]])
        # Use the budget on window boundaries first, sharing it across both tracks.
        wheel_count = min(len(orange), max(ATTITUDE_BUDGET // 2, ATTITUDE_BUDGET - len(bounds)))
        blue = _sample(sorted(bounds), ATTITUDE_BUDGET - wheel_count)
        capacity = ATTITUDE_BUDGET - len(blue) - wheel_count
        if capacity:
            regular = np.unique(times.searchsorted(np.arange(times[0], times[-1], 2.)))
            blue.extend(_sample([index for index in regular if index not in bounds], capacity))
        self.attitude_lidar = self._attitude_segments(view["blue"][blue], stretch, z_visual_ratio)
        self.attitude_wheel = self._attitude_segments(_sample(orange, wheel_count), stretch, z_visual_ratio)
        if len(self.attitude_lidar) or len(self.attitude_wheel):
            for tint in ("#c64b43", "#3c9261", "#388acf"):
                self._lines("attitude", [], colors=tint, linewidths=1.25, zorder=6)

    @staticmethod
    def _attitude_segments(poses, stretch, z_visual_ratio=1.):
        poses = np.asarray(poses).reshape(-1, 4, 4)
        origin = poses[:, None, :3, 3] * stretch
        # Keep the 3D triad visually isotropic even when box_aspect stretches Z.
        axis_scale = np.array([.35, .35, .35 / max(z_visual_ratio, 1e-6)])
        vectors = poses[:, :3, :3].transpose(0, 2, 1) * axis_scale
        return np.stack((np.broadcast_to(origin, vectors.shape), origin + vectors), axis=2)

    def _limits(self, orange_paths, xy_lo, xy_hi, z_lo, z_hi, scale):
        if orange_paths:
            orange = np.concatenate(orange_paths)
            low, high = orange.min(axis=0), orange.max(axis=0)
            xy_lo = np.minimum(xy_lo, low[:2] - .4)
            xy_hi = np.maximum(xy_hi, high[:2] + .4)
            z_lo, z_hi = min(z_lo, low[2]), max(z_hi, high[2])
        margin = max(.05 * scale, .15 * max(z_hi - z_lo, .05 * scale))
        z_span = z_hi - z_lo + 2 * margin
        self.ax.set(xlim=(xy_lo[0], xy_hi[0]), ylim=(xy_lo[1], xy_hi[1]), zlim=(z_lo - margin, z_hi + margin))
        xy_span = xy_hi - xy_lo
        box_z = max(z_span, .18 * max(xy_span))
        self.ax.set_box_aspect([*xy_span, box_z], zoom=1.13)
        return float(box_z / max(z_span, 1e-6))

    def _update_layers(self):
        lidar, wheel, windows, attitude, ground = (self.layers[key].get() for key in LAYERS)
        visibility = dict(outside=lidar and windows, full=lidar and not windows,
                          lidar=lidar and windows, wheel=wheel and windows,
                          endpoints=lidar, ground=ground)
        for key, visible in visibility.items():
            for artist in self.artists[key]:
                artist.set_visible(visible)
        show_lidar, show_wheel = self._attitude_layers()
        solid = self.attitude_lidar if show_lidar else self.attitude_lidar[:0]
        dashed = self.attitude_wheel if show_wheel else self.attitude_wheel[:0]
        for axis, collection in enumerate(self.artists["attitude"]):
            collection.set_segments(np.concatenate((solid[:, axis], dashed[:, axis])))
            if len(solid) or len(dashed):
                collection.set_linestyle(["solid"] * len(solid) + ["dashed"] * len(dashed))
        if self.ax.get_legend():
            self.ax.get_legend().remove()
        entries = [
            ("dashed", TRACK, "--", lidar),
            ("lidar", BLUE, "-", lidar and windows),
            ("wheel", ORANGE, "-", wheel and windows and bool(self.artists["wheel"])),
            ("attitude", MUTED, "", attitude and (lidar or wheel and windows)),
        ]
        if any(self.artists.values()):
            handles = [Line2D([], [], color=color, linestyle=style, label=self._text(key))
                       for key, color, style, visible in entries if visible]
            if handles:
                prop = self.chart_font.copy() if self.chart_font else font_manager.FontProperties()
                prop.set_size(8)
                self.ax.legend(handles=handles, prop=prop, loc="upper left", bbox_to_anchor=(.018, .967),
                               bbox_transform=self.figure.transFigure, frameon=False, labelcolor=INK, handlelength=1.8, borderaxespad=0)
        self._update_detail_visibility()
        self.canvas.draw_idle()
