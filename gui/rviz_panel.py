"""Non-modal controls for one isolated offline RViz comparison."""
from functools import partial
from queue import Empty
import tkinter as tk
from tkinter import filedialog, ttk

from .rviz_launcher import RvizLauncher
from .rviz_topmost import RailTopmost, X11Topmost, is_wslg
from .state import build_rviz_context


class RvizPanel(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        title = "RViz 点云对比 · 离线"
        self._rail = self._x11 = self._key_timer = None
        self._wslg = self.tk.call("tk", "windowingsystem") == "x11" and is_wslg()
        if self._wslg:
            # Distinguish simultaneous panels across GUI processes.
            title += f" [{self.winfo_id():x}]"
        self.title(title)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.launcher = RvizLauncher()
        self.context = {}
        self.dirty = self.closing = self.active = self.ready = False
        self.paused = True
        self.blink = self.dragging = False
        self.pending_seek = None
        self.seek_seq = 0
        self.source = tk.StringVar(self)
        self.new = tk.StringVar(self)
        self.old = tk.StringVar(self)
        self.dynamic = tk.BooleanVar(self, True)
        self.pinned = tk.BooleanVar(self)
        self.speed = tk.StringVar(self, "1×")
        self.inputs = []
        self.transport = []
        self.modes = []
        self.config(padx=12, pady=10)

        def row():
            frame = ttk.Frame(self)
            frame.pack(fill="x", pady=3)
            return frame

        top = row()
        self.train = ttk.Button(top, text="训练包", command=partial(self.select, False))
        self.test = ttk.Button(top, text="盲测包", command=partial(self.select, True))
        self.play_mode = ttk.Checkbutton(top, text="动态播放", variable=self.dynamic)
        for widget in (self.train, self.test, self.play_mode):
            widget.pack(side="left", padx=3)
        self.pin_button = ttk.Checkbutton(top, text="总在最前", variable=self.pinned, command=self._pin)
        self.pin_button.pack(side="right")
        self.bind("<Map>", self._mapped)
        self.bind("<Unmap>", self._unmapped)
        for label, var in (("点云来源", self.source), ("NEW 整车", self.new), ("OLD 可选", self.old)):
            line = row()
            ttk.Label(line, text=label, width=10).pack(side="left")
            entry = ttk.Entry(line, textvariable=var, width=34)
            entry.pack(side="left", fill="x", expand=True)
            browse = ttk.Button(line, text="文件…", width=6, command=partial(self._browse, var))
            browse.pack(side="left", padx=(5, 0))
            self.inputs.extend((entry, browse))
            if var is self.source:
                folder = ttk.Button(line, text="目录…", width=6, command=partial(self._browse, var, True))
                folder.pack(side="left", padx=(3, 0))
                self.inputs.append(folder)
        commands = row()
        self.start_button = ttk.Button(commands, text="启动 RViz", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(commands, text="停止", command=self.stop)
        self.stop_button.pack(side="left", padx=4)
        self.clock = ttk.Label(commands, text="— / — s", font="TkHeadingFont")
        self.clock.pack(side="right")

        self.position = tk.DoubleVar(self)
        self.slider = ttk.Scale(row(), variable=self.position, from_=0, to=1, orient="horizontal", command=self._slide)
        self.slider.pack(fill="x", pady=3)
        self.slider.bind("<ButtonPress-1>", self._press)
        self.slider.bind("<ButtonRelease-1>", self._release)
        self.transport.append(self.slider)
        line = row()
        self.shortcuts = {}
        for key, label, delta in (("Left", "后退一秒", -1), ("comma", "后退一帧", -0.1),
                                  ("space", "播放", 0), ("period", "前进一帧", 0.1),
                                  ("Right", "前进一秒", 1)):
            if delta:
                cmd = lambda d=delta: self.launcher.send("step", delta=d)
            else:
                cmd = lambda: self.launcher.send("play" if self.paused else "pause")
            btn = ttk.Button(line, text=label, width=9, command=cmd)
            btn.pack(side="left", fill="x", expand=True)
            self.transport.append(btn)
            self.shortcuts[key] = btn
        self.toggle = self.shortcuts["space"]
        line = row()
        self.rate = ttk.Combobox(line, state="readonly", width=6, textvariable=self.speed,
                                 values=("0.25×", "0.5×", "1×", "2×"))
        self.rate.pack(side="right", padx=(5, 0))
        self.rate.bind("<<ComboboxSelected>>", lambda _: self.launcher.send("speed", speed=float(self.speed.get()[:-1])))
        self.marks = ttk.Frame(line)
        self.marks.pack(side="left", fill="x", expand=True)
        self.buttons = []
        line = row()
        for key, label, color, cmd in (
                ("1", "原厂 OLD", "#ffb562", lambda: self.launcher.send("mode", mode="old")),
                ("2", "标定 NEW", "#64dedc", lambda: self.launcher.send("mode", mode="new")),
                ("a", "2s 自动闪烁", "#e0e6ef", lambda: self.launcher.send("blink", enabled=not self.blink))):
            btn = tk.Button(line, text=label, command=cmd, background=color, foreground="#172737",
                            font="TkHeadingFont", pady=8, width=13)
            btn.pack(side="left", fill="x", expand=True, padx=2)
            self.modes.append(btn)
            self.shortcuts[key] = btn
        self.status = ttk.Label(row(), text="OLD 留空时使用录包或快照中的原厂外参", wraplength=500)
        self.status.pack(anchor="w")
        self.key_help = ttk.Label(
            row(), font="TkSmallCaptionFont",
            text="快捷键  Space 播放/暂停 · ←/→ 退/进一秒 · , / . 退/进一帧 · 1 原厂 · 2 标定 · a/A 2s 自动闪烁")
        self.key_help.pack()
        self.bind("<KeyPress>", self._shortcut)
        self._syncing = False
        for var in (self.source, self.new, self.old, self.dynamic):
            var.trace_add("write", partial(self._changed, var))
        self.refresh()

    def _pin(self):
        enabled = self.pinned.get()
        # Tk on X11 sends the _NET_WM_STATE_ABOVE ClientMessage itself.
        self.attributes("-topmost", enabled)
        if self._rail:
            self._detach_input()
            if enabled:
                try:
                    self._x11 = X11Topmost(self)
                except OSError:
                    self.status.configure(text="WSLg 输入同步不可用，已取消置顶")
                    self.pinned.set(False)
                    self.attributes("-topmost", False)
                    enabled = False
                else:
                    self._sync_keys()
            self._rail.set(enabled)

    def _route_shortcuts(self):
        # Tk can retain a logical focus widget while X keys go to RViz.
        # Use the actual HWND foreground state, except during text entry
        # and modal grabs (including the Tcl-created combobox popup).
        if not (self.ready and not self.closing and self._rail.foreground):
            return False
        if self.tk.call("grab", "current", self):
            return False
        focus = self.tk.call("focus", "-displayof", self)
        return not focus or self.tk.call("winfo", "class", focus) not in ("Entry", "TEntry")

    def _unmapped(self, event):
        if event.widget is self:
            self._detach_input()

    def _sync_keys(self):
        self._x11.shortcuts(self._route_shortcuts())
        self._key_timer = self.after(15, self._sync_keys)

    def _detach_input(self):
        if self._key_timer:
            self.after_cancel(self._key_timer)
            self._key_timer = None
        if self._x11:
            self._x11.close()
            self._x11 = None

    def _mapped(self, event):
        widget = event.widget
        if widget is self:
            # Warm up PowerShell off the Tk thread before the first click.
            if self._wslg and self._rail is None:
                self._rail = RailTopmost(self.title())
            if self.pinned.get():
                self._pin()
        elif isinstance(widget, (tk.Button, ttk.Button, ttk.Checkbutton, ttk.Scale)):
            # Handle Space and arrows before the focused control's class binding.
            # This also covers newly created bookmark buttons.
            tags = widget.bindtags()
            if tags[1] == widget.winfo_class():
                widget.bindtags((tags[0], tags[2], tags[1], *tags[3:]))

    def _shortcut(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry)) or event.state & 0x0c:  # Ctrl/Alt
            return
        button = self.shortcuts.get("a" if event.keysym == "A" else event.keysym)
        if button is not None:
            if self.ready and not self.closing:
                button.invoke()  # Tk ignores disabled buttons, including static transport.
            return "break"

    def destroy(self):
        self._detach_input()
        if self._rail:
            self._rail.close()
        super().destroy()

    def _browse(self, var, directory=False):
        if directory:
            value = filedialog.askdirectory(parent=self)
        else:
            pattern = "*.mcap *.db3 *.npz" if var is self.source else "*.yaml *.yml"
            value = filedialog.askopenfilename(parent=self, filetypes=[("可用文件", pattern)])
        if value:
            var.set(value)

    @property
    def snapshot(self):
        return self.source.get().lower().endswith(".npz")

    def _changed(self, var, *_):
        if not self._syncing:
            self.dirty = True
        if var is self.source:
            self.dynamic.set(not self.snapshot)
            self._bookmarks()
        self.refresh()

    def sync(self, report):
        if self.active or self.dirty or self.closing:
            return
        self.context = build_rviz_context(report)
        self._syncing = True
        try:
            self.select(False)
            self.new.set(str(self.context["new_yaml"] or ""))
        finally:
            self._syncing = False

    def select(self, test):
        self.source.set(str(self.context["holdout_bag" if test else "bag"] or ""))

    def _bookmarks(self):
        for btn in self.buttons:
            btn.destroy()
        self.buttons.clear()
        marks = []
        for prefix in ("", "holdout_"):
            if self.source.get() and self.source.get() == str(self.context.get(prefix + "bag")):
                marks = self.context[prefix + "bookmarks"]
        for i, mark in enumerate(marks or [None]):
            btn = ttk.Button(self.marks, text=mark["label"] if mark else "无书签", width=7,
                             command=partial(self.launcher.send, "seek", abs_ns=mark["mid_ns"]) if mark else None)
            btn.grid(row=i // 6, column=i % 6, sticky="ew")
            self.marks.columnconfigure(i % 6, weight=1)
            self.buttons.append(btn)
        self.has_marks = bool(marks)

    def refresh(self):
        def enable(widget, on):
            widget.configure(state="normal" if on else "disabled")

        idle = not self.active and not self.closing
        for widget in self.inputs:
            enable(widget, idle)
        enable(self.train, idle and self.context.get("bag"))
        enable(self.test, idle and self.context.get("holdout_bag"))
        enable(self.play_mode, idle and not self.snapshot)
        enable(self.start_button, idle)
        enable(self.stop_button, self.active and not self.closing)
        moving = self.ready and self.dynamic.get() and not self.snapshot
        for widget in self.transport:
            enable(widget, moving)
        self.rate.configure(state="readonly" if moving else "disabled")
        for btn in self.buttons:
            enable(btn, self.ready and self.has_marks and not self.snapshot)
        for btn in self.modes:
            enable(btn, self.ready)

    def _press(self, event):
        if not self.slider.instate(["disabled"]):
            self.dragging = True
            self.launcher.send("pause")

    def _slide(self, value):
        if not self.dragging:
            self._seek()
        elif not self.pending_seek:
            self.pending_seek = self.after(50, self._seek)

    def _seek(self):
        self.pending_seek = None
        if self.ready:
            self.seek_seq = self.launcher.send("seek", t=self.position.get()) or 0

    def _cancel_drag(self):
        if self.pending_seek:
            self.after_cancel(self.pending_seek)
            self.pending_seek = None
        self.dragging = False

    def _release(self, event):
        if self.dragging:
            self._cancel_drag()
            self._seek()

    def start(self):
        try:
            self.launcher.start(self.source.get().strip(), self.new.get().strip(),
                                self.old.get().strip(), self.dynamic.get())
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.configure(text=str(exc))
            return
        self.status.configure(text="正在启动本机离线会话…")
        self.active = True
        self.stopping = False
        self.error = None
        self.seek_seq = 0
        self.focus_set()
        self.refresh()
        self.after(15, self._poll)

    def _event(self, event):
        kind = event["event"]
        if kind in ("error", "exit"):
            if not self.error or kind == "error":
                self.error = event["message"]
                self.status.configure(text=self.error)
        elif kind in ("indexing", "loading"):
            self.status.configure(text="正在索引录包…" if kind == "indexing" else "正在加载点云与外参…")
        elif kind in ("ready", "state"):
            if kind == "ready":
                self.ready = True
                self.slider.configure(to=event["duration"])
                self.refresh()
            self.paused, self.blink = event["paused"], event["blink"]
            self.toggle.configure(text="播放" if self.paused else "暂停")
            self.speed.set(f'{event["speed"]:g}×')
            if not self.dragging and event["seq"] >= self.seek_seq:
                self.position.set(event["t"])
            self.clock.configure(text=f'{event["t"]:.2f} / {event["duration"]:.2f} s')
            mode = event["mode"]
            for btn, selected in zip(self.modes, (mode == "old", mode == "new", self.blink)):
                btn.configure(relief="sunken" if selected else "raised")
            state = ("暂停" if self.paused else "播放中") if self.dynamic.get() else "单帧"
            self.status.configure(text=f'{state}  ·  {mode.upper()}  ·  {"2s 自动闪烁" if self.blink else "固定外参"}')

    def _poll(self):
        busy = self.launcher.busy
        # A burst of acknowledgements must yield to Tk input. Consecutive
        # state snapshots supersede one another, never ready/error/exit.
        latest = None
        exhausted = False
        for _ in range(64):
            try:
                event = self.launcher.events.get_nowait()
            except Empty:
                break
            if self.stopping:
                continue
            if event["event"] == "state":
                latest = event
                continue
            if latest:
                self._event(latest)
                latest = None
            self._event(event)
        else:
            exhausted = True
        if latest:
            self._event(latest)
        if busy or exhausted:
            self.after(1 if exhausted else 15, self._poll)
            return
        self.active = self.ready = False
        self._cancel_drag()
        if self.closing:
            self.destroy()
        else:
            self.status.configure(text=self.error or "离线会话已停止")
            self.refresh()

    def stop(self):
        self.launcher.stop()
        self.stopping = True
        self.ready = False
        self._cancel_drag()
        self.status.configure(text="正在关闭 RViz…")
        self.refresh()

    def close(self):
        self.closing = True
        if self.active:
            self.withdraw()
            self.stop()
        else:
            self.destroy()
