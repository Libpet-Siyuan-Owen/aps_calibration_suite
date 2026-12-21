"""Interactive single-placement cloud inspection in the batch window."""
from pathlib import Path
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .lidar_cube_core import COLORS
from .v02_batch import RADAR_NAMES, SLOTS
from .v02_results import Results


class ScenePanel(ttk.Frame):
    standard = ('本次联合外参', '/tf_static')
    browse = '选择 YAML 文件…'

    def __init__(self, parent, events):
        super().__init__(parent)
        self.events = events
        self.cancel = Event()
        self.external_cancel = Event()
        self.external_busy = False
        self.report = self.scene = self.slot = self.results = None
        self.custom = None
        self.selected_external = None
        self.external_entries = []
        self.source_entries = []
        self.source = 'joint'
        bar = ttk.Frame(self, padding=4)
        bar.pack(fill='x')
        ttk.Label(bar, text='标定包').pack(side='left')
        self.bags = ttk.Combobox(bar, state='readonly', width=48)
        self.bags.pack(side='left', padx=4)
        self.bags.bind('<<ComboboxSelected>>', lambda _: self.load())
        ttk.Label(bar, text='外参').pack(side='left', padx=(12, 0))
        self.sources = ttk.Combobox(bar, state='readonly', width=25)
        self.sources.pack(side='left', padx=4)
        self.sources.bind('<<ComboboxSelected>>', self.choose_source)
        self.evaluate_button = ttk.Button(bar, text='评价当前外参', command=self.evaluate_current,
                                          state='disabled')
        self.evaluate_button.pack(side='left', padx=(4, 2))
        self.cancel_evaluate_button = ttk.Button(bar, text='取消评价', command=self.cancel_evaluation,
                                                 state='disabled')
        self.cancel_evaluate_button.pack(side='left', padx=(0, 6))
        self.planes = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text='显示拟合平面', variable=self.planes, command=self.draw).pack(side='left')
        figure = Figure(figsize=(9, 3.7), dpi=90)
        self.ax = figure.add_subplot(111, projection='3d')
        figure.subplots_adjust(left=.03, right=.97, top=.98, bottom=.10)
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.canvas.mpl_connect('scroll_event', self.zoom)
        self.note = tk.StringVar()
        ttk.Label(self, textvariable=self.note, wraplength=1050).pack(anchor='w', padx=8)
        self.caption = ttk.Label(self)
        self.caption.pack(anchor='w', padx=8)

    def open(self, report):
        self.report = report
        self.external_cancel.set()
        self.external_cancel = Event()
        self.external_busy = False
        self.evaluate_button.configure(state='disabled')
        self.cancel_evaluate_button.configure(state='disabled')
        self.slot = self.custom = None
        self.selected_external = None
        self.external_entries = report.external_evaluations()
        self.source = 'joint'
        self.planes.set(True)
        self.bags.configure(values=[f'{s}  ·  {name}' for s,(name,_,_) in report.cases.items()])
        self.bags.current(0)
        self.refresh_sources()
        self.sources.current(0)
        if self.results:
            self.results.destroy()
        self.results = Results(self)
        self.results.pack(fill='x', padx=6)
        self.results.new(report.path.name)
        self.results.selector.configure(state='disabled')
        self.caption.configure(text=f'下方指标取自原标定报告　{report.path.name}')
        for stage, field in [('初始','initial'), ('复验','validation')]:
            for slot, row in zip(SLOTS, report.data[field]):
                self.results.current.bag(slot, stage, row['sensors'], row['pairs'])
        for side, (delta, angle) in report.data.get('mount_changes', {}).items():
            self.results.current.mount(side, delta, angle)
        if 'mount_changes' not in report.data:
            self.results.current.mounts.insert('', 'end', values=('旧报告未记录', *(['—']*5)))
        self.load()

    def refresh_sources(self, selected=None):
        self.source_entries = [
            ('joint', self.standard[0], None),
            ('initial', self.standard[1], None),
        ]
        self.source_entries.extend(
            ('external', entry.get('_label', Path(entry['_yaml_path']).name), entry)
            for entry in self.external_entries)
        self.source_entries.append(('browse', self.browse, None))
        self.sources.configure(values=[label for _, label, _ in self.source_entries])
        if selected is None:
            index = 0
        else:
            index = next((i for i, (_, _, entry) in enumerate(self.source_entries)
                          if entry is selected or (entry and selected and
                             entry.get('cache_key') == selected.get('cache_key'))), 0)
        self.sources.current(index)

    def selected_entry(self):
        index = self.sources.current()
        return self.source_entries[index] if 0 <= index < len(self.source_entries) else ('joint', self.standard[0], None)

    def activate_source(self, kind, label, entry):
        self.external_cancel.set()
        self.external_cancel = Event()
        self.external_busy = False
        self.cancel_evaluate_button.configure(state='disabled')
        self.selected_external = entry if kind == 'external' else None
        if kind == 'joint':
            self.source = 'joint'
        elif kind == 'initial':
            self.source = 'initial'
        elif kind == 'external':
            self.source = Path(entry['_yaml_path'])
            if entry.get('rows'):
                self.results.add_external_evaluation(
                    entry.get('_label', label), entry['rows'], entry.get('mount_changes', {}))
            else:
                self.results.clear_external_evaluation()
        self.evaluate_button.configure(state='normal' if kind == 'external' else 'disabled')
        self.load()

    def choose_source(self, _=None):
        kind, label, entry = self.selected_entry()
        if kind == 'browse':
            previous = self.selected_external
            path = filedialog.askopenfilename(parent=self, initialdir=self.report.path,
                    filetypes=[('外参 YAML', '*.yaml *.yml'), ('全部文件','*')])
            if not path:
                current = next((i for i, (_, _, item) in enumerate(self.source_entries)
                                if item is previous), None)
                if current is None:
                    current = next((i for i, (source_kind, _, _) in enumerate(self.source_entries)
                                    if source_kind == self.source), 0)
                self.sources.current(current)
                return
            self.custom = Path(path).expanduser().resolve()
            entry = dict(_label=self.custom.name, _yaml_path=str(self.custom),
                         source={'path': str(self.custom), 'file_name': self.custom.name})
            self.external_entries = [item for item in self.external_entries
                                     if item.get('_yaml_path') != str(self.custom)]
            self.external_entries.insert(0, entry)
            self.refresh_sources(entry)
            kind, label, entry = self.selected_entry()
        self.activate_source(kind, label, entry)

    def evaluate_current(self):
        if self.external_busy or not self.selected_external or self.report is None:
            return
        entry = self.selected_external
        if entry.get('rows'):
            self.results.add_external_evaluation(
                entry.get('_label', Path(entry['_yaml_path']).name),
                entry['rows'], entry.get('mount_changes', {}))
            self.note.set(f"已载入外部评价：{entry.get('_label', Path(entry['_yaml_path']).name)}")
            return
        source = Path(entry['_yaml_path'])
        self.external_cancel = Event()
        token = self.external_cancel
        self.external_busy = True
        self.evaluate_button.configure(state='disabled')
        self.cancel_evaluate_button.configure(state='normal')
        self.note.set(f'正在评价外部外参：{source.name}')

        def progress(message):
            self.events.put(('external_progress', (self, token, message)))

        def worker():
            try:
                result = self.report.evaluate_external(source, progress=progress, cancelled=token.is_set)
                value = (self, token, result, '')
            except Exception as exc:
                value = (self, token, None, str(exc))
            self.events.put(('external_done', value))

        Thread(target=worker, daemon=True).start()

    def cancel_evaluation(self):
        self.external_cancel.set()
        self.note.set('正在取消外部外参评价…')

    def receive_external_progress(self, token, message):
        if token is self.external_cancel and not token.is_set():
            self.note.set(message)

    def receive_external_result(self, token, result, error):
        if token is not self.external_cancel:
            return
        self.external_busy = False
        self.cancel_evaluate_button.configure(state='disabled')
        if error:
            self.evaluate_button.configure(state='normal')
            self.note.set(f'外部外参评价失败：{error}')
            return
        entry = result
        source_path = entry.get('source', {}).get('path')
        # 移除同 cache_key 的旧记录及评价前插入的临时未评价项，避免下拉列表出现重复条目
        self.external_entries = [
            item for item in self.external_entries
            if item.get('cache_key') != entry.get('cache_key')
            and not (not item.get('cache_key') and item.get('_yaml_path') in (source_path, str(self.custom)))
        ]
        self.external_entries.insert(0, entry)
        self.selected_external = entry
        self.custom = Path(entry['_yaml_path'])
        self.source = self.custom
        self.refresh_sources(entry)
        self.evaluate_button.configure(state='normal')
        self.results.add_external_evaluation(entry.get('_label', self.custom.name),
                                             entry['rows'], entry.get('mount_changes', {}))
        self.note.set(f"外部外参评价完成：{entry.get('_label', self.custom.name)}")
        self.load()

    def load(self):
        self.cancel.set()
        token = self.cancel = Event()
        slot = SLOTS[self.bags.current()]
        if self.slot != slot:
            self.slot = slot
            self.ax.clear()
            self.ax.view_init(elev=22, azim=-58)
            bounds = self.report.cases[slot][1]
            mid, radius = bounds.mean(axis=1), np.ptp(bounds, axis=1).max()*.52
            for axis, c in zip('xyz', mid):
                getattr(self.ax, 'set_'+axis+'lim')(c-radius,c+radius)
            self.ax.set_box_aspect((1,1,1))
            self.ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)')
        self.scene = None
        self.draw()
        self.note.set('正在读取点云与拟合面；缺少缓存时将从原包重新累计…')
        report, source = self.report, self.source
        def worker():
            try:
                scene = report.load(slot, source, token.is_set)
                value = (token, scene, '')
            except Exception as exc:
                value = (token, None, str(exc))
            if not token.is_set():
                self.events.put(('scene', value))
        Thread(target=worker, daemon=True).start()

    def receive(self, token, scene, error):
        if token is not self.cancel or token.is_set():
            return
        self.scene = scene
        if error:
            self.note.set(f'{self.slot}　{error}')
        else:
            self.note.set('　　'.join(f'{RADAR_NAMES[s]}雷达 {len(p):,} 点 · {len(scene.metadata["faces"][s])}/3 面'
                                      for s,p in scene.points.items()))
        self.draw()

    def draw(self):
        for artist in list(self.ax.collections):
            artist.remove()
        legend = self.ax.get_legend()
        if legend is not None:
            legend.remove()
        if self.scene:
            handles = []
            for side, points in self.scene.points.items():
                color = COLORS[side]
                handles.append(self.ax.scatter(*points.T, s=1, c=color, alpha=.65, depthshade=False, label=side))
                if self.planes.get():
                    faces = [f['vertices'] for f in self.scene.metadata['faces'][side] if f['vertices']]
                    if faces:
                        self.ax.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors=color,
                                                                  linewidths=1.3, alpha=.24))
            self.ax.legend(handles=handles, loc='upper left', markerscale=4)
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes is not self.ax:
            return
        for axis in 'xyz':
            a,b = getattr(self.ax,'get_'+axis+'lim')()
            mid = (a+b)/2
            radius = (b-a)/2 * (.85 if event.step>0 else 1/.85)
            getattr(self.ax,'set_'+axis+'lim')(mid-radius,mid+radius)
        self.canvas.draw_idle()
