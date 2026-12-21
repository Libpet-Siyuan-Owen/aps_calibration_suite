"""V02 运行结果表。每轮保留独立的界面记录。"""
from datetime import datetime
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from .v02_charts import MetricChart, chart_rows, initial_deviation, match_detail
from .v02_batch import RADAR_NAMES, SLOTS, initial_selection_rows
from .v03_guidance import face_action, with_action
from .v03_weighted_replay import describe as describe_weighted_replay
from .v04_front_metrics import summarize
from .v04_count_markers import CountMarkers, MARK


def number(value, scale=1):
    return '—' if value is None else f'{value * scale:.2f}'


def plane_counts(faces, field):
    by_index = {face['plane_index']:face for face in faces}
    parts=[]
    for i in (1,2,3):
        entry=by_index.get(i,{})
        value=entry.get(field)
        parts.append(('—' if value is None else str(value))+(MARK if entry.get('valid') is False else ''))
    return ' / '.join(parts)


class RunTables(ttk.Notebook):
    def __init__(self, parent):
        super().__init__(parent)
        self.records = {}
        self.issues = []
        self.row_reasons = {}
        self.detail_window = None
        self.pages = []
        self.charts = {}
        self.comparison_rows = []
        self.stage_labels = {'初始': '修正前 · /tf_static', '复验': '修正后 · 联合外参'}
        self.external_label = None
        self.planes = self.table('平面拟合', (
            '摆位', '雷达', '阶段', '滤波前三面内点数', '滤波后三面内点数', '拟合面数', '正交前直角差 °', '最大 RMS mm', '评级'))
        self.pairs = self.table('面面匹配', ('摆位', '配对', '阶段', '交点距离 cm', '平均法向夹角 °', '评级'))
        self.coverage = self.table('修正前后指标对比', ('雷达','实测 / 总摆位','平均角点距离（cm）',
                                                  '平均法向夹角（°）','说明'))
        self.mounts = self.table('安装修正 · 相对 /tf_static', ('雷达', 'ΔX cm', 'ΔY cm', 'ΔZ cm', '位移 cm', '转角 °'))

    def table(self, title, columns):
        tab = ttk.Frame(self)
        self.add(tab, text=title)
        body = ttk.Frame(tab)
        body.pack(fill='both', expand=True)
        if title == '平面拟合':
            ttk.Label(body, text='内点数顺序为 P1 / P2 / P3，— 表示缺少该面或计数。').pack(side='bottom', anchor='w')
        elif title == '面面匹配':
            ttk.Label(body, text='双击新报告的复验行可查看求解权重下的点面误差与派生角点。').pack(side='bottom',anchor='w')
        elif title == '修正前后指标对比':
            ttk.Label(body, text='同组摆位均值：/tf_static → 联合外参 → 外部 YAML（已评价时显示）').pack(side='bottom',anchor='w')
        self.pages.append((tab, body))
        view = ttk.Treeview(body, columns=columns, show='headings', height=6)
        for col in columns:
            view.heading(col, text=col)
            is_count = col in ('滤波前三面内点数', '滤波后三面内点数')
            view.column(col, width=175 if is_count else 100, minwidth=145 if is_count else 50, anchor='center')
        if '评级' in columns:
            view.bind('<Double-1>', lambda event: self.open_row_reason(view, event))
        for tag, color in [('PASS', '#176347'), ('WARNING', '#915b00'), ('FAIL', '#ad2626'),
                           ('PARTIAL', '#915b00'), ('SKIP', '#596475')]:
            view.tag_configure(tag, foreground=color)
        scroll = ttk.Scrollbar(body, command=view.yview)
        view.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        if title=='平面拟合':
            self.count_markers=CountMarkers(view,scroll)
        view.pack(fill='both', expand=True)
        return view

    def render(self, page, chart_mode, slot):
        tab, body = self.pages[page]
        if chart_mode and page < 3:
            body.pack_forget()
            if page not in self.charts:
                self.charts[page] = MetricChart(tab)
            chart = self.charts[page]
            chart.pack(fill='both', expand=True)
            chart.display(page, self.comparison_rows if page==2 else chart_rows(
                self.records, page, slot, self.chart_stages()), self.chart_legends())
        else:
            if page in self.charts:
                self.charts[page].pack_forget()
            body.pack(fill='both', expand=True)

    def chart_stages(self):
        return [stage for stage in ('初始', '复验', '外部')
                if any(key[1] == stage for key in self.records)]

    def chart_legends(self):
        return [self.stage_labels[stage] for stage in self.chart_stages()]

    def bag(self, slot, stage, stats, pairs):
        if stage=='初始':
            stats,pairs=initial_selection_rows(stats,pairs)
        stage_text = self.stage_labels.get(stage, stage)
        for side, sensor in stats.items():
            fit = sensor['summary']
            faces = sensor.get('faces', [])
            counts = sensor.get('display_counts')
            if counts is None:
                counts=list(faces)
                if 'face_votes' in sensor:
                    counts.extend(dict(plane_index=k+1,valid=False) for k,v in enumerate(sensor['face_votes'])
                                  if not v['confirmed'] and k not in sensor.get('axis_ids',[]))
            if fit['quality'] == 'FAIL':
                failed = next((f['plane_index'] for f in faces if f.get('quality')=='FAIL'),None)
                self.add_issue(with_action(f"{slot} · {stage} · {RADAR_NAMES[side]}雷达拟合：{fit['reason']}",
                                           face_action(slot, side, faces, failed)))
            rating = {'PARTIAL':f"部分采用 {fit['plane_count']}/3 面",'SKIP':'跳过',
                      'FAIL':'FAIL · 详情'}.get(fit['quality'],fit['quality'])
            dev = fit.get('pre_ortho_right_angle_deviation_deg')
            if dev is None:
                dev = fit['max_right_angle_deviation_deg']
            item = self.planes.insert('', 'end', tags=(fit['quality'],), values=(
                slot, RADAR_NAMES[side], stage_text, plane_counts(counts, 'raw_inlier_count'), plane_counts(counts, 'inlier_count'),
                fit['plane_count'], number(dev),
                number(fit['max_plane_rms_m'], 1000), rating))
            if any(f.get('valid') is False for f in counts):
                self.count_markers.rows[item]={'PARTIAL':'#915b00','FAIL':'#ad2626','PASS':'#176347',
                                               'WARNING':'#915b00'}.get(fit['quality'],'#596475')
                for col in ('#4','#5'):
                    needed=self.count_markers.font.measure(self.planes.set(item,col))+12
                    if self.planes.column(col,'minwidth')<needed:
                        self.planes.column(col,minwidth=needed,width=max(needed,self.planes.column(col,'width')))
                self.count_markers.schedule()
            if fit['quality'] in ('PARTIAL','SKIP'):
                self.row_reasons[self.planes,item] = fit['reason']
            if fit['quality'] == 'FAIL':
                self.row_reasons[self.planes, item] = self.issues[-1]
        for key, match in pairs.items():
            if not key.startswith('front-'):
                continue
            name = '–'.join(RADAR_NAMES[s] for s in key.split('-'))
            quality = match['quality']
            rating = quality
            if 'initial_common_axes' in match:
                rating = f"共有 {len(match['initial_common_axes'])}/3 面" if quality=='PARTIAL' else '跳过'
            if 'expected_faces' in match and match['expected_faces']<3:
                rating = ('跳过' if quality=='SKIP' else
                          f"{quality} · {match.get('matched_planes',0)}/{match['expected_faces']} 面")
            tag = quality
            if quality == 'FAIL':
                detail = f'{slot} · {stage} · {name}匹配：' + match_detail(key, match, stage)
                if initial_deviation(stage, match):
                    rating, tag = '初始偏差 · 详情', 'WARNING'
                else:
                    rating = 'FAIL · 详情'
                    a,b = key.split('-')
                    actions = []
                    if not match.get('matches') and not match.get('measured'):
                        actions.append('三面对应未确认，先核对这两台雷达的外参坐标系和同一靶角。以下列出各雷达支持点最少的面供排查。')
                    for s, field in ((a,'plane_a_index'),(b,'plane_b_index')):
                        faces = stats[s].get('faces', [])
                        indices = [m[field] for m in match.get('matches',[]) if m['quality']=='FAIL']
                        for index in indices or [None]:
                            actions.append(face_action(slot,s,faces,index))
                    detail = with_action(detail, '\n'.join(actions))
                    self.add_issue(detail)
            item = self.pairs.insert('', 'end', tags=(tag,), values=(
                slot, name, stage_text, number(match.get('corner_distance_m'), 100),
                number(match.get('normal_error_deg') if match.get('matched_planes')==3 else None), rating))
            if quality == 'FAIL':
                self.row_reasons[self.pairs, item] = detail
            elif 'initial_common_axes' in match:
                self.row_reasons[self.pairs,item] = match['reason']
            if 'solve_weighted' in match:
                label = self.row_reasons.get((self.pairs,item), f'{slot} · {stage} · {name}：{quality}')
                self.row_reasons[self.pairs,item] = label+'\n'+describe_weighted_replay(match['solve_weighted'])

        self.records[slot, stage] = stats, pairs
        self.refresh_comparison()
        if self.master.displayed is self:
            self.master.update_issues()

        if self.master.displayed is self and self.master.mode.get() == '柱状图':
            self.master.refresh_view()

    def refresh_comparison(self):
        if not all((slot, stage) in self.records for slot in SLOTS for stage in ('初始', '复验')):
            return

        def rows(stage):
            return [dict(slot=slot, pairs=self.records[slot, stage][1]) for slot in SLOTS]

        initial_rows = rows('初始')
        summaries = {
            '初始': summarize(initial_rows),
            '复验': summarize(rows('复验'), initial_rows),
        }
        if all((slot, '外部') in self.records for slot in SLOTS):
            summaries['外部'] = summarize(rows('外部'), initial_rows)

        self.coverage.delete(*self.coverage.get_children())
        self.comparison_rows = []
        source_names = [('初始', '修正前'), ('复验', '联合外参')]
        if '外部' in summaries:
            source_names.append(('外部', self.external_label or '外部 YAML'))
        for side, _ in [*summaries['初始']['by_sensor'].items(), ('total', summaries['初始']['total'])]:
            label = RADAR_NAMES.get(side, '合计')
            readings = []
            coverage_parts = []
            notes = []
            corner_values = []
            normal_values = []
            for stage, source_name in source_names:
                group = summaries[stage]['total'] if side == 'total' else summaries[stage]['by_sensor'][side]
                if stage == '初始':
                    corner = group['corner_cm']
                    normal = group['normal_deg']
                else:
                    corner = group['paired_corner_cm']
                    normal = group['paired_normal_deg']
                hint = f"{source_name}：实测 {group['measured']}/{group['possible']}，同组 {group['paired']} 对"
                readings.append((corner, normal, hint))
                coverage_parts.append(f"{source_name} {group['measured']}/{group['possible']}")
                notes.append(f"{source_name} {group['measured']}/{group['possible']}")
                corner_values.append(number(corner))
                normal_values.append(number(normal))
            self.comparison_rows.append((label, readings))
            self.coverage.insert('', 'end', values=(label, ' · '.join(coverage_parts),
                ' → '.join(corner_values), ' → '.join(normal_values), '；'.join(notes)))

    def open_row_reason(self, view, event):
        reason = self.row_reasons.get((view, view.identify_row(event.y)))
        if reason:
            from tkinter import messagebox
            messagebox.showinfo('本行指标详情', reason, parent=self)

    def add_issue(self, message):
        message = with_action(message)
        self.issues.append(message)
        if self.detail_window is not None and self.detail_window.winfo_exists():
            self.detail_text.configure(state='normal')
            self.insert_issue(message)
            self.detail_text.configure(state='disabled')

    def insert_issue(self, message):
        reason, _, advice = message.partition('\n推荐动作：')
        self.detail_text.insert('end', reason+'\n')
        if advice:
            self.detail_text.insert('end', '推荐动作：'+advice+'\n', 'action')
        self.detail_text.insert('end', '\n')

    def show_issues(self):
        if self.detail_window is not None and self.detail_window.winfo_exists():
            self.detail_window.lift()
            return
        self.detail_window = tk.Toplevel(self)
        self.detail_window.title('本轮标定 · 失败原因与推荐动作')
        self.detail_text = ScrolledText(self.detail_window, wrap='word', width=80, height=18)
        self.detail_text.pack(fill='both', expand=True)
        self.detail_text.tag_configure('action', foreground='#145a45', spacing1=4)
        for message in self.issues:
            self.insert_issue(message)
        self.detail_text.configure(state='disabled')

    def mount(self, side, delta, rotation, label=None):
        name = f'{label} · {RADAR_NAMES[side]}' if label else ('前 · 锁定' if side == 'front' else RADAR_NAMES[side])
        length = sum(x * x for x in delta) ** .5
        self.mounts.insert('', 'end', values=(name, *(number(x) for x in delta), number(length), number(rotation)))

    def set_external(self, label, rows, mount_changes):
        old_label = self.stage_labels.get('外部')
        if old_label:
            for view in (self.planes, self.pairs):
                for item in list(view.get_children()):
                    if view.set(item, '阶段') == old_label:
                        view.delete(item)
            for item in list(self.mounts.get_children()):
                if self.mounts.set(item, '雷达').startswith('外部 ·'):
                    self.mounts.delete(item)
        self.external_label = label
        self.stage_labels['外部'] = f'外部 · {label}'
        for row in rows:
            self.bag(row['slot'], '外部', row['sensors'], row['pairs'])
        if mount_changes:
            first = mount_changes.get(SLOTS[0], {})
            for side, (delta, rotation) in first.items():
                self.mount(side, delta, rotation, label=f'外部 · {label}')

    def clear_external(self):
        for view in (self.planes, self.pairs):
            for item in list(view.get_children()):
                if view.set(item, '阶段') == self.stage_labels.get('外部'):
                    view.delete(item)
        for item in list(self.mounts.get_children()):
            if self.mounts.set(item, '雷达').startswith('外部 ·'):
                self.mounts.delete(item)
        self.external_label = None
        self.stage_labels.pop('外部', None)
        for slot in SLOTS:
            self.records.pop((slot, '外部'), None)
        self.refresh_comparison()


class Results(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        bar = ttk.Frame(self)
        bar.pack(fill='x')
        ttk.Label(bar, text='运行结果').pack(side='left', padx=4)
        self.selector = ttk.Combobox(bar, state='readonly', width=42)
        self.selector.pack(side='left', padx=4)
        self.selector.bind('<<ComboboxSelected>>', lambda _: self.show(self.selector.current()))
        ttk.Label(bar, text='展示方式').pack(side='left', padx=(12, 3))
        self.mode = ttk.Combobox(bar, state='readonly', values=('数据表', '柱状图'), width=7)
        self.preferred_mode = '数据表'
        self.mode.current(0)
        self.mode.pack(side='left')
        self.mode.bind('<<ComboboxSelected>>', self.refresh_view)
        self.slot_controls = ttk.Frame(bar)
        ttk.Label(self.slot_controls, text='摆位').pack(side='left', padx=(12, 3))
        self.slot = ttk.Combobox(self.slot_controls, state='readonly', values=SLOTS, width=13)
        self.slot.current(0)
        self.slot.pack(side='left')
        self.slot.bind('<<ComboboxSelected>>', self.refresh_view)
        self.issues_button = ttk.Button(bar, text='失败原因与建议（0）', state='disabled',
                                       command=lambda: self.displayed.show_issues())
        self.issues_button.pack(side='right', padx=4)
        self.runs = []
        self.labels = []
        self.current = self.displayed = self.make_run()
        self.displayed.pack(fill='both', expand=True)

    def update_issues(self):
        count = len(self.displayed.issues)
        self.issues_button.configure(text=f'失败原因与建议（{count}）', state='normal' if count else 'disabled')

    def add_external_evaluation(self, label, rows, mount_changes):
        # 始终作用于当前正在展示的运行结果页，避免切换历史运行后更新错位
        self.displayed.set_external(label, rows, mount_changes)
        self.update_issues()
        self.refresh_view()

    def clear_external_evaluation(self):
        self.displayed.clear_external()
        self.update_issues()
        self.refresh_view()

    def make_run(self):
        run = RunTables(self)
        run.bind('<<NotebookTabChanged>>', self.refresh_view)
        return run

    def refresh_view(self, event=None):
        if isinstance(getattr(event, 'widget', None), RunTables) and event.widget is not self.displayed:
            return
        page = self.displayed.index('current')
        if getattr(event, 'widget', None) is self.mode:
            self.preferred_mode = self.mode.get()
        self.mode.set('数据表' if page == 3 else self.preferred_mode)
        chart_mode = self.mode.get() == '柱状图'
        if page == 3:
            self.mode.state(['disabled'])
        else:
            self.mode.state(['!disabled'])
        if chart_mode and page < 2:
            self.slot_controls.pack(side='left')
        else:
            self.slot_controls.pack_forget()
        self.displayed.render(page, chart_mode, self.slot.get())

    def new(self, machine):
        if self.runs:
            self.current = self.make_run()
        self.runs.append(self.current)
        self.labels.append(f'{len(self.runs)}  ·  {machine}  ·  {datetime.now():%H:%M:%S}')
        self.selector.configure(values=self.labels)
        self.selector.current(len(self.runs) - 1)
        self.show(len(self.runs) - 1)

    def show(self, index):
        self.displayed.pack_forget()
        self.displayed = self.runs[index]
        self.update_issues()
        self.displayed.pack(fill='both', expand=True)
        self.refresh_view()
