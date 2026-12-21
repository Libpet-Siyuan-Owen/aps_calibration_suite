"""Shared status colors and scrollable report tables."""
from tkinter import font, ttk

from .state import ACCEPTANCE_COLUMNS, display

STATUS_COLORS = {
    "PASS": ("#11633f", "#e3f3e9"),
    "WARN": ("#81530c", "#fff1d1"),
    "REVIEW": ("#76520e", "#fff8e7"),
    "FAIL": ("#a32729", "#fbe7e8"),
}


class Table(ttk.Frame):
    def __init__(self, parent, columns, *, height=4, widths=None, horizontal=True):
        super().__init__(parent)
        self.keys = tuple(key for key, _ in columns)
        self.tree = ttk.Treeview(self, columns=self.keys, show="headings", height=height)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=vertical.set)
        if horizontal:
            bar = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
            bar.grid(row=1, column=0, sticky="ew")
            self.tree.configure(xscrollcommand=bar.set)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        for key, label in columns:
            width = (widths or {}).get(key, max(86, len(label) * 10 + 16))
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, minwidth=width, anchor="center")
        for status, (fg, bg) in STATUS_COLORS.items():
            self.tree.tag_configure(status, foreground=fg, background=bg)

    def replace(self, rows):
        self.tree.delete(*self.tree.get_children())
        for row in rows:
            self.tree.insert("", "end", values=[display(row.get(key)) for key in self.keys],
                             tags=(row.get("status", ""),))


class AcceptanceTable(Table):
    """Fit four columns to the viewport and keep unabridged values for selection."""

    def __init__(self, parent):
        super().__init__(parent, ACCEPTANCE_COLUMNS, height=6, horizontal=False)
        self.rows = []
        style = ttk.Style(self)
        self.face = font.Font(root=self, font=style.lookup("Treeview", "font") or "TkDefaultFont")
        style.configure("Acceptance.Treeview", rowheight=max(25, self.face.metrics("linespace") + 6))
        self.tree.configure(style="Acceptance.Treeview", selectmode="browse")
        for key in self.keys:
            self.tree.column(key, minwidth=1, stretch=False, anchor="center" if key == "status" else "w")
        self.tree.bind("<Configure>", self._fit)
        self.tree.bind("<Button-1>", self._block_resize)

    def _block_resize(self, event):
        if self.tree.identify_region(event.x, event.y) == "separator":
            return "break"

    def replace(self, rows):
        self.rows = rows
        self.tree.delete(*self.tree.get_children())
        for i, row in enumerate(rows):
            self.tree.insert("", "end", iid=str(i), tags=(row["status"],))
        self._fit()
        if rows:
            self.tree.selection_set("0")
            self.tree.focus("0")
            self.tree.see("0")

    def _fit(self, event=None):
        width = self.tree.winfo_width() - 4
        if width < 100:
            return
        status = self.face.measure("未检测") + 28
        item = min(width // 4, max(width * 15 // 100, self.face.measure("四雷达 18×18 条件数") + 20))
        remaining = width - item - status
        advice = max(remaining * 36 // 100, self.face.measure("查看静态靶标 3D 复验，适当收缩ROI") + 18)
        advice = min(advice, remaining // 2)
        widths = (item, status, remaining - advice, advice)
        for key, size in zip(self.keys, widths):
            self.tree.column(key, width=size)
        for i, row in enumerate(self.rows):
            values = (row["item"], row["label"], row["result"], row["advice"])
            self.tree.item(str(i), values=[self._shorten(v, w - 14) for v, w in zip(values, widths)])

    def _shorten(self, text, width):
        if self.face.measure(text) <= width:
            return text
        lo, hi = 0, len(text)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.face.measure(text[:mid] + "…") <= width:
                lo = mid
            else:
                hi = mid
        return text[:lo] + "…"
