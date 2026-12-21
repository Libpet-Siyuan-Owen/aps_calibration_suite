"""Render only the invalid-face suffix in black inside Tk 8.6 Treeview cells."""
import tkinter as tk
from tkinter import font, ttk

MARK = '（无效面）'


class CountMarkers:
    def __init__(self, tree, scrollbar):
        self.tree = tree
        self.rows = {}
        self.cells = []
        self.pending = False
        self.font = font.Font(font=ttk.Style(tree).lookup('Treeview','font') or 'TkDefaultFont',root=tree)
        def scrolled(first,last):
            scrollbar.set(first,last)
            self.schedule()
        tree.configure(yscrollcommand=scrolled)
        for event in ('<Configure>','<Map>','<<TreeviewSelect>>','<B1-Motion>','<ButtonRelease-1>'):
            tree.bind(event,self.schedule,add='+')

    def schedule(self,*_):
        if not self.pending:
            self.pending=True
            self.tree.after_idle(self.draw)

    def cell(self,index):
        if index==len(self.cells):
            c=tk.Canvas(self.tree,bd=0,highlightthickness=0,takefocus=False)
            def forward(e,kind):
                self.tree.event_generate(kind,x=e.x_root-self.tree.winfo_rootx(),y=e.y_root-self.tree.winfo_rooty(),
                                         state=e.state)
            for event in ('<ButtonPress-1>','<ButtonRelease-1>','<Button-4>','<Button-5>'):
                c.bind(event,lambda e,kind=event:forward(e,kind))
            c.bind('<MouseWheel>',lambda e:self.tree.event_generate('<MouseWheel>',delta=e.delta))
            self.cells.append(c)
        return self.cells[index]

    def draw(self):
        self.pending=False
        tree=self.tree
        n=0
        if tree.winfo_ismapped():
            style=ttk.Style(tree)
            for iid,color in self.rows.items():
                for col in ('#4','#5'):
                    bounds=tree.bbox(iid,col)
                    if not bounds:continue
                    x,y,w,h=bounds
                    text=tree.set(iid,col)
                    c=self.cell(n);n+=1
                    bg=style.lookup('Treeview','background') or 'white'
                    selected=iid in tree.selection()
                    c.configure(background='#dbeafe' if selected else bg)
                    c.place(x=x,y=y,width=w,height=h)
                    c.delete('all')
                    pos=(w-self.font.measure(text))/2
                    for i,part in enumerate(text.split(MARK)):
                        if i:
                            c.create_text(pos,h/2,text=MARK,font=self.font,fill='#000000',anchor='w')
                            pos+=self.font.measure(MARK)
                        if part:
                            c.create_text(pos,h/2,text=part,font=self.font,fill=color,anchor='w')
                            pos+=self.font.measure(part)
        for cell in self.cells[n:]:
            cell.place_forget()
