"""Worker-to-main-thread events shared by the two background workflows."""
from queue import Empty, Queue
from threading import Event, Thread


class BackgroundJob:
    def __init__(self):
        self.events = Queue()
        self.cancelled = Event()
        self.busy = False

    def start(self, operation):
        if self.busy:
            raise RuntimeError("已有后台任务正在运行")
        self.cancelled.clear()
        self.busy = True

        def work():
            try:
                result = operation(self.progress, self.cancelled.is_set)
            except Exception as exc:
                self.events.put(("error", exc))
            else:
                self.events.put(("result", result))

        Thread(target=work, daemon=True).start()

    def progress(self, stage, fraction, message):
        self.events.put(("progress", (stage, fraction, message)))

    def cancel(self):
        if self.busy:
            self.cancelled.set()

    def poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                return
            if kind != "progress":
                self.busy = False
            yield kind, value
