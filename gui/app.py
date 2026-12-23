"""Desktop window for dynamic calibration and target review."""
from .dynamic_view import DynamicView


class APSCalibrationApp:
    def __init__(self, root, *, bag=None, report=None):
        self.root = root
        self.closing = False
        root.title("APS Calibration Suite")
        root.geometry("1280x900")
        root.minsize(1050, 710)
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.dynamic = DynamicView(root, bag=bag)
        self.dynamic.pack(fill="both", expand=True)

        if report is not None:
            self.dynamic.load_report(report)
        root.after(50, self._poll)

    def _poll(self):
        self.dynamic.poll()
        if (self.closing and not self.dynamic.job.busy and not self.dynamic.target.job.busy
                and not (self.dynamic.rviz and self.dynamic.rviz.active)):
            self.root.destroy()
        else:
            self.root.after(50, self._poll)

    def close(self):
        self.closing = True
        self.dynamic.close_rviz()
        self.dynamic.cancel_calibration()
        self.dynamic.start_button.configure(state="disabled")
        self.dynamic.load_button.configure(state="disabled")
