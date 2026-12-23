"""Mirror Tk's X11 topmost state to the host window on WSLg."""
import base64
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from threading import Thread


_POWERSHELL = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")


def is_wslg():
    if not os.environ.get("WSL_DISTRO_NAME") or os.environ.get("DISPLAY") not in (":0", ":0.0"):
        return False
    try:
        return (Path("/tmp/.X11-unix/X0").samefile("/mnt/wslg/.X11-unix/X0")
                and _POWERSHELL.is_file())
    except OSError:
        return False


# Keep one hidden helper per mapped panel. Only data goes
# through stdin. The title is never evaluated as PowerShell code.
_SCRIPT = r"""
$ErrorActionPreference = "Stop"
Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class Rail {
    [DllImport("user32.dll", CharSet=CharSet.Unicode)]
    static extern IntPtr FindWindowEx(IntPtr parent, IntPtr prev, string cls, string title);
    [DllImport("user32.dll")]
    static extern int GetWindowLong(IntPtr hwnd, int index);
    [DllImport("user32.dll")]
    static extern bool SetWindowPos(IntPtr hwnd, IntPtr after, int x, int y, int w, int h, uint flags);

    public static void Run() {
        string data = Console.ReadLine();
        if (data == null) return;
        string[] titles = System.Text.Encoding.UTF8.GetString(Convert.FromBase64String(data)).Split('|');
        string line;
        while ((line = Console.ReadLine()) != null) {
            bool pin = line == "1";
            // On remap WSLg may briefly expose two matching HWNDs. Collect
            // both before changing Z order, which affects FindWindowEx.
            var windows = new List<IntPtr>();
            foreach (string title in titles) {
                IntPtr h = IntPtr.Zero;
                while ((h = FindWindowEx(IntPtr.Zero, h, "RAIL_WINDOW", title)) != IntPtr.Zero)
                    windows.Add(h);
            }
            foreach (IntPtr h in windows) {
                if (((GetWindowLong(h, -20) & 8) != 0) == pin) continue;
                // SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE
                SetWindowPos(h, new IntPtr(pin ? -1 : -2), 0, 0, 0, 0, 0x13);
            }
        }
    }
}
"@
[Rail]::Run()
"""


class RailTopmost:
    def __init__(self, title):
        self._requests = SimpleQueue()
        titles = f"{title} ({os.environ['WSL_DISTRO_NAME']})|{title}"
        self._thread = Thread(target=self._run, args=(titles,), daemon=True)
        self._thread.start()

    def set(self, enabled):
        if self._thread.is_alive():
            self._requests.put(enabled)

    def close(self):
        self._requests.put(None)

    def _run(self, titles):
        try:
            with subprocess.Popen(
                [_POWERSHELL, "-NoLogo", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                 "-EncodedCommand", base64.b64encode(_SCRIPT.encode("utf-16le")).decode("ascii")],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ) as proc:
                proc.stdin.write(base64.b64encode(titles.encode()) + b"\n")
                proc.stdin.flush()
                enabled = self._requests.get()
                while enabled is not None:
                    proc.stdin.write(b"1\n" if enabled else b"0\n")
                    proc.stdin.flush()
                    # The host may create the new HWND after Tk's Map event.
                    # Retry once, unless superseded by a toggle or shutdown.
                    try:
                        enabled = self._requests.get(timeout=.25 if enabled else None)
                    except Empty:
                        proc.stdin.write(b"1\n")
                        proc.stdin.flush()
                        enabled = self._requests.get()
        except OSError:
            # Interop can be disabled even if the Windows drive is mounted.
            return
