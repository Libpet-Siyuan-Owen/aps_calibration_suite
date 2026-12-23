"""Keep WSLg host stacking, XWayland hit testing and panel shortcuts aligned."""
import base64
import ctypes as c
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

    [DllImport("user32.dll")]
    static extern IntPtr GetForegroundWindow();
    static volatile IntPtr[] pinned = new IntPtr[0];

    public static void Run() {
        string data = Console.ReadLine();
        if (data == null) return;
        string[] titles = System.Text.Encoding.UTF8.GetString(Convert.FromBase64String(data)).Split('|');
        // Report only whether our own RAIL window is in the foreground.
        var watcher = new System.Threading.Thread(() => {
            bool last = false;
            while (true) {
                IntPtr fg = GetForegroundWindow();
                bool active = Array.IndexOf(pinned, fg) >= 0;
                if (last != active) Console.WriteLine(active ? "1" : "0");
                last = active;
                System.Threading.Thread.Sleep(pinned.Length > 0 ? 8 : 50);
            }
        });
        watcher.IsBackground = true;
        watcher.Start();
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
            pinned = pin ? windows.ToArray() : new IntPtr[0];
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
        self.foreground = False
        self._requests = SimpleQueue()
        titles = f"{title} ({os.environ['WSL_DISTRO_NAME']})|{title}"
        self._thread = Thread(target=self._run, args=(titles,), daemon=True)
        self._thread.start()

    def set(self, enabled):
        if self._thread.is_alive():
            self._requests.put(enabled)

    def close(self):
        self._requests.put(None)

    def _observe(self, stream):
        try:
            for line in stream:
                self.foreground = line.strip() == b"1"
        finally:
            self.foreground = False

    def _run(self, titles):
        try:
            with subprocess.Popen(
                [_POWERSHELL, "-NoLogo", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                 "-EncodedCommand", base64.b64encode(_SCRIPT.encode("utf-16le")).decode("ascii")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            ) as proc:
                Thread(target=self._observe, args=(proc.stdout,), daemon=True).start()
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
                # End the helper before Popen closes the reader thread's pipe.
                proc.stdin.close()
        except OSError:
            # Interop can be disabled even if the Windows drive is mounted.
            return


class X11Topmost:
    """Keep the XWayland input stack in step with a pinned RAIL window.

    Weston ignores plain ConfigureWindow(Above) on managed windows. Use
    override_redirect only around that request on our own outer frame.
    An independent XCB connection keeps stale-frame errors out of Tk.
    """

    def __init__(self, panel):
        self.panel = panel
        self.frame = int(panel.frame(), 0)
        self.x = x = c.CDLL("libxcb.so.1")
        self.free = c.CDLL(None).free
        self.free.argtypes = [c.c_void_p]
        x.xcb_connect.restype = c.c_void_p
        x.xcb_poll_for_event.restype = c.c_void_p
        self.conn = conn = c.c_void_p(x.xcb_connect(None, None))
        if not conn or x.xcb_connection_has_error(conn):
            if conn:
                x.xcb_disconnect(conn)
            raise OSError("Cannot connect to XWayland")
        try:
            x.xcb_query_tree_reply.restype = c.c_void_p
            reply = x.xcb_query_tree_reply(conn, x.xcb_query_tree(conn, self.frame), None)
            if not reply:
                raise OSError("Missing WSLg window frame")
            # xcb_query_tree_reply_t starts with an 8-byte reply header.
            self.root = c.c_uint32.from_address(reply + 8).value
            self.free(reply)
            if not self.frame or self.frame == self.root:
                raise OSError("Invalid WSLg window frame")
            # SubstructureNotify on the root, no event redirection.
            x.xcb_change_window_attributes(conn, self.root, 1 << 11, c.byref(c.c_uint32(1 << 19)))
            self.keys = self._keycodes()
            self.enabled = False
            self.pending = None
            self.fd = x.xcb_get_file_descriptor(conn)
            panel.tk.createfilehandler(self.fd, 2, self._events)  # tk.READABLE
            self._raise()
        except Exception:
            x.xcb_disconnect(conn)
            raise

    def _raise(self):
        x, conn = self.x, self.conn
        on, off = c.byref(c.c_uint32(1)), c.byref(c.c_uint32(0))
        # CWOverrideRedirect, CWStackMode=Above, then restore management.
        x.xcb_change_window_attributes(conn, self.frame, 1 << 9, on)
        x.xcb_configure_window(conn, self.frame, 1 << 6, off)
        x.xcb_change_window_attributes(conn, self.frame, 1 << 9, off)
        x.xcb_flush(conn)

    def _keycodes(self):
        # Resolve only the panel accelerators using the server's keymap.
        try:
            lib = c.CDLL("libxcb-keysyms.so.1")
        except OSError:
            return {}
        lib.xcb_key_symbols_alloc.restype = c.c_void_p
        lib.xcb_key_symbols_get_keycode.restype = c.c_void_p
        symbols = c.c_void_p(lib.xcb_key_symbols_alloc(self.conn))
        if not symbols:
            return {}
        result = {}
        syms = {"space": 32, "Left": 0xff51, "Right": 0xff53, "comma": 44, "period": 46}
        for key in self.panel.shortcuts:
            sym = syms[key] if key in syms else ord(key)
            codes = lib.xcb_key_symbols_get_keycode(symbols, sym)
            if codes:
                code = c.c_ubyte.from_address(codes).value
                if code:
                    result[code] = key
                self.free(codes)
        lib.xcb_key_symbols_free(symbols)
        return result

    def shortcuts(self, enabled):
        # Weston can leave X focus on RViz even after a real panel click.
        # Only route the eight plain accelerators while our HWND has focus.
        if enabled == self.enabled:
            return
        self.enabled = enabled
        for code, key in self.keys.items():
            for mask in (0, 2, 16, 18):  # allow CapsLock and NumLock
                for mods in ((mask, mask | 1) if key == "a" else (mask,)):
                    if enabled:
                        self.x.xcb_grab_key(self.conn, 0, self.root, mods, code, 1, 1)
                    else:
                        self.x.xcb_ungrab_key(self.conn, code, self.root, mods)
        self.x.xcb_flush(self.conn)

    def _events(self, *_):
        changed = False
        for _ in range(128):
            ptr = self.x.xcb_poll_for_event(self.conn)
            if not ptr:
                break
            event = c.string_at(ptr, 32)
            self.free(ptr)
            kind = event[0]
            if kind == 2 and self.enabled:  # KeyPress
                key = self.keys.get(event[1])
                if key and self.panel._route_shortcuts():
                    self.panel.shortcuts[key].invoke()
            elif kind in (19, 22):  # MapNotify, ConfigureNotify
                # Ignore override-redirect popups and our own restacks.
                if not event[12 if kind == 19 else 26]:
                    changed = True
        else:
            # XCB may have buffered more events even when its fd is no
            # longer readable. Resume after giving Tk input a turn.
            if self.pending is None:
                self.pending = self.panel.after(1, self._resume)
        if changed and not self.panel.tk.call("grab", "current", self.panel):
            self._raise()

    def _resume(self):
        self.pending = None
        self._events()

    def close(self):
        if self.pending is not None:
            self.panel.after_cancel(self.pending)
        self.panel.tk.deletefilehandler(self.fd)
        self.x.xcb_disconnect(self.conn)
