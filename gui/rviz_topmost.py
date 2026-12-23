"""Keep WSLg host stacking, XWayland hit testing and panel shortcuts aligned."""
import base64
import ctypes as c
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import struct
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
            x.xcb_get_window_attributes_reply.restype = c.c_void_p
            x.xcb_translate_coordinates_reply.restype = c.c_void_p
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
            self.drag = None
            self._install_caption()
            self._sync_stack()
            self.fd = x.xcb_get_file_descriptor(conn)
            panel.tk.createfilehandler(self.fd, 2, self._events)  # tk.READABLE
            self._schedule_drain()
        except Exception:
            x.xcb_disconnect(conn)
            raise

    def _sync_stack(self, changed=None):
        # QueryTree lists siblings bottom first. At startup consider all
        # viewable managed frames, then only those that just changed.
        x, conn = self.x, self.conn
        reply = x.xcb_query_tree_reply(conn, x.xcb_query_tree(conn, self.root), None)
        if not reply:
            return
        count = c.c_uint16.from_address(reply + 16).value
        stack = (c.c_uint32 * count).from_address(reply + 32)[:]
        self.free(reply)
        if self.frame not in stack:
            return
        for window in reversed(stack[stack.index(self.frame) + 1:]):
            if changed is not None and window not in changed:
                continue
            attrs = x.xcb_get_window_attributes_reply(
                conn, x.xcb_get_window_attributes(conn, window), None)
            if attrs:
                # map_state == Viewable, override_redirect == False
                managed = c.string_at(attrs + 26, 2) == bytes((2, 0))
                self.free(attrs)
                if managed:
                    self._raise()
                    break

    def _raise(self):
        x, conn = self.x, self.conn
        on, off = c.byref(c.c_uint32(1)), c.byref(c.c_uint32(0))
        # CWOverrideRedirect, CWStackMode=Above, then restore management.
        x.xcb_change_window_attributes(conn, self.frame, 1 << 9, on)
        x.xcb_configure_window(conn, self.frame, 1 << 6, off)
        x.xcb_change_window_attributes(conn, self.frame, 1 << 9, off)
        x.xcb_flush(conn)

    def _install_caption(self):
        # WSLg exposes Weston's title as HTCLIENT. When another surface
        # owns Weston focus the native move may never start. An InputOnly
        # child gives just the title text its own implicit pointer grab.
        x, conn = self.x, self.conn
        cookie = x.xcb_translate_coordinates(conn, self.panel.winfo_id(), self.frame, 0, 0)
        reply = x.xcb_translate_coordinates_reply(conn, cookie, None)
        if not reply:
            raise OSError("Missing WSLg client")
        side, top = struct.unpack("=hh", c.string_at(reply + 12, 4))
        self.free(reply)
        self.caption = None
        height = top - side  # symmetric frame borders plus title at the top
        if height <= 0 or side < 0:
            return
        self.caption_x = side + 2 * height
        self.caption_y = side
        self.reserved = 2 * side + 6 * height  # icon and window controls
        self.frame_width = self.panel.winfo_width() + 2 * side
        self.caption = x.xcb_generate_id(conn)
        attrs = (c.c_uint32 * 2)(1, 4 | 8 | 256)  # override, press/release and Button1Motion
        x.xcb_create_window(conn, 0, self.caption, self.frame, self.caption_x, side,
                            max(1, self.frame_width - self.reserved), height, 0, 2, 0,
                            (1 << 9) | (1 << 11), attrs)
        x.xcb_map_window(conn, self.caption)

    def _resize_caption(self, width):
        if self.caption and width != self.frame_width:
            self.frame_width = width
            size = c.c_uint32(max(1, width - self.reserved))
            self.x.xcb_configure_window(self.conn, self.caption, 4, c.byref(size))
            self.x.xcb_flush(self.conn)

    def _title_event(self, event):
        kind, button = event[:2]
        if kind != 6 and button != 1:
            return
        rx, ry, local_x, local_y = struct.unpack_from("=hhhh", event, 20)
        if kind == 4:
            if not self.panel.tk.call("grab", "current", self.panel):
                # Weston includes a 32 X-pixel shadow in frame coordinates
                # but excludes it from client move requests. Anchor once,
                # independent of delayed ConfigureNotify and Windows DPI.
                self.drag = (self.caption_x + local_x - 32, self.caption_y + local_y - 32)
                self.last_pointer = (rx, ry)
        elif self.drag:
            dx, dy = self.drag
            if (rx, ry) != self.last_pointer:
                self.panel.geometry(f"+{rx - dx}+{ry - dy}")
                self.last_pointer = (rx, ry)
            if kind == 5:
                self.drag = None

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
        changed = set()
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
            elif kind in (4, 5, 6) and struct.unpack_from("=I", event, 12)[0] == self.caption:
                self._title_event(event)
            elif kind in (19, 22):  # MapNotify, ConfigureNotify
                window = struct.unpack_from("=I", event, 8)[0]
                if window == self.frame:
                    if kind == 22:
                        self._resize_caption(struct.unpack_from("=H", event, 20)[0])
                elif not event[12 if kind == 19 else 26]:
                    changed.add(window)
        else:
            self._schedule_drain()
        if changed and not self.panel.tk.call("grab", "current", self.panel):
            self._sync_stack(changed)
            self._schedule_drain()

    def _schedule_drain(self):
        # Waiting for an XCB reply can buffer events and clear fd readiness.
        if self.pending is None:
            self.pending = self.panel.after(1, self._resume)

    def _resume(self):
        self.pending = None
        self._events()

    def close(self):
        if self.pending is not None:
            self.panel.after_cancel(self.pending)
        self.panel.tk.deletefilehandler(self.fd)
        self.x.xcb_disconnect(self.conn)
