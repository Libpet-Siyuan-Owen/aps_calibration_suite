"""Offline comparison tests use only temporary bags, loopback DDS and a stand-in viewer."""
import base64
import ctypes
import gc
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from rclpy.serialization import serialize_message
import yaml

from gui.app import APSCalibrationApp
from gui.rviz_launcher import RVIZ, RvizLauncher, reserve_domain, ros_environment
from gui.rviz_panel import RvizPanel
from gui.rviz_topmost import RailTopmost, X11Topmost, is_wslg
from gui.state import build_rviz_context
from scripts.rviz import offline_ab_rviz as ab


START = 1797324112204164526


def segments(origin):
    return dict(origin_ns=origin,
                start_static=dict(id=1, start_ns=origin, end_ns=origin + 9),
                target_static=[dict(id=7, start_offset_s=.11, end_offset_s=.13)],
                end_static=dict(id=8, start_ns=origin + 200000000, end_ns=origin + 300000001))


class ContextTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = dict(_gui=dict(report_path=self.root / "calibration_report.json"),
                           parameters=dict(bag="train"), four_lidars=dict(bag="old"))

    def test_single_and_unambiguous_vehicle_yaml_only(self):
        for name in ("sensor_kit_calibration.yaml", "calibrated_extrinsics.yaml"):
            (self.root / name).touch()
            self.report["_gui"]["calibrated_tf_static"] = self.root / name
            self.assertIsNone(build_rviz_context(self.report)["new_yaml"])
        path = self.root / "a_calibrated_tf_static.yaml"
        path.touch()
        context = build_rviz_context(self.report)
        self.assertEqual(context["bag"], self.root / "train")
        self.assertEqual(context["new_yaml"], path)
        self.assertFalse(context["holdout_bag"])
        (self.root / "b_calibrated_tf_static.yaml").touch()
        self.assertIsNone(build_rviz_context(self.report)["new_yaml"])
        self.report["_gui"]["calibrated_tf_static"] = path
        self.assertEqual(build_rviz_context(self.report)["new_yaml"], path)

    def test_external_holdout_and_embedded_precedence(self):
        root = self.root / "external"
        (root / "holdout").mkdir(parents=True)
        (root / "segments.json").write_text(json.dumps(segments(123)))
        (root / "holdout/segments.json").write_text(json.dumps(segments(456)))
        self.report["parameters"]["holdout_bag"] = "blind"
        four = self.report["four_lidars"]
        four.update(segments=segments(START), segments_path="external/segments.json")
        context = build_rviz_context(self.report)
        self.assertEqual([m["id"] for m in context["bookmarks"]], [1, 7, 8])
        self.assertEqual([m["mid_ns"] for m in context["bookmarks"]],
                         [START + 4, START + 120000000, START + 250000000])
        self.assertEqual(context["holdout_bookmarks"][0]["mid_ns"], 460)
        four.pop("segments")
        self.assertEqual(build_rviz_context(self.report)["bookmarks"][0]["mid_ns"], 127)

    def test_moved_delivery_and_custom_artifact_directory(self):
        self.report["parameters"].update(artifacts_name="external", holdout_bag="blind")
        root = self.root / "external"
        (root / "holdout").mkdir(parents=True)
        (root / "segments.json").write_text(json.dumps(segments(12)))
        (root / "holdout/segments.json").write_text(json.dumps(segments(99)))
        context = build_rviz_context(self.report)
        self.assertEqual(context["bookmarks"][0]["mid_ns"], 16)
        self.assertEqual(context["holdout_bookmarks"][0]["mid_ns"], 103)

    def test_historical_paths_missing_and_bad_segments(self):
        self.report.pop("parameters")
        self.report["four_lidars"]["holdout"] = dict(bag="test", artifacts={"segments.json": "test.json"})
        f = self.root / "test.json"
        f.write_text(json.dumps(segments(234)))
        context = build_rviz_context(self.report)
        self.assertEqual(context["bag"], self.root / "old")
        self.assertEqual(context["holdout_bag"], self.root / "test")
        self.assertEqual(context["holdout_bookmarks"][0]["mid_ns"], 238)
        f.write_text("{")
        self.assertFalse(build_rviz_context(self.report)["holdout_bookmarks"])
        self.report["four_lidars"] = {}
        self.report["base_link"] = dict(bag="a", holdout_bag="b")
        self.assertEqual(build_rviz_context(self.report)["holdout_bag"], self.root / "b")
        self.assertFalse(build_rviz_context(None)["bookmarks"])


class ProtocolTests(unittest.TestCase):
    def test_coalescing_and_barriers(self):
        control = ab.Control(io.StringIO())
        commands = [dict(seq=i, cmd="seek", t=i / 100) for i in range(1, 1001)]
        commands += [dict(cmd="pause", seq=1001), dict(cmd="seek", seq=1002, abs_ns=START)]
        control.read(map(json.dumps, commands))
        self.assertEqual([(c["cmd"], c["seq"]) for c in control.pending],
                         [("seek", 1000), ("pause", 1001), ("seek", 1002), ("quit", 1002)])

    def test_invalid_commands_and_stale_sequences(self):
        control = ab.Control(io.StringIO())
        invalid = [dict(cmd="seek", abs_ns=float(START)), dict(cmd="step", delta=True),
                   dict(cmd="speed", speed=3), dict(cmd="blink", enabled="false"),
                   dict(cmd="mode", mode="BAD"), dict(cmd="seek", t=float("nan")),
                   dict(cmd="seek", abs_ns=1, t=0), dict(cmd="play", seq=1)]
        control.read(["{", "[]", '{"cmd":"pause","seq":1}'] +
                     [json.dumps({"seq": 2, **c}) for c in invalid])
        self.assertEqual([c["cmd"] for c in control.pending], ["error", "error", "pause"] +
                         ["error"] * len(invalid) + ["quit"])

    def test_status_rate_and_error_format(self):
        out = io.StringIO()
        control = ab.Control(out)
        with patch.object(ab.time, "monotonic", return_value=4):
            for _ in range(100):
                control.process()
            control.read(["{}"])
            control.process()
        events = [json.loads(line.removeprefix("APS_AB_JSON ")) for line in out.getvalue().splitlines()]
        self.assertEqual([e["event"] for e in events], ["state", "error"])


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bag = Path(tmp.name) / "no tf #1.db3"
        self.tf = self.bag.with_suffix(".yaml")
        self.tf.write_text(yaml.safe_dump({"base_link": {
            ab.FRAMES[s]: dict(x=1, y=0, z=1) for s in ab.SENSORS}}))
        conn = sqlite3.connect(self.bag)
        with conn:
            conn.execute("CREATE TABLE topics(id INTEGER, name TEXT)")
            conn.execute("CREATE TABLE messages(topic_id INTEGER, timestamp INTEGER, data BLOB)")
            conn.execute("INSERT INTO messages VALUES(0, ?, NULL)", (START,))
            for idx, (topic, sensor) in enumerate(ab.TOPICS.items(), 1):
                conn.execute("INSERT INTO topics VALUES(?,?)", (idx, topic))
                for i, offset in enumerate((10000000, 40000000, 200000000), 1):
                    msg = ab.make_pointcloud2(np.ones((i, 3)), ab.FRAMES[sensor], ab.PointCloud2().header.stamp)
                    conn.execute("INSERT INTO messages VALUES(?,?,?)", (idx, START + offset, serialize_message(msg)))
        conn.close()

    def test_adjacent_precise_seeks_do_not_share_cache(self):
        timeline = ab.BagTimeline(self.bag)
        self.addCleanup(timeline.close)
        self.assertEqual(timeline.start_ns, START)
        for t, count in ((.024999999, 1), (.025000001, 2), (.024999999, 1)):
            self.assertEqual(len(timeline.read_frame_at(t)["front"]), count)

    def test_decode_nearest_only_stable_tie_and_empty_fallback(self):
        with sqlite3.connect(self.bag) as conn:
            empty = ab.make_pointcloud2(np.empty((0, 3)), "empty", ab.PointCloud2().header.stamp)
            conn.execute("UPDATE messages SET data=? WHERE topic_id=1 AND timestamp=?",
                         (serialize_message(empty), START + 40000000))
        conn.close()
        timeline = ab.BagTimeline(self.bag)
        self.addCleanup(timeline.close)
        with patch.object(ab, "deserialize_message", wraps=ab.deserialize_message) as decode:
            tied = timeline.read_frame_at(.025)
            self.assertEqual([len(scan) for scan in tied.values()], [1] * 4)
            self.assertEqual(decode.call_count, 4)
            nearest = timeline.read_frame_at(.04)
            self.assertEqual(sorted(map(len, nearest.values())), [1, 2, 2, 2])
            self.assertEqual(decode.call_count, 9)
            self.assertNotIn("empty", timeline.frame_ids.values())

    def test_interrupted_tick_keeps_last_published_frame(self):
        timeline = ab.BagTimeline(self.bag)
        self.addCleanup(timeline.close)
        old = timeline.read_frame_at(.01)
        node = Mock(timeline=timeline, cur_time_s=.01, clouds=old, playing=True, _lock=Lock())
        pending = Mock(side_effect=[False, False, True])
        ab.OfflineABNode.seek_to(node, .04, pause=True, interrupted=pending)
        self.assertEqual(node.cur_time_s, .01)
        self.assertTrue(node.playing)
        self.assertIs(node.clouds, old)
        node._rebuild_cloud_messages.assert_not_called()
        node.publish_all.assert_not_called()
        self.assertEqual(len(timeline.read_frame_at(.04)["front"]), 2)

    def test_mcap_forward_overlap_uses_only_new_records(self):
        timeline = ab.BagTimeline(self.bag)
        self.addCleanup(timeline.close)
        timeline.close()
        timeline.end_ns = START + 500000000
        timeline.duration_s = .5
        channel = Mock(topic=next(iter(ab.TOPICS)))
        sensor = ab.TOPICS[channel.topic]
        messages = []
        for i in range(1, 6):
            msg = ab.make_pointcloud2(np.ones((i, 3)), ab.FRAMES[sensor], ab.PointCloud2().header.stamp)
            messages.append(Mock(log_time=START + i * 100000000, data=serialize_message(msg)))

        def read(*, start_time, end_time, **_):
            for message in messages:
                if start_time <= message.log_time < end_time:
                    yield None, channel, message

        reader = Mock()
        reader.iter_messages.side_effect = read
        timeline._mcap_entries.append((self.bag, START, timeline.end_ns, io.BytesIO(), reader))
        for t, count in ((.1, 1), (.2, 2), (.3, 3), (.11, 1)):
            frame = timeline.read_frame_at(t, interrupted=lambda: False)
            self.assertEqual(len(frame[sensor]), count)
        starts = [c.kwargs["start_time"] - START for c in reader.iter_messages.call_args_list]
        self.assertEqual(starts, [0, 240000000, 340000000, 0])

    def run_player(self, commands, *extra):
        args = [sys.executable, str(RVIZ / "offline_ab_rviz.py"), "--control-stdin",
                "--bag", str(self.bag), "--new-yaml", str(self.tf), "--old-yaml", str(self.tf), *extra]
        with reserve_domain() as domain:
            proc = subprocess.run(args, env=ros_environment(domain), text=True, capture_output=True,
                                  input="".join(json.dumps(dict(seq=i, **cmd)) + "\n"
                                                for i, cmd in enumerate(commands, 1)), timeout=25)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(all(line.startswith("APS_AB_JSON ") for line in proc.stdout.splitlines()))
        events = [json.loads(line[12:]) for line in proc.stdout.splitlines()]
        self.assertEqual([e["event"] for e in events[:3]], ["indexing", "loading", "ready"])
        self.assertTrue(events[-1]["quitting"])
        self.assertFalse(any(e["event"] == "error" for e in events))
        return events

    def test_real_ros_commands_explicit_old_and_quit(self):
        events = self.run_player([
            dict(cmd="pause"), dict(cmd="seek", abs_ns=START + 25000001), dict(cmd="mode", mode="old"),
            dict(cmd="mode", mode="new"), dict(cmd="step", delta=.1), dict(cmd="speed", speed=.25),
            dict(cmd="play"), dict(cmd="blink", enabled=True), dict(cmd="quit")], "--play")
        self.assertFalse(events[2]["paused"])
        ack = {e["seq"]: e for e in events}
        self.assertTrue(ack[1]["paused"])
        self.assertEqual(ack[2]["abs_ns"], START + 25000001)
        self.assertEqual(ack[2]["points"]["front"], 2)
        self.assertEqual([ack[i]["mode"] for i in (3, 4)], ["old", "new"])
        self.assertEqual(ack[5]["abs_ns"], START + 125000001)
        self.assertEqual(ack[6]["speed"], .25)
        self.assertFalse(ack[7]["paused"])
        self.assertTrue(ack[8]["blink"])
        self.assertIn("base_link", ack[9]["diff_summary"])

    def test_snapshot_cli_export_and_control_without_keyboard(self):
        snapshot = self.bag.with_suffix(".npz")
        player = [sys.executable, str(RVIZ / "offline_ab_rviz.py")]
        with reserve_domain() as domain:
            env = ros_environment(domain)
            subprocess.run(player + ["--bag", str(self.bag), "--old-yaml", str(self.tf), "--time", "0",
                                     "--save-snapshot", str(snapshot)], env=env, capture_output=True,
                           check=True, timeout=20)
            proc = subprocess.run(player + ["--snapshot", str(snapshot), "--new-yaml", str(self.tf),
                                            "--control-stdin"], env=env, capture_output=True,
                                  input='{"seq":1,"cmd":"mode","mode":"old"}\n', text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        events = [json.loads(line[12:]) for line in proc.stdout.splitlines()]
        self.assertEqual(events[-1]["mode"], "old")
        self.assertTrue(events[-1]["paused"])
        self.assertEqual(events[-1]["duration"], 0)
        self.assertNotIn("按键", proc.stderr)

    def test_real_static_bag_uses_same_epoch_and_eof(self):
        events = self.run_player([dict(cmd="seek", t=.025000001)])
        self.assertTrue(events[2]["paused"])
        self.assertEqual(events[-1]["abs_ns"], START + 25000001)
        self.assertEqual(events[-1]["points"]["front"], 2)


class LauncherTests(unittest.TestCase):
    def test_local_environment_domain_lock_and_busy_udp(self):
        original = dict(os.environ)
        with reserve_domain() as first, reserve_domain() as second:
            self.assertNotEqual(first, second)
            env = ros_environment(first)
            self.assertEqual(env["ROS_DOMAIN_ID"], str(first))
            self.assertEqual(env["RMW_IMPLEMENTATION"], "rmw_cyclonedds_cpp")
            self.assertEqual(env["CYCLONEDDS_URI"], (RVIZ / "cyclonedds_local.xml").as_uri())
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", 7400 + 250 * first + 51))
            with reserve_domain() as other:
                self.assertNotEqual(first, other)
        self.assertEqual(original, dict(os.environ))

    def test_missing_rviz_preflight(self):
        launcher = RvizLauncher()
        with patch("gui.rviz_launcher.shutil.which", return_value=None), patch.object(launcher, "_supervise") as start:
            launcher._run([])
            start.assert_not_called()
        self.assertIn("rviz2", launcher.events.get_nowait()["message"])

    def test_viewer_crash_reaps_stubborn_grandchild_and_sends_quit(self):
        launcher = RvizLauncher()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            player = [sys.executable, "-c",
                      "import sys,pathlib; pathlib.Path(sys.argv[1]).write_text(input())", str(folder / "quit")]
            child = ("import os,signal,time,pathlib,sys; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                     "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)")
            viewer = [sys.executable, "-c", """
import subprocess, sys, pathlib, time
subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])
while not pathlib.Path(sys.argv[2]).exists():
    time.sleep(.01)
sys.exit(7)
""", child, str(folder / "child")]
            launcher._supervise(player, viewer, dict(os.environ))
            self.assertIn("7", launcher.events.get_nowait()["message"])
            self.assertEqual(json.loads((folder / "quit").read_text())["cmd"], "quit")
            pid = int((folder / "child").read_text())
            wait_for(lambda: not Path(f"/proc/{pid}").exists())
            launcher.stop()
            launcher.stop()

    def test_player_exit_stops_viewer(self):
        launcher = RvizLauncher()
        launcher._supervise([sys.executable, "-c", "raise SystemExit(8)"],
                            [sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ))
        self.assertIn("8", launcher.events.get_nowait()["message"])


def wait_for(condition, update=lambda: None, timeout=5):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        update()
        time.sleep(.01)


class RailTests(unittest.TestCase):
    def test_non_wsl_and_other_displays_skip_windows(self):
        with patch.dict(os.environ, WSL_DISTRO_NAME="", DISPLAY=":0"):
            self.assertFalse(is_wslg())
        with patch.dict(os.environ, WSL_DISTRO_NAME="Ubuntu", DISPLAY=":99"):
            self.assertFalse(is_wslg())

    def test_hidden_helper_reuses_pipe_and_stops_on_close(self):
        output = io.BytesIO()
        with patch.dict(os.environ, WSL_DISTRO_NAME="Ubuntu"), patch("gui.rviz_topmost.subprocess.Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.stdin.write.side_effect = output.write
            proc.stdout = io.BytesIO(b"1\n0\n")
            bridge = RailTopmost("浮窗 [123]")
            bridge.set(True)
            bridge.set(False)
            bridge.close()
            bridge._thread.join(timeout=2)
            self.assertFalse(bridge._thread.is_alive())
            popen.assert_called_once()
            args = popen.call_args.args[0]
            self.assertEqual(args[args.index("-WindowStyle") + 1], "Hidden")
            title, *values = output.getvalue().splitlines()
            self.assertEqual(base64.b64decode(title).decode(), "浮窗 [123] (Ubuntu)|浮窗 [123]")
            self.assertEqual(values, [b"1", b"0"])
            proc.stdin.close.assert_called_once()
            popen.return_value.__exit__.assert_called_once()

    def _sync(self):
        sync = X11Topmost.__new__(X11Topmost)
        sync.x, sync.panel, sync.free = Mock(), Mock(), Mock()
        sync.conn, sync.frame, sync.root = 1, 123, 5
        sync.fd = 42
        sync.pending = sync.drag = sync.caption = None
        sync.panel.tk.call.return_value = ""
        return sync

    def _dispatch(self, sync, *events):
        buffers = [ctypes.create_string_buffer(bytes(e), 32) for e in events]
        sync.x.xcb_poll_for_event.side_effect = [*map(ctypes.addressof, buffers), None]
        sync._events()

    def test_x11_restack_only_managed_frames_without_focus(self):
        sync = self._sync()
        tree = ctypes.create_string_buffer(40)
        attrs = ctypes.create_string_buffer(44)
        sync.x.xcb_query_tree_reply.return_value = ctypes.addressof(tree)
        sync.x.xcb_get_window_attributes_reply.return_value = ctypes.addressof(attrs)
        struct.pack_into("=H", tree, 16, 2)
        struct.pack_into("=II", tree, 32, 123, 456)
        mapped = struct.pack("=B7xI", 19, 456)
        configured = struct.pack("=B7xI", 22, 456)
        self._dispatch(sync, mapped + bytes([1]), configured + bytes(14) + bytes([1]))
        sync.x.xcb_query_tree.assert_not_called()
        for state, override in ((0, 0), (2, 1)):
            struct.pack_into("=BB", attrs, 26, state, override)
            self._dispatch(sync, mapped)
        sync.x.xcb_configure_window.assert_not_called()
        struct.pack_into("=BB", attrs, 26, 2, 0)
        self._dispatch(sync, mapped, configured)
        sync.x.xcb_configure_window.assert_called_once()
        self.assertEqual(sync.x.xcb_configure_window.call_args.args[:3], (1, 123, 64))
        changes = sync.x.xcb_change_window_attributes.call_args_list
        self.assertEqual([c.args[3]._obj.value for c in changes], [1, 0])
        sync.x.xcb_set_input_focus.assert_not_called()
        sync.panel.tk.call.return_value = ".dialog"
        self._dispatch(sync, mapped)
        sync.x.xcb_configure_window.assert_called_once()

    def test_own_configure_and_lower_sibling_never_toggle_override(self):
        sync = self._sync()
        sync.caption, sync.frame_width, sync.reserved = 99, 640, 202
        self._dispatch(sync, struct.pack("=B7xI", 19, 123),
                       struct.pack("=B7xI8xH", 22, 123, 640))
        sync.x.xcb_query_tree.assert_not_called()
        sync.x.xcb_configure_window.assert_not_called()
        self._dispatch(sync, struct.pack("=B7xI8xH", 22, 123, 710))
        resize = sync.x.xcb_configure_window.call_args.args
        self.assertEqual(resize[:3], (1, 99, 4))
        self.assertEqual(resize[3]._obj.value, 508)
        tree = ctypes.create_string_buffer(44)
        struct.pack_into("=H14xIII", tree, 16, 3, 456, 123, 999)
        sync.x.xcb_query_tree_reply.return_value = ctypes.addressof(tree)
        self._dispatch(sync, struct.pack("=B7xI", 22, 456))
        sync.x.xcb_get_window_attributes.assert_not_called()
        sync.x.xcb_change_window_attributes.assert_not_called()
        sync.close()
        sync.panel.after_cancel.assert_called_once_with(sync.pending)
        sync.x.xcb_disconnect.assert_called_once_with(1)

    def test_inactive_caption_anchors_to_press_and_commits_release(self):
        sync = self._sync()
        coords = ctypes.create_string_buffer(32)
        struct.pack_into("=hh", coords, 12, 38, 59)
        sync.x.xcb_translate_coordinates_reply.return_value = ctypes.addressof(coords)
        sync.panel.winfo_width.return_value = 564
        sync.x.xcb_generate_id.return_value = 99
        sync._install_caption()
        args = sync.x.xcb_create_window.call_args.args
        self.assertEqual(args[2:10], (99, 123, 80, 38, 438, 21, 0, 2))

        def pointer(kind, x, y, window=99, button=1):
            return struct.pack("=BB10xI4xhhhh", kind, button, window, x, y, 240, 9)

        down = pointer(4, 1038, 250)
        move = pointer(6, 1068, 265)
        up = pointer(5, 1098, 280)
        self._dispatch(sync, pointer(4, 0, 0, window=123), pointer(4, 0, 0, button=3), move, up)
        sync.panel.tk.call.return_value = ".dialog"
        self._dispatch(sync, down, move, up)
        sync.panel.geometry.assert_not_called()
        sync.panel.tk.call.return_value = ""
        self._dispatch(sync, down, pointer(5, 1038, 250))
        sync.panel.geometry.assert_not_called()
        self._dispatch(sync, down, move, move, up, move)
        self.assertEqual(sync.panel.geometry.call_args_list, [call("+780+250"), call("+810+265")])
        self.assertIsNone(sync.drag)
        sync.x.xcb_change_window_attributes.assert_not_called()

    def test_undecorated_frame_has_no_title_input_window(self):
        sync = self._sync()
        coords = ctypes.create_string_buffer(32)
        sync.x.xcb_translate_coordinates_reply.return_value = ctypes.addressof(coords)
        sync._install_caption()
        sync._resize_caption(800)
        self.assertIsNone(sync.caption)
        sync.x.xcb_create_window.assert_not_called()
        sync.x.xcb_configure_window.assert_not_called()

    def test_x11_shortcuts_scoped_to_accelerators_and_recheck_foreground(self):
        sync = X11Topmost.__new__(X11Topmost)
        sync.x, sync.panel, sync.free = Mock(), Mock(), Mock()
        sync.conn, sync.root = 1, 123
        sync.enabled, sync.keys = False, {65: "space", 38: "a"}
        toggle = Mock()
        sync.panel.shortcuts = {"space": toggle}
        sync.shortcuts(True)
        sync.shortcuts(True)
        grabs = sync.x.xcb_grab_key.call_args_list
        self.assertEqual(len(grabs), 12)
        self.assertEqual({c.args[4] for c in grabs}, {65, 38})
        self.assertFalse(any(c.args[3] & 0x0c for c in grabs))
        key = ctypes.create_string_buffer(bytes([2, 65]), 32)
        sync.panel._route_shortcuts.side_effect = [True, False]
        sync.x.xcb_poll_for_event.side_effect = [ctypes.addressof(key)] * 2 + [None]
        sync._events()
        toggle.invoke.assert_called_once()
        sync.shortcuts(False)
        self.assertEqual(sync.x.xcb_ungrab_key.call_count, len(grabs))

    def test_interop_failure_does_not_raise_on_toggle_or_close(self):
        with (patch.dict(os.environ, WSL_DISTRO_NAME="Ubuntu"),
              patch("gui.rviz_topmost.subprocess.Popen", side_effect=OSError) as popen):
            bridge = RailTopmost("panel")
            bridge.set(True)
            bridge._thread.join(timeout=2)
            self.assertFalse(bridge._thread.is_alive())
            bridge.set(False)
            bridge.close()
            popen.assert_called_once()


class PanelTests(unittest.TestCase):
    def setUp(self):
        gc.collect()
        self.addCleanup(gc.collect)
        self.root = tk.Tk()
        self.errors = []
        self.root.report_callback_exception = lambda *args: self.errors.append(args)
        self.app = APSCalibrationApp(self.root)
        self.view = self.app.dynamic
        self.view.report = dict(parameters=dict(bag="a.mcap", holdout_bag="b.db3"),
                                four_lidars=dict(segments=segments(START), holdout=dict(segments=segments(123))))
        # Only the dedicated bridge tests should launch or simulate PowerShell.
        native = patch("gui.rviz_panel.is_wslg", return_value=False)
        native.start()
        self.addCleanup(native.stop)
        self.view.rviz_button.invoke()
        self.root.update()
        self.panel = self.view.rviz
        self.event = dict(event="ready", seq=0, duration=10., t=2., mode="new", paused=False,
                          speed=1., blink=False, diff_summary="base_link")

    def tearDown(self):
        if not self.app.closing:
            self.app.close()
            self.root.mainloop()
        self.assertEqual(self.errors, [])

    def test_five_transport_buttons_and_key_help(self):
        panel = self.panel
        self.assertFalse(hasattr(panel, "diff"))
        for text in ("Space 播放/暂停", "←/→ 退/进一秒", ", / . 退/进一帧",
                     "1 原厂", "2 标定", "a/A 2s 自动闪烁"):
            self.assertIn(text, panel.key_help["text"])
        self.assertGreaterEqual(panel.key_help.winfo_width(), panel.key_help.winfo_reqwidth())
        self.assertGreaterEqual(panel.key_help.winfo_height(), panel.key_help.winfo_reqheight())
        buttons = panel.toggle.master.winfo_children()
        self.assertEqual([b["text"] for b in buttons], ["后退一秒", "后退一帧", "播放", "前进一帧", "前进一秒"])
        del self.event["diff_summary"]
        with patch.object(panel.launcher, "send") as send:
            panel._event(self.event)
            self.assertEqual(buttons[2]["text"], "暂停")
            for btn in buttons:
                btn.invoke()
            panel._event(dict(self.event, event="state", paused=True))
            self.assertEqual(buttons[2]["text"], "播放")
            buttons[2].invoke()
            self.assertEqual(send.call_args_list, [
                call("step", delta=-1), call("step", delta=-.1), call("pause"),
                call("step", delta=.1), call("step", delta=1), call("play")])

    def _keys(self, widget, *keys):
        self.root.update()

        def focus():
            widget.focus_force()
            self.root.update()

        wait_for(lambda: widget.focus_get() is widget, focus)
        for key in keys:
            widget.event_generate("<KeyPress>", keysym=key)
        self.root.update()

    def test_shortcuts_ready_static_disabled_and_focus(self):
        panel = self.panel
        transport = ("space", "Left", "Right", "comma", "period")
        modes = ("1", "2", "a", "A")
        with patch.object(panel.launcher, "send") as send:
            self._keys(panel, *transport, *modes)
            send.assert_not_called()
            panel._event(self.event)
            self._keys(panel.modes[0], "space")
            self._keys(panel.slider, *transport[1:])
            self._keys(panel, *modes[:3])
            panel._event(dict(self.event, event="state", paused=True, blink=True))
            self._keys(panel.pin_button, "space", "A")
            self.assertFalse(panel.pinned.get())
            self.assertEqual(send.call_args_list, [
                call("pause"), call("step", delta=-1), call("step", delta=1),
                call("step", delta=-.1), call("step", delta=.1), call("mode", mode="old"),
                call("mode", mode="new"), call("blink", enabled=True), call("play"),
                call("blink", enabled=False)])
            send.reset_mock()
            panel.toggle.state(["disabled"])
            panel.modes[1].configure(state="disabled")
            self._keys(panel, "space", "2")
            send.assert_not_called()
            panel.dynamic.set(False)
            self._keys(panel, *transport, "2")
            send.assert_called_once_with("mode", mode="new")
            send.reset_mock()
            panel.source.set("manual.npz")
            self._keys(panel, *transport, "1", "a")
            self.assertEqual(send.call_args_list, [call("mode", mode="old"), call("blink", enabled=False)])

    def test_entry_typing_is_not_intercepted(self):
        panel = self.panel
        panel._event(self.event)
        plain = tk.Entry(panel)
        plain.pack()
        with patch.object(panel.launcher, "send") as send:
            for entry in (panel.inputs[0], plain):
                entry.delete(0, "end")
                self._keys(entry, "space", "1", "2", "a", "A", "comma", "Left", "period", "Right")
                self.assertEqual(entry.get(), " 12aA.,")
                self.assertEqual(entry.index("insert"), 7)
            send.assert_not_called()

    def test_topmost_mirror_remap_and_close(self):
        with patch("gui.rviz_panel.is_wslg", return_value=True), patch("gui.rviz_panel.RailTopmost") as bridge:
            panel = RvizPanel(self.root)
            self.root.update()
            bridge.assert_called_once_with(panel.title())
            with patch.object(panel, "attributes") as tk_pin:
                panel.pin_button.invoke()
                self.assertIsNotNone(panel._x11)
                panel.withdraw()
                self.root.update()
                self.assertIsNone(panel._x11)
                panel.deiconify()
                self.root.update()
                panel.pin_button.invoke()
                self.assertEqual(tk_pin.call_args_list, [call("-topmost", v) for v in (True, True, False)])
                self.assertIsNone(panel._key_timer)
                self.assertIsNone(panel._x11)
                self.assertEqual(bridge.return_value.set.call_args_list, [call(True), call(True), call(False)])
            panel.close()
            bridge.return_value.close.assert_called_once_with()

    def test_stale_x_focus_shortcuts_require_foreground_and_no_entry_or_grab(self):
        panel = self.panel
        panel._rail = Mock(foreground=True)
        self.assertFalse(panel._route_shortcuts())
        panel._event(self.event)
        self._keys(panel.toggle)
        self.assertTrue(panel._route_shortcuts())
        panel._rail.foreground = False
        self.assertFalse(panel._route_shortcuts())
        panel._rail.foreground = True
        self._keys(panel.inputs[0])
        self.assertFalse(panel._route_shortcuts())
        self._keys(panel)
        panel.grab_set()
        try:
            self.assertFalse(panel._route_shortcuts())
        finally:
            panel.grab_release()

    def test_burst_yields_and_preserves_ready_error_and_exit(self):
        panel = self.panel
        panel.active, panel.stopping, panel.error = True, False, None
        events = panel.launcher.events
        events.put(self.event)
        for i in range(100):
            events.put(dict(self.event, event="state", seq=i))
        events.put(dict(event="error", message="test"))
        events.put(dict(event="exit", message="exit"))
        with patch.object(panel, "after") as after, patch.object(panel, "_event", wraps=panel._event) as render:
            panel._poll()
            after.assert_called_once_with(1, panel._poll)
            self.assertEqual(events.qsize(), 39)
            self.assertTrue(panel.active and panel.ready)
            self.assertEqual(render.call_args.args[0]["seq"], 62)
            panel._poll()
            self.assertEqual([c.args[0]["event"] for c in render.call_args_list],
                             ["ready", "state", "state", "error", "exit"])
            self.assertFalse(panel.active)
            self.assertEqual(panel.status["text"], "test")

    def test_failed_input_sync_cancels_visual_pin(self):
        panel = self.panel
        panel._rail = Mock()
        with patch("gui.rviz_panel.X11Topmost", side_effect=OSError), patch.object(panel, "attributes") as attrs:
            panel.pin_button.invoke()
            self.assertFalse(panel.pinned.get())
            panel._rail.set.assert_called_once_with(False)
            self.assertEqual(attrs.call_args_list, [call("-topmost", True), call("-topmost", False)])
            self.assertIsNone(panel._key_timer)

    def test_native_topmost_without_rail(self):
        with patch("gui.rviz_panel.RailTopmost") as bridge:
            panel = RvizPanel(self.root)
            self.root.update()
            with patch.object(panel, "attributes") as tk_pin:
                panel.pin_button.invoke()
                panel.pin_button.invoke()
                self.assertEqual(tk_pin.call_args_list, [call("-topmost", True), call("-topmost", False)])
            panel.destroy()
            bridge.assert_not_called()

    def test_single_instance_resync_and_manual_snapshot(self):
        panel = self.panel
        self.view.report["parameters"]["bag"] = "other.mcap"
        self.view.overview_rviz.invoke()
        self.assertIs(self.view.rviz, panel)
        self.assertEqual(panel.source.get(), "other.mcap")
        panel.test.invoke()
        self.assertEqual(panel.source.get(), "b.db3")
        panel.source.set("manual.npz")
        self.view.rviz_button.invoke()
        self.assertEqual(panel.source.get(), "manual.npz")
        self.assertFalse(panel.dynamic.get())
        panel._event(self.event)
        self.assertTrue(panel.slider.instate(["disabled"]))
        self.assertTrue(panel.buttons[0].instate(["disabled"]))
        self.assertEqual(panel.modes[0]["state"], "normal")
        panel.close()
        self.view.rviz_button.invoke()
        self.assertIsNot(self.view.rviz, panel)

    def test_bookmarks_and_throttled_drag_ignore_stale_state(self):
        panel = self.panel
        with patch.object(panel.launcher, "send", return_value=12) as send:
            panel.test.invoke()
            panel._event(self.event)
            panel.buttons[1].invoke()
            send.assert_called_once_with("seek", abs_ns=120000123)
            send.reset_mock()
            panel._press(None)
            for i in range(100):
                panel.slider.set(i / 10)
            send.assert_called_once_with("pause")
            panel._event(dict(self.event, event="state"))
            self.assertEqual(panel.position.get(), 9.9)
            wait_for(lambda: send.call_count == 2, self.root.update)
            panel.slider.set(4)
            panel._release(None)
            self.assertEqual(send.call_count, 3)
            send.assert_called_with("seek", t=4.)
            panel._event(dict(self.event, event="state", seq=11))
            self.assertEqual(panel.position.get(), 4.)
            panel._event(dict(self.event, event="state", seq=12))
            self.assertEqual(panel.position.get(), 2.)
            self.assertIsNone(panel.pending_seek)

    def test_main_close_waits_for_pair_and_running_preserves_context(self):
        panel = self.panel
        with patch.object(panel.launcher, "_run", side_effect=lambda _: time.sleep(.25)):
            panel.source.set(str(RVIZ))
            panel.new.set(str(RVIZ / "cyclonedds_local.xml"))
            panel.dirty = False
            panel.start()
            self.view.overview_rviz.invoke()
            self.assertEqual(panel.source.get(), str(RVIZ))
            self.assertTrue(panel.active)
            self.app.close()
            self.root.mainloop()
            self.assertFalse(panel.active)
            self.assertFalse(panel.launcher.busy)
