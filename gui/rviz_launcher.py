"""Local-only RViz pair. Tk owns the handle, a supervisor owns both sessions."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from queue import SimpleQueue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

RVIZ = Path(__file__).resolve().parents[1] / "scripts/rviz"


def ros_environment(domain):
    raw = subprocess.check_output(
        ["bash", "-c", "source /opt/ros/humble/setup.bash >&2 && env -0"], timeout=10)
    env = dict(os.fsdecode(item).split("=", 1) for item in raw.split(b"\0") if item)
    # Humble adds lo twice if LOCALHOST_ONLY=1 is combined with our explicit lo XML.
    env.update(ROS_DOMAIN_ID=str(domain), RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
               ROS_LOCALHOST_ONLY="0", CYCLONEDDS_URI=(RVIZ / "cyclonedds_local.xml").as_uri())
    return env


@contextmanager
def reserve_domain():
    # DDS base, multicast pair, then both unicast ports per participant (index 0..20).
    for domain in range(50, 101):
        if str(domain) == os.environ.get("ROS_DOMAIN_ID"):
            continue
        with open(f"/tmp/aps-rviz-{os.getuid()}-{domain}.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for offset in (0, 1, *range(10, 52)):
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                        probe.bind(("", 7400 + 250 * domain + offset))
            except OSError:
                continue
            yield domain
            return
    raise RuntimeError("未找到空闲的本机 ROS_DOMAIN_ID")


def _signal_group(proc, sig):
    try:
        os.killpg(proc.pid, sig)
        return True
    except ProcessLookupError:
        return False


def _terminate(procs):
    # An exited session leader may still have live descendants.
    for proc in procs:
        _signal_group(proc, signal.SIGTERM)
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        for proc in procs:
            proc.poll()
        if not any(_signal_group(p, 0) for p in procs):
            break
        time.sleep(0.03)
    for proc in procs:
        if _signal_group(proc, 0):
            _signal_group(proc, signal.SIGKILL)
        proc.wait()


class RvizLauncher:
    def __init__(self):
        self.events = SimpleQueue()
        self._stop = threading.Event()
        self._thread = None
        self._player = None
        self._lock = threading.Lock()
        self.seq = 0

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, source, new_yaml, old_yaml="", play=True):
        if self.busy:
            raise RuntimeError("RViz 已启动")
        if not source:
            raise ValueError("请选择点云来源")
        source = Path(source).expanduser().resolve()
        snapshot = source.suffix.lower() == ".npz"
        if not source.is_dir() and not (source.is_file() and source.suffix.lower() in (".db3", ".mcap", ".npz")):
            raise ValueError("请选择录包目录、MCAP、DB3 或 NPZ 文件")
        args = [sys.executable, str(RVIZ / "offline_ab_rviz.py"),
                "--snapshot" if snapshot else "--bag", str(source), "--control-stdin"]
        for flag, file in (("--new-yaml", new_yaml), ("--old-yaml", old_yaml)):
            if flag == "--old-yaml" and not file:
                continue
            if not file or not Path(file).expanduser().is_file():
                raise ValueError(f"请选择有效的整车 YAML 文件 ({flag})")
            args.extend([flag, str(Path(file).expanduser().resolve())])
        if play and not snapshot:
            args.append("--play")
        self._stop.clear()
        self.seq = 0
        self._thread = threading.Thread(target=self._run, args=(args,))
        self._thread.start()

    def send(self, cmd, **fields):
        with self._lock:
            if not self._player or self._player.poll() is not None:
                return None
            self.seq += 1
            line = json.dumps(dict(cmd=cmd, seq=self.seq, **fields)) + "\n"
            try:
                os.write(self._player.stdin.fileno(), line.encode())
            except OSError:
                self._stop.set()
                return None
            return self.seq

    def stop(self):
        self._stop.set()

    def _read(self, stream):
        for raw in stream:
            if raw.startswith(b"APS_AB_JSON "):
                try:
                    self.events.put(json.loads(raw.split(b" ", 1)[1]))
                except ValueError:
                    self.events.put(dict(event="error", message="播放进程返回无效 JSON"))

    def _run(self, args):
        try:
            with reserve_domain() as domain:
                env = ros_environment(domain)
                rviz = shutil.which("rviz2", path=env["PATH"])
                if not rviz:
                    raise FileNotFoundError("未找到 rviz2，请安装 ROS 2 Humble RViz")
                if not self._stop.is_set():
                    self._supervise(args, [rviz, "-d", str(RVIZ / "aps_offline_ab.rviz")], env)
        except Exception as exc:
            self.events.put(dict(event="error", message=str(exc)))

    def _supervise(self, args, viewer, env):
        procs = []
        reader = None
        try:
            player = subprocess.Popen(args, start_new_session=True, env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            procs.append(player)
            os.set_blocking(player.stdin.fileno(), False)
            with self._lock:
                self._player = player
            reader = threading.Thread(target=self._read, args=(player.stdout,))
            reader.start()
            procs.append(subprocess.Popen(viewer, env=env, start_new_session=True,
                                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL))
            while not self._stop.wait(0.04):
                for name, proc in zip(("播放进程", "RViz"), procs):
                    if proc.poll() is not None:
                        self.events.put(dict(event="exit", message=f"{name} 已退出（{proc.returncode}）"))
                        return
        finally:
            if procs:
                self.send("quit")
                with self._lock:
                    self._player = None
                player.stdin.close()
                try:
                    player.wait(timeout=1.2)
                except subprocess.TimeoutExpired:
                    pass
                _terminate(procs)
                if reader:
                    reader.join()
                player.stdout.close()
