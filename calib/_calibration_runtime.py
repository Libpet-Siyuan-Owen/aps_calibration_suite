"""Shared startup, progress, cancellation and output-directory handling."""
from contextlib import contextmanager
from ntpath import splitdrive
import os
from pathlib import Path
import sys


_REPO_ROOT = Path(__file__).resolve().parents[1]
_ROS_ROOT = Path("/opt/ros/humble")
_DEP_REFS = ("excalibur-main", "motion3d-0.1.1", "minimal", "extra", "extra2", "builddeps")


def _ros_prefixes(repo):
    overlay = os.environ.get("APS_ROS_OVERLAY")
    install = Path(overlay).expanduser().resolve() if overlay else repo.parent.parent / "install"
    if install.is_file():
        install = install.parent  # Also accept the legacy local_setup.bash setting.
    if install.is_dir():
        yield install
        yield from sorted(path for path in install.iterdir() if path.is_dir())
    yield _ROS_ROOT


def bootstrap_runtime_paths(repo_root=None) -> list[str]:
    """Append available project and ROS Python paths in discovery order."""
    repo = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
    configured = os.environ.get("APS_PYTHON_DEPS")
    deps = [Path(configured).expanduser()] if configured else []
    deps.extend((repo / ".deps", repo.parent / "Base2Sensorkit_cal" / ".deps"))
    candidates = [repo]
    for root in deps:
        candidates.append(root)
        candidates.extend(root / "refs" / ref for ref in _DEP_REFS)
    for prefix in _ros_prefixes(repo):
        for lib in ("local/lib", "lib"):
            for packages in ("dist-packages", "site-packages"):
                candidates.extend(sorted((prefix / lib).glob(f"python3.*/{packages}")))

    existing = {Path(path).resolve() for path in sys.path if isinstance(path, str)}
    added = []
    for path in candidates:
        if path.is_dir() and (resolved := path.resolve()) not in existing:
            added.append(str(resolved))
            existing.add(resolved)
    sys.path.extend(added)
    return added


def ensure_ros_library_path():
    """Restart a Linux entry point if ROS library paths were missing at process start."""
    if sys.platform != "linux":
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    paths = current.split(os.pathsep) if current else []
    existing = {Path(path).resolve() for path in paths}
    added = []
    for prefix in _ros_prefixes(_REPO_ROOT):
        lib = (prefix / "lib").resolve()
        if lib.is_dir() and lib not in existing:
            added.append(str(lib))
            existing.add(lib)
    if added:
        env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join([*paths, *added]))
        # The dynamic linker reads this variable at process start.
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


class CalibrationCancelled(RuntimeError):
    """A cooperative cancellation request stopped calibration."""


class ReadOnlySourceError(ValueError):
    """The requested output resolves inside a read-only source tree."""


def default_workers():
    return min(8, max(1, os.cpu_count() or 1))


def check_cancel(cancel_check):
    if cancel_check is not None and cancel_check():
        raise CalibrationCancelled("Calibration cancelled")


def checkpoint(progress_cb, cancel_check, stage, progress, message):
    check_cancel(cancel_check)
    if progress_cb is not None:
        progress_cb(stage, progress, message)
    check_cancel(cancel_check)


def writable_output(path):
    path = Path(path).resolve()
    tools = Path(__file__).resolve().parents[2]
    for name in ("Base2Sensorkit_cal", "lidar_cube_viewer_V05"):
        if path.is_relative_to((tools / name).resolve()):
            raise ReadOnlySourceError(f"Calibration output is inside a read-only source: {path}")
    return path


def _validate_artifact_name(name):
    if (not name or name in (".", "..") or any(char in name for char in "/\\\0")
            or splitdrive(name)[0]):
        raise ValueError("artifacts_name must be a single directory name")


def artifact_root(bag, name):
    _validate_artifact_name(name)
    return writable_output(bag / name)


def resolve_artifact_root(bag, name, *, output_dir=None):
    """Use <bag>/<name> when writable, or redirect under output_dir for read-only source bags."""
    _validate_artifact_name(name)
    try:
        return writable_output(Path(bag) / name)
    except ReadOnlySourceError:
        if output_dir is None:
            raise
        output = Path(output_dir).resolve()
        redirected = writable_output(output / name)
        if redirected == output or not redirected.is_relative_to(output):
            raise ValueError(f"Calibration artifacts must resolve under output_dir: {redirected}")
        return redirected


@contextmanager
def output_lock(path, *, name=None):
    """Serialize publication in the same output directory on WSL."""
    path.mkdir(parents=True, exist_ok=True)
    if os.name != "posix":
        yield
        return
    import fcntl

    if name is None:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    else:
        fd = os.open(path / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
