"""Optional float64 kernel for the 18-neighbour PCA in align_relative_3d."""
import ctypes
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory

import numpy as np


def numpy_covariance(p, ids):
    near = p[ids]
    centered = near - near.mean(axis=1)[:, None, :]
    return centered.transpose(0, 2, 1) @ centered / near.shape[1]


def _load():
    source = Path(__file__).with_suffix(".c")
    code = source.read_bytes()
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    cache = (Path(root) / "aps_calibration_suite").resolve()
    if not Path(root).is_absolute() or cache.is_relative_to(source.resolve().parents[1]):
        return None
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = cache / f"cov18-{sysconfig.get_platform()}-{sha256(code).hexdigest()}.so"
    if not library.exists():
        cc = shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            return None
        # Concurrent first users compile privately and only publish complete files.
        with TemporaryDirectory(dir=cache) as temp:
            built = Path(temp) / library.name
            subprocess.run([cc, "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                            "-x", "c", "-", "-o", built], input=code, check=True,
                           cwd=temp, stderr=subprocess.DEVNULL, timeout=30)
            built.replace(library)
    kernel = ctypes.CDLL(str(library)).covariance18
    kernel.argtypes = [np.ctypeslib.ndpointer(dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
                       for dtype in (np.float64, np.intp)] + [ctypes.c_size_t, ctypes.c_void_p]
    kernel.restype = None

    def calculate(p, ids):
        # Only contiguous voxel centers and indices from their own 18-NN query.
        if (p.shape[1:] != (3,) or ids.shape[1:] != (18,) or
                ids.min(initial=0) < 0 or ids.max(initial=-1) >= len(p)):
            return numpy_covariance(p, ids)
        out = np.empty((len(ids), 3, 3))
        kernel(p, ids, len(ids), out.ctypes.data)
        return out

    # BLAS implementations can use a different reduction order or FMA.
    rng = np.random.default_rng(94)
    points = rng.normal(size=(64, 3))
    ids = rng.integers(len(points), size=(32, 18), dtype=np.intp)
    if calculate(points, ids).tobytes() == numpy_covariance(points, ids).tobytes():
        return calculate
    return None


@lru_cache(maxsize=1)
def _kernel():
    try:
        return _load()
    except (OSError, subprocess.SubprocessError, AttributeError, RuntimeError, ValueError):
        return None


def covariance_function():
    if os.environ.get("APS_DISABLE_COVARIANCE_KERNEL") == "1":
        return numpy_covariance
    return _kernel() or numpy_covariance
