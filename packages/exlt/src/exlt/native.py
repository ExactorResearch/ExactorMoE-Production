"""Optional native C99 accelerator loader for EXLT v2 (with graceful NumPy fallback)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_C_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or tempfile.gettempdir()
    d = Path(base) / "exlt_v2_native"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _compile_kernel(c_src: Path) -> Path | None:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    src_hash = hashlib.sha256(c_src.read_bytes()).hexdigest()[:12]
    so_path = _cache_dir() / f"libexlt_kernel_{src_hash}.so"
    if so_path.exists():
        return so_path

    tmp_so = so_path.with_suffix(".tmp.so")
    cmd = [cc, "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(tmp_so), "-lm"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        os.replace(tmp_so, so_path)
        return so_path
    except Exception:
        # Retry without -march=native for cross-arch / restricted toolchains
        try:
            cmd_safe = [cc, "-O3", "-shared", "-fPIC", str(c_src), "-o", str(tmp_so), "-lm"]
            subprocess.run(cmd_safe, check=True, capture_output=True, timeout=30)
            os.replace(tmp_so, so_path)
            return so_path
        except Exception:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            return None


def get_native_lib() -> ctypes.CDLL | None:
    """Return loaded native C99 kernel library, compiling once if needed."""
    global _C_LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _C_LIB
    _TRIED_LOAD = True

    if os.environ.get("EXLT_DISABLE_NATIVE", "0") == "1":
        return None

    c_src = Path(__file__).resolve().parent / "_kernel.c"
    if not c_src.exists():
        return None

    so_path = _compile_kernel(c_src)
    if so_path is None:
        return None

    try:
        lib = ctypes.CDLL(str(so_path))
        lib.exlt_eval_single.argtypes = [
            ctypes.c_void_p,  # weights_q
            ctypes.c_void_p,  # bias
            ctypes.c_float,   # scale
            ctypes.c_int32,   # n_inputs
            ctypes.c_int32,   # n_outputs
            ctypes.c_void_p,  # active_idx
            ctypes.c_int32,   # n_active
            ctypes.c_float,   # min_conf
            ctypes.c_void_p,  # out_probs
        ]
        lib.exlt_eval_single.restype = ctypes.c_int32

        lib.exlt_eval_batch.argtypes = [
            ctypes.c_void_p,  # weights_q
            ctypes.c_void_p,  # bias
            ctypes.c_float,   # scale
            ctypes.c_int32,   # n_inputs
            ctypes.c_int32,   # n_outputs
            ctypes.c_void_p,  # active_flat
            ctypes.c_int32,   # n_steps
            ctypes.c_int32,   # k_active
            ctypes.c_float,   # min_conf
            ctypes.c_void_p,  # out_probs_flat
        ]
        lib.exlt_eval_batch.restype = ctypes.c_int64
        _C_LIB = lib
    except Exception:
        _C_LIB = None

    return _C_LIB


def native_available() -> bool:
    """Return True if the C99 int8/int16 SIMD kernel is compiled and loaded."""
    return get_native_lib() is not None


def eval_single_native(
    weights_q: np.ndarray,
    bias: np.ndarray,
    scale: float,
    active_idx: np.ndarray,
    min_conf: float,
) -> tuple[np.ndarray, int]:
    """Run single-step native C99 evaluation."""
    lib = get_native_lib()
    if lib is None:
        raise RuntimeError("Native EXLT C99 kernel is not available")
    w = np.ascontiguousarray(weights_q, dtype=np.int8)
    b = np.ascontiguousarray(bias, dtype=np.float32)
    idx = np.ascontiguousarray(active_idx, dtype=np.int32)
    n_inputs, n_outputs = w.shape
    out = np.empty(n_outputs, dtype=np.float32)
    n_skipped = int(lib.exlt_eval_single(
        w.ctypes.data, b.ctypes.data, ctypes.c_float(scale),
        int(n_inputs), int(n_outputs),
        idx.ctypes.data, int(len(idx)),
        ctypes.c_float(min_conf), out.ctypes.data,
    ))
    return out, n_skipped


def eval_batch_native(
    weights_q: np.ndarray,
    bias: np.ndarray,
    scale: float,
    active_flat: np.ndarray,
    min_conf: float,
) -> tuple[np.ndarray, int]:
    """Run batched native C99 evaluation over (n_steps, k_active) index rows."""
    lib = get_native_lib()
    if lib is None:
        raise RuntimeError("Native EXLT C99 kernel is not available")
    w = np.ascontiguousarray(weights_q, dtype=np.int8)
    b = np.ascontiguousarray(bias, dtype=np.float32)
    idx = np.ascontiguousarray(active_flat, dtype=np.int32)
    if idx.ndim != 2:
        raise ValueError(f"active_flat must be 2D (n_steps, k_active), got {idx.shape}")
    n_inputs, n_outputs = w.shape
    n_steps, k_active = idx.shape
    out = np.empty((n_steps, n_outputs), dtype=np.float32)
    total_skipped = int(lib.exlt_eval_batch(
        w.ctypes.data, b.ctypes.data, ctypes.c_float(scale),
        int(n_inputs), int(n_outputs),
        idx.ctypes.data, int(n_steps), int(k_active),
        ctypes.c_float(min_conf), out.ctypes.data,
    ))
    return out, total_skipped
