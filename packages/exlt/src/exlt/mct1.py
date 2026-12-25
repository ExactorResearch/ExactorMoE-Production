"""MCT1 trace parser, raw capture loader, and multi-layer EXLT v2 trainer."""

from __future__ import annotations

import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .core import fit_logistic, pack_exlt, to_multihot


def parse_mct1(path: str | os.PathLike) -> tuple[int, int, int, dict[int, np.ndarray]]:
    """Parse llama.cpp LLAMA_MOE_CACHE_TRACE (MCT1) into per-layer (N, top_k) int32 arrays."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError(f"Invalid MCT1 header in {path}")

    off = 4
    n_layer, n_expert_used, n_group = struct.unpack_from("<III", data, off)
    off += 12

    n_expert_by_layer: dict[int, int] = {}
    for _ in range(n_group):
        _dev, n_expert, g_layers = struct.unpack_from("<III", data, off)
        off += 12
        layers = struct.unpack_from(f"<{g_layers}I", data, off)
        off += 4 * g_layers
        for il in layers:
            n_expert_by_layer[il] = n_expert
        off += 16 + 24
        (n_tensors,) = struct.unpack_from("<I", data, off)
        off += 4 + 8 * n_tensors

    n_experts = max(n_expert_by_layer.values()) if n_expert_by_layer else 128

    per_layer_chunks: dict[int, list[np.ndarray]] = {il: [] for il in range(n_layer)}
    end = len(data)
    while off + 12 <= end:
        il, n_used, n_ids = struct.unpack_from("<iii", data, off)
        off += 12
        byte_len = 4 * n_ids
        if off + byte_len > end:
            break
        arr = np.frombuffer(data, dtype=np.int32, count=n_ids, offset=off).copy()
        off += byte_len
        if 0 <= il < n_layer and n_used == n_expert_used and n_ids % n_used == 0:
            per_layer_chunks[il].append(arr.reshape(-1, n_used))

    layer_ids: dict[int, np.ndarray] = {}
    for il, chunks in per_layer_chunks.items():
        if chunks:
            layer_ids[il] = np.vstack(chunks)

    return n_layer, n_experts, n_expert_used, layer_ids


def load_raw_capture_dir(
    raw_dir: str | os.PathLike,
    n_layers: int = 48,
    top_k: int = 8,
) -> dict[int, np.ndarray]:
    """Load cap_L{i}_topk_ids.raw int8 routing dumps into per-layer (N, top_k) int32 arrays."""
    out: dict[int, np.ndarray] = {}
    for il in range(n_layers):
        p = os.path.join(raw_dir, f"cap_L{il}_topk_ids.raw")
        if os.path.exists(p):
            arr = np.fromfile(p, dtype=np.int8)
            n = len(arr) // top_k
            if n > 0:
                out[il] = arr[: n * top_k].reshape(n, top_k).astype(np.int32)
    return out


def _train_layer(task: tuple) -> dict:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    L, ids_l, ids_m1, ids_m2, ids_p1, out_dir, n_experts, lam_base, steps = task
    t0 = time.time()

    n = min(len(ids_l), len(ids_p1))
    if ids_m1 is not None:
        n = min(n, len(ids_m1))
    if ids_m2 is not None:
        n = min(n, len(ids_m2))

    xs = [to_multihot(ids_l[:n], n_experts)]
    if ids_m1 is not None:
        xs.append(to_multihot(ids_m1[:n], n_experts))
    if ids_m2 is not None:
        xs.append(to_multihot(ids_m2[:n], n_experts))
    X = np.hstack(xs)
    Y = to_multihot(ids_p1[:n], n_experts)

    lam = lam_base * (X.shape[1] / 256.0)
    W, b = fit_logistic(X, Y, lam=lam, steps=steps)
    blob = pack_exlt(W, b, n_experts)
    out_path = os.path.join(out_dir, f"L{L}.exlt")
    with open(out_path, "wb") as f:
        f.write(blob)

    return {
        "layer": L,
        "n_tokens": n,
        "n_inputs": int(X.shape[1]),
        "bytes": len(blob),
        "sec": round(time.time() - t0, 2),
    }


def train_from_layer_ids(
    layer_ids: dict[int, np.ndarray],
    n_layers: int,
    n_experts: int,
    out_dir: str | os.PathLike,
    lam: float = 4.0,
    steps: int = 80,
    workers: int = 4,
) -> list[dict]:
    """Train all consecutive L -> L+1 EXLT v2 sidecars from an in-memory layer_ids dict."""
    os.makedirs(out_dir, exist_ok=True)
    tasks = []
    for L in range(n_layers - 1):
        if L not in layer_ids or (L + 1) not in layer_ids:
            continue
        tasks.append((
            L,
            layer_ids[L],
            layer_ids.get(L - 1),
            layer_ids.get(L - 2),
            layer_ids[L + 1],
            str(out_dir),
            n_experts,
            lam,
            steps,
        ))
    if not tasks:
        raise RuntimeError("No consecutive layer pairs found in input trace.")

    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_train_layer, t) for t in tasks]):
            results.append(fut.result())
    results.sort(key=lambda r: r["layer"])
    return results


def train_from_mct1(
    mct1_path: str | os.PathLike,
    out_dir: str | os.PathLike,
    lam: float = 4.0,
    steps: int = 80,
    workers: int = 4,
) -> list[dict]:
    """Train all consecutive L -> L+1 EXLT v2 sidecars from an MCT1 trace."""
    n_layers, n_experts, _top_k, layer_ids = parse_mct1(mct1_path)
    return train_from_layer_ids(
        layer_ids=layer_ids,
        n_layers=n_layers,
        n_experts=n_experts,
        out_dir=out_dir,
        lam=lam,
        steps=steps,
        workers=workers,
    )
