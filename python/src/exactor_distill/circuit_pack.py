"""Module 2: Circuit-based physical disk defragmentation (EXCP v1 format).

Uses co-activation statistics + EXACTOR certainty-island rules to compute a
per-layer physical expert permutation that places experts traveling together
in the same reasoning circuit adjacent on disk, and packs each expert's
three matrices (gate, up, down) contiguously into a 4KB-aligned sidecar
`.excp` file.

This turns 3*k random GGUF seeks across distant tensors into contiguous
sequential reads on SSD/HDD.

EXCP v1 binary layout (little-endian):
    Header (64 bytes):
        magic         4s   "EXCP"
        version       u32  = 1
        n_layers      u32
        n_experts     u32
        table_offset  u64  (64)
        data_offset   u64  (4KB-aligned)
        reserved      32x

    Entry table: n_layers * n_experts records of 24 bytes each, indexed by
    [layer * n_experts + orig_expert_id]:
        offset        u64  byte offset in .excp file
        gate_bytes    u32
        up_bytes      u32
        down_bytes    u32
        total_bytes   u32  (gate + up + down, padded up to 4096 alignment)
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import numpy as np

from .rules_format import unpack_rules_blob

EXCP_MAGIC = b"EXCP"
EXCP_VERSION = 1
EXCP_HEADER = struct.Struct("<4sIIIQQ32x")  # 64 bytes
EXCP_ENTRY = struct.Struct("<QIIII")       # 24 bytes
PAGE_ALIGN = 4096


def _align_up(val: int, align: int = PAGE_ALIGN) -> int:
    return ((val + align - 1) // align) * align


def build_coactivation_matrix(
    topk_ids: np.ndarray,
    n_experts: int,
    exdr_path: str | None = None,
    island_boost: float = 10.0,
) -> np.ndarray:
    """Build symmetric (n_experts, n_experts) affinity matrix for one layer.

    Combines empirical intra-layer co-occurrence from `topk_ids` with optional
    cross-layer/circuit island affinity from `exdr_path` (boosting pairs of
    experts referenced by the same island or target).
    """
    aff = np.zeros((n_experts, n_experts), dtype=np.float64)
    if len(topk_ids) > 0:
        ids = np.asarray(topk_ids, dtype=np.int64)
        n, k = ids.shape
        # Vectorized co-occurrence accumulation
        onehot = np.zeros((n, n_experts), dtype=np.float32)
        rows = np.arange(n)[:, None]
        valid = (ids >= 0) & (ids < n_experts)
        for j in range(k):
            m = valid[:, j]
            onehot[np.where(m)[0], ids[m, j]] = 1.0
        aff += (onehot.T @ onehot).astype(np.float64)

    if exdr_path and os.path.exists(exdr_path):
        with open(exdr_path, "rb") as f:
            blob = f.read()
        _, _, rules = unpack_rules_blob(blob)
        for r in rules:
            # Experts appearing together in a rule's positive condition mask
            pos_e = []
            for bit in range(min(64, n_experts)):
                if (r.pos_lo >> bit) & 1:
                    pos_e.append(bit)
            for bit in range(64, min(128, n_experts)):
                if (r.pos_hi >> (bit - 64)) & 1:
                    pos_e.append(bit)
            w = island_boost * max(float(r.weight), 0.1)
            for i in range(len(pos_e)):
                for j in range(i + 1, len(pos_e)):
                    a, b = pos_e[i], pos_e[j]
                    aff[a, b] += w
                    aff[b, a] += w

    np.fill_diagonal(aff, 0.0)
    return aff


def compute_circuit_permutation(
    aff: np.ndarray,
    usage: np.ndarray | None = None,
) -> list[int]:
    """Greedy nearest-neighbor circuit ordering maximizing adjacent affinity.

    Starts from the highest-affinity (or most-used) expert and greedily
    appends the unvisited expert with highest affinity to the current tail
    (with a small window lookback of 2 for smoother local clusters).
    """
    n = aff.shape[0]
    if n == 0:
        return []
    degree = aff.sum(axis=1)
    if usage is not None:
        start = int(np.argmax(degree + 1e-3 * usage))
    else:
        start = int(np.argmax(degree))

    visited = np.zeros(n, dtype=bool)
    order = [start]
    visited[start] = True

    while len(order) < n:
        cur = order[-1]
        scores = aff[cur].copy()
        if len(order) >= 2:
            scores += 0.35 * aff[order[-2]]
        scores[visited] = -1.0
        nxt = int(np.argmax(scores))
        if scores[nxt] <= 0.0:
            # Disconnected component: pick remaining node with highest degree
            rem = np.where(~visited)[0]
            nxt = int(rem[np.argmax(degree[rem])])
        order.append(nxt)
        visited[nxt] = True
    return order


def measure_locality_gain(
    topk_ids: np.ndarray,
    perm: list[int],
    window: int = 2,
) -> dict:
    """Measure physical index distance between co-activated experts before/after.

    `adjacent_frac` = fraction of active pairs within `window` slots on disk.
    """
    n_experts = len(perm)
    pos_of = np.empty(n_experts, dtype=np.int64)
    for disk_slot, orig_e in enumerate(perm):
        pos_of[orig_e] = disk_slot

    ids = np.asarray(topk_ids, dtype=np.int64)
    # Sample up to 4096 rows for fast exact statistics
    if len(ids) > 4096:
        ids = ids[:4096]

    orig_dists = []
    perm_dists = []
    orig_adj = perm_adj = total_pairs = 0

    for row in ids:
        valid = [int(e) for e in row if 0 <= e < n_experts]
        valid.sort()
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                a, b = valid[i], valid[j]
                d_orig = abs(a - b)
                d_perm = abs(int(pos_of[a]) - int(pos_of[b]))
                orig_dists.append(d_orig)
                perm_dists.append(d_perm)
                if d_orig <= window:
                    orig_adj += 1
                if d_perm <= window:
                    perm_adj += 1
                total_pairs += 1

    return {
        "mean_dist_orig": float(np.mean(orig_dists)) if orig_dists else 0.0,
        "mean_dist_circuit": float(np.mean(perm_dists)) if perm_dists else 0.0,
        "adj_frac_orig": orig_adj / max(total_pairs, 1),
        "adj_frac_circuit": perm_adj / max(total_pairs, 1),
        "total_pairs": total_pairs,
    }


@dataclass
class ExcpPackStats:
    n_layers: int
    n_experts: int
    total_bytes: int
    mean_dist_orig: float
    mean_dist_circuit: float
    adj_frac_orig: float
    adj_frac_circuit: float


def _expert_slice_bytes(tensor_data: np.ndarray, n_experts: int, e: int) -> bytes:
    """Extract raw bytes for expert `e` along the expert axis == n_experts."""
    shape = tensor_data.shape
    if shape[0] == n_experts:
        return np.ascontiguousarray(tensor_data[e]).tobytes()
    if len(shape) >= 3 and shape[2] == n_experts:
        return np.ascontiguousarray(tensor_data[:, :, e]).tobytes()
    if len(shape) >= 2 and shape[1] == n_experts:
        return np.ascontiguousarray(tensor_data[:, e]).tobytes()
    raise ValueError(f"cannot locate expert axis ({n_experts}) in shape {shape}")


def pack_gguf_circuits(
    gguf_path: str,
    work_dir: str,
    out_excp_path: str,
    sidecar_dir: str | None = None,
    top_k: int = 8,
    max_layers: int = 0,
) -> ExcpPackStats:
    """Stream GGUF expert tensors into a circuit-ordered 4KB-aligned .excp file."""
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    tensors = {t.name: t for t in reader.tensors}

    # Detect layers and expert count from blk.0.ffn_gate_exps.weight
    g0 = tensors["blk.0.ffn_gate_exps.weight"]
    n_experts = int(g0.data.shape[0])
    layer_ids = sorted(
        int(name.split(".")[1])
        for name in tensors
        if name.endswith(".ffn_gate_exps.weight")
    )
    if max_layers > 0:
        layer_ids = layer_ids[:max_layers]
    n_layers = len(layer_ids)

    # 1. Compute circuit permutation per layer
    perms: dict[int, list[int]] = {}
    loc_stats: list[dict] = []
    for L in layer_ids:
        ipath = os.path.join(work_dir, f"cap_L{L}_topk_ids.raw")
        if os.path.exists(ipath):
            raw = np.fromfile(ipath, dtype=np.int8)
            n_tok = len(raw) // top_k
            topk_ids = raw[: n_tok * top_k].reshape(n_tok, top_k).astype(np.int64)
        else:
            topk_ids = np.zeros((0, top_k), dtype=np.int64)

        exdr_p = os.path.join(sidecar_dir, f"L{L}.exdr") if sidecar_dir else None
        aff = build_coactivation_matrix(topk_ids, n_experts, exdr_path=exdr_p)
        perm = compute_circuit_permutation(aff)
        perms[L] = perm
        if len(topk_ids) > 0:
            loc_stats.append(measure_locality_gain(topk_ids, perm))

    # 2. Write EXCP file: header + placeholder entry table + aligned expert blocks
    table_offset = EXCP_HEADER.size
    table_bytes = n_layers * n_experts * EXCP_ENTRY.size
    data_offset = _align_up(table_offset + table_bytes, PAGE_ALIGN)

    entries: list[tuple[int, int, int, int, int]] = [
        (0, 0, 0, 0, 0) for _ in range(n_layers * n_experts)
    ]

    os.makedirs(os.path.dirname(out_excp_path) or ".", exist_ok=True)
    with open(out_excp_path, "wb") as f:
        f.write(b"\x00" * data_offset)
        cur_off = data_offset

        for L in layer_ids:
            t_gate = tensors[f"blk.{L}.ffn_gate_exps.weight"].data
            t_up = tensors[f"blk.{L}.ffn_up_exps.weight"].data
            t_down = tensors[f"blk.{L}.ffn_down_exps.weight"].data

            for orig_e in perms[L]:
                bg = _expert_slice_bytes(t_gate, n_experts, orig_e)
                bu = _expert_slice_bytes(t_up, n_experts, orig_e)
                bd = _expert_slice_bytes(t_down, n_experts, orig_e)
                payload_len = len(bg) + len(bu) + len(bd)
                aligned_len = _align_up(payload_len, PAGE_ALIGN)
                pad = aligned_len - payload_len

                f.write(bg)
                f.write(bu)
                f.write(bd)
                if pad > 0:
                    f.write(b"\x00" * pad)

                entries[L * n_experts + orig_e] = (
                    cur_off, len(bg), len(bu), len(bd), aligned_len
                )
                cur_off += aligned_len

        # Seek back to write header and entry table
        f.seek(0)
        f.write(EXCP_HEADER.pack(EXCP_MAGIC, EXCP_VERSION, n_layers, n_experts, table_offset, data_offset))
        for off, gb, ub, db, tb in entries:
            f.write(EXCP_ENTRY.pack(off, gb, ub, db, tb))

    total_bytes = os.path.getsize(out_excp_path)
    return ExcpPackStats(
        n_layers=n_layers,
        n_experts=n_experts,
        total_bytes=total_bytes,
        mean_dist_orig=float(np.mean([s["mean_dist_orig"] for s in loc_stats])) if loc_stats else 0.0,
        mean_dist_circuit=float(np.mean([s["mean_dist_circuit"] for s in loc_stats])) if loc_stats else 0.0,
        adj_frac_orig=float(np.mean([s["adj_frac_orig"] for s in loc_stats])) if loc_stats else 0.0,
        adj_frac_circuit=float(np.mean([s["adj_frac_circuit"] for s in loc_stats])) if loc_stats else 0.0,
    )


__all__ = [
    "EXCP_ENTRY",
    "EXCP_HEADER",
    "EXCP_MAGIC",
    "EXCP_VERSION",
    "ExcpPackStats",
    "build_coactivation_matrix",
    "compute_circuit_permutation",
    "measure_locality_gain",
    "pack_gguf_circuits",
]
