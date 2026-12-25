#!/usr/bin/env python3
"""Extract top-k-set certainty islands for one or all MoE layers.

A set-island is a pure cube where the router's ENTIRE top-k decision is
invariant: every observed token inside the cube has the same sorted
expert set. When such an island fires it certifies the complete routing
decision, unlike per-expert islands which only vote for one expert.

Reads the same captures as build_islands.py and writes:

    work/islands_set_L{L}.npz        meta json (heldout metrics, sets)
    work/islands_set_L{L}_cubes.npz  per-set cube arrays (s{i} keys)

Usage:
    python scripts/build_set_islands.py --work work \
        --meta-gguf models/olmoe-distilled-v2.gguf \
        --layers 0 --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.islands import (  # noqa: E402
    ISLAND_WEIGHT,
    binarize_layer,
    decode_set_key,
    encode_topk_sets,
    eval_set_islands_heldout,
    extract_expert_islands,
    filter_sets_by_heldout,
    load_layer_inputs,
)


def _read_exactor_tensors(gguf_path: str, layer: int):
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    dims = thr = meta = None
    for t in reader.tensors:
        if t.name == f"blk.{layer}.exactor.dims":
            dims = np.asarray(t.data, dtype=np.int64)
        elif t.name == f"blk.{layer}.exactor.thresholds":
            thr = np.asarray(t.data, dtype=np.float32)
        elif t.name == f"blk.{layer}.exactor.meta":
            meta = json.loads(bytes(t.data.tobytes()).decode("utf-8"))
    if dims is None or thr is None or meta is None:
        raise RuntimeError(f"missing exactor tensors for layer {layer}")
    return dims, thr, meta


def _sets_worker(args):
    """Extract set-islands for a chunk of set keys (one task per chunk)."""
    z_lo, z_hi, set_keys, train_mask, keys_chunk, n_bits, kw = args
    out = {}
    for sk in keys_chunk:
        y = set_keys == sk
        isls, stats = extract_expert_islands(
            z_lo, z_hi, y, n_bits, train_mask, **kw
        )
        out[int(sk)] = (isls, stats)
    return out


def process_layer(
    layer: int,
    work_dir: str,
    meta_gguf: str,
    hidden_dim: int = 2048,
    n_bits: int = 64,
    min_set_support: int = 64,
    max_sets: int = 384,
    max_islands: int = 8,
    min_token_support: int = 16,
    max_seeds: int = 1024,
    chunk_size: int = 8,
    workers: int = 1,
    min_precision: float = 0.9,
    min_heldout_cov: int = 8,
) -> dict:
    t0 = time.time()
    dims, thr, meta = _read_exactor_tensors(meta_gguf, layer)

    H, ids, _probs = load_layer_inputs(work_dir, layer, hidden_dim)
    n = H.shape[0]
    set_keys = encode_topk_sets(ids)
    z_lo, z_hi = binarize_layer(H, dims, thr)
    del H

    train_mask = (np.arange(n) % 5) != 0
    held_mask = ~train_mask

    # per-set support on train rows only
    tr_keys = set_keys[train_mask]
    uniq, counts = np.unique(tr_keys, return_counts=True)
    order = np.argsort(-counts)
    cand = uniq[order]
    cand_counts = counts[order]
    sel_mask = cand_counts >= min_set_support
    selected = cand[sel_mask][:max_sets]
    print(
        f"L{layer}: {len(uniq)} unique sets, "
        f"{int(sel_mask.sum())} with train_support>={min_set_support}, "
        f"processing {len(selected)}",
        flush=True,
    )

    kw = dict(
        max_islands=max_islands,
        min_token_support=min_token_support,
        max_seeds=max_seeds,
    )
    chunks = [selected[i:i + chunk_size] for i in range(0, len(selected), chunk_size)]
    tasks = [
        (z_lo, z_hi, set_keys, train_mask, ch, n_bits, kw) for ch in chunks
    ]

    islands_by_set: dict[int, list] = {}
    per_set_stats: dict[int, dict] = {}

    def _merge(part):
        for sk, (isls, stats) in part.items():
            if isls:
                islands_by_set[sk] = isls
            per_set_stats[sk] = stats

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_sets_worker, tasks):
                _merge(part)
    else:
        for t in tasks:
            _merge(_sets_worker(t))

    # validation filter: drop set-islands that are not pure on held-out
    islands_by_set, set_report = filter_sets_by_heldout(
        z_lo, z_hi, set_keys, islands_by_set, held_mask,
        min_precision=min_precision, min_coverage=min_heldout_cov,
    )
    n_dropped = sum(1 for v in set_report.values() if v["coverage"] > 0) - len(islands_by_set)
    print(
        f"L{layer}: kept {len(islands_by_set)} sets, "
        f"dropped {n_dropped} below prec>={min_precision}",
        flush=True,
    )

    heldout = eval_set_islands_heldout(
        z_lo, z_hi, set_keys, islands_by_set, held_mask
    )

    # serialize: sets array (n_sets,8) int64 + cubes npz keyed s{i}
    set_list = sorted(islands_by_set.keys())
    sets_arr = np.array(
        [decode_set_key(int(k)) for k in set_list], dtype=np.int64
    ) if set_list else np.zeros((0, 8), dtype=np.int64)

    cubes = {}
    for i, k in enumerate(set_list):
        arr = np.array(
            [[isl.care_lo, isl.care_hi, isl.val_lo, isl.val_hi,
              isl.support, isl.token_support] for isl in islands_by_set[k]],
            dtype=np.uint64,
        )
        cubes[f"s{i}"] = arr

    meta_out = {
        "layer": layer,
        "n_bits": n_bits,
        "island_weight": ISLAND_WEIGHT,
        "min_set_support": min_set_support,
        "max_sets": max_sets,
        "n_candidate_sets": int(len(selected)),
        "n_sets_with_islands": len(set_list),
        "heldout": heldout,
        "per_set": {str(k): per_set_stats.get(k, {}) for k in selected.tolist()},
        "set_report": {str(k): v for k, v in set_report.items()},
        "set_keys": [str(int(k)) for k in set_list],
    }
    np.savez_compressed(
        os.path.join(work_dir, f"islands_set_L{layer}.npz"),
        meta=json.dumps(meta_out),
        sets=sets_arr,
    )
    with open(os.path.join(work_dir, f"islands_set_L{layer}.json"), "w") as f:
        json.dump(meta_out, f, indent=2)
    np.savez_compressed(
        os.path.join(work_dir, f"islands_set_L{layer}_cubes.npz"),
        **cubes,
    )

    h = heldout
    print(
        f"layer {layer}: {len(set_list)} sets with islands, "
        f"heldout exact={h['token_exact']:.3f} "
        f"any={h['token_any_island']:.3f} "
        f"amb={h['token_ambiguous']:.3f} "
        f"wrong={h['token_wrong']:.3f} "
        f"prec_decided={h['precision_on_decided']:.3f} "
        f"({time.time()-t0:.0f}s)",
        flush=True,
    )
    return meta_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--meta-gguf", required=True)
    ap.add_argument("--layers", default="", help="comma list (default: all)")
    ap.add_argument("--hidden-dim", type=int, default=2048)
    ap.add_argument("--n-bits", type=int, default=64, choices=[64, 128])
    ap.add_argument("--min-set-support", type=int, default=64)
    ap.add_argument("--max-sets", type=int, default=384)
    ap.add_argument("--max-islands", type=int, default=8)
    ap.add_argument("--min-token-support", type=int, default=16)
    ap.add_argument("--max-seeds", type=int, default=1024)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--min-precision", type=float, default=0.9,
                    help="held-out precision required to emit a set-island")
    ap.add_argument("--min-heldout-cov", type=int, default=8,
                    help="min held-out rows covered to emit a set-island")
    args = ap.parse_args()

    cap = sorted(
        int(f.split("_")[1][1:])
        for f in os.listdir(args.work)
        if f.startswith("cap_L") and f.endswith("_hidden.f32")
    )
    layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else cap

    for L in layers:
        process_layer(
            L, args.work, args.meta_gguf,
            hidden_dim=args.hidden_dim, n_bits=args.n_bits,
            min_set_support=args.min_set_support, max_sets=args.max_sets,
            max_islands=args.max_islands,
            min_token_support=args.min_token_support,
            max_seeds=args.max_seeds, chunk_size=args.chunk_size,
            workers=args.workers,
            min_precision=args.min_precision,
            min_heldout_cov=args.min_heldout_cov,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
