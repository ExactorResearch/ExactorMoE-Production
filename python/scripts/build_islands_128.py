#!/usr/bin/env python3
"""128-bit certainty-island extraction.

Same as build_islands.py but refits the activation binarizer at 128 bits
per layer (mutual information vs top-1 expert, same criterion as the
original distiller) and grows cubes in B^128.

Outputs per layer:
    work/islands128_L{L}_cubes.npz   cube arrays per original expert id
    work/islands128_L{L}.npz         meta json (heldout metrics, remap)
    work/binary128_L{L}.npz          selected_dims + thresholds for GGUF

Usage:
    python scripts/build_islands_128.py --work work \
        --meta-gguf models/olmoe-distilled-v2.gguf --workers 6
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

from exactor_distill.binarizer import ActivationBinarizer  # noqa: E402
from exactor_distill.islands import (  # noqa: E402
    ISLAND_WEIGHT,
    _bits_to_u64,
    eval_islands_heldout,
    extract_expert_islands,
    load_layer_inputs,
)
from build_islands import _read_exactor_tensors, _worker  # noqa: E402

N_BITS = 128


def process_layer(
    layer: int,
    work_dir: str,
    meta_gguf: str,
    hidden_dim: int = 2048,
    max_islands: int = 48,
    min_token_support: int = 16,
    max_seeds: int = 1024,
    workers: int = 6,
) -> dict:
    t0 = time.time()
    dims64, thr64, meta = _read_exactor_tensors(meta_gguf, layer)
    remap = {int(k): int(v) for k, v in meta["expert_remap"].items()}
    surviving = sorted(remap.keys())

    H, ids, probs = load_layer_inputs(work_dir, layer, hidden_dim)
    n = H.shape[0]

    # refit binarizer at 128 bits against top-1 expert (same as distiller)
    b = ActivationBinarizer(n_bits=N_BITS)
    b.fit(H, ids[:, 0])
    dims = np.asarray(b.selected_dims, dtype=np.int64)
    thr = np.asarray(b.thresholds, dtype=np.float32)
    np.savez_compressed(
        os.path.join(work_dir, f"binary128_L{layer}.npz"),
        selected_dims=dims.astype(np.int32), thresholds=thr,
    )
    print(f"  L{layer}: binarizer fit done ({time.time()-t0:.0f}s)", flush=True)

    bits = (H[:, dims] >= thr).astype(np.uint8)
    z_lo, z_hi = _bits_to_u64(bits)
    del H, bits

    train_mask = (np.arange(n) % 5) != 0
    held_mask = ~train_mask

    kw = dict(max_islands=max_islands, min_token_support=min_token_support,
              max_seeds=max_seeds)
    tasks = []
    for e in surviving:
        y = (ids == e).any(axis=1)
        tasks.append((e, z_lo, z_hi, y, N_BITS, train_mask, kw))

    islands_by_expert: dict[int, list] = {}
    per_expert_stats: dict[int, dict] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for e, isls, stats in ex.map(_worker, tasks):
                islands_by_expert[e] = isls
                per_expert_stats[e] = stats
                print(
                    f"  L{layer} e{e}: {stats['islands']} islands "
                    f"cov={stats['uniq_coverage']:.2f} pos={stats['n_pos_tokens']}",
                    flush=True,
                )
    else:
        for t in tasks:
            e, isls, stats = _worker(t)
            islands_by_expert[e] = isls
            per_expert_stats[e] = stats

    heldout = eval_islands_heldout(z_lo, z_hi, ids, islands_by_expert, held_mask)

    cubes = {
        f"e{e}": np.array(
            [[i.care_lo, i.care_hi, i.val_lo, i.val_hi, i.support, i.token_support]
             for i in isls],
            dtype=np.uint64,
        )
        for e, isls in islands_by_expert.items() if isls
    }
    np.savez_compressed(
        os.path.join(work_dir, f"islands128_L{layer}_cubes.npz"), **cubes
    )
    meta_out = {
        "layer": layer,
        "n_bits": N_BITS,
        "expert_remap": {str(k): v for k, v in remap.items()},
        "island_weight": ISLAND_WEIGHT,
        "heldout": heldout,
        "per_expert": {str(k): v for k, v in per_expert_stats.items()},
    }
    np.savez_compressed(
        os.path.join(work_dir, f"islands128_L{layer}.npz"),
        meta=json.dumps(meta_out),
    )
    with open(os.path.join(work_dir, f"islands128_L{layer}.npz.json"), "w") as f:
        json.dump(meta_out, f, indent=2)

    print(
        f"layer {layer}: 128-bit islands done, "
        f"heldout pair_cov={heldout['pair_coverage']:.3f} "
        f"prec={heldout['precision_on_fired']:.3f} "
        f"tok_cov={heldout['token_any_island']:.3f} "
        f"({time.time()-t0:.0f}s)",
        flush=True,
    )
    return meta_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--meta-gguf", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--hidden-dim", type=int, default=2048)
    ap.add_argument("--max-islands", type=int, default=48)
    ap.add_argument("--min-token-support", type=int, default=16)
    ap.add_argument("--max-seeds", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=6)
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
            hidden_dim=args.hidden_dim,
            max_islands=args.max_islands,
            min_token_support=args.min_token_support,
            max_seeds=args.max_seeds,
            workers=args.workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
