#!/usr/bin/env python3
"""Extract certainty islands for one or all MoE layers.

Reads the streaming captures in --work (hidden memmaps + reconstructed
top-k labels), the binarizer state and expert remap from the distilled
GGUF, grows pure boolean cubes per surviving expert, evaluates them on a
held-out split, and writes:

    work/islands_L{L}.npz    per-expert cube arrays + stats json

Usage:
    python scripts/build_islands.py --work work \
        --meta-gguf models/olmoe-distilled-v2.gguf \
        --layers 0 --max-islands 48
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
    eval_islands_heldout,
    extract_expert_islands,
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


def _worker(args):
    """Top-level for ProcessPoolExecutor pickling."""
    (e, z_lo, z_hi, y, n_bits, train_mask, kw) = args
    isls, stats = extract_expert_islands(
        z_lo, z_hi, y, n_bits, train_mask, **kw
    )
    return e, isls, stats


def process_layer(
    layer: int,
    work_dir: str,
    meta_gguf: str,
    hidden_dim: int = 2048,
    n_bits: int = 64,
    max_islands: int = 48,
    min_token_support: int = 16,
    max_seeds: int = 1024,
    workers: int = 1,
    experts_subset: list[int] | None = None,
) -> dict:
    t0 = time.time()
    dims, thr, meta = _read_exactor_tensors(meta_gguf, layer)
    remap = {int(k): int(v) for k, v in meta["expert_remap"].items()}
    n_new = int(meta["n_experts_new"])
    surviving = sorted(remap.keys())

    H, ids, probs = load_layer_inputs(work_dir, layer, hidden_dim)
    n = H.shape[0]
    z_lo, z_hi = binarize_layer(H, dims, thr)
    del H

    # 80/20 train/held-out split (stratified by row index)
    train_mask = (np.arange(n) % 5) != 0
    held_mask = ~train_mask

    kw = dict(
        max_islands=max_islands,
        min_token_support=min_token_support,
        max_seeds=max_seeds,
    )
    targets = experts_subset if experts_subset is not None else surviving

    islands_by_expert: dict[int, list] = {}
    per_expert_stats: dict[int, dict] = {}

    if workers > 1:
        tasks = []
        for e in targets:
            if e not in remap:
                continue
            y = (ids == e).any(axis=1)
            tasks.append((e, z_lo, z_hi, y, n_bits, train_mask, kw))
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
        for e in targets:
            if e not in remap:
                continue
            y = (ids == e).any(axis=1)
            isls, stats = extract_expert_islands(
                z_lo, z_hi, y, n_bits, train_mask, **kw
            )
            islands_by_expert[e] = isls
            per_expert_stats[e] = stats
            print(
                f"  L{layer} e{e}: {stats['islands']} islands "
                f"cov={stats['uniq_coverage']:.2f} pos={stats['n_pos_tokens']}",
                flush=True,
            )

    heldout = eval_islands_heldout(z_lo, z_hi, ids, islands_by_expert, held_mask)

    # serialize islands: flat arrays per expert
    out = {
        "layer": layer,
        "n_bits": n_bits,
        "expert_remap": {str(k): v for k, v in remap.items()},
        "island_weight": ISLAND_WEIGHT,
        "heldout": heldout,
        "per_expert": {},
        "cubes": {},
    }
    for e, isls in islands_by_expert.items():
        if not isls:
            continue
        out["cubes"][str(e)] = np.array(
            [[i.care_lo, i.care_hi, i.val_lo, i.val_hi, i.support, i.token_support] for i in isls],
            dtype=np.uint64,
        )
        out["per_expert"][str(e)] = per_expert_stats.get(e, {})

    out_path = os.path.join(work_dir, f"islands_L{layer}.npz")
    meta_json = {k: v for k, v in out.items() if k != "cubes"}
    np.savez_compressed(out_path, meta=json.dumps(meta_json))
    # also dump a human-readable json sidecar
    with open(out_path + ".json", "w") as f:
        json.dump(meta_json, f, indent=2)
    # cubes need a separate npz since json can't hold them
    np.savez_compressed(
        os.path.join(work_dir, f"islands_L{layer}_cubes.npz"),
        **{f"e{e}": c for e, c in out["cubes"].items()},
    )

    print(
        f"layer {layer}: {len(islands_by_expert)} experts with islands, "
        f"heldout pair_cov={heldout['pair_coverage']:.3f} "
        f"prec={heldout['precision_on_fired']:.3f} "
        f"tok_cov={heldout['token_any_island']:.3f} "
        f"({time.time()-t0:.0f}s)",
        flush=True,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--meta-gguf", required=True)
    ap.add_argument("--layers", default="", help="comma list (default: all with captures)")
    ap.add_argument("--hidden-dim", type=int, default=2048)
    ap.add_argument("--n-bits", type=int, default=64, choices=[64, 128])
    ap.add_argument("--max-islands", type=int, default=48)
    ap.add_argument("--min-token-support", type=int, default=16)
    ap.add_argument("--max-seeds", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--experts", default="", help="comma list of ORIGINAL expert ids")
    args = ap.parse_args()

    cap = sorted(
        int(f.split("_")[1][1:])
        for f in os.listdir(args.work)
        if f.startswith("cap_L") and f.endswith("_hidden.f32")
    )
    layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else cap
    experts = [int(x) for x in args.experts.split(",") if x.strip()] or None

    for L in layers:
        process_layer(
            L, args.work, args.meta_gguf,
            hidden_dim=args.hidden_dim, n_bits=args.n_bits,
            max_islands=args.max_islands,
            min_token_support=args.min_token_support,
            max_seeds=args.max_seeds,
            workers=args.workers,
            experts_subset=experts,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
