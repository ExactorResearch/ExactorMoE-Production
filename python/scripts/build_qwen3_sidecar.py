#!/usr/bin/env python3
"""Build lightweight EXDR sidecar files (L{0..46}.exdr) for Qwen3-30B-A3B.

Reads routing captures `cap_L{L}_topk_ids.raw` (int8 [N, top_k]) dumped via
EXACTOR_DUMP_DIR and extracts 128-bit certainty islands over the exact 128-bit
active expert bitmask `e_mask[L]` -> target expert in `L+1`.

Produces compact `L{L}.exdr` files in `--out-dir` without duplicating the
multi-GB GGUF file on disk.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.islands import (  # noqa: E402
    encode_expert_bitmasks_128,
    extract_prefetch_islands,
)
from exactor_distill.rules_format import PackedRule, pack_rules_blob  # noqa: E402


def _load_ids(work_dir: str, layer: int, top_k: int = 8) -> np.ndarray:
    p = os.path.join(work_dir, f"cap_L{layer}_topk_ids.raw")
    arr = np.fromfile(p, dtype=np.int8)
    n = len(arr) // top_k
    return arr[: n * top_k].reshape(n, top_k).astype(np.int64)


def _process_one(args):
    L, work_dir, out_dir, top_k, n_experts, min_purity, max_islands, min_support, max_train_rows, max_seeds = args
    t0 = time.time()
    ids_src = _load_ids(work_dir, L, top_k=top_k)
    ids_dst = _load_ids(work_dir, L + 1, top_k=top_k)
    n = min(len(ids_src), len(ids_dst))
    ids_src = ids_src[:n]
    ids_dst = ids_dst[:n]

    lo, hi = encode_expert_bitmasks_128(ids_src)
    train_mask = np.ones(n, dtype=bool)

    isls_by_exp, stats = extract_prefetch_islands(
        lo, hi, ids_dst,
        n_bits=128,
        train_mask=train_mask,
        n_experts=n_experts,
        min_purity=min_purity,
        max_islands_per_expert=max_islands,
        min_token_support=min_support,
        max_train_rows=max_train_rows,
        max_seeds=max_seeds,
    )

    rules: list[PackedRule] = []
    for e in sorted(isls_by_exp):
        for isl in isls_by_exp[e]:
            pr = isl.to_packed_rule(expert_idx=e, weight=float(isl.confidence))
            pr.n_bits = 128
            rules.append(pr)

    blob = pack_rules_blob(rules, n_bits=128)
    out_path = os.path.join(out_dir, f"L{L}.exdr")
    with open(out_path, "wb") as f:
        f.write(blob)

    return L, len(rules), len(blob), stats["mean_care_bits"], round(time.time() - t0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-layers", type=int, default=48)
    ap.add_argument("--n-experts", type=int, default=128)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--min-purity", type=float, default=0.80)
    ap.add_argument("--max-islands", type=int, default=12)
    ap.add_argument("--min-support", type=int, default=12)
    ap.add_argument("--max-train-rows", type=int, default=8000)
    ap.add_argument("--max-seeds", type=int, default=48)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = [
        (L, args.work, args.out_dir, args.top_k, args.n_experts, args.min_purity,
         args.max_islands, args.min_support, args.max_train_rows, args.max_seeds)
        for L in range(args.n_layers - 1)
    ]

    tot_rules = 0
    tot_bytes = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_process_one, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            L, nr, nb, mc, dt = fut.result()
            tot_rules += nr
            tot_bytes += nb
            done += 1
            print(f"  L{L}->L{L+1}: {nr} rules, care={mc:.1f}b, {nb}B ({dt}s) [{done}/{len(tasks)}]", flush=True)

    print(f"Done: {len(tasks)} sidecars, {tot_rules} islands, {tot_bytes/1024:.1f} KB total in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
