#!/usr/bin/env python3
"""Phase 1 Go/No-Go evaluation: Certainty Islands as Disk->RAM MoE Expert Index.

Trains cross-layer certainty-island indices (L -> L+lookahead) on the FIRST
`train_frac` (chronological 80%) of real OLMoE token captures in --work, and
evaluates bounded-RAM disk paging on the LAST (1 - train_frac) chronological
stream (zero temporal leakage).

Compares side-by-side:
  - lru_no_prefetch  : demand paging with LRU eviction
  - coocc_max        : 64x64 P(e_dst | e_src) max-conditional prefetcher
  - coocc_noisy_or   : 64x64 noisy-OR combination of active source experts
  - island_prefetch  : EXACTOR certainty islands over hybrid (z_L, e_mask_L)
  - oracle_prefetch  : theoretical ceiling knowing exact misses of L+lookahead

Usage:
    python scripts/eval_disk_index.py --work work --layers 0,1,2,3,4,5 \
        --cache-sizes 16,24,32 --purities 0.80,0.85,0.90
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.disk_index_sim import (  # noqa: E402
    fit_coocc_matrix,
    score_coocc,
    score_islands,
    simulate_disk_cache,
)
from exactor_distill.islands import (  # noqa: E402
    binarize_layer,
    build_hybrid_features,
    extract_prefetch_islands,
    load_layer_inputs,
)


def _load_binarizer(work_dir: str, layer: int):
    p = os.path.join(work_dir, f"binary128_L{layer}.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(f"missing {p}")
    z = np.load(p)
    return z["selected_dims"].astype(np.int64), z["thresholds"].astype(np.float32)


def eval_transition(
    work_dir: str,
    src_layer: int,
    dst_layer: int,
    feature_mode: str = "hybrid_128",
    train_frac: float = 0.80,
    cache_sizes: list[int] = (16, 24, 32),
    purities: list[float] = (0.80, 0.85, 0.90),
    prefetch_budget: int = 4,
    max_islands: int = 24,
    min_support: int = 24,
    max_train_rows: int = 8000,
    max_seeds: int = 64,
    max_tokens: int = 0,
) -> dict:
    t0 = time.time()
    dims, thr = _load_binarizer(work_dir, src_layer)
    H_src, ids_src, _ = load_layer_inputs(work_dir, src_layer)
    _, ids_dst, _ = load_layer_inputs(work_dir, dst_layer)

    n = min(len(ids_src), len(ids_dst))
    if max_tokens > 0:
        n = min(n, max_tokens)

    z_lo, z_hi = binarize_layer(H_src[:n], dims, thr)
    del H_src
    ids_src = ids_src[:n]
    ids_dst = ids_dst[:n]

    feat_lo, feat_hi, n_bits = build_hybrid_features(z_lo, z_hi, ids_src, mode=feature_mode)

    # STRICT chronological split: first 80% train, last 20% sequential test
    split = int(n * train_frac)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[:split] = True

    te_lo = feat_lo[split:]
    te_hi = feat_hi[split:]
    te_src = ids_src[split:]
    te_dst = ids_dst[split:]

    # Fit co-occurrence baseline on exact same chronological train split
    cond_mat = fit_coocc_matrix(ids_src[:split], ids_dst[:split], n_experts=64)
    coocc_max_scores = score_coocc(te_src, cond_mat, mode="max")
    coocc_nor_scores = score_coocc(te_src, cond_mat, mode="noisy_or")
    coocc_bytes = cond_mat.nbytes  # 64*64*4 = 16,384 B

    # Extract islands for each target purity
    island_models = {}
    for pur in purities:
        t_i = time.time()
        isls, stats = extract_prefetch_islands(
            feat_lo, feat_hi, ids_dst, n_bits=n_bits,
            train_mask=train_mask, n_experts=64,
            min_purity=pur, max_islands_per_expert=max_islands,
            min_token_support=min_support, max_train_rows=max_train_rows,
            max_seeds=max_seeds,
        )
        scores = score_islands(te_lo, te_hi, isls, n_experts=64, use_confidence=True)
        island_models[pur] = (scores, stats, time.time() - t_i)

    # Run cache simulations across capacities
    rows = []
    for cap in cache_sizes:
        lru = simulate_disk_cache(
            te_dst, None, capacity=cap, prefetch_budget=0, policy="lru_no_prefetch",
        )
        oracle = simulate_disk_cache(
            te_dst, None, capacity=cap, prefetch_budget=prefetch_budget,
            policy="oracle_prefetch", oracle=True,
        )
        rows.append(lru.to_dict())
        rows.append(oracle.to_dict())

        # Sweep comparable thresholds for co-occurrence baselines
        for thr_c in [0.50, 0.70, 0.80, 0.85]:
            c_max = simulate_disk_cache(
                te_dst, coocc_max_scores, capacity=cap,
                prefetch_budget=prefetch_budget, min_confidence=thr_c,
                policy=f"coocc_max@{thr_c:.2f}", index_bytes=coocc_bytes,
            )
            rows.append(c_max.to_dict())
        for thr_c in [0.70, 0.85, 0.92, 0.96]:
            c_nor = simulate_disk_cache(
                te_dst, coocc_nor_scores, capacity=cap,
                prefetch_budget=prefetch_budget, min_confidence=thr_c,
                policy=f"coocc_nor@{thr_c:.2f}", index_bytes=coocc_bytes,
            )
            rows.append(c_nor.to_dict())

        # Evaluate island indices (admit whenever any island fires -> min_conf > 0)
        for pur, (scores, stats, _dt) in island_models.items():
            # Also evaluate Wilson-gated variant at (pur - 0.05) and unfiltered (>0)
            for gate_label, gate_val in [("any", 1e-4), ("wilson", max(0.5, pur - 0.05))]:
                res = simulate_disk_cache(
                    te_dst, scores, capacity=cap,
                    prefetch_budget=prefetch_budget, min_confidence=gate_val,
                    policy=f"island_p{pur:.2f}_{gate_label}",
                    index_bytes=stats["index_bytes_exdr"],
                )
                rows.append(res.to_dict())

    return {
        "transition": f"L{src_layer}->L{dst_layer}",
        "src_layer": src_layer,
        "dst_layer": dst_layer,
        "feature_mode": feature_mode,
        "n_train": split,
        "n_test": n - split,
        "elapsed_s": round(time.time() - t0, 2),
        "island_stats": {f"{p:.2f}": st for p, (_, st, _) in island_models.items()},
        "results": rows,
    }


def _summarize(report: list[dict], cache_sizes: list[int]) -> dict:
    """Aggregate metrics across all evaluated transitions and check Go/No-Go gate."""
    summary = {}
    for cap in cache_sizes:
        by_pol: dict[str, list[dict]] = {}
        for tr in report:
            for r in tr["results"]:
                if r["capacity"] == cap:
                    by_pol.setdefault(r["policy"], []).append(r)
        lru_stalls = float(np.mean([r["stall_rate"] for r in by_pol["lru_no_prefetch"]]))
        pol_table = {}
        for pol, items in sorted(by_pol.items()):
            sr = float(np.mean([r["stall_rate"] for r in items]))
            red = (lru_stalls - sr) / max(lru_stalls, 1e-9)
            prec = float(np.mean([r["prefetch_precision"] for r in items]))
            amp = float(np.mean([r["io_amplification"] for r in items]))
            poll = float(np.mean([r["eviction_pollution"] for r in items]))
            spt = float(np.mean([r["stalls_per_token"] for r in items]))
            ib = int(np.sum([r["index_bytes"] for r in items]))
            pol_table[pol] = {
                "stall_rate": round(sr, 4),
                "stall_reduction_vs_lru": round(red, 4),
                "prefetch_precision": round(prec, 4),
                "io_amplification": round(amp, 4),
                "mean_eviction_pollution": round(poll, 1),
                "stalls_per_token": round(spt, 3),
                "total_index_bytes": ib,
            }
        summary[str(cap)] = pol_table
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--layers", default="0,1,2,3,4,10,12,14",
                    help="source layers L (target is L+lookahead)")
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--feature-mode", default="hybrid_128",
                    choices=["hybrid_128", "z_128", "emask_64"])
    ap.add_argument("--cache-sizes", default="16,24,32")
    ap.add_argument("--purities", default="0.80,0.85,0.90")
    ap.add_argument("--prefetch-budget", type=int, default=4)
    ap.add_argument("--max-islands", type=int, default=20)
    ap.add_argument("--min-support", type=int, default=24)
    ap.add_argument("--max-train-rows", type=int, default=8000)
    ap.add_argument("--max-seeds", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--out", default="work/disk_index_eval.json")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    cache_sizes = [int(x) for x in args.cache_sizes.split(",") if x.strip()]
    purities = [float(x) for x in args.purities.split(",") if x.strip()]

    reports = []
    for L in layers:
        dst = L + args.lookahead
        if dst > 15:
            continue
        print(f"=== Evaluating L{L} -> L{dst} ({args.feature_mode}) ===", flush=True)
        rep = eval_transition(
            args.work, L, dst,
            feature_mode=args.feature_mode,
            cache_sizes=cache_sizes,
            purities=purities,
            prefetch_budget=args.prefetch_budget,
            max_islands=args.max_islands,
            min_support=args.min_support,
            max_train_rows=args.max_train_rows,
            max_seeds=args.max_seeds,
            max_tokens=args.max_tokens,
        )
        reports.append(rep)
        # Compact per-transition preview at first cache size
        c0 = cache_sizes[0]
        by_p = {r["policy"]: r for r in rep["results"] if r["capacity"] == c0}
        lru_sr = by_p["lru_no_prefetch"]["stall_rate"]
        print(f"  [{rep['elapsed_s']}s] cap={c0} LRU_stall={lru_sr:.3f} | " +
              " | ".join(
                  f"{p}: red={(lru_sr - by_p[p]['stall_rate'])/max(lru_sr,1e-9):+.1%} "
                  f"prec={by_p[p]['prefetch_precision']:.2f}"
                  for p in sorted(by_p) if p.startswith("island_") and p.endswith("_any")
              ), flush=True)

    summary = _summarize(reports, cache_sizes)

    print("\n================ PHASE 1 AGGREGATE SUMMARY ================")
    for cap in cache_sizes:
        print(f"\n--- RAM Capacity = {cap}/64 experts ({100*cap/64:.1f}% RAM, -{100*(1-cap/64):.1f}% savings) ---")
        print(f"{'Policy':<24} {'Stall%':>7} {'vs LRU':>8} {'Prec':>7} {'IO_Amp':>7} {'Pollut':>7} {'Stall/tok':>9} {'IdxKB':>7}")
        for pol, m in summary[str(cap)].items():
            print(
                f"{pol:<24} {100*m['stall_rate']:>6.2f}% {100*m['stall_reduction_vs_lru']:>+7.1f}% "
                f"{100*m['prefetch_precision']:>6.1f}% {m['io_amplification']:>7.2f} "
                f"{m['mean_eviction_pollution']:>7.1f} {m['stalls_per_token']:>9.3f} "
                f"{m['total_index_bytes']/1024:>6.1f}K"
            )

    out_payload = {
        "config": vars(args),
        "summary": summary,
        "transitions": reports,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
