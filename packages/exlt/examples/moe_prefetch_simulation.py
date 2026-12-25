#!/usr/bin/env python3
"""End-to-end MoE VRAM Cache & Prefetch Simulator comparing LRU vs Markov-1 vs EXLT v2.

Shows how the Continuous Certainty Islands zones (min_conf=0.65, hot_conf=0.70)
and bounded prefetch budget (B=2) cut synchronous cache misses while keeping
bandwidth amplification (IO_Amp) tight.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from exlt import (
    ContinuousCertaintyPredictor,
    Markov1Baseline,
    generate_synthetic_moe_trace,
    to_multihot,
)


def simulate_prefetch_cache(
    ids_next: np.ndarray,
    pred_probs: np.ndarray | None,
    cache_cap: int = 32,
    min_conf: float = 0.65,
    hot_conf: float = 0.70,
    budget: int = 2,
) -> dict:
    """Simulate a bounded LRU cache with optional predictive prefetch + Hotness Guard."""
    # OrderedDict maps expert_id -> access_count (hotness class proxy)
    cache: OrderedDict[int, int] = OrderedDict()
    sync_misses = 0
    total_accesses = 0
    pf_issued = 0
    pf_hits = 0

    for t in range(len(ids_next)):
        prefetched_now: set[int] = set()
        if pred_probs is not None and budget > 0:
            row = pred_probs[t]
            cand_idx = np.where(row >= min_conf)[0]
            if len(cand_idx) > 0:
                order = cand_idx[np.argsort(-row[cand_idx])]
                issued = 0
                for e_raw in order:
                    e = int(e_raw)
                    if e in cache:
                        continue
                    score = float(row[e])
                    # Hotness Guard: speculative prefetches (< hot_conf) only evict cold entries (freq <= 1)
                    if len(cache) >= cache_cap:
                        victim = None
                        for k_id, freq in cache.items():
                            if score >= hot_conf or freq <= 1:
                                victim = k_id
                                break
                        if victim is None:
                            continue
                        del cache[victim]
                    cache[e] = 0  # mark as prefetched (cold until demanded)
                    prefetched_now.add(e)
                    pf_issued += 1
                    issued += 1
                    if issued >= budget:
                        break

        # Demand arrival at layer L+1
        for e_raw in ids_next[t]:
            e = int(e_raw)
            total_accesses += 1
            if e in cache:
                if e in prefetched_now:
                    pf_hits += 1
                freq = cache[e] + 1
                cache.move_to_end(e)
                cache[e] = freq
            else:
                sync_misses += 1
                if len(cache) >= cache_cap:
                    cache.popitem(last=False)
                cache[e] = 1

    pf_wasted = pf_issued - pf_hits
    pf_prec = 100.0 * pf_hits / max(pf_issued, 1)
    io_amp = (sync_misses + pf_issued) / max(sync_misses + pf_hits, 1)
    return {
        "sync_misses": sync_misses,
        "miss_rate_pct": round(100.0 * sync_misses / max(total_accesses, 1), 2),
        "pf_issued": pf_issued,
        "pf_hits": pf_hits,
        "pf_wasted": pf_wasted,
        "pf_prec_pct": round(pf_prec, 2),
        "io_amp": round(io_amp, 3),
    }


def main() -> None:
    ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(n_tokens=4000, n_experts=128, top_k=8, seed=123)
    n_exp = 128
    split = 3000

    X_cur = to_multihot(ids_cur, n_exp)
    X_3l = np.hstack([X_cur, to_multihot(ids_m1, n_exp), to_multihot(ids_m2, n_exp)])
    Y = to_multihot(ids_next, n_exp)

    mk = Markov1Baseline.fit(X_cur[:split], Y[:split])
    p_mk = mk.predict_proba_from_ids(ids_cur[split:])

    exlt_model = ContinuousCertaintyPredictor.fit(X_3l[:split], Y[:split], lam=4.0, steps=80)
    p_exlt = exlt_model.predict_proba(X_3l[split:])

    cache_cap = 32  # simulates ~25% of 128 experts resident (4 GB VRAM regime)
    base = simulate_prefetch_cache(ids_next[split:], None, cache_cap=cache_cap)

    print(f"MoE Cache Prefetch Simulation (cache_cap={cache_cap}/128, {len(ids_next)-split} held-out tokens)")
    print(f"{'Policy':28s} | {'Sync Misses':>11s} | {'Stall Red.':>10s} | {'PF Prec':>8s} | {'IO_Amp':>6s}")
    print("-" * 76)
    print(
        f"{'Demand LRU (no prefetch)':28s} | {base['sync_misses']:11d} | {'0.0%':>10s} | {'—':>8s} | {'1.000':>6s}"
    )

    configs = [
        ("Markov-1 (c=0.65, B=2)", p_mk, 0.65, 0.70, 2),
        ("EXLT v2 (c=0.45, B=4)", p_exlt, 0.45, 0.70, 4),
        ("EXLT v2 (c=0.65, B=2) [GPU]", p_exlt, 0.65, 0.70, 2),
        ("EXLT v2 (c=0.70, B=1)", p_exlt, 0.70, 0.70, 1),
    ]
    for label, probs, mc, hc, b in configs:
        r = simulate_prefetch_cache(ids_next[split:], probs, cache_cap=cache_cap, min_conf=mc, hot_conf=hc, budget=b)
        red = 100.0 * (base["sync_misses"] - r["sync_misses"]) / max(base["sync_misses"], 1)
        print(
            f"{label:28s} | {r['sync_misses']:11d} | {red:+9.1f}% | {r['pf_prec_pct']:7.1f}% | {r['io_amp']:6.3f}"
        )


if __name__ == "__main__":
    main()
