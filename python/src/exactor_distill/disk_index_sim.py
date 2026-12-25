"""Chronological Disk-to-RAM MoE expert cache & prefetcher simulator.

Evaluates certainty-island cross-layer indexing (L -> L+1 / L+2) against
honest baselines on sequential token streams without temporal data leakage:

  1. lru_no_prefetch  - demand paging with LRU eviction (no lookahead)
  2. coocc_max        - 64x64 P(e_dst | e_src) max-conditional prefetcher
  3. coocc_sum        - 64x64 additive co-occurrence prefetcher
  4. island_prefetch  - EXACTOR certainty islands over (z_L, e_mask_L)
  5. oracle_prefetch  - theoretical ceiling knowing exact L+1 misses

The neural router in layer L+1 is NEVER modified or bypassed: quality/PPL is
100% lossless across every policy.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np

from .islands import Island, _cube_contains


@dataclass
class SimResult:
    policy: str
    capacity: int
    prefetch_budget: int
    min_confidence: float
    n_tokens: int
    total_accesses: int
    warm_hits: int
    prefetch_hits: int
    sync_stalls: int
    prefetches_issued: int
    wasted_prefetches: int
    eviction_pollution: int
    stall_rate: float
    prefetch_precision: float
    io_amplification: float
    stalls_per_token: float
    disk_reads_per_token: float
    index_bytes: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def score_islands(
    lo: np.ndarray,
    hi: np.ndarray,
    islands_by_expert: dict[int, list[Island]],
    n_experts: int = 64,
    use_confidence: bool = True,
) -> np.ndarray:
    """Evaluate all islands on packed u64 arrays -> (N, n_experts) f32 scores.

    Each entry holds the maximum confidence (Wilson lower bound) or purity
    among all islands firing for that (token, expert), or 0.0 if none fired.
    """
    n = len(lo)
    scores = np.zeros((n, n_experts), dtype=np.float32)
    for e, isls in islands_by_expert.items():
        if e < 0 or e >= n_experts or not isls:
            continue
        col = scores[:, e]
        for isl in isls:
            val = float(isl.confidence if use_confidence else isl.purity)
            m = _cube_contains(lo, hi, isl.care_lo, isl.care_hi, isl.val_lo, isl.val_hi)
            np.maximum(col, np.where(m, val, 0.0).astype(np.float32), out=col)
    return scores


def fit_coocc_matrix(
    src_ids: np.ndarray,
    dst_ids: np.ndarray,
    n_experts: int = 64,
    smoothing: float = 1.0,
) -> np.ndarray:
    """Fit conditional matrix P(e_dst in L_dst | e_src in L_src) on train split."""
    n = len(src_ids)
    S = np.zeros((n, n_experts), dtype=np.float32)
    D = np.zeros((n, n_experts), dtype=np.float32)
    rows = np.arange(n)[:, None]
    S[rows, src_ids] = 1.0
    D[rows, dst_ids] = 1.0
    co = S.T @ D
    cnt = S.sum(axis=0)[:, None] + smoothing
    return (co / cnt).astype(np.float32)


def score_coocc(
    src_ids: np.ndarray,
    cond_mat: np.ndarray,
    mode: str = "max",
) -> np.ndarray:
    """Compute (N, n_experts) cross-layer scores from source layer top-k ids.

    mode='max': max_{e in src_ids} P(dst | e) in [0, 1] (directly comparable
                to island confidence thresholds).
    mode='sum': normalized noisy-OR / 1 - prod(1 - P(dst | e)) in [0, 1],
                combining evidence from all k active source experts.
    """
    n = len(src_ids)
    n_experts = cond_mat.shape[1]
    gathered = cond_mat[src_ids]  # (N, k, n_experts)
    if mode == "max":
        return gathered.max(axis=1).astype(np.float32)
    if mode == "noisy_or":
        return (1.0 - np.prod(1.0 - np.clip(gathered, 0.0, 0.9999), axis=1)).astype(np.float32)
    if mode == "sum":
        s = gathered.sum(axis=1)
        return (s / max(float(src_ids.shape[1]), 1.0)).astype(np.float32)
    raise ValueError(f"unknown coocc score mode: {mode}")


def simulate_disk_cache(
    dst_ids: np.ndarray,
    pred_scores: np.ndarray | None,
    capacity: int,
    prefetch_budget: int = 4,
    min_confidence: float = 0.0,
    policy: str = "custom",
    oracle: bool = False,
    low_priority_prefetch: bool = False,
    index_bytes: int = 0,
    warmup_tokens: int = 64,
) -> SimResult:
    """Simulate a single layer's bounded RAM expert cache over sequential tokens.

    For each token t:
      1. Async prefetch phase (overlapped with layer L compute):
         Pick up to `prefetch_budget` experts NOT already in RAM whose
         prediction score >= `min_confidence` (highest score first).
         Load them into RAM, evicting LRU victims if cache is full.
      2. Exact neural router demand phase at layer L+1:
         Access true top-k experts `dst_ids[t]`.
         - Resident & warm        -> warm_hit
         - Resident & prefetched  -> prefetch_hit (synchronous stall saved!)
         - Not resident           -> sync_stall (blocks waiting on NVMe!)
         Track eviction_pollution when a sync_stall hits an expert that was
         just evicted by a prefetch on the same step.

    `warmup_tokens` primes the LRU cache before counting metrics so cold-start
    ramp does not distort steady-state rates.
    """
    n_tokens, k = dst_ids.shape
    cache: OrderedDict[int, bool] = OrderedDict()  # expert_id -> is_unreferenced_prefetch

    total_accesses = 0
    warm_hits = 0
    prefetch_hits = 0
    sync_stalls = 0
    prefetches_issued = 0
    wasted_prefetches = 0
    eviction_pollution = 0

    use_prefetch = (prefetch_budget > 0) and (oracle or pred_scores is not None)
    eff_warmup = min(warmup_tokens, n_tokens // 10)

    for t in range(n_tokens):
        counting = t >= eff_warmup
        true_row = dst_ids[t]
        victims_this_step: set[int] = set()
        prefetched_this_step: list[int] = []

        # --- Phase 1: Async prefetch before layer L+1 router ---
        if use_prefetch:
            cands: list[int] = []
            if oracle:
                for e in true_row:
                    ei = int(e)
                    if ei not in cache:
                        cands.append(ei)
                        if len(cands) >= prefetch_budget:
                            break
            else:
                row_s = pred_scores[t]
                # Fast filter: only indices clearing min_confidence
                above = np.flatnonzero(row_s >= min_confidence)
                if above.size > 0:
                    if above.size > 1:
                        above = above[np.argsort(-row_s[above])]
                    for e in above:
                        ei = int(e)
                        if ei not in cache:
                            cands.append(ei)
                            if len(cands) >= prefetch_budget:
                                break

            for ei in cands:
                if len(cache) >= capacity:
                    victim, _ = cache.popitem(last=False)
                    victims_this_step.add(victim)
                cache[ei] = True
                prefetched_this_step.append(ei)
                if counting:
                    prefetches_issued += 1

        # --- Phase 2: Exact router demand at layer L+1 ---
        used_set = set()
        for e in true_row:
            ei = int(e)
            used_set.add(ei)
            if counting:
                total_accesses += 1
            if ei in cache:
                was_prefetched = cache[ei]
                cache[ei] = False
                cache.move_to_end(ei)
                if counting:
                    if was_prefetched:
                        prefetch_hits += 1
                    else:
                        warm_hits += 1
            else:
                if counting:
                    sync_stalls += 1
                    if ei in victims_this_step:
                        eviction_pollution += 1
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[ei] = False

        if prefetched_this_step:
            for ei in prefetched_this_step:
                if ei not in used_set:
                    if counting:
                        wasted_prefetches += 1
                    if low_priority_prefetch and ei in cache:
                        cache.move_to_end(ei, last=False)

    counted_tokens = max(1, n_tokens - eff_warmup)
    true_misses = sync_stalls + prefetch_hits
    return SimResult(
        policy=policy,
        capacity=capacity,
        prefetch_budget=prefetch_budget,
        min_confidence=min_confidence,
        n_tokens=counted_tokens,
        total_accesses=total_accesses,
        warm_hits=warm_hits,
        prefetch_hits=prefetch_hits,
        sync_stalls=sync_stalls,
        prefetches_issued=prefetches_issued,
        wasted_prefetches=wasted_prefetches,
        eviction_pollution=eviction_pollution,
        stall_rate=sync_stalls / max(total_accesses, 1),
        prefetch_precision=prefetch_hits / max(prefetches_issued, 1),
        io_amplification=(sync_stalls + prefetches_issued) / max(true_misses, 1),
        stalls_per_token=sync_stalls / counted_tokens,
        disk_reads_per_token=(sync_stalls + prefetches_issued) / counted_tokens,
        index_bytes=index_bytes,
    )


__all__ = [
    "SimResult",
    "fit_coocc_matrix",
    "score_coocc",
    "score_islands",
    "simulate_disk_cache",
]
