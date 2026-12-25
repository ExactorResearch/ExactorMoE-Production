"""Tests for cross-layer certainty-island prefetch indexing & disk-RAM cache sim."""

import numpy as np
import pytest

from exactor_distill.disk_index_sim import (
    fit_coocc_matrix,
    score_coocc,
    score_islands,
    simulate_disk_cache,
)
from exactor_distill.islands import (
    _cube_contains,
    _grow_cube,
    build_hybrid_features,
    encode_expert_bitmasks,
    extract_prefetch_islands,
    grow_soft_cube,
    unpack_u64_to_bits,
    wilson_lower_bound,
)


def test_grow_cube_keeps_low_index_high_mi_bits():
    # Bit 0 is high-MI (discriminates all negatives), bit 5 is noisy.
    # Seed has bit 0 = 1, bit 5 = 1. Only negative has bit 0 = 0, bit 5 = 0.
    # Dropping high indices first (default) drops bit 5 and keeps bit 0!
    seed_lo = (1 << 0) | (1 << 5)
    neg_lo = np.array([0], dtype=np.uint64)
    neg_hi = np.array([0], dtype=np.uint64)
    cl, ch, vl, vh = _grow_cube(seed_lo, 0, neg_lo, neg_hi, n_bits=8)
    assert cl == (1 << 0)
    assert (vl & cl) == (1 << 0)
    assert ch == 0 and (vh & ch) == 0


def test_wilson_lower_bound_monotonic():
    assert wilson_lower_bound(0, 10) == 0.0
    small = wilson_lower_bound(9, 10)
    large = wilson_lower_bound(900, 1000)
    assert 0.5 < small < large < 0.9


def test_grow_soft_cube_respects_purity_and_recovers_pattern():
    rng = np.random.default_rng(7)
    n, n_bits = 2000, 32
    X = rng.integers(0, 2, size=(n, n_bits), dtype=np.uint8)
    # True rule: bit 2 == 1 and bit 7 == 0 -> positive with 92% probability, else 5%
    pattern = (X[:, 2] == 1) & (X[:, 7] == 0)
    y = np.where(pattern, rng.random(n) < 0.92, rng.random(n) < 0.05)

    seed_idx = int(np.where(pattern & y)[0][0])
    # Drop irrelevant bits first, keep bits 2 and 7 last
    order = [v for v in range(n_bits) if v not in (2, 7)] + [2, 7]
    cl, ch, vl, vh, pos, tot = grow_soft_cube(
        X[seed_idx], X, y, min_purity=0.85, var_order=order,
    )
    assert tot >= 200
    assert pos / tot >= 0.85
    # Verify cube bitmask reproduces exact membership
    lo = np.zeros(n, dtype=np.uint64)
    for j in range(n_bits):
        lo |= X[:, j].astype(np.uint64) << np.uint64(j)
    inside = _cube_contains(lo, np.zeros_like(lo), cl, ch, vl, vh)
    assert int(inside.sum()) == tot
    assert int((inside & y).sum()) == pos


def test_hybrid_features_and_extract_prefetch_islands():
    rng = np.random.default_rng(11)
    n = 3000
    z_lo = rng.integers(0, 1 << 32, size=n, dtype=np.uint64)
    z_hi = np.zeros(n, dtype=np.uint64)
    src_ids = np.zeros((n, 4), dtype=np.int64)
    dst_ids = np.zeros((n, 4), dtype=np.int64)
    for i in range(n):
        src_ids[i] = rng.choice(16, size=4, replace=False)
        dst_ids[i] = rng.choice(16, size=4, replace=False)
    # Strong cross-layer signal: when src expert 3 is active AND z_lo bit 1 == 1,
    # dst expert 10 is active 95% of the time.
    trig = ((src_ids == 3).any(axis=1)) & (((z_lo >> np.uint64(1)) & np.uint64(1)) == 1)
    for i in np.where(trig)[0]:
        if rng.random() < 0.95 and 10 not in dst_ids[i]:
            dst_ids[i, 0] = 10

    fl, fh, nb = build_hybrid_features(z_lo, z_hi, src_ids, mode="hybrid_128")
    assert nb == 128
    # Spot-check unpack roundtrip
    bits = unpack_u64_to_bits(fl[:10], fh[:10], 128)
    emask = encode_expert_bitmasks(src_ids[:10])
    assert np.array_equal(fh[:10], emask)
    assert np.all(bits[:, 64 + 3] == (src_ids[:10] == 3).any(axis=1).astype(np.uint8))

    train_mask = np.zeros(n, dtype=bool)
    train_mask[:2400] = True
    isls, stats = extract_prefetch_islands(
        fl, fh, dst_ids, n_bits=128, train_mask=train_mask,
        n_experts=16, min_purity=0.85, max_islands_per_expert=8,
        min_token_support=20,
    )
    assert 10 in isls and len(isls[10]) >= 1
    assert stats["total_islands"] >= 1
    scores = score_islands(fl[2400:], fh[2400:], isls, n_experts=16)
    fired = scores[:, 10] > 0
    assert fired.sum() >= 20
    true_10 = (dst_ids[2400:] == 10).any(axis=1)
    prec = float(true_10[fired].mean())
    assert prec >= 0.85


def test_disk_cache_simulator_accounting_and_oracle_upper_bound():
    rng = np.random.default_rng(21)
    n = 600
    # Alternating regimes every 40 tokens so LRU misses at regime switches
    dst_ids = np.zeros((n, 4), dtype=np.int64)
    src_ids = np.zeros((n, 4), dtype=np.int64)
    for t in range(n):
        regime = (t // 40) % 4
        base = regime * 4
        src_ids[t] = [base, base + 1, base + 2, base + 3]
        dst_ids[t] = [(base + 4) % 16, (base + 5) % 16, (base + 6) % 16, (base + 7) % 16]

    lru = simulate_disk_cache(dst_ids, None, capacity=6, prefetch_budget=0, policy="lru")
    oracle = simulate_disk_cache(
        dst_ids, None, capacity=6, prefetch_budget=4, policy="oracle", oracle=True,
    )
    # Exact accounting identity: warm_hits + prefetch_hits + sync_stalls == total_accesses
    assert lru.warm_hits + lru.prefetch_hits + lru.sync_stalls == lru.total_accesses
    assert oracle.warm_hits + oracle.prefetch_hits + oracle.sync_stalls == oracle.total_accesses
    assert lru.prefetch_hits == 0 and lru.prefetches_issued == 0
    assert oracle.sync_stalls == 0  # budget=4 covers all 4 regime-switch misses!
    assert oracle.prefetch_precision == pytest.approx(1.0)

    # Co-occurrence predictor should match oracle on deterministic regime mapping
    cond = fit_coocc_matrix(src_ids[:300], dst_ids[:300], n_experts=16)
    sc = score_coocc(src_ids[300:], cond, mode="max")
    co = simulate_disk_cache(
        dst_ids[300:], sc, capacity=6, prefetch_budget=4, min_confidence=0.8, policy="coocc",
    )
    assert co.sync_stalls == 0
    assert co.prefetch_precision == pytest.approx(1.0)
