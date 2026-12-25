"""Certainty-island extraction for MoE router distillation.

Translates the exactor-jev "islands of certainty" pattern to the router:
only activation regions where the neural router's top-k decision is
certifiably stable become deterministic boolean rules; the rest of the
space (the "ocean of uncertainty") falls back to the neural router /
calibrated ESOP rules.

An *island* for expert e is a cube (conjunction of literals) in the
binarized activation space B^n_bits that:
  - contains only observed positive minterms for e (100% pure on train),
  - is grown greedily by dropping literals while purity holds,
  - is emitted as a literal-only EXDR rule with a high confidence weight.

Wire convention (matches exactor-exdr.cpp): variable i maps to bit i of
the lo u64 lane (i < 64) or bit (i-64) of the hi lane, LSB-first.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .rules_format import PackedRule

# Confidence logit assigned to island rules. Must dominate calibrated ESOP
# weights (log-probs <= ~-1) and prior catch-alls; in hybrid mode it is
# scaled by (1-alpha) before mixing with neural logits.
ISLAND_WEIGHT = 8.0


@dataclass
class Island:
    """One certified cube: vars in `care` must equal `val` (val bits outside
    care are ignored; callers mask with care)."""

    care_lo: int
    care_hi: int
    val_lo: int
    val_hi: int
    support: int = 0          # unique positive minterms covered (train)
    token_support: int = 0    # rows covered (train)
    purity: float = 1.0       # empirical train purity (pos / total in cube)
    confidence: float = 1.0   # Wilson lower bound (or 1.0 for pure islands)

    def to_packed_rule(self, expert_idx: int, weight: float = ISLAND_WEIGHT) -> PackedRule:
        # pos mask = care bits whose required value is 1; neg = care bits = 0
        return PackedRule(
            pos_lo=self.val_lo & self.care_lo,
            pos_hi=self.val_hi & self.care_hi,
            neg_lo=(self.care_lo & ~self.val_lo) & 0xFFFFFFFFFFFFFFFF,
            neg_hi=(self.care_hi & ~self.val_hi) & 0xFFFFFFFFFFFFFFFF,
            weight=weight,
            expert_idx=expert_idx,
            xor_factors=[],
        )


def wilson_lower_bound(pos: int, total: int, z: float = 1.6448536269514722) -> float:
    """One-sided Wilson score lower bound (default z=1.645 -> 95% confidence)."""
    if total <= 0 or pos <= 0:
        return 0.0
    p = pos / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    rad = z * float(np.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total))
    return max(0.0, (center - rad) / denom)


def _bits_to_u64(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, n_bits) uint8 -> (lo, hi) u64 arrays, variable-indexed (bit i = var i)."""
    bits = np.asarray(bits, dtype=np.uint8)
    n, nb = bits.shape
    lo = np.zeros(n, dtype=np.uint64)
    hi = np.zeros(n, dtype=np.uint64)
    for j in range(min(nb, 64)):
        lo |= bits[:, j].astype(np.uint64) << np.uint64(j)
    for j in range(64, nb):
        hi |= bits[:, j].astype(np.uint64) << np.uint64(j - 64)
    return lo, hi


def _cube_contains(
    lo: np.ndarray, hi: np.ndarray,
    care_lo: int, care_hi: int, val_lo: int, val_hi: int,
) -> np.ndarray:
    """Boolean mask: which points satisfy the cube."""
    ok_lo = (lo & np.uint64(care_lo)) == np.uint64(val_lo & care_lo)
    ok_hi = (hi & np.uint64(care_hi)) == np.uint64(val_hi & care_hi)
    return ok_lo & ok_hi


def _grow_cube(
    seed_lo: int, seed_hi: int,
    neg_lo: np.ndarray, neg_hi: np.ndarray,
    n_bits: int,
    var_order: list[int] | None = None,
) -> tuple[int, int, int, int]:
    """Greedy literal-drop expansion of a seed minterm.

    Returns (care_lo, care_hi, val_lo, val_hi). Purity is guaranteed
    against `neg_*` (observed negatives); unobserved space may be covered.
    Single pass yields a prime cube: once a var is blocked it can never
    become unblocked, since per-negative mismatch bits only shrink.

    By default, iterates in reverse index order (`n_vars-1` down to `0`)
    because ActivationBinarizer orders selected dims from highest to lowest
    mutual information — dropping low-MI bits first preserves the most
    discriminative features.
    """
    care_lo = 0xFFFFFFFFFFFFFFFF if n_bits > 64 else (1 << n_bits) - 1
    care_hi = ((1 << (n_bits - 64)) - 1) if n_bits > 64 else 0
    val_lo = seed_lo & care_lo
    val_hi = seed_hi & care_hi

    # per-negative remaining mismatch vs (care,val); in-cube iff mism == 0
    mism_lo = (neg_lo ^ np.uint64(val_lo)) & np.uint64(care_lo)
    mism_hi = (neg_hi ^ np.uint64(val_hi)) & np.uint64(care_hi)

    n_vars = min(n_bits, 128)
    order = var_order if var_order is not None else range(n_vars - 1, -1, -1)
    for v in order:
        if v < 64:
            bit = np.uint64(1) << np.uint64(v)
            # a negative enters the cube iff its remaining mismatch is
            # exactly this bit
            if np.any((mism_lo == bit) & (mism_hi == np.uint64(0))):
                continue  # dropping v would admit a negative
            care_lo &= ~(1 << v)
            mism_lo &= ~bit
        else:
            bit = np.uint64(1) << np.uint64(v - 64)
            if np.any((mism_lo == np.uint64(0)) & (mism_hi == bit)):
                continue
            care_hi &= ~(1 << (v - 64))
            mism_hi &= ~bit
    return care_lo, care_hi, val_lo, val_hi


def _unique_pairs(lo: np.ndarray, hi: np.ndarray):
    """Unique (lo,hi) u64 pairs -> (uniq_lo, uniq_hi) arrays."""
    key = np.stack([lo, hi], axis=1).view(np.dtype((np.void, 16))).ravel()
    uniq = np.unique(key)
    uv = uniq.view(np.uint64).reshape(-1, 2)
    return uv[:, 0].copy(), uv[:, 1].copy()


def extract_expert_islands(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    y: np.ndarray,
    n_bits: int,
    train_mask: np.ndarray,
    max_islands: int = 48,
    min_token_support: int = 16,
    max_seeds: int = 1024,
) -> tuple[list[Island], dict]:
    """Extract pure cubes for one expert.

    z_*: packed activation minterms (variable-indexed u64 lanes)
    y: bool, True where expert e is in the router top-k
    train_mask: bool over rows; islands are grown on train rows only
    """
    tr = train_mask
    pos_lo = z_lo[tr & y]
    pos_hi = z_hi[tr & y]
    neg_lo = z_lo[tr & ~y]
    neg_hi = z_hi[tr & ~y]

    # unique positive minterms with frequencies, most frequent first
    key = np.stack([pos_lo, pos_hi], axis=1).view(np.dtype((np.void, 16))).ravel()
    uniq, counts = np.unique(key, return_counts=True)
    order = np.argsort(-counts)
    uv = uniq.view(np.uint64).reshape(-1, 2)
    uniq_lo = uv[:, 0][order].copy()
    uniq_hi = uv[:, 1][order].copy()

    neg_lo_u, neg_hi_u = _unique_pairs(neg_lo, neg_hi)

    islands: list[Island] = []
    covered = np.zeros(len(uniq_lo), dtype=bool)
    n_pos_tokens = int((tr & y).sum())

    seeds_tried = 0
    for i in range(len(uniq_lo)):
        if len(islands) >= max_islands:
            break
        if covered[i] or seeds_tried >= max_seeds:
            continue
        seeds_tried += 1
        care_lo, care_hi, val_lo, val_hi = _grow_cube(
            int(uniq_lo[i]), int(uniq_hi[i]), neg_lo_u, neg_hi_u, n_bits
        )
        isl = Island(care_lo, care_hi, val_lo, val_hi)
        inside_u = _cube_contains(uniq_lo, uniq_hi, care_lo, care_hi, val_lo, val_hi)
        isl.support = int(inside_u.sum())
        if isl.support == 0:
            continue
        in_pos = _cube_contains(pos_lo, pos_hi, care_lo, care_hi, val_lo, val_hi)
        isl.token_support = int(in_pos.sum())
        if isl.token_support < min_token_support:
            continue
        covered |= inside_u
        islands.append(isl)
        if covered.sum() >= 0.98 * len(uniq_lo):
            break

    stats = {
        "n_pos_tokens": n_pos_tokens,
        "n_unique_pos": int(len(uniq_lo)),
        "n_unique_neg": int(len(neg_lo_u)),
        "seeds_tried": seeds_tried,
        "islands": len(islands),
        "uniq_coverage": float(covered.sum() / max(len(uniq_lo), 1)),
    }
    return islands, stats


def eval_islands_heldout(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    ids: np.ndarray,
    islands_by_expert: dict[int, list[Island]],
    held_mask: np.ndarray,
) -> dict:
    """Coverage/precision of islands on held-out rows (original expert ids).

    coverage  = fraction of (row, true-expert) pairs covered by an island.
    precision = fraction of fired (row, expert) pairs that are true top-k.
    """
    idx = np.where(held_mask)[0]
    xlo = z_lo[idx]
    xhi = z_hi[idx]
    n = len(idx)

    fired: dict[int, np.ndarray] = {}
    for e, isls in islands_by_expert.items():
        if not isls:
            continue
        m = np.zeros(n, dtype=bool)
        for isl in isls:
            m |= _cube_contains(xlo, xhi, isl.care_lo, isl.care_hi, isl.val_lo, isl.val_hi)
        fired[e] = m

    sub_ids = ids[idx]
    pairs_total = 0
    pairs_covered = 0
    fired_total = 0
    fired_true = 0
    for e, m in fired.items():
        hit = (sub_ids == e).any(axis=1)
        pairs_total += int(hit.sum())
        pairs_covered += int((m & hit).sum())
        fired_total += int(m.sum())
        fired_true += int((m & hit).sum())

    any_fired = np.zeros(n, dtype=bool)
    for m in fired.values():
        any_fired |= m
    token_cov = float(any_fired.mean()) if n else 0.0

    return {
        "pairs_covered": pairs_covered,
        "pairs_total": pairs_total,
        "pair_coverage": pairs_covered / max(pairs_total, 1),
        "precision_on_fired": fired_true / max(fired_total, 1),
        "token_any_island": token_cov,
        "mean_fired_per_token": float(sum(int(m.sum()) for m in fired.values()) / max(n, 1)),
        "heldout_tokens": int(n),
    }


def encode_topk_sets(ids: np.ndarray) -> np.ndarray:
    """(N,k) expert ids -> (N,) uint64 key of the sorted set (8 bits per id).

    k must be <= 8 so the key fits in u64. ids are original expert ids.
    """
    ids = np.asarray(ids, dtype=np.int64)
    n, k = ids.shape
    assert k <= 8, f"top-k {k} exceeds 8 ids per u64 set key"
    s = np.sort(ids, axis=1)
    key = np.zeros(n, dtype=np.uint64)
    for j in range(k):
        key |= s[:, j].astype(np.uint64) << np.uint64(8 * j)
    return key


def decode_set_key(key: int) -> list[int]:
    """Inverse of encode_topk_sets: always returns k=8 ids (0 is a valid id)."""
    return [int((key >> np.uint64(8 * j)) & np.uint64(0xFF)) for j in range(8)]


def eval_set_islands_heldout(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    set_keys: np.ndarray,
    islands_by_set: dict[int, list[Island]],
    held_mask: np.ndarray,
) -> dict:
    """Held-out metrics for set-islands.

    exact      = row covered by exactly one set-island and it is the true set
    ambiguous  = row covered by islands of >=2 distinct sets
    wrong      = row covered by exactly one set-island but it is not the true set
    """
    idx = np.where(held_mask)[0]
    xlo = z_lo[idx]
    xhi = z_hi[idx]
    keys = set_keys[idx]
    n = len(idx)

    masks: dict[int, np.ndarray] = {}
    for sk, isls in islands_by_set.items():
        if not isls:
            continue
        m = np.zeros(n, dtype=bool)
        for isl in isls:
            m |= _cube_contains(xlo, xhi, isl.care_lo, isl.care_hi, isl.val_lo, isl.val_hi)
        if m.any():
            masks[int(sk)] = m

    ks = np.array(sorted(masks.keys()), dtype=np.uint64)
    M = np.stack([masks[int(k)] for k in ks]) if len(ks) else np.zeros((0, n), bool)
    cover_cnt = M.sum(axis=0) if len(ks) else np.zeros(n, dtype=np.int64)

    key_to_i = {int(k): i for i, k in enumerate(ks)}
    true_i = np.array([key_to_i.get(int(k), -1) for k in keys], dtype=np.int64)
    ar = np.arange(n)
    covered_by_true = np.where(
        true_i >= 0, M[np.clip(true_i, 0, None), ar], False
    ) if len(ks) else np.zeros(n, dtype=bool)

    exact = (cover_cnt == 1) & covered_by_true
    ambiguous = cover_cnt > 1
    wrong = (cover_cnt == 1) & ~covered_by_true
    decided = exact | wrong

    processed = set(int(k) for k in ks)
    true_in_processed = np.array([int(k) in processed for k in keys], dtype=bool)

    return {
        "heldout_tokens": int(n),
        "sets_with_islands": int(len(ks)),
        "token_any_island": float((cover_cnt > 0).mean()) if n else 0.0,
        "token_exact": float(exact.mean()) if n else 0.0,
        "token_ambiguous": float(ambiguous.mean()) if n else 0.0,
        "token_wrong": float(wrong.mean()) if n else 0.0,
        "precision_on_decided": float(exact.sum() / max(decided.sum(), 1)),
        "exact_among_processed": float(
            (exact & true_in_processed).sum() / max(true_in_processed.sum(), 1)
        ),
        "true_set_processed_frac": float(true_in_processed.mean()) if n else 0.0,
    }


def filter_sets_by_heldout(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    set_keys: np.ndarray,
    islands_by_set: dict[int, list[Island]],
    held_mask: np.ndarray,
    min_precision: float = 0.9,
    min_coverage: int = 8,
) -> tuple[dict[int, list[Island]], dict[int, dict]]:
    """Keep only set-islands whose held-out precision clears the bar.

    precision = P(true set == S | an island of S fires on the row).
    Returns (filtered islands, per-set {precision, coverage}).
    """
    idx = np.where(held_mask)[0]
    xlo = z_lo[idx]
    xhi = z_hi[idx]
    keys = set_keys[idx]
    kept: dict[int, list[Island]] = {}
    report: dict[int, dict] = {}
    for sk, isls in islands_by_set.items():
        if not isls:
            continue
        m = np.zeros(len(idx), dtype=bool)
        for isl in isls:
            m |= _cube_contains(xlo, xhi, isl.care_lo, isl.care_hi, isl.val_lo, isl.val_hi)
        cov = int(m.sum())
        if cov == 0:
            report[sk] = {"precision": 0.0, "coverage": 0}
            continue
        prec = float((keys[m] == sk).mean())
        report[sk] = {"precision": prec, "coverage": cov}
        if prec >= min_precision and cov >= min_coverage:
            kept[sk] = isls
    return kept, report


def load_layer_inputs(work_dir: str, layer: int, hidden_dim: int = 2048):
    """Load hidden memmap + reconstructed labels."""
    hpath = os.path.join(work_dir, f"cap_L{layer}_hidden.f32")
    nbytes = os.path.getsize(hpath)
    n = nbytes // (4 * hidden_dim)
    H = np.memmap(hpath, dtype=np.float32, mode="r", shape=(n, hidden_dim))

    ids_path = os.path.join(work_dir, f"cap_L{layer}_topk_ids")
    shp = np.load(ids_path + "_shape.npy")
    n2, k = int(shp[0]), int(shp[1])
    assert n2 == n, f"hidden/labels row mismatch: {n} vs {n2}"
    ids = np.fromfile(ids_path + ".raw", dtype=np.int8).reshape(n, k).astype(np.int64)

    probs_path = os.path.join(work_dir, f"cap_L{layer}_topk_probs")
    probs = np.fromfile(probs_path + ".raw", dtype=np.float16).reshape(n, k).astype(np.float32)
    return H, ids, probs


def binarize_layer(H, dims: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Same transform as runtime: hidden[dims[b]] >= thresholds[b]."""
    b = (H[:, dims] >= thresholds).astype(np.uint8)
    return _bits_to_u64(b)


def encode_expert_bitmasks(ids: np.ndarray, n_experts: int = 64) -> np.ndarray:
    """(N, k) expert ids -> (N,) uint64 exact boolean mask (bit e = 1 iff e active)."""
    if n_experts > 64:
        raise ValueError(f"encode_expert_bitmasks supports up to 64 experts, got {n_experts}")
    ids = np.asarray(ids, dtype=np.uint64)
    mask = np.zeros(len(ids), dtype=np.uint64)
    for j in range(ids.shape[1]):
        mask |= np.uint64(1) << ids[:, j]
    return mask


def encode_expert_bitmasks_128(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, k) expert ids in 0..127 -> (lo, hi) uint64 exact boolean masks."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    lo = np.zeros(n, dtype=np.uint64)
    hi = np.zeros(n, dtype=np.uint64)
    for j in range(ids.shape[1]):
        col = ids[:, j]
        m_lo = (col >= 0) & (col < 64)
        m_hi = (col >= 64) & (col < 128)
        lo[m_lo] |= np.uint64(1) << col[m_lo].astype(np.uint64)
        hi[m_hi] |= np.uint64(1) << (col[m_hi] - 64).astype(np.uint64)
    return lo, hi


def build_hybrid_features(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    src_ids: np.ndarray,
    mode: str = "hybrid_128",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Assemble packed (lo, hi, n_bits) boolean features for cross-layer indexing.

    Modes:
      - 'z_128':      128-bit binarized hidden state (lo=z_lo, hi=z_hi)
      - 'emask_64':   64-bit exact active expert bitmask of source layer
      - 'hybrid_128': lo=top-64 MI hidden bits (z_lo), hi=exact 64-bit e_mask
    """
    if mode == "z_128":
        return z_lo.astype(np.uint64, copy=False), z_hi.astype(np.uint64, copy=False), 128
    emask = encode_expert_bitmasks(src_ids)
    if mode == "emask_64":
        return emask, np.zeros_like(emask), 64
    if mode == "hybrid_128":
        return z_lo.astype(np.uint64, copy=False), emask, 128
    raise ValueError(f"unknown feature mode: {mode}")


def unpack_u64_to_bits(lo: np.ndarray, hi: np.ndarray, n_bits: int) -> np.ndarray:
    """(N,) u64 lanes (variable-indexed LSB-first) -> (N, n_bits) uint8 {0,1}."""
    n = len(lo)
    out = np.empty((n, n_bits), dtype=np.uint8)
    lo_n = min(n_bits, 64)
    for j in range(lo_n):
        out[:, j] = ((lo >> np.uint64(j)) & np.uint64(1)).astype(np.uint8)
    for j in range(64, n_bits):
        out[:, j] = ((hi >> np.uint64(j - 64)) & np.uint64(1)).astype(np.uint8)
    return out


def _expert_bit_stats(
    X_bits: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Precompute per-bit conditional positive rates for one expert."""
    Xf = X_bits.astype(np.float32, copy=False)
    yf = y.astype(np.float32, copy=False)
    n = float(len(y))
    base = float(yf.mean())
    x_sum = Xf.sum(axis=0)
    xy_sum = Xf.T @ yf
    c1 = x_sum + 1e-6
    c0 = (n - x_sum) + 1e-6
    p1 = xy_sum / c1
    p0 = (float(yf.sum()) - xy_sum) / c0
    return p1, p0, base, c1 / n, c0 / n


def _per_expert_drop_order(
    X_bits: np.ndarray,
    y: np.ndarray,
    seed_bits: np.ndarray | None = None,
    precomputed: tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray] | None = None,
) -> list[int]:
    """Order variables from LEAST to MOST predictive for binary target y.

    Variables with lowest |P(y=1|x_v=1) - P(y=1|x_v=0)| * sqrt(p*(1-p))
    are attempted for dropping first, preserving the highest-signal bits.
    If `seed_bits` is provided, uses the signed lift of the seed's bit value
    so zero-bits of sparse one-hot/k-hot features (e.g. inactive experts)
    are dropped before active expert bits that strongly predict y.
    """
    if precomputed is not None:
        p1, p0, base, f1, f0 = precomputed
    else:
        p1, p0, base, f1, f0 = _expert_bit_stats(X_bits, y)

    if seed_bits is not None:
        sb = seed_bits.astype(bool)
        lift = np.where(sb, p1 - base, p0 - base)
        freq = np.where(sb, f1, f0)
        score = lift * np.sqrt(np.clip(freq, 1e-6, 1.0))
    else:
        score = np.abs(p1 - p0) * np.sqrt(np.clip(f1 * f0, 1e-6, 0.25))
    return np.argsort(score).tolist()


import ctypes as _ctypes
import subprocess as _subprocess

_FAST_CUBE_FN = None
_FAST_CUBE_PROBED = False


def _load_fast_cube():
    global _FAST_CUBE_FN, _FAST_CUBE_PROBED
    if _FAST_CUBE_PROBED:
        return _FAST_CUBE_FN
    _FAST_CUBE_PROBED = True
    here = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(here, '_fast_cube.so')
    c_path = os.path.join(here, '_fast_cube.c')
    if not os.path.exists(so_path) and os.path.exists(c_path):
        try:
            _subprocess.run(
                ['gcc', '-O3', '-march=native', '-shared', '-fPIC', c_path, '-o', so_path, '-lm'],
                check=True, stdout=_subprocess.DEVNULL, stderr=_subprocess.DEVNULL,
            )
        except Exception:
            return None
    if not os.path.exists(so_path):
        return None
    try:
        lib = _ctypes.CDLL(so_path)
        fn = lib.grow_soft_cube_fast
        fn.argtypes = [
            _ctypes.c_int, _ctypes.c_int,
            _ctypes.c_void_p, _ctypes.c_void_p,
            _ctypes.c_void_p, _ctypes.c_void_p,
            _ctypes.c_void_p, _ctypes.c_void_p, _ctypes.c_void_p,
            _ctypes.c_double, _ctypes.c_int, _ctypes.c_double,
            _ctypes.c_void_p, _ctypes.c_void_p,
        ]
        fn.restype = None
        _FAST_CUBE_FN = fn
    except Exception:
        _FAST_CUBE_FN = None
    return _FAST_CUBE_FN


def _build_sparse_cube_ctx(X_T: np.ndarray):
    """Precompute per-row popcount + per-bit CSR ones lists once per layer."""
    X_T = np.ascontiguousarray(X_T, dtype=np.uint8)
    n_bits, _n_rows = X_T.shape
    row_pop = np.ascontiguousarray(X_T.sum(axis=0, dtype=np.uint8))
    offs = [0]
    idxs = []
    for v in range(n_bits):
        nz = np.flatnonzero(X_T[v]).astype(np.int32)
        idxs.append(nz)
        offs.append(offs[-1] + len(nz))
    ones_off = np.ascontiguousarray(np.array(offs, dtype=np.int32))
    ones_idx = np.ascontiguousarray(np.concatenate(idxs) if idxs else np.empty(0, dtype=np.int32))
    return X_T, row_pop, ones_off, ones_idx


def grow_soft_cube(
    seed_bits: np.ndarray,
    X_bits: np.ndarray,
    y: np.ndarray,
    min_purity: float = 0.85,
    var_order: list[int] | None = None,
    passes: int = 1,
    wilson_z: float = 0.0,
    X_T: np.ndarray | None = None,
    fast_ctx: tuple | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Greedy soft-purity cube expansion using O(N) incremental mismatch counts.

    Drops literals in `var_order` (least-informative first) as long as the
    cube's train purity (or Wilson lower bound when wilson_z > 0) stays
    >= `min_purity`. Pass pre-transposed contiguous `X_T` of shape (n_bits, N)
    for ~10x faster cache-friendly bit iteration.

    Returns (care_lo, care_hi, val_lo, val_hi, pos_count, total_count).
    """
    if fast_ctx is not None:
        fn = _load_fast_cube()
        if fn is not None:
            c_XT, c_pop, c_off, c_idx = fast_ctx
            n_bits, n_rows = c_XT.shape
            sb_c = np.ascontiguousarray(seed_bits, dtype=np.uint8)
            y_c = np.ascontiguousarray(y, dtype=np.uint8)
            ord_c = np.ascontiguousarray(
                var_order if var_order is not None else list(range(n_bits - 1, -1, -1)),
                dtype=np.int32,
            )
            out_u64 = np.zeros(4, dtype=np.uint64)
            out_cnt = np.zeros(2, dtype=np.int32)
            fn(
                n_bits, n_rows,
                c_XT.ctypes.data, c_pop.ctypes.data,
                c_off.ctypes.data, c_idx.ctypes.data,
                y_c.ctypes.data, sb_c.ctypes.data, ord_c.ctypes.data,
                float(min_purity), int(max(1, passes)), float(wilson_z),
                out_u64.ctypes.data, out_cnt.ctypes.data,
            )
            return (
                int(out_u64[0]), int(out_u64[1]),
                int(out_u64[2]), int(out_u64[3]),
                int(out_cnt[0]), int(out_cnt[1]),
            )

    if X_T is None:
        X_T = np.ascontiguousarray(X_bits.T)
    n_bits, n_rows = X_T.shape
    sb = np.asarray(seed_bits, dtype=np.uint8)
    mism_T = (X_T != sb[:, None])  # (n_bits, N) C-contiguous bool
    mism_cnt = mism_T.sum(axis=0, dtype=np.int16)

    in_cube = mism_cnt == 0
    cur_tot = int(in_cube.sum())
    cur_pos = int((in_cube & y).sum())
    if cur_tot == 0 or (cur_pos / cur_tot) < min_purity:
        return 0, 0, 0, 0, 0, 0

    order = var_order if var_order is not None else list(range(n_bits - 1, -1, -1))
    active = np.ones(n_bits, dtype=bool)
    y_u8 = y.astype(np.bool_, copy=False)

    for _ in range(max(1, passes)):
        dropped_any = False
        for v in order:
            if not active[v]:
                continue
            mv = mism_T[v]  # contiguous 1D view (N,)
            newly_in = (mism_cnt == 1) & mv
            add_tot = int(np.count_nonzero(newly_in))
            if add_tot == 0:
                active[v] = False
                mism_cnt -= mv
                dropped_any = True
                continue
            add_pos = int(np.count_nonzero(newly_in & y_u8))
            new_tot = cur_tot + add_tot
            new_pos = cur_pos + add_pos
            if wilson_z > 0.0:
                metric = wilson_lower_bound(new_pos, new_tot, z=wilson_z)
            else:
                metric = new_pos / new_tot
            if metric >= min_purity:
                active[v] = False
                mism_cnt -= mv
                cur_tot = new_tot
                cur_pos = new_pos
                dropped_any = True
        if not dropped_any:
            break

    care_lo = care_hi = val_lo = val_hi = 0
    for v in range(n_bits):
        if not active[v]:
            continue
        if v < 64:
            bit = 1 << v
            care_lo |= bit
            if sb[v]:
                val_lo |= bit
        else:
            bit = 1 << (v - 64)
            care_hi |= bit
            if sb[v]:
                val_hi |= bit
    return care_lo, care_hi, val_lo, val_hi, cur_pos, cur_tot


def extract_prefetch_islands(
    z_lo: np.ndarray,
    z_hi: np.ndarray,
    target_ids: np.ndarray,
    n_bits: int,
    train_mask: np.ndarray,
    n_experts: int = 64,
    min_purity: float = 0.85,
    max_islands_per_expert: int = 16,
    min_token_support: int = 24,
    max_train_rows: int = 24000,
    max_seeds: int = 256,
    wilson_z: float = 1.6448536269514722,
    seed: int = 42,
) -> tuple[dict[int, list[Island]], dict]:
    """Extract soft-purity cross-layer prefetch islands for every target expert.

    Each island is tagged with its exact full-train empirical purity and
    Wilson score lower bound (`confidence`) so the runtime prefetcher can
    rank and admission-gate disk reads cleanly.
    """
    tr_idx = np.where(train_mask)[0]
    full_lo = z_lo[tr_idx]
    full_hi = z_hi[tr_idx]
    full_ids = target_ids[tr_idx]

    if len(tr_idx) > max_train_rows:
        rng = np.random.default_rng(seed)
        sub_sel = np.sort(rng.choice(len(tr_idx), max_train_rows, replace=False))
        sub_lo = full_lo[sub_sel]
        sub_hi = full_hi[sub_sel]
        sub_ids = full_ids[sub_sel]
    else:
        sub_lo, sub_hi, sub_ids = full_lo, full_hi, full_ids

    X_sub = unpack_u64_to_bits(sub_lo, sub_hi, n_bits)
    X_sub_T = np.ascontiguousarray(X_sub.T)
    fast_ctx = _build_sparse_cube_ctx(X_sub_T) if _load_fast_cube() is not None else None
    islands_by_expert: dict[int, list[Island]] = {}
    total_islands = 0
    care_lens: list[int] = []

    for e in range(n_experts):
        y_sub = (sub_ids == e).any(axis=1)
        n_pos_sub = int(y_sub.sum())
        if n_pos_sub < min_token_support:
            continue

        y_full = (full_ids == e).any(axis=1)
        pos_idx = np.where(y_sub)[0]

        # Prioritize most frequent positive minterms as seeds
        pos_key = np.stack([sub_lo[pos_idx], sub_hi[pos_idx]], axis=1).view(
            np.dtype((np.void, 16))
        ).ravel()
        _, first_pos, counts = np.unique(pos_key, return_index=True, return_counts=True)
        seed_order = pos_idx[first_pos[np.argsort(-counts)]]

        bit_stats = _expert_bit_stats(X_sub, y_sub)
        covered_sub = np.zeros(len(sub_lo), dtype=bool)
        ex_islands: list[Island] = []
        tried = 0
        consecutive_fails = 0
        max_consecutive_fails = 16

        for si in seed_order:
            if (
                len(ex_islands) >= max_islands_per_expert
                or tried >= max_seeds
                or consecutive_fails >= max_consecutive_fails
            ):
                break
            if covered_sub[si]:
                continue
            tried += 1
            sb = X_sub[si]
            v_order = _per_expert_drop_order(
                X_sub, y_sub, seed_bits=sb, precomputed=bit_stats,
            )
            cl, ch, vl, vh, _p, _t = grow_soft_cube(
                sb, X_sub, y_sub, min_purity=min_purity, var_order=v_order,
                passes=1, X_T=X_sub_T, fast_ctx=fast_ctx,
            )
            if cl == 0 and ch == 0:
                consecutive_fails += 1
                continue

            # Quick sub-train check before scanning full_lo
            in_sub = _cube_contains(sub_lo, sub_hi, cl, ch, vl, vh)
            new_pos_sub = int(np.count_nonzero(in_sub & y_sub & ~covered_sub))
            if new_pos_sub < max(4, min_token_support // 4):
                consecutive_fails += 1
                continue

            # Verify exact purity & support on FULL train split
            in_full = _cube_contains(full_lo, full_hi, cl, ch, vl, vh)
            tot_full = int(np.count_nonzero(in_full))
            if tot_full < min_token_support:
                consecutive_fails += 1
                continue
            pos_full = int(np.count_nonzero(in_full & y_full))
            if pos_full < min_token_support:
                consecutive_fails += 1
                continue
            pur = pos_full / tot_full
            if pur < min_purity:
                consecutive_fails += 1
                continue
            conf = wilson_lower_bound(pos_full, tot_full, z=wilson_z)

            consecutive_fails = 0
            covered_sub |= in_sub
            ex_islands.append(
                Island(
                    care_lo=cl,
                    care_hi=ch,
                    val_lo=vl,
                    val_hi=vh,
                    support=tot_full,
                    token_support=pos_full,
                    purity=pur,
                    confidence=conf,
                )
            )
            care_lens.append(bin(cl).count("1") + bin(ch).count("1"))

        if ex_islands:
            islands_by_expert[e] = ex_islands
            total_islands += len(ex_islands)

    stats = {
        "n_experts_indexed": len(islands_by_expert),
        "total_islands": total_islands,
        "mean_care_bits": float(np.mean(care_lens)) if care_lens else 0.0,
        "index_bytes_exdr": total_islands * 48,
        "min_purity": min_purity,
        "n_bits": n_bits,
    }
    return islands_by_expert, stats


__all__ = [
    "ISLAND_WEIGHT",
    "Island",
    "binarize_layer",
    "build_hybrid_features",
    "decode_set_key",
    "encode_expert_bitmasks",
    "encode_expert_bitmasks_128",
    "encode_topk_sets",
    "eval_islands_heldout",
    "eval_set_islands_heldout",
    "extract_expert_islands",
    "extract_prefetch_islands",
    "filter_sets_by_heldout",
    "grow_soft_cube",
    "load_layer_inputs",
    "unpack_u64_to_bits",
    "wilson_lower_bound",
]
