"""Benchmark: routing agreement, KLD, and size reduction for distilled MoE."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass
class LayerBenchmark:
    layer_id: int
    top1_agreement: float
    topk_agreement: float
    kld_mean: float
    n_samples: int


def _softmax(x: np.ndarray, axis=-1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _kld(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return (p * np.log(p / q)).sum(axis=-1)


def eval_rules_router(
    packed: np.ndarray,
    plan,
    top_k: int,
    n_experts_new: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate distilled rules -> (expert_scores (N,n_new), activated_mask (N,n_new))."""
    from .binarizer import eval_rule

    N = len(packed)
    scores = np.full((N, n_experts_new), -np.inf, dtype=np.float32)
    for new_idx in sorted(plan.surviving):
        best = np.full(N, -np.inf, dtype=np.float32)
        for r in plan.surviving[new_idx]:
            fires = eval_rule(packed, r)
            best = np.where(fires & (r.weight > best), r.weight, best)
        scores[:, new_idx] = best
    # softmax over scores (treat -inf as 0 prob)
    scores = np.where(np.isfinite(scores), scores, -1e9)
    probs = _softmax(scores, axis=-1)
    probs[~np.isfinite(scores)] = 0.0
    return scores, probs


def benchmark_layer(
    plan,
    packed_val: np.ndarray,
    orig_probs: np.ndarray,
    orig_topk_ids: np.ndarray,
    top_k: int,
) -> LayerBenchmark:
    """Compare rule-based routing vs original router on validation data.

    orig_probs: (N, n_experts_orig) softmax probs from original router.
    orig_topk_ids: (N, k) expert ids chosen originally.
    """
    from .binarizer import packed_to_lohi  # noqa: F401  (packed already packed)

    scores, rule_probs = eval_rules_router(
        packed_val, plan, top_k, plan.n_experts_new
    )

    # Map rule probs back to original expert space via remap
    n_orig = plan.n_experts_orig
    mapped = np.zeros((len(packed_val), n_orig), dtype=np.float32)
    for old_id, new_id in plan.expert_remap.items():
        mapped[:, old_id] = rule_probs[:, new_id]

    # renormalize over surviving experts
    s = mapped.sum(axis=1, keepdims=True)
    mapped = np.where(s > 0, mapped / np.maximum(s, 1e-9), 0.0)

    # top-k agreement
    rule_topk = np.argsort(-mapped, axis=1)[:, :top_k]
    agree = np.mean(
        [len(set(rule_topk[i]) & set(orig_topk_ids[i])) / top_k
         for i in range(len(packed_val))]
    )
    top1 = np.mean(rule_topk[:, 0] == orig_topk_ids[:, 0])

    kld = float(np.mean(_kld(orig_probs, mapped + 1e-9)))
    return LayerBenchmark(
        layer_id=plan.layer_id,
        top1_agreement=float(top1),
        topk_agreement=float(agree),
        kld_mean=kld,
        n_samples=len(packed_val),
    )


def file_size_report(paths: list[str]) -> dict[str, int]:
    return {p: os.path.getsize(p) for p in paths}


__all__ = [
    "LayerBenchmark",
    "benchmark_layer",
    "eval_rules_router",
    "file_size_report",
]
