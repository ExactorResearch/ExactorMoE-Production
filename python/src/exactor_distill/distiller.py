"""MoERouterDistiller: synthesize per-expert ESOP rules via exactor-py.

Uses `exactor.simplify_esop` (the GXOR/ESOP engine in exactor-core-v128) to
produce compact XOR-label rules. Implements the temperature-based support
pruning pattern from micromind-ai-v2/backend/rule_simplifier.py at the Python
level, since the core does not expose a temperature parameter.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np


def _esop_worker(job):
    """Run simplify_esop in a worker process; return plain picklable tuples."""
    import exactor as _ex

    names, lo_list, hi_list, dc_lo_list, dc_hi_list = job
    result = _ex.simplify_esop(names, lo_list, hi_list, dc_lo_list, dc_hi_list)
    raw_rules = result.get("rules", []) if isinstance(result, dict) else result
    out = []
    for r in raw_rules:
        xors = [
            (int(a), int(b), int(c))
            for a, b, c in (getattr(r, "xor_factors", []) or [])
        ]
        out.append(
            (
                int(getattr(r, "pos_lo", 0)),
                int(getattr(r, "pos_hi", 0)),
                int(getattr(r, "neg_lo", 0)),
                int(getattr(r, "neg_hi", 0)),
                bool(getattr(r, "from_sop", False)),
                xors,
            )
        )
    return out


def _tuples_to_rule_views(tuples):
    """Rebuild rule-like views from worker tuples for PackedRule.from_compiled."""
    views = []
    for pos_lo, pos_hi, neg_lo, neg_hi, _from_sop, xors in tuples:
        views.append(
            SimpleNamespace(
                pos_lo=pos_lo,
                pos_hi=pos_hi,
                neg_lo=neg_lo,
                neg_hi=neg_hi,
                xor_factors=xors,
                weight=1.0,
            )
        )
    return views

try:
    import exactor  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "exactor-py must be installed (maturin develop in exactor-py/) "
        "before using MoERouterDistiller"
    ) from exc

from .binarizer import (
    ActivationBinarizer,
    eval_rule,
    pack_minterms_lohi,
    packed_to_lohi,
)
from .rules_format import PackedRule, pack_rules_blob


@dataclass
class ExpertPlan:
    """Distillation result for one MoE layer."""

    layer_id: int
    n_bits: int
    binarizer_state: dict
    surviving: dict[int, list[PackedRule]] = field(default_factory=dict)
    expert_remap: dict[int, int] = field(default_factory=dict)
    pruned: list[int] = field(default_factory=list)
    n_experts_orig: int = 0
    n_experts_new: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

    def rules_blob(self) -> bytes:
        rules: list[PackedRule] = []
        for new_idx in sorted(self.surviving):
            for r in self.surviving[new_idx]:
                r.expert_idx = new_idx
                rules.append(r)
        return pack_rules_blob(rules, n_bits=self.n_bits)


def temperature_to_min_support(temperature: float) -> float:
    """Map temperature to a minimum-support threshold (micromind pattern).

    Same formula as micromind-ai-v2 rule_simplifier.temperature_to_params:
    min_support = 0.0001 * 10^(3.5*t) for t in [0,1]. A rule is kept only if
    the fraction of the expert's positive rows it covers meets this threshold.
    t=0 disables pruning; t=1 keeps only rules covering >=31.6% of positives.
    """
    t = min(1.0, max(0.0, float(temperature)))
    return 0.0001 * (10.0 ** (3.5 * t))


def temperature_to_dc_params(temperature: float) -> tuple[int, int]:
    """Map temperature to don't-care generation params (micromind pattern).

    Returns (flip_bits, dc_max): each positive minterm gets `flip_bits`
    random bit flips as don't-care candidates, capped at `dc_max`.
    t=0 disables don't-cares (pure memorization baseline).
    """
    t = min(1.0, max(0.0, float(temperature)))
    flip_bits = int(round(t * 24))
    dc_max = int(t * 120_000)
    return flip_bits, dc_max


def _dc_candidates(
    pos_lo: np.ndarray,
    pos_hi: np.ndarray | None,
    packed: np.ndarray,
    y_full: np.ndarray,
    n_bits: int,
    flip_bits: int,
    dc_max: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Hamming-1 don't-care candidates around positive minterms.

    Flips `flip_bits` random variable positions per positive minterm,
    excluding candidates observed as negatives for this expert and
    members of the ON-set itself. Returns (lo, hi|None) u64 arrays in
    packed order, capped at dc_max.
    """
    if flip_bits <= 0 or dc_max <= 0 or len(pos_lo) == 0:
        return np.zeros(0, dtype=np.uint64), None

    rng = np.random.default_rng(seed)
    m = len(pos_lo)
    hi0 = pos_hi if pos_hi is not None else np.zeros(m, dtype=np.uint64)
    pos_key = set(
        (int(h) << 64) | int(l) for l, h in zip(pos_lo.tolist(), hi0.tolist())
    )

    # observed negatives for this expert -> u128 key set
    neg_packed = packed[~y_full]
    nlo, nhi = packed_to_lohi(neg_packed)
    nhi = nhi if nhi is not None else np.zeros(len(nlo), dtype=np.uint64)
    neg_key = set(
        (int(h) << 64) | int(l) for l, h in zip(nlo.tolist(), nhi.tolist())
    )

    # (minterm, var) flip pairs; duplicate vars in one minterm are harmless
    # (they reproduce the original minterm, excluded via pos_key)
    src = np.repeat(np.arange(m, dtype=np.int64), flip_bits)
    var = rng.integers(0, n_bits, size=len(src))
    bitpos = n_bits - 1 - var
    lane1 = bitpos >= 64
    bit = np.where(lane1, bitpos - 64, bitpos).astype(np.uint64)
    mask = np.uint64(1) << bit

    plo = pos_lo.astype(np.uint64)[src]
    phi = hi0.astype(np.uint64)[src]
    lo = plo ^ np.where(lane1, np.uint64(0), mask)
    hi = phi ^ np.where(lane1, mask, np.uint64(0))

    # dedup candidates
    key = np.stack([lo, hi], axis=1).view(np.dtype((np.void, 16))).ravel()
    uniq = np.unique(key)
    uv = uniq.view(np.uint64).reshape(-1, 2)
    ulo, uhi = uv[:, 0], uv[:, 1]

    # exclude ON-set members and observed negatives
    keep = np.ones(len(ulo), dtype=bool)
    for i in range(len(ulo)):
        k = (int(uhi[i]) << 64) | int(ulo[i])
        if k in pos_key or k in neg_key:
            keep[i] = False
    ulo, uhi = ulo[keep], uhi[keep]

    if len(ulo) > dc_max:
        sel = rng.choice(len(ulo), dc_max, replace=False)
        sel.sort()
        ulo, uhi = ulo[sel], uhi[sel]

    if n_bits <= 64 and not np.any(uhi):
        return ulo, None
    return ulo, uhi


def _rule_support(packed: np.ndarray, rule, n_bits: int = 64) -> int:
    """Count rows covered by a compiled rule (positive or not)."""
    return int(np.count_nonzero(eval_rule(packed, rule, n_bits=n_bits)))


def _dedup_minterms(packed: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Unique (lo,hi) minterms preserving first-seen order."""
    lo, hi = packed_to_lohi(packed)
    lo_arr = np.asarray(lo, dtype=np.uint64)
    if hi is None:
        uniq, idx = np.unique(lo_arr, return_index=True)
        return uniq[np.argsort(idx)], None
    hi_arr = np.asarray(hi, dtype=np.uint64)
    key = np.empty(len(lo_arr), dtype=[("lo", "<u8"), ("hi", "<u8")])
    key["lo"] = lo_arr
    key["hi"] = hi_arr
    uniq, idx = np.unique(key, return_index=True)
    u = uniq[np.argsort(idx)]
    return u["lo"], u["hi"]


class MoERouterDistiller:
    """Distill a MoE router into per-expert ESOP rules."""

    def __init__(
        self,
        n_bits: int = 64,
        temperature: float = 0.15,
        min_rate: float = 0.001,
        max_minterms_per_expert: int = 200_000,
        variable_names: list[str] | None = None,
        eval_rows: int = 32768,
        eval_agreement: bool = True,
        esop_workers: int = 0,
        keep_experts: int = 0,
        agreement_rows: int = 2048,
        dc_temperature: float = 0.0,
    ):
        self.n_bits = n_bits
        self.temperature = temperature
        self.dc_temperature = dc_temperature
        self.dc_flip_bits, self.dc_max = temperature_to_dc_params(dc_temperature)
        self.min_rate = min_rate
        self.max_minterms_per_expert = max_minterms_per_expert
        self.eval_rows = eval_rows
        self.eval_agreement = eval_agreement
        self.esop_workers = esop_workers or min(6, os.cpu_count() or 1)
        self.keep_experts = keep_experts
        self.agreement_rows = agreement_rows
        self.variable_names = variable_names or [f"b{i}" for i in range(n_bits)]
        self.min_support = temperature_to_min_support(temperature)

    def distill_layer(
        self,
        H: np.ndarray,
        top_k_experts: np.ndarray,
        top_k_weights: np.ndarray,
        n_experts: int,
        layer_id: int = 0,
        binarizer_state: dict | None = None,
    ) -> ExpertPlan:
        H = np.asarray(H, dtype=np.float32)
        top_k_experts = np.asarray(top_k_experts)
        top_k_weights = np.asarray(top_k_weights, dtype=np.float32)

        if binarizer_state is not None:
            binarizer = ActivationBinarizer.from_state_dict(binarizer_state)
        else:
            binarizer = ActivationBinarizer(n_bits=self.n_bits)
            binarizer.fit(H, top_k_experts[:, 0])
        packed = binarizer.transform_packed(H)

        # fixed random subset for support/weight evaluation (keeps runtime
        # bounded on large token counts; statistically representative)
        if len(packed) > self.eval_rows:
            sel = np.random.default_rng(0).choice(len(packed), self.eval_rows, replace=False)
            sel.sort()
            packed_e = packed[sel]
            top_k_e = top_k_experts[sel]
            w_e = top_k_weights[sel]
        else:
            packed_e, top_k_e, w_e = packed, top_k_experts, top_k_weights

        plan = ExpertPlan(
            layer_id=layer_id,
            n_bits=self.n_bits,
            binarizer_state=binarizer.state_dict(),
            n_experts_orig=n_experts,
        )

        surviving_old: dict[int, list[PackedRule]] = {}
        stats_terms: list[int] = []
        stats_xor: list[int] = []

        # Phase 1: per-expert eval masks + positive minterm jobs
        jobs: dict[int, tuple] = {}
        eval_masks: dict[int, tuple] = {}
        usage: dict[int, float] = {}
        for exp_id in range(n_experts):
            in_topk = top_k_e == exp_id
            y_eval = np.any(in_topk, axis=1)
            usage[exp_id] = float(y_eval.mean())
            if float(y_eval.mean()) < self.min_rate:
                plan.pruned.append(exp_id)
                continue
            w_pos = np.where(in_topk, w_e, 0.0).sum(axis=1)
            eval_masks[exp_id] = (in_topk, y_eval, w_pos)

            in_topk_full = top_k_experts == exp_id
            y_full = np.any(in_topk_full, axis=1)
            pos_lo, pos_hi = _dedup_minterms(packed[y_full])
            if pos_lo.size == 0:
                plan.pruned.append(exp_id)
                continue
            if pos_lo.size > self.max_minterms_per_expert:
                rng = np.random.default_rng(0)
                sel = rng.choice(pos_lo.size, self.max_minterms_per_expert, replace=False)
                pos_lo = pos_lo[sel]
                pos_hi = pos_hi[sel] if pos_hi is not None else None

            lo_list, hi_list = pack_minterms_lohi(pos_lo, pos_hi)
            dc_lo_l = dc_hi_l = None
            if self.dc_flip_bits > 0 and self.dc_max > 0:
                dc_lo, dc_hi = _dc_candidates(
                    pos_lo, pos_hi, packed, y_full, self.n_bits,
                    self.dc_flip_bits, self.dc_max, seed=1000 + exp_id,
                )
                if len(dc_lo):
                    dc_lo_l, dc_hi_l = pack_minterms_lohi(dc_lo, dc_hi)
            jobs[exp_id] = (self.variable_names, lo_list, hi_list, dc_lo_l, dc_hi_l)

        # Usage-based pruning: keep only the top-`keep_experts` most-used experts
        if self.keep_experts and 0 < self.keep_experts < len(jobs):
            ranked = sorted(jobs, key=lambda e: usage.get(e, 0.0), reverse=True)
            keep_set = set(ranked[: self.keep_experts])
            for exp_id in ranked[self.keep_experts :]:
                plan.pruned.append(exp_id)
            jobs = {e: j for e, j in jobs.items() if e in keep_set}

        # Phase 2: ESOP synthesis, parallel across experts
        results: dict[int, list] = {}
        items = sorted(jobs.items())
        workers = self.esop_workers
        if workers > 1 and len(items) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_esop_worker, job): exp_id for exp_id, job in items}
                done = 0
                for fut in as_completed(futs):
                    exp_id = futs[fut]
                    try:
                        results[exp_id] = fut.result()
                    except Exception as exc:
                        print(f"    layer {layer_id} expert {exp_id}: ESOP failed: {exc}")
                        results[exp_id] = []
                    done += 1
                    if done % 8 == 0 or done == len(items):
                        print(f"    layer {layer_id}: ESOP synthesis {done}/{len(items)} experts")
        else:
            for exp_id, job in items:
                results[exp_id] = _esop_worker(job)

        # Phase 3: support filter + weight calibration
        for exp_id, raw_tuples in results.items():
            if not raw_tuples:
                plan.pruned.append(exp_id)
                continue
            in_topk, y_eval, w_pos = eval_masks[exp_id]
            n_pos = max(1, int(y_eval.sum()))
            compiled: list[PackedRule] = []
            for view in _tuples_to_rule_views(raw_tuples):
                fires = eval_rule(packed_e, view, n_bits=self.n_bits)
                pos_fire = fires & y_eval
                frac = float(np.count_nonzero(pos_fire)) / n_pos
                if self.temperature <= 0.0 or frac >= self.min_support:
                    vals = w_pos[fires & (w_pos > 0)]
                    w = float(np.clip(vals.mean(), 1e-4, 1.0)) if vals.size else 1.0
                    pr = PackedRule.from_compiled(view, weight=w)
                    pr.n_bits = self.n_bits
                    compiled.append(pr)
            if not compiled:
                plan.pruned.append(exp_id)
                continue

            surviving_old[exp_id] = compiled
            stats_terms.append(len(compiled))
            stats_xor.append(sum(len(r.xor_factors) for r in compiled))

        new_idx = 0
        for old_id in sorted(surviving_old):
            plan.expert_remap[old_id] = new_idx
            plan.surviving[new_idx] = surviving_old[old_id]
            new_idx += 1
        plan.n_experts_new = new_idx
        agree = None
        if self.eval_agreement:
            ar = min(self.agreement_rows, len(packed_e))
            agree = self._train_agreement(
                packed_e[:ar], top_k_e[:ar], plan
            )
        plan.stats = {
            "esop_terms_total": int(sum(stats_terms)),
            "xor_factors_total": int(sum(stats_xor)),
            "rules_per_expert_mean": float(np.mean(stats_terms)) if stats_terms else 0.0,
            "min_support": self.min_support,
            "temperature": self.temperature,
            "topk_agreement_train": agree,
            "expert_usage": {int(k): float(v) for k, v in usage.items()},
        }
        return plan

    @staticmethod
    def _train_agreement(packed, top_k_ids, plan) -> float:
        """Mean |rule_topk ∩ orig_topk| / k on the eval subset (train agreement)."""
        from .binarizer import eval_rule

        n_new = plan.n_experts_new
        k = top_k_ids.shape[1]
        if n_new == 0 or len(packed) == 0:
            return 0.0
        scores = np.full((len(packed), n_new), -np.inf, dtype=np.float32)
        for new_idx, rules in plan.surviving.items():
            best = np.full(len(packed), -np.inf, dtype=np.float32)
            for r in rules:
                fires = eval_rule(packed, r, n_bits=plan.n_bits)
                best = np.where(fires & (r.weight > best), r.weight, best)
            scores[:, new_idx] = best
        scores = np.where(np.isfinite(scores), scores, -1e9)
        rule_topk = np.argsort(-scores, axis=1)[:, : min(k, n_new)]
        # map original ids -> new ids (-1 for pruned)
        remap = plan.expert_remap
        hits = 0.0
        for i in range(len(packed)):
            orig_new = {remap.get(int(o), -1) for o in top_k_ids[i]}
            orig_new.discard(-1)
            if not orig_new:
                continue
            hits += len(set(int(x) for x in rule_topk[i]) & orig_new) / k
        return float(hits / len(packed))

    @staticmethod
    def _calibrate_weight(
        packed: np.ndarray, rule, in_topk: np.ndarray, top_k_weights: np.ndarray,
        n_bits: int = 64,
    ) -> float:
        fires = eval_rule(packed, rule, n_bits=n_bits)
        if not np.any(fires):
            return 1.0
        w = np.where(in_topk, top_k_weights, 0.0).sum(axis=1)
        vals = w[fires & (w > 0)]
        if vals.size == 0:
            return 1.0
        return float(np.clip(vals.mean(), 1e-4, 1.0))

    def distill_model(
        self,
        layers: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    ) -> dict[int, ExpertPlan]:
        """layers maps layer_id -> (H, topk_ids, topk_w, n_experts)."""
        return {
            layer_id: self.distill_layer(H, ids, w, n_exp, layer_id=layer_id)
            for layer_id, (H, ids, w, n_exp) in layers.items()
        }


__all__ = [
    "ExpertPlan",
    "MoERouterDistiller",
    "temperature_to_min_support",
]
