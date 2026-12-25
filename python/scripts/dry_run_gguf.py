#!/usr/bin/env python3
"""Dry-run GGUF surgery on a real MoE file with SYNTHETIC distillation plans.

Validates tensor pruning, expert remap, padding, and exactor tensor injection
on a real quantized GGUF without needing the HF model or real activations.

Usage:
    python scripts/dry_run_gguf.py models/olmoe-1b-7b-0924-q4_k_m.gguf out.gguf
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.distiller import ExpertPlan
from exactor_distill.gguf_surgeon import prune_gguf_experts
from exactor_distill.rules_format import PackedRule


def fake_plan(layer_id: int, n_orig: int = 64, keep_count: int = 32) -> ExpertPlan:
    """Keep every other expert (32 of 64) with a few dummy ESOP rules."""
    keep_old = list(range(0, n_orig, 2))[:keep_count]
    remap = {old: new for new, old in enumerate(keep_old)}
    pruned = [e for e in range(n_orig) if e not in remap]

    surviving = {}
    for new_idx in range(len(keep_old)):
        surviving[new_idx] = [
            PackedRule(pos_lo=0b1010, neg_lo=0b0101, weight=0.8, expert_idx=new_idx,
                       xor_factors=[(0b1111, 0, 1)]),
            PackedRule(pos_lo=0b0011, weight=0.4, expert_idx=new_idx),
        ]
    dims = np.arange(64, dtype=np.uint32) * 7 % 2048
    thr = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    return ExpertPlan(
        layer_id=layer_id,
        n_bits=64,
        binarizer_state={"n_bits": 64, "selected_dims": dims, "thresholds": thr},
        surviving=surviving,
        expert_remap=remap,
        pruned=pruned,
        n_experts_orig=n_orig,
        n_experts_new=len(keep_old),
        stats={"dry_run": True},
    )


def main() -> int:
    inp = sys.argv[1] if len(sys.argv) > 1 else "models/olmoe-1b-7b-0924-q4_k_m.gguf"
    out = sys.argv[2] if len(sys.argv) > 2 else "models/olmoe-dryrun.gguf"

    import gguf

    print(f"[1/3] inspecting {inp}")
    rd = gguf.GGUFReader(inp)
    layer_ids = sorted(
        {int(t.name.split(".")[1]) for t in rd.tensors
         if t.name.startswith("blk.") and ("exps" in t.name or "gate_inp" in t.name)}
    )
    print(f"  MoE layers found: {layer_ids}")
    n_exp = None
    for t in rd.tensors:
        if "ffn_gate_exps" in t.name:
            n_exp = int(t.data.shape[0])  # numpy order: expert axis first
            print(f"  expert axis size (numpy dim0): {n_exp}, byte shape: {t.data.shape}")
            break
    assert n_exp, "no expert tensors found"

    plans = {L: fake_plan(L, n_orig=n_exp) for L in layer_ids}
    print(f"[2/3] surgery: {len(plans)} layers, {n_exp} -> {plans[layer_ids[0]].n_experts_new} experts/layer")
    res = prune_gguf_experts(inp, out, plans, compress_rules=False)
    print(f"  bytes: {res.bytes_in/1e9:.2f} GB -> {res.bytes_out/1e9:.2f} GB")

    print("[3/3] verifying output")
    rd2 = gguf.GGUFReader(out)
    bad = []
    for t in rd2.tensors:
        if ("exps" in t.name or "gate_inp" in t.name) and "exactor" not in t.name:
            exp_new = plans[int(t.name.split(".")[1])].n_experts_new
            # pad to multiple of 8
            exp_pad = ((exp_new + 7) // 8) * 8
            if t.data.shape[0] != exp_pad:
                bad.append((t.name, t.data.shape[0], exp_pad))
        if ".exactor." in t.name:
            print("  injected:", t.name, t.data.shape, t.tensor_type)
    if bad:
        print("  SHAPE MISMATCHES:", bad[:10])
        return 1
    print("  all expert tensors have expected padded shape")
    print("DRY RUN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
