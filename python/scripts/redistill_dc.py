#!/usr/bin/env python3
"""Re-synthesize ESOP rules with don't-care augmentation (temperature).

Reuses saved streaming captures (hidden memmaps + reconstructed top-k
labels) and the deployed binarizer state from the distilled GGUF, so no
model forward pass is needed. Splits rows 80/20 by index; distills on
train and measures top-k agreement on held-out rows.

Usage:
    python scripts/redistill_dc.py --work work \
        --meta-gguf models/olmoe-distilled-v2.gguf \
        --layers 0 --temps 0,0.4,0.7 --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from exactor_distill.binarizer import ActivationBinarizer  # noqa: E402
from exactor_distill.distiller import MoERouterDistiller  # noqa: E402
from exactor_distill.islands import load_layer_inputs  # noqa: E402


def _read_binarizer_state(gguf_path: str, layer: int, n_bits: int = 64):
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    dims = thr = None
    for t in reader.tensors:
        if t.name == f"blk.{layer}.exactor.dims":
            dims = np.asarray(t.data, dtype=np.int64)
        elif t.name == f"blk.{layer}.exactor.thresholds":
            thr = np.asarray(t.data, dtype=np.float32)
    if dims is None or thr is None:
        raise RuntimeError(f"missing exactor dims/thresholds for layer {layer}")
    assert len(dims) == n_bits, f"layer {layer}: {len(dims)} dims != {n_bits}"
    return {"n_bits": n_bits, "selected_dims": dims, "thresholds": thr}


def _heldout_agreement(plan, binarizer, H_held, ids_held, k):
    """Mean |rule_topk ∩ orig_topk| / k on held-out rows (orig id space)."""
    from exactor_distill.binarizer import eval_rule

    packed = binarizer.transform_packed(H_held)
    n_new = plan.n_experts_new
    if n_new == 0 or len(packed) == 0:
        return 0.0, 0
    scores = np.full((len(packed), n_new), -np.inf, dtype=np.float32)
    for new_idx, rules in plan.surviving.items():
        best = np.full(len(packed), -np.inf, dtype=np.float32)
        for r in rules:
            fires = eval_rule(packed, r, n_bits=plan.n_bits)
            best = np.where(fires & (r.weight > best), r.weight, best)
        scores[:, new_idx] = best
    scores = np.where(np.isfinite(scores), scores, -1e9)
    rule_topk = np.argsort(-scores, axis=1)[:, : min(k, n_new)]
    remap = plan.expert_remap
    hits = 0.0
    valid = 0
    for i in range(len(packed)):
        orig_new = {remap.get(int(o), -1) for o in ids_held[i]}
        orig_new.discard(-1)
        if not orig_new:
            continue
        valid += 1
        hits += len(set(int(x) for x in rule_topk[i]) & orig_new) / k
    return (hits / valid if valid else 0.0), int(valid)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--meta-gguf", required=True)
    ap.add_argument("--layers", default="0")
    ap.add_argument("--temps", default="0,0.4,0.7",
                    help="comma list of dc_temperature values")
    ap.add_argument("--hidden-dim", type=int, default=2048)
    ap.add_argument("--n-bits", type=int, default=64, choices=[64, 128])
    ap.add_argument("--n-experts", type=int, default=64)
    ap.add_argument("--keep-experts", type=int, default=48)
    ap.add_argument("--max-minterms", type=int, default=4000)
    ap.add_argument("--temperature", type=float, default=0.15,
                    help="support-pruning temperature (unchanged)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--agreement-rows", type=int, default=4096)
    ap.add_argument("--out", default="", help="optional jsonl results path")
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    out_f = open(args.out, "a") if args.out else None

    for L in layers:
        t0 = time.time()
        H, ids, probs = load_layer_inputs(args.work, L, args.hidden_dim)
        n = H.shape[0]
        k = ids.shape[1]
        bstate = _read_binarizer_state(args.meta_gguf, L, args.n_bits)

        train_mask = (np.arange(n) % 5) != 0
        held_mask = ~train_mask
        H_tr = np.asarray(H[train_mask])
        ids_tr = ids[train_mask]
        w_tr = probs[train_mask]
        H_held = np.asarray(H[held_mask])
        ids_held = ids[held_mask]
        del H

        for T in temps:
            tt = time.time()
            dist = MoERouterDistiller(
                n_bits=args.n_bits,
                temperature=args.temperature,
                max_minterms_per_expert=args.max_minterms,
                eval_rows=32768,
                eval_agreement=False,
                esop_workers=args.workers,
                keep_experts=args.keep_experts,
                agreement_rows=args.agreement_rows,
                dc_temperature=T,
            )
            plan = dist.distill_layer(
                H_tr, ids_tr, w_tr, args.n_experts, layer_id=L,
                binarizer_state=bstate,
            )
            binarizer = ActivationBinarizer.from_state_dict(plan.binarizer_state)
            agree, valid = _heldout_agreement(plan, binarizer, H_held, ids_held, k)
            n_rules = sum(len(r) for r in plan.surviving.values())
            rec = {
                "layer": L, "dc_temperature": T,
                "heldout_agreement": round(agree, 4),
                "heldout_valid": valid,
                "n_rules": int(n_rules),
                "n_experts_new": plan.n_experts_new,
                "n_pruned": len(plan.pruned),
                "seconds": round(time.time() - tt, 1),
            }
            print(json.dumps(rec), flush=True)
            if out_f:
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
        del H_tr, H_held, ids_tr, ids_held, w_tr
        print(f"layer {L} done ({time.time()-t0:.0f}s)", flush=True)
    if out_f:
        out_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
