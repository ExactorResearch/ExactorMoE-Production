#!/usr/bin/env python3
"""End-to-end exactor-distill pipeline.

Example:
    python scripts/run_distillation.py \
        --model Qwen/Qwen1.5-MoE-A2.7B-Chat \
        --gguf model.gguf \
        --data calib.jsonl \
        --out distilled.gguf \
        --n-bits 64 --temperature 0.15
"""

from __future__ import annotations

import argparse
import json
from typing import Any
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or path")
    ap.add_argument("--gguf", required=True, help="input .gguf path")
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--data", required=True, help="calibration jsonl (text per line)")
    ap.add_argument("--n-bits", type=int, default=64, choices=[64, 128])
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--min-rate", type=float, default=0.001)
    ap.add_argument("--max-samples", type=int, default=20000)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--n-experts", type=int, default=0,
                    help="expert count per layer (0=auto from captures/config)")
    ap.add_argument("--compress-rules", action="store_true")
    ap.add_argument("--layers", default="", help="comma-separated layer ids (default: all MoE)")
    ap.add_argument("--streaming", action="store_true",
                    help="layer-by-layer forward for low-RAM machines (OLMoE)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--max-minterms", type=int, default=4000,
                    help="cap positive minterms per expert fed to simplify_esop")
    ap.add_argument("--esop-workers", type=int, default=0,
                    help="parallel ESOP synthesis workers (0=auto, up to 6)")
    ap.add_argument("--keep-experts", type=int, default=0,
                    help="keep only top-K most-used experts per layer (0=all)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from exactor_distill.collector import MoERouterCollector
    from exactor_distill.distiller import MoERouterDistiller
    from exactor_distill.gguf_surgeon import prune_gguf_experts

    tok = None
    model = None
    if args.streaming:
        print(f"[1/4] streaming mode (no full model load): {args.model}")
        from exactor_distill.streaming import StreamingMoECollector
        work_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "work"
        )
        os.makedirs(work_dir, exist_ok=True)
        streamer = StreamingMoECollector(args.model, work_dir=work_dir)
        tok = streamer.tokenizer
    else:
        print(f"[1/4] loading {args.model}")
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map="cpu"
        )
        model.eval()

    texts = []
    with open(args.data, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.max_samples:
                break
            texts.append(json.loads(line).get("text", line.strip()))

    layer_ids = [int(x) for x in args.layers.split(",") if x.strip()] or None
    distiller = MoERouterDistiller(
        n_bits=args.n_bits, temperature=args.temperature, min_rate=args.min_rate,
        max_minterms_per_expert=args.max_minterms,
        esop_workers=args.esop_workers,
        keep_experts=args.keep_experts,
    )
    plans: dict[int, Any] = {}

    def _make_plan(layer_id: int, H, ids, w):
        n_exp = args.n_experts or int(ids.max()) + 1
        plan = distiller.distill_layer(H, ids, w, n_exp, layer_id=layer_id)
        plans[layer_id] = plan
        p = plan
        agree = p.stats.get("topk_agreement_train")
        agree_s = f"{agree:.3f}" if isinstance(agree, float) else "n/a"
        usage = p.stats.get("expert_usage", {})
        if usage:
            u = sorted(usage.values())
            usage_s = f"usage min/med/max {u[0]:.3f}/{u[len(u)//2]:.3f}/{u[-1]:.3f}"
        else:
            usage_s = ""
        print(
            f"  layer {layer_id}: {p.n_experts_orig} -> {p.n_experts_new} experts, "
            f"{len(p.pruned)} pruned, {p.stats.get('esop_terms_total', 0)} ESOP terms, "
            f"agree={agree_s} {usage_s}",
            flush=True,
        )

    if args.streaming:
        print(f"[2-3/4] streaming collect+distill ({len(texts)} samples, per-layer)")
        def _on_layer(L, cap):
            H, ids, w = cap.arrays_memmap(streamer.work_dir, tag=f"L{L}")
            _make_plan(L, H, ids, w)
            cap.hidden.clear(); cap.topk_ids.clear(); cap.topk_weights.clear()
            # free the per-layer hidden memmap (~1.6 GB) before next layer
            cap.hidden_memmap = None
            try:
                os.remove(os.path.join(streamer.work_dir, f"cap_L{L}_hidden.f32"))
            except OSError:
                pass
        caps = streamer.collect(
            texts, batch_size=args.batch_size, max_length=args.max_length,
            layer_ids=layer_ids, on_layer=_on_layer,
        )
        # any captures not covered by on_layer (shouldn't happen)
        for L, cap in caps.items():
            if L not in plans:
                H, ids, w = cap.arrays_memmap(streamer.work_dir, tag=f"L{L}")
                _make_plan(L, H, ids, w)
    else:
        print(f"[2/4] collecting router activations ({len(texts)} samples)")
        captures = {}
        bs = args.batch_size
        with MoERouterCollector(model, layer_ids=layer_ids) as coll:
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                enc = tok(batch, return_tensors="pt", truncation=True, max_length=args.max_length)
                with torch.no_grad():
                    model(**enc)
            captures = {k: v.arrays() for k, v in coll.captures.items()}
        print(f"[3/4] distilling {len(captures)} layers (n_bits={args.n_bits}, T={args.temperature})")
        for layer_id, (H, ids, w) in captures.items():
            _make_plan(layer_id, H, ids, w)

    print(f"[4/4] GGUF surgery -> {args.out}")
    res = prune_gguf_experts(
        args.gguf, args.out, plans, compress_rules=args.compress_rules
    )
    print(
        f"  {res.bytes_in/1e9:.2f} GB -> {res.bytes_out/1e9:.2f} GB "
        f"({100*(1-res.bytes_out/res.bytes_in):.1f}% reduction)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
