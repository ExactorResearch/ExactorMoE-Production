#!/usr/bin/env python3
"""Reproducible end-to-end benchmark runner for exlt-v2.

Runs:
  1. Standalone synthetic benchmark (latency, early-cutoff, fp32->int8 fidelity,
     Top-Hot / Markov-1 / 1L / 2L / 3L ablation, threshold sweep)
  2. Real MoE sidecar latency benchmarks (Qwen3-30B-A3B 384->128 & DeepSeek-V2-Lite 192->64)
     when sidecars are present in the parent repository
  3. Real Qwen3-30B-A3B 16,386-token chronological held-out evaluation (ECE, Brier,
     Ocean Skip %, Hotness Guard Precision, Top-2 Precision, fp32->int8 delta)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from exlt import (
    ContinuousCertaintyPredictor,
    ExltSidecar,
    bench_latency,
    compute_calibration_metrics,
    format_cross_domain_markdown,
    format_markdown_report,
    load_raw_capture_dir,
    run_cross_domain_benchmarks,
    run_full_benchmark,
    to_multihot,
)


def main() -> int:
    pkg_root = Path(__file__).resolve().parents[1]
    repo_root = pkg_root.parents[1]
    out_dir = pkg_root / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/3 Running standalone EXLT v2 benchmark suite...", flush=True)
    rep = run_full_benchmark(n_tokens=4000, min_conf=0.65, hot_conf=0.70, budget=2)
    print(format_markdown_report(rep), flush=True)

    real_sidecars: dict[str, dict] = {}
    qwen_l16 = repo_root / "sidecars" / "qwen3-30b-a3b" / "L16.exlt"
    ds_l16 = repo_root / "sidecars" / "deepseek-v2-lite" / "L16.exlt"

    if qwen_l16.exists():
        print("\n2/3 Benchmarking real Qwen3-30B-A3B L16.exlt (384 -> 128)...", flush=True)
        sc = ExltSidecar.load(qwen_l16)
        real_active = None
        cap_dir_check = repo_root / "work" / "retrain_cap"
        if cap_dir_check.exists():
            lids = load_raw_capture_dir(cap_dir_check, n_layers=48, top_k=8)
            if 14 in lids and 15 in lids and 16 in lids:
                n_r = min(len(lids[14]), len(lids[15]), len(lids[16]))
                sp = int(n_r * 0.8)
                real_active = np.hstack([
                    lids[16][sp:n_r],
                    lids[15][sp:n_r] + 128,
                    lids[14][sp:n_r] + 256,
                ]).astype(np.int32)
        real_sidecars["qwen3_30b_a3b_L16"] = {
            "summary": sc.summary(),
            "latency": bench_latency(
                sc, k_per_layer=8, n_native_calls=100000, n_numpy_calls=4000,
                min_conf=0.65, active_indices=real_active,
            ),
        }
        print(json.dumps(real_sidecars["qwen3_30b_a3b_L16"]["latency"], indent=2), flush=True)

    if ds_l16.exists():
        print("\n2b/3 Benchmarking real DeepSeek-Coder-V2-Lite L16.exlt (192 -> 64)...", flush=True)
        sc_ds = ExltSidecar.load(ds_l16)
        real_sidecars["deepseek_v2_lite_L16"] = {
            "summary": sc_ds.summary(),
            "latency": bench_latency(sc_ds, k_per_layer=6, n_native_calls=100000, n_numpy_calls=4000, min_conf=0.55),
        }
        print(json.dumps(real_sidecars["deepseek_v2_lite_L16"]["latency"], indent=2), flush=True)

    real_trace_eval: dict = {}
    cap_dir = repo_root / "work" / "retrain_cap"
    if cap_dir.exists():
        print("\n3/3 Running real Qwen3-30B-A3B held-out calibration & fp32->int8 check (L16->L17, 16,386 tok)...", flush=True)
        layer_ids = load_raw_capture_dir(cap_dir, n_layers=48, top_k=8)
        if 14 in layer_ids and 15 in layer_ids and 16 in layer_ids and 17 in layer_ids:
            n = min(len(layer_ids[14]), len(layer_ids[15]), len(layer_ids[16]), len(layer_ids[17]))
            split = int(n * 0.8)
            X = np.hstack([
                to_multihot(layer_ids[16][:n], 128),
                to_multihot(layer_ids[15][:n], 128),
                to_multihot(layer_ids[14][:n], 128),
            ])
            Y = to_multihot(layer_ids[17][:n], 128)
            t0 = time.perf_counter()
            model = ContinuousCertaintyPredictor.fit(X[:split], Y[:split], lam=4.0, steps=80, min_conf=0.65, hot_conf=0.70)
            fit_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            qdelta = model.quantization_delta(X[split:], Y[split:], budget=2)
            sweep = [asdict(m) for m in model.calibrate_thresholds(X[split:], Y[split:], budget=2)]
            real_trace_eval = {
                "transition": "L16->L17",
                "n_tokens": n,
                "train_tokens": split,
                "val_tokens": n - split,
                "fit_ms": fit_ms,
                "quantization_delta": qdelta,
                "threshold_sweep": sweep,
            }
            print(json.dumps({"fit_ms": fit_ms, "quantization_delta": qdelta}, indent=2), flush=True)

    print("\n4/4 Running 5 non-LLM & general ML cross-domain benchmarks...", flush=True)
    cross_domain = run_cross_domain_benchmarks()
    print(format_cross_domain_markdown(cross_domain), flush=True)

    full = {
        "standalone": rep,
        "real_sidecars": real_sidecars,
        "real_trace_eval": real_trace_eval,
        "cross_domain": cross_domain,
    }
    out_json = out_dir / "latest_benchmark.json"
    out_json.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
