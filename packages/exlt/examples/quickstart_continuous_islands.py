#!/usr/bin/env python3
"""Quick Start: Continuous Certainty Islands with exlt-v2.

Demonstrates:
  1. Training a 3-layer calibrated int8 logistic predictor (EXLT v2)
  2. Saving & reloading the compact binary .exlt sidecar
  3. Partitioning predictions into the 3 operational zones:
       - PCIe Certainty Island (p >= 0.65)
       - High-Certainty Hotness Guard (p >= 0.70)
       - Ocean of Uncertainty (p < 0.65, skipped via early logit cutoff)
  4. Threshold calibration sweep & fp32 -> int8 fidelity verification
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from exlt import (
    ContinuousCertaintyPredictor,
    generate_synthetic_moe_trace,
    load_exlt,
    native_available,
    to_multihot,
)


def main() -> None:
    print(f"Native C99 int8/int16 kernel available: {native_available()}")

    # 1. Generate a realistic 3-layer sparse MoE routing dataset (128 experts, top-8)
    ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(
        n_tokens=3000, n_experts=128, top_k=8, seed=7
    )
    n_exp = 128
    split = 2400

    X = np.hstack([
        to_multihot(ids_cur, n_exp),
        to_multihot(ids_m1, n_exp),
        to_multihot(ids_m2, n_exp),
    ])
    Y = to_multihot(ids_next, n_exp)

    # 2. Fit Continuous Certainty Islands predictor
    model = ContinuousCertaintyPredictor.fit(
        X[:split], Y[:split], lam=4.0, steps=80, min_conf=0.65, hot_conf=0.70
    )

    # 3. Save & reload in llama.cpp-compatible EXLT v2 binary format (~48.5 KB)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "L16.exlt"
        model.save(path)
        sidecar = load_exlt(path)
        print(f"\nSaved sidecar: {sidecar.summary()}")

        # 4. Run single-token inference on a held-out token
        sample = split + 5
        pred = sidecar.predict_islands(
            cur_ids=ids_cur[sample],
            prev_ids=ids_m1[sample],
            prev2_ids=ids_m2[sample],
            min_conf=0.65,
            hot_conf=0.70,
            budget=2,
        )
        truth = set(int(x) for x in ids_next[sample])
        print(f"\nHeld-out token #{sample} ground-truth L+1 experts: {sorted(truth)}")
        print(f"  PCIe Certainty Island (p >= 0.65) : {pred.certainty_island_ids}")
        print(f"  High-Certainty Hotness (p >= 0.70): {pred.high_certainty_ids}")
        print(f"  Top-2 DMA Prefetch Candidates     : {[(e, round(p, 3)) for e, p in pred.candidates]}")
        print(f"  Ocean of Uncertainty skipped      : {pred.n_ocean_skipped}/128 ({pred.ocean_skip_pct:.1f}% avoided expf)")
        hits = [e for e, _ in pred.candidates if e in truth]
        print(f"  Hits among Top-2 candidates       : {len(hits)}/{len(pred.candidates)} {hits}")

    # 5. Quantization fidelity (fp32 vs int8) & threshold calibration sweep
    qdelta = model.quantization_delta(X[split:], Y[split:], budget=2)
    print(f"\nint8 quantization fidelity vs fp32: {qdelta}")

    print("\nThreshold Calibration Sweep (held-out, B=2):")
    print(f"{'min_conf':>8s} | {'Prec':>7s} | {'Rec':>7s} | {'Top2 Prec':>9s} | {'Ocean Skip':>10s} | {'IO_Amp':>6s}")
    print("-" * 62)
    for m in model.calibrate_thresholds(X[split:], Y[split:], budget=2):
        print(
            f"{m.min_conf:8.2f} | {m.precision:6.2f}% | {m.recall:6.2f}% | "
            f"{m.topb_precision:8.2f}% | {m.ocean_skip_pct:9.1f}% | {m.io_amp:6.3f}"
        )


if __name__ == "__main__":
    main()
