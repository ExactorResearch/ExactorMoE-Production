#!/usr/bin/env python3
"""General Machine Learning example: Selective Prediction & Fast-Path Model Cascading.

Demonstrates how Continuous Certainty Islands (`exlt-v2`) apply directly to
general Machine Learning beyond LLMs:
  - Acts as an ultra-fast (< 0.5 us, 12 KB) int8 gate in front of an expensive
    downstream ML model (e.g., XGBoost / GNN / Transformer / human reviewer).
  - High-Certainty Island (p >= 0.75): auto-decide immediately on the fast path.
  - Review Island (p in [0.65, 0.75)): soft-flag / lightweight verification.
  - Ocean of Uncertainty (p < 0.65): abstain & delegate to the heavy ML model.
"""

from __future__ import annotations

import time

import numpy as np

from exlt import ContinuousCertaintyPredictor, make_fraud_triage_dataset, to_multihot


def main() -> None:
    ds = make_fraud_triage_dataset(n_steps=4500, seed=303)
    n = len(ds.Y_next)
    split = int(n * 0.8)

    X = np.hstack([
        to_multihot(ds.ids_cur, ds.n_step_features),
        to_multihot(ds.ids_m1, ds.n_step_features),
        to_multihot(ds.ids_m2, ds.n_step_features),
    ])
    Y = ds.Y_next

    model = ContinuousCertaintyPredictor.fit(
        X[:split], Y[:split], lam=4.0, steps=80, min_conf=0.65, hot_conf=0.75
    )

    # Simulate real-time selective prediction / model cascading over held-out events
    n_val = n - split
    auto_hits = 0
    auto_total = 0
    review_hits = 0
    review_total = 0
    delegated_events = 0

    t0 = time.perf_counter()
    for i in range(n_val):
        idx = split + i
        pred = model.predict_islands(
            cur_ids=ds.ids_cur[idx],
            prev_ids=ds.ids_m1[idx],
            prev2_ids=ds.ids_m2[idx],
            step_stride=ds.n_step_features,
            min_conf=0.65,
            hot_conf=0.75,
        )
        truth = set(int(a) for a in np.where(Y[idx] > 0.5)[0])

        if pred.high_certainty_ids:
            for a in pred.high_certainty_ids:
                auto_total += 1
                if a in truth:
                    auto_hits += 1
        review_only = [a for a in pred.certainty_island_ids if a not in pred.high_certainty_ids]
        for a in review_only:
            review_total += 1
            if a in truth:
                review_hits += 1
        if not pred.high_certainty_ids:
            delegated_events += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0

    fast_path_pct = 100.0 * (n_val - delegated_events) / max(n_val, 1)
    auto_prec = 100.0 * auto_hits / max(auto_total, 1)
    review_prec = 100.0 * review_hits / max(review_total, 1)

    print("=== General ML Selective Prediction & Fast-Path Cascade (Fraud/Cyber Triage) ===")
    print(f"Sidecar footprint           : {model.sidecar.summary()['size_kb']} KB (shape 384 -> 32, int8)")
    print(f"Evaluated {n_val} events in   : {dt_ms:.1f} ms")
    print(f"High-Certainty Auto-Decide  : {auto_total} alerts @ {auto_prec:.1f}% precision (p >= 0.75)")
    print(f"Review Island (soft flag)   : {review_total} alerts @ {review_prec:.1f}% precision (0.65 <= p < 0.75)")
    print(f"Events resolved on fast path: {fast_path_pct:.1f}% (rest cleanly abstained -> heavy model)")


if __name__ == "__main__":
    main()
