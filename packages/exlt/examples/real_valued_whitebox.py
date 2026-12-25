#!/usr/bin/env python3
"""White-Box Real-Valued Certainty Islands example (`RealCertaintyPredictor`).

Demonstrates how `exlt-v2` handles continuous/mixed real-valued features (x in R^d)
with zero extra dependencies beyond NumPy:
  1. Learns supervised 1D thermometer cuts + standardized log1p terms
  2. Mines compact 2-3 condition geometric Box Islands on residuals
  3. Produces calibrated probabilities, High-Certainty / Ocean zones, and
     per-sample white-box explanations via `.explain(x)`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from exlt import RealCertaintyPredictor


def make_demo_credit_data(n: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(mean=10.5, sigma=0.5, size=n).astype(np.float32)
    debt_ratio = rng.uniform(0.05, 0.85, size=n).astype(np.float32)
    age = rng.integers(18, 70, size=n).astype(np.float32)
    late_payments = rng.poisson(0.7, size=n).astype(np.float32)
    has_collateral = (rng.random(n) < 0.35).astype(np.float32)

    X = np.column_stack([income, debt_ratio, age, late_payments, has_collateral])
    names = ["income", "debt_ratio", "age", "late_payments", "has_collateral"]

    # Non-linear real-valued approval rule + interaction boxes + noise
    logit = (
        0.9 * (np.log1p(income) - 10.5)
        - 3.2 * (debt_ratio - 0.40)
        - 1.4 * late_payments
        + 0.8 * has_collateral
        + 2.4 * ((debt_ratio > 0.55) & (income > 45000) & (has_collateral > 0.5))
        - 2.2 * ((age < 26) & (late_payments >= 2))
        + rng.normal(0.0, 0.65, size=n)
    )
    probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0)))
    y = (rng.random(n) < probs).astype(np.float32)
    return X, y, names


def main() -> None:
    X, y, names = make_demo_credit_data(n=2000, seed=42)
    split = 1600

    model = RealCertaintyPredictor.fit(
        X[:split], y[:split],
        feature_names=names,
        max_splits=6,
        n_islands=16,
        min_conf=0.65,
        hot_conf=0.85,
    )

    zones = model.predict_zones(X[split:])
    p = zones["probs"]
    acc = 100.0 * float(((p >= 0.5) == y[split:]).mean())
    fast = zones["fast_path"]
    fast_acc = 100.0 * float(((p[fast] >= 0.5) == y[split:][fast]).mean()) if np.any(fast) else 0.0

    print("=== Real-Valued Certainty Islands (100% White-Box) ===")
    print(f"Held-out accuracy          : {acc:.2f}% (learned {len(model.cut_specs)} cuts + {len(model.islands)} box islands)")
    print(f"High-Certainty Fast-Path   : {100 * fast.mean():.1f}% resolved at {fast_acc:.2f}% accuracy")
    print(f"Ocean of Uncertainty       : {100 * zones['ocean'].mean():.1f}% abstained for human/heavy review")

    if model.islands:
        print("\nTop discovered white-box Box Islands:")
        for isl in sorted(model.islands, key=lambda x: -abs(x.weight))[:3]:
            print(f"  ({isl.weight:+.3f})  {isl.format(names)}")

    print("\nWhite-box explanation for held-out sample #0:")
    exp = model.explain(X[split])
    print(f"  prob={exp.prob:.4f}, zone={exp.zone}, true_label={int(y[split])}")
    print(f"  + positive drivers: {exp.top_positive_reasons[:3]}")
    print(f"  - negative drivers: {exp.top_negative_reasons[:3]}")

    # Save & reload cleanly as JSON
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "real_credit.json"
        model.save(path)
        reloaded = RealCertaintyPredictor.load(path)
        assert np.allclose(p, reloaded.predict_proba(X[split:]), atol=1e-6)
        print(f"\nSaved & reloaded RealEXLT model ({path.stat().st_size / 1024:.1f} KB) cleanly.")


if __name__ == "__main__":
    main()
