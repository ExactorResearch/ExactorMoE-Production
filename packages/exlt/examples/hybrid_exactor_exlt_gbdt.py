#!/usr/bin/env python3
"""Hybrid Architecture Example: exactor.tech (XOR features) + EXLT v2 (int8) + GBDT Cascade.

Demonstrates how symbolic XOR synthesis (`exactor.tech`) and Continuous Certainty
Islands (`exlt-v2`) complement each other on non-linear tabular ML problems:
  1. Fit EXLT v2 on raw 32 binary features (captures additive signals, blind to XOR).
  2. Mine compact XOR/AND basis terms from EXLT v2 residuals:
       - If `EXACTOR_API_TOKEN` is set in the environment, calls `https://exactor.tech/api/simplify`.
       - Otherwise falls back to the 8 cached ESOP/XOR terms discovered on this dataset so
         the script runs out-of-the-box with zero API keys.
  3. Re-fit EXLT v2 (`int8`, 64 bytes) on `[raw_32_bits, 8_xor_terms]`.
  4. Compare against a 250-tree GBDT (`HistGradientBoostingClassifier`) and run the
     3-stage cascade (`Hybrid Fast-Path` on High-Certainty Islands -> `GBDT` on Ocean).

Requires `scikit-learn` (`pip install scikit-learn`) for the GBDT baseline.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from exlt import ContinuousCertaintyPredictor

# Cached xespresso ASTs discovered by https://exactor.tech/api/simplify on Blocks A & B
_CACHED_BLOCK_A_AST = [
    [{"x": [5, 4, 3], "p": 1}, {"x": [2, 1, 0], "p": 0}],
    [{"x": [5, 4, 3, 2], "p": 1}, {"x": [1, 0], "p": 1}],
]
_CACHED_BLOCK_B_AST = [
    [1, 2, 5, 6],
    [1, 2, 4, 7],
    [1, 4, 8, 11],
    [1, 10, 11],
    [0, 3, 4, 7],
    [0, 3, 5, 6],
]


def make_nonlinear_fraud_dataset(n: int = 12000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic fraud/cyber dataset (~66% positive) with additive + XOR mismatch signals."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, 32), dtype=np.uint8)

    w_add = np.array([1.4, 1.1, -1.3, 1.0, -0.9, 1.2, 0.8, -1.0, 0.9, 0.7], dtype=np.float32)
    logit = -4.2 + (X[:, 12:22].astype(np.float32) @ w_add)

    b = X[:, :12]
    s1 = ((b[:, 0] ^ b[:, 1]) & b[:, 2]).astype(np.float32)
    s2 = ((b[:, 3] ^ b[:, 4] ^ b[:, 5]) & (1 - b[:, 2])).astype(np.float32)
    s3 = ((b[:, 6] ^ b[:, 7]) & (b[:, 8] ^ b[:, 9])).astype(np.float32)
    s4 = ((b[:, 10] ^ b[:, 11]) & b[:, 6]).astype(np.float32)

    logit += 4.2 * s1 + 4.4 * s2 + 4.6 * s3 + 3.4 * s4
    logit += rng.normal(0.0, 0.85, size=n).astype(np.float32)

    probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0)))
    y = (rng.random(n) < probs).astype(np.float32)
    return X, y


def eval_xespresso_terms_on_cols(ast: list, X_full: np.ndarray, col_indices: list[int]) -> np.ndarray:
    bits = X_full[:, col_indices]
    n = len(bits)
    if not ast:
        return np.zeros((n, 0), dtype=np.uint8)
    cols = []
    for term in ast:
        if not term:
            cols.append(np.ones(n, dtype=np.uint8))
            continue
        ok = np.ones(n, dtype=bool)
        for fac in term:
            if isinstance(fac, int):
                ok &= (bits[:, fac >> 1] == (fac & 1))
            else:
                acc = np.zeros(n, dtype=np.uint8)
                for v in fac["x"]:
                    acc ^= bits[:, v]
                ok &= (acc == fac["p"])
        cols.append(ok.astype(np.uint8))
    return np.column_stack(cols)


def mine_block_via_api(token: str, col_indices: list[int], X_tr: np.ndarray, y_tr: np.ndarray, p_base: np.ndarray) -> list:
    nb = len(col_indices)
    w = (1 << np.arange(nb - 1, -1, -1, dtype=np.int32))
    codes = (X_tr[:, col_indices].astype(np.int32) @ w).astype(np.int32)
    tot = np.bincount(codes, minlength=1 << nb)
    resid = np.bincount(codes, weights=(y_tr - p_base), minlength=1 << nb) / np.maximum(tot, 1)

    minterms = np.where((tot >= 15) & (resid >= 0.12))[0].tolist()
    dont_cares = np.where((tot < 15) | ((resid > 0.02) & (resid < 0.12)))[0].tolist()
    payload = {
        "variables": [f"b{c}" for c in col_indices],
        "minterms": minterms,
        "dont_cares": dont_cares,
    }
    req = urllib.request.Request(
        "https://exactor.tech/api/simplify",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return json.loads(res["xespresso"])


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        lo, hi = edges[bi], edges[bi + 1]
        m = (probs >= lo) & (probs <= hi if bi == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (int(m.sum()) / len(y)) * abs(float(y[m].mean()) - float(probs[m].mean()))
    return round(ece, 5)


def main() -> None:
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import f1_score, roc_auc_score
    except ImportError:
        raise SystemExit("Please install scikit-learn to run this example: pip install scikit-learn")

    X, y = make_nonlinear_fraud_dataset(n=12000, seed=42)
    split = 9600
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]

    # 1. Base EXLT v2 on raw 32 bits
    base_model = ContinuousCertaintyPredictor.fit(X_tr.astype(np.float32), y_tr[:, None], lam=2.0, steps=300)
    p_base_tr = base_model.predict_proba(X_tr.astype(np.float32))[:, 0]
    p_base_te = base_model.predict_proba(X_te.astype(np.float32))[:, 0]

    # 2. Discover XOR residual basis features (live exactor.tech API if token set, else cached AST)
    token = os.environ.get("EXACTOR_API_TOKEN", "").strip()
    if token:
        print("Using live https://exactor.tech/api/simplify via EXACTOR_API_TOKEN...")
        ast_a = mine_block_via_api(token, list(range(0, 6)), X_tr, y_tr, p_base_tr)
        ast_b = mine_block_via_api(token, list(range(6, 12)), X_tr, y_tr, p_base_tr)
    else:
        print("EXACTOR_API_TOKEN not set; using cached 8 xespresso XOR/AND basis terms from exactor.tech.")
        ast_a, ast_b = _CACHED_BLOCK_A_AST, _CACHED_BLOCK_B_AST

    phi_tr = np.hstack([
        eval_xespresso_terms_on_cols(ast_a, X_tr, list(range(0, 6))),
        eval_xespresso_terms_on_cols(ast_b, X_tr, list(range(6, 12))),
    ]).astype(np.float32)
    phi_te = np.hstack([
        eval_xespresso_terms_on_cols(ast_a, X_te, list(range(0, 6))),
        eval_xespresso_terms_on_cols(ast_b, X_te, list(range(6, 12))),
    ]).astype(np.float32)

    # 3. Hybrid EXLT v2 (raw 32 bits + discovered XOR terms, int8 quantized)
    X_hyb_tr = np.hstack([X_tr.astype(np.float32), phi_tr])
    X_hyb_te = np.hstack([X_te.astype(np.float32), phi_te])
    hyb_model = ContinuousCertaintyPredictor.fit(X_hyb_tr, y_tr[:, None], lam=2.0, steps=350)
    p_hyb_te = hyb_model.predict_proba(X_hyb_te)[:, 0]

    # 4. GBDT baselines (raw vs XOR-augmented) + 3-Stage Cascade
    gbdt_raw = HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.08, random_state=42)
    gbdt_raw.fit(X_tr.astype(np.float32), y_tr.astype(np.int32))
    p_gbdt_raw = gbdt_raw.predict_proba(X_te.astype(np.float32))[:, 1].astype(np.float32)

    gbdt_hyb = HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.08, random_state=42)
    gbdt_hyb.fit(X_hyb_tr, y_tr.astype(np.int32))
    p_gbdt_hyb = gbdt_hyb.predict_proba(X_hyb_te)[:, 1].astype(np.float32)

    lo_th, hi_th = 0.20, 0.80
    ocean = (p_hyb_te > lo_th) & (p_hyb_te < hi_th)
    fast = ~ocean
    p_cascade = np.where(fast, p_hyb_te, p_gbdt_hyb)

    print(f"\nHybrid EXLT v2 sidecar size: {hyb_model.sidecar.size_bytes} bytes ({phi_tr.shape[1]} XOR features)")
    print(f"{'System':42s} | {'Acc':>6s} | {'F1':>6s} | {'AUC':>6s} | {'ECE':>7s}")
    print("-" * 78)
    for name, pr in [
        ("EXLT v2 alone (raw 32b)", p_base_te),
        ("exactor.tech ESOP alone (0/1)", (phi_te.sum(axis=1) > 0).astype(np.float32)),
        ("GBDT (250 trees) on raw 32b", p_gbdt_raw),
        ("Hybrid: exactor.tech XOR + EXLT v2 int8", p_hyb_te),
        ("GBDT + exactor.tech XOR features", p_gbdt_hyb),
        ("3-Stage Cascade (Hybrid -> GBDT+XOR)", p_cascade),
    ]:
        acc = 100.0 * float(((pr >= 0.5) == y_te).mean())
        f1 = 100.0 * float(f1_score(y_te, (pr >= 0.5).astype(int)))
        auc = float(roc_auc_score(y_te, pr))
        ece = compute_ece(pr, y_te)
        print(f"{name:42s} | {acc:5.2f}% | {f1:5.2f}% | {auc:6.4f} | {ece:7.5f}")

    fast_acc = 100.0 * float(((p_hyb_te[fast] >= 0.5) == y_te[fast]).mean())
    print(f"\nCascade Fast-Path: {100*fast.mean():.1f}% resolved at {fast_acc:.2f}% accuracy; {100*ocean.mean():.1f}% delegated to GBDT.")


if __name__ == "__main__":
    main()
