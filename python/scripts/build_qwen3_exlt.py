#!/usr/bin/env python3
"""Build EXLT v1 (Exactor Linear Transition) 2-layer additive sidecars L{0..46}.exlt.

For each transition L -> L+1, fits a fast closed-form Ridge probability predictor
from active expert bitmasks of (L, L-1) -> P(expert e active in L+1), quantizes
weights to int8 (32 KB/layer for L>0, 16 KB for L=0), and writes L{L}.exlt.
"""

from __future__ import annotations

import argparse
import os
import struct
import time

import numpy as np

EXLT_MAGIC = b"EXLT"
EXLT_VERSION = 1


def _load_ids(work_dir: str, layer: int, top_k: int) -> np.ndarray:
    p = os.path.join(work_dir, f"cap_L{layer}_topk_ids.raw")
    arr = np.fromfile(p, dtype=np.int8)
    n = len(arr) // top_k
    return arr[: n * top_k].reshape(n, top_k).astype(np.int32)


def _to_multihot(ids: np.ndarray, n_experts: int) -> np.ndarray:
    n, k = ids.shape
    X = np.zeros((n, n_experts), dtype=np.float32)
    rows = np.repeat(np.arange(n), k)
    cols = np.clip(ids.ravel(), 0, n_experts - 1)
    X[rows, cols] = 1.0
    return X


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    ones = np.ones((len(X), 1), dtype=np.float32)
    A = np.hstack([X, ones])
    AtA = A.T @ A
    reg = np.eye(A.shape[1], dtype=np.float32) * lam
    reg[-1, -1] = 0.0  # do not regularize bias
    AtA += reg
    W_full = np.linalg.solve(AtA, A.T @ Y)  # (n_in + 1, n_experts)
    return W_full[:-1].astype(np.float32), W_full[-1].astype(np.float32)


def _pack_exlt(W: np.ndarray, b: np.ndarray, n_experts: int) -> bytes:
    n_inputs = W.shape[0]
    max_abs = float(np.max(np.abs(W)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0 / 127.0
    W_q = np.clip(np.rint(W / scale), -127, 127).astype(np.int8)
    hdr = struct.pack("<4sIIIf", EXLT_MAGIC, EXLT_VERSION, n_experts, n_inputs, scale)
    return hdr + b.astype(np.float32).tobytes() + W_q.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-layers", type=int, default=48)
    ap.add_argument("--n-experts", type=int, default=128)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=25.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # Load all layer multihot matrices (16k x 128 f32 = ~8 MB/layer)
    X_all = [_to_multihot(_load_ids(args.work, L, args.top_k), args.n_experts) for L in range(args.n_layers)]
    n = min(len(x) for x in X_all)
    X_all = [x[:n] for x in X_all]

    split = int(n * 0.8)
    tot_bytes = 0
    recs_35, precs_35 = [], []

    for L in range(args.n_layers - 1):
        Y = X_all[L + 1]
        if L == 0:
            X = X_all[L]
            lam = args.lam * 0.6
        else:
            X = np.hstack([X_all[L], X_all[L - 1]])
            lam = args.lam

        # Held-out sanity metric on last 20%
        W_ev, b_ev = _fit_ridge(X[:split], Y[:split], lam)
        preds = np.clip(X[split:] @ W_ev + b_ev, 0.0, 1.0)
        m = preds >= 0.35
        hits = float(Y[split:][m].sum())
        tot_true = float(Y[split:].sum())
        iss = int(m.sum())
        recs_35.append(100.0 * hits / max(tot_true, 1.0))
        precs_35.append(100.0 * hits / max(iss, 1))

        # Fit final deployment weights on 100% of clean tokens
        W_fin, b_fin = _fit_ridge(X, Y, lam)
        blob = _pack_exlt(W_fin, b_fin, args.n_experts)
        out_path = os.path.join(args.out_dir, f"L{L}.exlt")
        with open(out_path, "wb") as f:
            f.write(blob)
        tot_bytes += len(blob)

    dt = time.time() - t_start
    print(
        f"Done: {args.n_layers - 1} EXLT sidecars, {tot_bytes / 1024:.1f} KB total "
        f"({dt:.2f}s) | Held-out @ p>=0.35: mean Recall={np.mean(recs_35):.1f}%, "
        f"mean Precision={np.mean(precs_35):.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
