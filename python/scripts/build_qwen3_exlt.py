#!/usr/bin/env python3
"""Build EXLT v2 (Exactor Logistic Transition) 3-layer calibrated sidecars L{0..46}.exlt.

For each transition L -> L+1, fits a calibrated multi-output L2 Logistic Regression
from active expert bitmasks of (L, L-1, L-2) -> P(expert e active in L+1), quantizes
weights to int8 (~48 KB/layer for L>=2, ~32 KB for L=1, ~16 KB for L=0), and writes
L{L}.exlt (format version=2, sigmoid activation).

Uses ProcessPoolExecutor with single-threaded BLAS per worker for ~10x faster training.
"""

from __future__ import annotations

import argparse
import os
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

EXLT_MAGIC = b"EXLT"
EXLT_VERSION = 2  # v2: calibrated logistic logits (runtime applies sigmoid)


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


def _fit_logistic(
    X: np.ndarray,
    Y: np.ndarray,
    lam: float,
    steps: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized multi-output L2 Logistic Regression via Nesterov accelerated GD."""
    n, d = X.shape
    n_out = Y.shape[1]
    W = np.zeros((d, n_out), dtype=np.float32)
    p0 = np.clip(Y.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b = np.log(p0 / (1.0 - p0)).astype(np.float32)

    vW = np.zeros_like(W)
    vb = np.zeros_like(b)
    lr = 6.0 / np.sqrt(max(d / 128.0, 1.0))
    mu = 0.85
    inv_n = np.float32(1.0 / n)
    reg = np.float32(lam / n)

    for _ in range(steps):
        Wn = W + mu * vW
        bn = b + mu * vb
        logits = X @ Wn + bn
        np.clip(logits, -15.0, 15.0, out=logits)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = (probs - Y) * inv_n
        gW = X.T @ err + reg * Wn
        gb = err.sum(axis=0)
        vW = mu * vW - lr * gW
        vb = mu * vb - lr * gb
        W += vW
        b += vb

    return W, b


def _pack_exlt_v2(W: np.ndarray, b: np.ndarray, n_experts: int) -> bytes:
    n_inputs = W.shape[0]
    max_abs = float(np.max(np.abs(W)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0 / 127.0
    W_q = np.clip(np.rint(W / scale), -127, 127).astype(np.int8)
    hdr = struct.pack("<4sIIIf", EXLT_MAGIC, EXLT_VERSION, n_experts, n_inputs, scale)
    return hdr + b.astype(np.float32).tobytes() + W_q.tobytes()


def _train_one_layer(args):
    L, work_dir, out_dir, n_experts, top_k, lam_base, steps = args
    t0 = time.time()

    ids_l = _load_ids(work_dir, L, top_k)
    ids_p1 = _load_ids(work_dir, L + 1, top_k)
    xs = [_to_multihot(ids_l, n_experts)]
    n = min(len(ids_l), len(ids_p1))
    if L >= 1:
        ids_m1 = _load_ids(work_dir, L - 1, top_k)
        n = min(n, len(ids_m1))
        xs.append(_to_multihot(ids_m1, n_experts))
    if L >= 2:
        ids_m2 = _load_ids(work_dir, L - 2, top_k)
        n = min(n, len(ids_m2))
        xs.append(_to_multihot(ids_m2, n_experts))

    X = np.hstack([x[:n] for x in xs])
    Y = _to_multihot(ids_p1[:n], n_experts)
    lam = lam_base * (X.shape[1] / 256.0)

    # Held-out sanity check (chronological 80/20)
    split = int(n * 0.8)
    W_ev, b_ev = _fit_logistic(X[:split], Y[:split], lam=lam, steps=steps)
    logits = np.clip(X[split:] @ W_ev + b_ev, -15.0, 15.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    m = probs >= 0.40
    hits = float(Y[split:][m].sum())
    tot_true = float(Y[split:].sum())
    iss = int(m.sum())
    rec = 100.0 * hits / max(tot_true, 1.0)
    prec = 100.0 * hits / max(iss, 1)

    # Final deployment model on 100% of clean tokens
    W_fin, b_fin = _fit_logistic(X, Y, lam=lam, steps=steps)
    blob = _pack_exlt_v2(W_fin, b_fin, n_experts)
    out_path = os.path.join(out_dir, f"L{L}.exlt")
    with open(out_path, "wb") as f:
        f.write(blob)

    return L, X.shape[1], len(blob), rec, prec, round(time.time() - t0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-layers", type=int, default=48)
    ap.add_argument("--n-experts", type=int, default=128)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    tasks = [
        (L, args.work, args.out_dir, args.n_experts, args.top_k, args.lam, args.steps)
        for L in range(args.n_layers - 1)
    ]

    tot_bytes = 0
    recs, precs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_train_one_layer, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            L, nin, nb, rec, prec, dt = fut.result()
            tot_bytes += nb
            recs.append(rec)
            precs.append(prec)
            done += 1
            if done % 8 == 0 or done == len(tasks):
                print(
                    f"  [{done:2d}/{len(tasks)}] L{L:2d}->L{L+1:2d} (in={nin}): "
                    f"held-out @0.40 rec={rec:.1f}% prec={prec:.1f}% ({dt}s)",
                    flush=True,
                )

    dt_tot = time.time() - t_start
    print(
        f"Done: {len(tasks)} EXLT v2 (3-layer Logistic) sidecars, {tot_bytes / 1024:.1f} KB total "
        f"({dt_tot:.1f}s) | Held-out @ p>=0.40: mean Recall={np.mean(recs):.1f}%, "
        f"mean Precision={np.mean(precs):.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
