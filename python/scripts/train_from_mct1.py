#!/usr/bin/env python3
"""Architecture-agnostic MCT1 trace -> EXLT v2 trainer & academic baseline evaluator.

Reads any MoE routing trace written by llama.cpp's `LLAMA_MOE_CACHE_TRACE` (`MCT1`
binary format) — works out-of-the-box for Qwen3-MoE, DeepSeek-V2, OLMoE, Mixtral, etc.
without model-specific C++ capture code.

Also benchmarks academic baselines on the exact chronological 80/20 split:
  1. Static Top-Hot (marginal prior P(e in L+1))
  2. Markov-1 (empirical co-occurrence max_{a in L} P(e in L+1 | a in L))
  3. Logistic 1-Layer (L -> L+1)
  4. Logistic 2-Layer (L, L-1 -> L+1)
  5. EXLT v2 3-Layer (L, L-1, L-2 -> L+1) -> packed int8 sidecars L{0..N-2}.exlt
"""

from __future__ import annotations

import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

EXLT_MAGIC = b"EXLT"
EXLT_VERSION = 2


def parse_mct1(path: str) -> tuple[int, int, int, dict[int, np.ndarray]]:
    """Parse llama_moe_cache MCT1 trace into per-layer (n_tokens, top_k) int32 arrays."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError(f"Invalid MCT1 header in {path}")

    off = 4
    n_layer, n_expert_used, n_group = struct.unpack_from("<III", data, off)
    off += 12

    n_expert_by_layer: dict[int, int] = {}
    for _ in range(n_group):
        _dev, n_expert, g_layers = struct.unpack_from("<III", data, off)
        off += 12
        layers = struct.unpack_from(f"<{g_layers}I", data, off)
        off += 4 * g_layers
        for il in layers:
            n_expert_by_layer[il] = n_expert
        # split, split_sum (2x f64), group_host_bytes, dev_host_bytes, alignment (3x u64)
        off += 16 + 24
        (n_tensors,) = struct.unpack_from("<I", data, off)
        off += 4 + 8 * n_tensors

    n_experts = max(n_expert_by_layer.values()) if n_expert_by_layer else 128

    per_layer_chunks: dict[int, list[np.ndarray]] = {il: [] for il in range(n_layer)}
    end = len(data)
    while off + 12 <= end:
        il, n_used, n_ids = struct.unpack_from("<iii", data, off)
        off += 12
        byte_len = 4 * n_ids
        if off + byte_len > end:
            break
        arr = np.frombuffer(data, dtype=np.int32, count=n_ids, offset=off).copy()
        off += byte_len
        if 0 <= il < n_layer and n_used == n_expert_used and n_ids % n_used == 0:
            per_layer_chunks[il].append(arr.reshape(-1, n_used))

    layer_ids: dict[int, np.ndarray] = {}
    for il, chunks in per_layer_chunks.items():
        if chunks:
            layer_ids[il] = np.vstack(chunks)

    return n_layer, n_experts, n_expert_used, layer_ids


def _load_raw_dir(raw_dir: str, n_layers: int, top_k: int) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for il in range(n_layers):
        p = os.path.join(raw_dir, f"cap_L{il}_topk_ids.raw")
        if os.path.exists(p):
            arr = np.fromfile(p, dtype=np.int8)
            n = len(arr) // top_k
            out[il] = arr[: n * top_k].reshape(n, top_k).astype(np.int32)
    return out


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
    steps: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    n_out = Y.shape[1]
    W = np.zeros((d, n_out), dtype=np.float32)
    p0 = np.clip(Y.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b = np.log(p0 / (1.0 - p0)).astype(np.float32)

    vW = np.zeros_like(W)
    vb = np.zeros_like(b)
    lr = 6.0 / np.sqrt(max(d / 128.0, 1.0))
    mu = 0.85
    inv_n = np.float32(1.0 / max(n, 1))
    reg = np.float32(lam / max(n, 64))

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


def _eval_scores(probs: np.ndarray, Y: np.ndarray, conf_th: float, budget: int) -> dict[str, float]:
    """Evaluate both thresholded precision/recall and top-B GPU prefetch hit rate."""
    tot_true = float(Y.sum())
    if tot_true <= 0:
        return {"prec": 0.0, "rec": 0.0, "topb_prec": 0.0, "topb_rec": 0.0}

    m = probs >= conf_th
    hits = float(Y[m].sum())
    iss = int(m.sum())
    prec = 100.0 * hits / max(iss, 1)
    rec = 100.0 * hits / tot_true

    # Top-B with threshold gate (matches llama_moe_cache budget selection)
    n_tok, n_exp = probs.shape
    b_eff = min(budget, n_exp)
    top_idx = np.argpartition(probs, -b_eff, axis=1)[:, -b_eff:]
    top_probs = np.take_along_axis(probs, top_idx, axis=1)
    top_y = np.take_along_axis(Y, top_idx, axis=1)
    gate = top_probs >= conf_th
    bhits = float(top_y[gate].sum())
    biss = int(gate.sum())
    return {
        "prec": round(prec, 2),
        "rec": round(rec, 2),
        "topb_prec": round(100.0 * bhits / max(biss, 1), 2),
        "topb_rec": round(100.0 * bhits / tot_true, 2),
    }


def _pack_exlt_v2(W: np.ndarray, b: np.ndarray, n_experts: int) -> bytes:
    n_inputs = W.shape[0]
    max_abs = float(np.max(np.abs(W)))
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0 / 127.0
    W_q = np.clip(np.rint(W / scale), -127, 127).astype(np.int8)
    hdr = struct.pack("<4sIIIf", EXLT_MAGIC, EXLT_VERSION, n_experts, n_inputs, scale)
    return hdr + b.astype(np.float32).tobytes() + W_q.tobytes()


def _train_and_eval_layer(task: tuple) -> dict:
    (
        L,
        ids_l,
        ids_m1,
        ids_m2,
        ids_p1,
        out_dir,
        n_experts,
        lam_base,
        steps,
        conf_th,
        budget,
        run_ablation,
        write_sidecar,
    ) = task
    t0 = time.time()

    n = min(len(ids_l), len(ids_p1))
    if ids_m1 is not None:
        n = min(n, len(ids_m1))
    if ids_m2 is not None:
        n = min(n, len(ids_m2))

    X_l = _to_multihot(ids_l[:n], n_experts)
    Y = _to_multihot(ids_p1[:n], n_experts)

    xs = [X_l]
    if ids_m1 is not None:
        xs.append(_to_multihot(ids_m1[:n], n_experts))
    if ids_m2 is not None:
        xs.append(_to_multihot(ids_m2[:n], n_experts))
    X_full = np.hstack(xs)

    split = int(n * 0.8)
    X_tr_l, Y_tr = X_l[:split], Y[:split]
    X_va_l, Y_va = X_l[split:], Y[split:]

    metrics: dict[str, dict[str, float]] = {}

    if run_ablation and split > 10 and (n - split) > 10:
        # 1. Static Top-Hot prior
        p_hot = np.broadcast_to(Y_tr.mean(axis=0, keepdims=True), Y_va.shape)
        metrics["top_hot"] = _eval_scores(p_hot, Y_va, conf_th, budget)

        # 2. Markov-1 empirical co-occurrence: P(e_{L+1} | e_L), aggregated by max over active experts in L
        cnt_l = np.maximum(X_tr_l.sum(axis=0, keepdims=True).T, 1.0)
        cond_mk = (X_tr_l.T @ Y_tr) / cnt_l  # (n_exp, n_exp)
        ids_va_l = np.clip(ids_l[split:n], 0, n_experts - 1)
        p_mk = cond_mk[ids_va_l].max(axis=1)
        metrics["markov_1"] = _eval_scores(p_mk, Y_va, conf_th, budget)

        # 3. Logistic 1-Layer (L -> L+1)
        W1, b1 = _fit_logistic(X_tr_l, Y_tr, lam=lam_base * (X_tr_l.shape[1] / 256.0), steps=steps)
        p_1l = 1.0 / (1.0 + np.exp(-np.clip(X_va_l @ W1 + b1, -15.0, 15.0)))
        metrics["exlt_1l"] = _eval_scores(p_1l, Y_va, conf_th, budget)

        # 4. Logistic 2-Layer (L, L-1 -> L+1) if available
        if ids_m1 is not None:
            X_2l = np.hstack(xs[:2])
            W2, b2 = _fit_logistic(X_2l[:split], Y_tr, lam=lam_base * (X_2l.shape[1] / 256.0), steps=steps)
            p_2l = 1.0 / (1.0 + np.exp(-np.clip(X_2l[split:] @ W2 + b2, -15.0, 15.0)))
            metrics["exlt_2l"] = _eval_scores(p_2l, Y_va, conf_th, budget)

        # 5. EXLT v2 3-Layer (L, L-1, L-2 -> L+1)
        W3, b3 = _fit_logistic(X_full[:split], Y_tr, lam=lam_base * (X_full.shape[1] / 256.0), steps=steps)
        p_3l = 1.0 / (1.0 + np.exp(-np.clip(X_full[split:] @ W3 + b3, -15.0, 15.0)))
        metrics["exlt_3l"] = _eval_scores(p_3l, Y_va, conf_th, budget)

    n_bytes = 0
    if write_sidecar:
        lam_fin = lam_base * (X_full.shape[1] / 256.0)
        W_fin, b_fin = _fit_logistic(X_full, Y, lam=lam_fin, steps=steps)
        blob = _pack_exlt_v2(W_fin, b_fin, n_experts)
        n_bytes = len(blob)
        with open(os.path.join(out_dir, f"L{L}.exlt"), "wb") as f:
            f.write(blob)

    return {
        "layer": L,
        "n_tokens": n,
        "n_inputs": int(X_full.shape[1]),
        "bytes": n_bytes,
        "metrics": metrics,
        "sec": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train EXLT v2 & evaluate baselines from MCT1 or raw captures")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mct1", help="Path to LLAMA_MOE_CACHE_TRACE MCT1 file")
    src.add_argument("--raw-dir", help="Path to directory with cap_L*_topk_ids.raw")
    ap.add_argument("--out-dir", required=True, help="Output directory for L*.exlt sidecars")
    ap.add_argument("--n-layers", type=int, default=48, help="Used only with --raw-dir")
    ap.add_argument("--n-experts", type=int, default=128, help="Used only with --raw-dir")
    ap.add_argument("--top-k", type=int, default=8, help="Used only with --raw-dir")
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--conf", type=float, default=0.65, help="Threshold for Top-B & precision eval")
    ap.add_argument("--budget", type=int, default=2, help="Prefetch budget B for Top-B eval")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Skip writing .exlt sidecars")
    ap.add_argument("--report-json", default="", help="Optional path to save ablation JSON")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mct1:
        n_layers, n_experts, top_k, layer_ids = parse_mct1(args.mct1)
        print(f"Loaded MCT1: n_layers={n_layers}, n_experts={n_experts}, top_k={top_k}, "
              f"captured_layers={len(layer_ids)}, tokens/layer~{len(next(iter(layer_ids.values())))}")
    else:
        n_layers, n_experts, top_k = args.n_layers, args.n_experts, args.top_k
        layer_ids = _load_raw_dir(args.raw_dir, n_layers, top_k)
        print(f"Loaded raw_dir: n_layers={n_layers}, n_experts={n_experts}, top_k={top_k}")

    tasks = []
    for L in range(n_layers - 1):
        if L not in layer_ids or (L + 1) not in layer_ids:
            continue
        tasks.append((
            L,
            layer_ids[L],
            layer_ids.get(L - 1),
            layer_ids.get(L - 2),
            layer_ids[L + 1],
            args.out_dir,
            n_experts,
            args.lam,
            args.steps,
            args.conf,
            args.budget,
            not args.no_ablation,
            not args.eval_only,
        ))

    if not tasks:
        raise RuntimeError("No consecutive layer pairs found in input trace.")

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_train_and_eval_layer, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["layer"])
    tot_kb = sum(r["bytes"] for r in results) / 1024.0
    print(f"Completed {len(results)} layer transitions in {time.time() - t0:.1f}s "
          f"(sidecars: {tot_kb:.1f} KB)")

    if not args.no_ablation and results[0]["metrics"]:
        methods = ["top_hot", "markov_1", "exlt_1l", "exlt_2l", "exlt_3l"]
        print(f"\n=== Held-out 80/20 Ablation (@ conf>={args.conf:.2f}, budget B={args.budget}) ===")
        print(f"{'Method':12s} | {'Prec':>7s} | {'Rec':>7s} | {'TopB Prec':>9s} | {'TopB Rec':>8s}")
        print("-" * 56)
        summary = {}
        for m in methods:
            vals = [r["metrics"][m] for r in results if m in r["metrics"]]
            if not vals:
                continue
            s = {k: round(float(np.mean([v[k] for v in vals])), 2) for k in vals[0]}
            summary[m] = s
            print(f"{m:12s} | {s['prec']:6.2f}% | {s['rec']:6.2f}% | {s['topb_prec']:8.2f}% | {s['topb_rec']:7.2f}%")

        if args.report_json:
            Path(args.report_json).write_text(
                json.dumps({"summary": summary, "per_layer": results}, indent=2),
                encoding="utf-8",
            )
            print(f"Saved ablation report to {args.report_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
