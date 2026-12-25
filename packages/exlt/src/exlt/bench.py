"""Reproducible benchmark suite for EXLT v2 (latency, early-cutoff, quantization, baselines)."""

from __future__ import annotations

import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .baselines import evaluate_baselines
from .core import (
    ContinuousCertaintyPredictor,
    ExltSidecar,
    compute_calibration_metrics,
    to_multihot,
)
from .native import native_available


def generate_synthetic_moe_trace(
    n_tokens: int = 4000,
    n_experts: int = 128,
    top_k: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic 3-layer correlated sparse MoE routing transitions (L-2, L-1, L -> L+1).

    Models latent semantic clusters + residual cross-layer pathways + stochastic routing noise
    so users can benchmark EXLT v2 vs Top-Hot / Markov-1 / 1L / 2L out of the box.
    """
    rng = np.random.default_rng(seed)
    n_clusters = 16
    cluster_id = rng.integers(0, n_clusters, size=n_tokens)

    # Each layer has cluster preferences plus sparse cross-layer transition couplings
    C_m2 = rng.normal(0.0, 0.4, size=(n_clusters, n_experts)).astype(np.float32)
    C_m1 = rng.normal(0.0, 0.4, size=(n_clusters, n_experts)).astype(np.float32)
    C_cur = rng.normal(0.0, 0.4, size=(n_clusters, n_experts)).astype(np.float32)
    for c in range(n_clusters):
        base = (c * (n_experts // n_clusters)) % n_experts
        idx = (base + np.arange(top_k + 4)) % n_experts
        C_m2[c, idx] += 1.6
        C_m1[c, (idx + 3) % n_experts] += 1.6
        C_cur[c, (idx + 7) % n_experts] += 1.6

    W_cur_next = (rng.normal(0.0, 0.25, size=(n_experts, n_experts)) * (rng.random((n_experts, n_experts)) < 0.08)).astype(np.float32)
    W_m1_next = (rng.normal(0.0, 0.20, size=(n_experts, n_experts)) * (rng.random((n_experts, n_experts)) < 0.06)).astype(np.float32)
    W_m2_next = (rng.normal(0.0, 0.15, size=(n_experts, n_experts)) * (rng.random((n_experts, n_experts)) < 0.05)).astype(np.float32)
    # Strong diagonal / shifted skip pathways mimicking real residual MoE routing
    for e in range(n_experts):
        W_cur_next[e, (e + 1) % n_experts] += 1.85
        W_cur_next[e, (e + 5) % n_experts] += 0.95
        W_m1_next[e, (e + 2) % n_experts] += 1.35
        W_m2_next[e, (e + 4) % n_experts] += 0.95

    def _topk(logits: np.ndarray) -> np.ndarray:
        idx = np.argpartition(logits, -top_k, axis=1)[:, -top_k:]
        return np.sort(idx, axis=1).astype(np.int32)

    ids_m2 = _topk(C_m2[cluster_id] + rng.normal(0.0, 0.9, size=(n_tokens, n_experts)))
    ids_m1 = _topk(C_m1[cluster_id] + 0.35 * to_multihot(ids_m2, n_experts) @ W_m1_next + rng.normal(0.0, 0.9, size=(n_tokens, n_experts)))
    ids_cur = _topk(C_cur[cluster_id] + 0.45 * to_multihot(ids_m1, n_experts) @ W_cur_next + rng.normal(0.0, 0.9, size=(n_tokens, n_experts)))

    X_cur = to_multihot(ids_cur, n_experts)
    X_m1 = to_multihot(ids_m1, n_experts)
    X_m2 = to_multihot(ids_m2, n_experts)
    next_logits = (
        X_cur @ W_cur_next
        + X_m1 @ W_m1_next
        + X_m2 @ W_m2_next
        + rng.normal(0.0, 0.75, size=(n_tokens, n_experts))
    )
    ids_next = _topk(next_logits)
    return ids_m2, ids_m1, ids_cur, ids_next


def bench_latency(
    sidecar: ExltSidecar,
    k_per_layer: int = 8,
    n_native_calls: int = 50000,
    n_numpy_calls: int = 4000,
    min_conf: float = 0.65,
    seed: int = 42,
    active_indices: np.ndarray | None = None,
) -> dict:
    """Microbenchmark inference latency (µs/call) & early logit cutoff speedup."""
    rng = np.random.default_rng(seed)
    n_exp = sidecar.n_outputs
    n_hist = sidecar.n_history_layers

    n_rows = max(n_native_calls, n_numpy_calls)
    if active_indices is not None:
        base_idx = np.ascontiguousarray(active_indices, dtype=np.int32)
        k_active = int(base_idx.shape[1])
        reps = (n_rows + len(base_idx) - 1) // len(base_idx)
        active = np.tile(base_idx, (reps, 1))[:n_rows]
    else:
        k_active = k_per_layer * n_hist
        active = np.empty((n_rows, k_active), dtype=np.int32)
        for h in range(n_hist):
            base = h * n_exp
            for r in range(n_rows):
                active[r, h * k_per_layer : (h + 1) * k_per_layer] = base + rng.choice(n_exp, size=k_per_layer, replace=False)

    res: dict = {
        "n_outputs": n_exp,
        "n_inputs": sidecar.n_inputs,
        "k_active": k_active,
        "sidecar_kb": round(sidecar.size_bytes / 1024.0, 2),
        "native_available": native_available(),
    }

    # 1. Pure NumPy benchmark
    sub = active[:n_numpy_calls]
    t0 = time.perf_counter()
    _, skip_np_cut = sidecar.predict_batch_indices(sub, min_conf=min_conf, use_native=False)
    dt_np_cut = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, _ = sidecar.predict_batch_indices(sub, min_conf=0.0, use_native=False)
    dt_np_full = time.perf_counter() - t0

    res["numpy_cutoff_us"] = round(dt_np_cut * 1e6 / n_numpy_calls, 2)
    res["numpy_full_us"] = round(dt_np_full * 1e6 / n_numpy_calls, 2)
    res["ocean_skip_pct"] = round(100.0 * skip_np_cut / (n_numpy_calls * n_exp), 2)

    # 2. Native C99 int8/int16 kernel benchmark (mirrors C++ runtime)
    if native_available():
        sub_c = active[:n_native_calls]
        # Warmup
        sidecar.predict_batch_indices(sub_c[:256], min_conf=min_conf, use_native=True)

        t0 = time.perf_counter()
        _, skip_c = sidecar.predict_batch_indices(sub_c, min_conf=min_conf, use_native=True)
        dt_c_cut = time.perf_counter() - t0

        t0 = time.perf_counter()
        _, _ = sidecar.predict_batch_indices(sub_c, min_conf=0.0, use_native=True)
        dt_c_full = time.perf_counter() - t0

        c_cut_us = dt_c_cut * 1e6 / n_native_calls
        c_full_us = dt_c_full * 1e6 / n_native_calls
        res["native_cutoff_us"] = round(c_cut_us, 3)
        res["native_full_us"] = round(c_full_us, 3)
        res["cutoff_speedup_x"] = round(c_full_us / max(c_cut_us, 1e-9), 2)
        res["native_throughput_kcalls_s"] = round(1e3 / max(c_cut_us, 1e-9), 1)
        res["ocean_skip_pct"] = round(100.0 * skip_c / (n_native_calls * n_exp), 2)

    return res


def run_full_benchmark(
    sidecar_path: str | os.PathLike | None = None,
    n_tokens: int = 4000,
    min_conf: float = 0.65,
    hot_conf: float = 0.70,
    budget: int = 2,
) -> dict:
    """Run self-contained EXLT v2 benchmark suite (latency, baselines, quantization, sweep)."""
    ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(n_tokens=n_tokens, n_experts=128, top_k=8)
    n_exp = 128
    split = int(n_tokens * 0.8)

    X_3l = np.hstack([
        to_multihot(ids_cur, n_exp),
        to_multihot(ids_m1, n_exp),
        to_multihot(ids_m2, n_exp),
    ])
    Y = to_multihot(ids_next, n_exp)

    # Train EXLT v2 model & measure training time + int8 fidelity
    t0 = time.perf_counter()
    model = ContinuousCertaintyPredictor.fit(
        X_3l[:split], Y[:split], lam=4.0, steps=80, min_conf=min_conf, hot_conf=hot_conf
    )
    train_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    quant = model.quantization_delta(X_3l[split:], Y[split:], budget=budget)
    sweep = [asdict(m) for m in model.calibrate_thresholds(X_3l[split:], Y[split:], budget=budget)]

    baselines_raw = evaluate_baselines(
        ids_cur=ids_cur,
        ids_next=ids_next,
        n_experts=n_exp,
        ids_prev=ids_m1,
        ids_prev2=ids_m2,
        min_conf=min_conf,
        hot_conf=hot_conf,
        budget=budget,
    )
    baselines = {k: asdict(v) for k, v in baselines_raw.items()}

    sc_for_lat = ExltSidecar.load(sidecar_path) if sidecar_path else model.sidecar
    # Build realistic held-out active index matrix when benchmarking synthetic 3L sidecar
    if sidecar_path is None:
        val_active = np.hstack([
            ids_cur[split:],
            ids_m1[split:] + n_exp,
            ids_m2[split:] + 2 * n_exp,
        ]).astype(np.int32)
        latency = bench_latency(sc_for_lat, k_per_layer=8, min_conf=min_conf, active_indices=val_active)
    else:
        latency = bench_latency(sc_for_lat, k_per_layer=8, min_conf=min_conf)

    return {
        "system": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "native_c_kernel": native_available(),
        },
        "config": {
            "n_tokens": n_tokens,
            "n_experts": n_exp,
            "top_k": 8,
            "min_conf": min_conf,
            "hot_conf": hot_conf,
            "budget": budget,
            "sidecar_source": str(sidecar_path) if sidecar_path else "synthetic_3l",
        },
        "train_one_layer_ms": train_ms,
        "sidecar_summary": sc_for_lat.summary(),
        "quantization_fidelity": quant,
        "latency": latency,
        "baselines": baselines,
        "threshold_sweep": sweep,
    }


def format_markdown_report(rep: dict) -> str:
    """Format benchmark dictionary into clean Markdown tables."""
    lines: list[str] = []
    lat = rep["latency"]
    cfg = rep["config"]
    q = rep["quantization_fidelity"]
    sc = rep["sidecar_summary"]

    lines.append("## EXLT v2 Benchmark Report")
    lines.append("")
    lines.append(
        f"- **Shape:** `{sc['n_inputs']} -> {sc['n_outputs']}` (`{sc['history_layers']}` history layers), "
        f"sidecar size **`{sc['size_kb']} KB`** (`{sc['compression_vs_fp32']}x` smaller than `fp32`)"
    )
    lines.append(f"- **Single-layer train time:** `{rep['train_one_layer_ms']} ms` (`{cfg['n_tokens']}` tokens, 80/20 split)")
    lines.append("")

    lines.append("### 1. Inference Latency & Early Logit Cutoff (Ocean Rejection)")
    lines.append("")
    lines.append("| Backend | Full Sigmoid (`min_conf=0`) | Early Logit Cutoff (`min_conf=0.65`) | Speedup | Ocean Skipped (`expf` avoided) |")
    lines.append("|---|---:|---:|---:|---:|")
    if lat.get("native_available"):
        lines.append(
            f"| **Native C99 (`int8 -> int16`)** | `{lat['native_full_us']:.3f} µs/call` | "
            f"**`{lat['native_cutoff_us']:.3f} µs/call`** (`{lat['native_throughput_kcalls_s']:.0f}k calls/s`) | "
            f"**`{lat['cutoff_speedup_x']:.2f}x`** | **`{lat['ocean_skip_pct']:.1f}%`** |"
        )
    lines.append(
        f"| **Pure NumPy fallback** | `{lat['numpy_full_us']:.2f} µs/call` | "
        f"`{lat['numpy_cutoff_us']:.2f} µs/call` | "
        f"`{lat['numpy_full_us'] / max(lat['numpy_cutoff_us'], 1e-6):.2f}x` | `{lat['ocean_skip_pct']:.1f}%` |"
    )
    lines.append("")

    lines.append("### 2. Baseline Comparison (Held-Out 80/20, `@ p >= 0.65, B = 2`)")
    lines.append("")
    lines.append("| Method | Prec | Rec | F1 | `Top-2` Prec | `Top-2` Rec | ECE | Brier | `IO_Amp` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("top_hot", "markov_1", "exlt_1l", "exlt_2l", "exlt_3l"):
        if name not in rep["baselines"]:
            continue
        m = rep["baselines"][name]
        lines.append(
            f"| `{name}` | `{m['precision']:.2f}%` | `{m['recall']:.2f}%` | `{m['f1']:.2f}%` | "
            f"`{m['topb_precision']:.2f}%` | `{m['topb_recall']:.2f}%` | "
            f"`{m['ece']:.5f}` | `{m['brier_score']:.5f}` | `{m['io_amp']:.3f}` |"
        )
    lines.append("")

    lines.append("### 3. `int8` Quantization Fidelity (`fp32` vs `int8`)")
    lines.append("")
    lines.append(
        f"- Max `|Δp|`: `{q['max_abs_prob_diff']}` | Mean `|Δp|`: `{q['mean_abs_prob_diff']}` | "
        f"Prec: `{q['fp32_prec']:.2f}% -> {q['int8_prec']:.2f}%` | "
        f"`Top-2` Prec: `{q['fp32_topb_prec']:.2f}% -> {q['int8_topb_prec']:.2f}%`"
    )
    lines.append("")

    lines.append("### 4. Continuous Certainty Island Threshold Sweep (`B = 2`)")
    lines.append("")
    lines.append("| Threshold (`min_conf`) | Zone Role | Prec | Rec | `Top-2` Prec | Ocean Skipped | `IO_Amp` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for row in rep["threshold_sweep"]:
        th = row["min_conf"]
        role = "Aggressive / CPU" if th < 0.50 else ("Balanced" if th < 0.65 else ("PCIe Island (default)" if abs(th - 0.65) < 1e-6 else ("Hotness Guard" if abs(th - 0.70) < 1e-6 else "Ultra-High Certainty")))
        lines.append(
            f"| `{th:.2f}` | {role} | `{row['precision']:.2f}%` | `{row['recall']:.2f}%` | "
            f"`{row['topb_precision']:.2f}%` | `{row['ocean_skip_pct']:.1f}%` | `{row['io_amp']:.3f}` |"
        )
    return "\n".join(lines)
