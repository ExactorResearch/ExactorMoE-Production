"""Non-LLM & cross-domain workloads for EXLT v2 (Continuous Certainty Islands).

Demonstrates and benchmarks EXLT v2 beyond MoE LLMs across 5 distinct domains:
  1. storage_nvme      — Database / NVMe B-tree page prefetching (128 pages)
  2. cdn_api           — Edge CDN & microservice API cache pre-warming (96 routes)
  3. fraud_triage      — Real-time FinTech / cyber alert triage (rectangular 384 -> 32)
  4. recsys_shards     — High-throughput RecSys embedding shard prefetch (rectangular 384 -> 64)
  5. real_code_stream  — Real non-LLM source-code identifier/symbol cache stream (Python stdlib)
"""

from __future__ import annotations

import hashlib
import inspect
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .baselines import Markov1Baseline, StaticHotBaseline
from .bench import bench_latency
from .core import ContinuousCertaintyPredictor, compute_calibration_metrics, to_multihot


@dataclass
class DomainDataset:
    name: str
    title: str
    n_step_features: int
    n_outputs: int
    k_active_per_step: int
    min_conf: float
    hot_conf: float
    budget: int
    ids_m2: np.ndarray
    ids_m1: np.ndarray
    ids_cur: np.ndarray
    Y_next: np.ndarray


def _topk_rows(scores: np.ndarray, k: int) -> np.ndarray:
    idx = np.argpartition(scores, -k, axis=1)[:, -k:]
    return np.sort(idx, axis=1).astype(np.int32)


def make_storage_nvme_dataset(n_steps: int = 4000, seed: int = 101) -> DomainDataset:
    """Database / NVMe page access trace: B-tree traversals + sequential scan streaks + OLTP noise."""
    rng = np.random.default_rng(seed)
    n_pages = 128
    k = 4

    # Simulate 24 query templates (multi-page B-tree paths + range scans) interleaved with random OLTP misses
    seq = np.zeros((n_steps + 3, k), dtype=np.int32)
    cur_template = 0
    step_in_template = 0
    for t in range(n_steps + 3):
        if step_in_template == 0 or rng.random() < 0.20:
            cur_template = int(rng.integers(0, 24))
            step_in_template = 0
        base = (cur_template * 5 + step_in_template * 2) % n_pages
        # 2 deterministic traversal/scan pages + 1 conditional secondary index + 1 noisy OLTP page
        p0 = base
        p1 = (base + 1) % n_pages
        p2 = (cur_template * 3 + (step_in_template % 4) * 7) % n_pages
        if rng.random() < 0.25:
            p2 = int(rng.integers(0, n_pages))
        p3 = int(rng.integers(0, n_pages))
        row = sorted({p0, p1, p2, p3})
        while len(row) < k:
            cand = int(rng.integers(0, n_pages))
            if cand not in row:
                row.append(cand)
        seq[t] = sorted(row[:k])
        step_in_template = (step_in_template + 1) % 6

    return DomainDataset(
        name="storage_nvme",
        title="NVMe / DB B-Tree Page Prefetch (128 -> 128)",
        n_step_features=n_pages,
        n_outputs=n_pages,
        k_active_per_step=k,
        min_conf=0.65,
        hot_conf=0.75,
        budget=2,
        ids_m2=seq[:-3],
        ids_m1=seq[1:-2],
        ids_cur=seq[2:-1],
        Y_next=to_multihot(seq[3:], n_pages),
    )


def make_cdn_api_dataset(n_steps: int = 4000, seed: int = 202) -> DomainDataset:
    """Edge CDN & microservice session trace: 96 endpoints/assets with multi-step user funnels."""
    rng = np.random.default_rng(seed)
    n_routes = 96
    k = 5
    n_funnels = 12

    # 3-step funnel trajectories where step t+1 depends on (t, t-1, t-2)
    seq = np.zeros((n_steps + 3, k), dtype=np.int32)
    funnel = 0
    stage = 0
    for t in range(n_steps + 3):
        if stage == 0 or rng.random() < 0.18:
            funnel = int(rng.integers(0, n_funnels))
            stage = 0
        # Funnel-specific microservice fan-out (3 core assets + 2 burst/random assets)
        anchor = (funnel * 7 + stage * 3) % n_routes
        core = [
            anchor,
            (anchor + 1) % n_routes,
            (funnel * 5 + ((stage + 2) % 5) * 4) % n_routes,
        ]
        # Branching at stage 3 depends on funnel parity + stage history
        if stage >= 2 and rng.random() < 0.80:
            core.append((funnel * 4 + 48 + stage) % n_routes)
        s = set(core)
        while len(s) < k:
            s.add(int(rng.integers(0, n_routes)))
        seq[t] = sorted(list(s))[:k]
        stage = (stage + 1) % 5

    return DomainDataset(
        name="cdn_api",
        title="Edge CDN / Microservice Cache Pre-warming (96 -> 96)",
        n_step_features=n_routes,
        n_outputs=n_routes,
        k_active_per_step=k,
        min_conf=0.65,
        hot_conf=0.70,
        budget=2,
        ids_m2=seq[:-3],
        ids_m1=seq[1:-2],
        ids_cur=seq[2:-1],
        Y_next=to_multihot(seq[3:], n_routes),
    )


def make_fraud_triage_dataset(n_steps: int = 4500, seed: int = 303) -> DomainDataset:
    """Real-time FinTech / Cyber alert triage (rectangular 384 telemetry flags -> 32 alert classes).

    Models sparse discrete behavioral signals across 3 sliding time windows (t-2, t-1, t).
    Multi-step escalation patterns trigger specific fraud/intrusion alert classes; benign
    noise makes single-window heuristics noisy, so Continuous Certainty Islands separate:
      - p >= 0.75: Auto-block / high-certainty escalation
      - p in [0.65, 0.75): Fast secondary review
      - p < 0.65: Ocean of Uncertainty -> abstain (prevent alert fatigue)
    """
    rng = np.random.default_rng(seed)
    n_flags = 128
    n_alerts = 32
    k = 6

    # Generate 3-window telemetry flags (128 flags, 6 active per window)
    ids_m2 = np.array([np.sort(rng.choice(n_flags, size=k, replace=False)) for _ in range(n_steps)], dtype=np.int32)
    ids_m1 = np.array([np.sort(rng.choice(n_flags, size=k, replace=False)) for _ in range(n_steps)], dtype=np.int32)
    ids_cur = np.array([np.sort(rng.choice(n_flags, size=k, replace=False)) for _ in range(n_steps)], dtype=np.int32)

    # Inject realistic multi-window attack/fraud chains into ~35% of windows
    Y = np.zeros((n_steps, n_alerts), dtype=np.float32)
    for t in range(n_steps):
        if rng.random() < 0.40:
            n_ev = int(rng.integers(1, 3))
            for _ in range(n_ev):
                a = int(rng.integers(0, n_alerts))
                # Alert `a` has multi-window precursor indicators across t-2, t-1, t
                f_m2 = (a * 3) % n_flags
                f_m1 = (a * 3 + 1) % n_flags
                f_c0 = (a * 3 + 2) % n_flags
                f_c1 = (a * 3 + 33) % n_flags
                ids_m2[t, 0] = f_m2
                ids_m1[t, 0] = f_m1
                ids_cur[t, 0] = f_c0
                if rng.random() < 0.85:
                    ids_cur[t, 1] = f_c1
                # Genuine alert fires with 90% probability when full multi-window chain appears
                if rng.random() < 0.90:
                    Y[t, a] = 1.0
        # Decoy single-window spikes (false-alarm traps for 1-window Markov baselines!)
        if rng.random() < 0.25:
            decoy = int(rng.integers(0, n_alerts))
            ids_cur[t, 2] = (decoy * 3 + 2) % n_flags
            # Without t-2 & t-1 precursors, rarely a real incident (~12%)
            if rng.random() < 0.12:
                Y[t, decoy] = 1.0

    return DomainDataset(
        name="fraud_triage",
        title="Real-Time Cyber / Fraud Alert Triage (384 -> 32)",
        n_step_features=n_flags,
        n_outputs=n_alerts,
        k_active_per_step=k,
        min_conf=0.65,
        hot_conf=0.75,
        budget=2,
        ids_m2=ids_m2,
        ids_m1=ids_m1,
        ids_cur=ids_cur,
        Y_next=Y,
    )


def make_recsys_shards_dataset(n_steps: int = 4000, seed: int = 404) -> DomainDataset:
    """High-throughput RecSys / Feature-Store embedding shard prefetch (rectangular 384 -> 64)."""
    rng = np.random.default_rng(seed)
    n_items = 128
    n_shards = 64
    k = 6

    n_personas = 16
    persona = rng.integers(0, n_personas, size=n_steps)
    P_m2 = rng.normal(0.0, 0.35, size=(n_personas, n_items)).astype(np.float32)
    P_m1 = rng.normal(0.0, 0.35, size=(n_personas, n_items)).astype(np.float32)
    P_cur = rng.normal(0.0, 0.35, size=(n_personas, n_items)).astype(np.float32)
    for p in range(n_personas):
        idx = (p * 8 + np.arange(10)) % n_items
        P_m2[p, idx] += 1.5
        P_m1[p, (idx + 2) % n_items] += 1.5
        P_cur[p, (idx + 5) % n_items] += 1.5

    ids_m2 = _topk_rows(P_m2[persona] + rng.normal(0.0, 0.85, size=(n_steps, n_items)), k)
    ids_m1 = _topk_rows(P_m1[persona] + rng.normal(0.0, 0.85, size=(n_steps, n_items)), k)
    ids_cur = _topk_rows(P_cur[persona] + rng.normal(0.0, 0.85, size=(n_steps, n_items)), k)

    # Shard activations combine 3-step item co-affinity
    W0 = (rng.normal(0.0, 0.25, size=(n_items, n_shards)) * (rng.random((n_items, n_shards)) < 0.10)).astype(np.float32)
    W1 = (rng.normal(0.0, 0.20, size=(n_items, n_shards)) * (rng.random((n_items, n_shards)) < 0.08)).astype(np.float32)
    W2 = (rng.normal(0.0, 0.18, size=(n_items, n_shards)) * (rng.random((n_items, n_shards)) < 0.06)).astype(np.float32)
    for i in range(n_items):
        W0[i, i % n_shards] += 1.7
        W1[i, (i + 3) % n_shards] += 1.25
        W2[i, (i + 7) % n_shards] += 0.95

    logits = (
        to_multihot(ids_cur, n_items) @ W0
        + to_multihot(ids_m1, n_items) @ W1
        + to_multihot(ids_m2, n_items) @ W2
        + rng.normal(0.0, 0.70, size=(n_steps, n_shards))
    )
    shard_ids = _topk_rows(logits, 4)

    return DomainDataset(
        name="recsys_shards",
        title="RecSys Embedding Shard Prefetch (384 -> 64)",
        n_step_features=n_items,
        n_outputs=n_shards,
        k_active_per_step=k,
        min_conf=0.65,
        hot_conf=0.70,
        budget=2,
        ids_m2=ids_m2,
        ids_m1=ids_m1,
        ids_cur=ids_cur,
        Y_next=to_multihot(shard_ids, n_shards),
    )


def make_real_code_stream_dataset(max_windows: int = 4500) -> DomainDataset:
    """Real non-LLM sequential data: identifier symbol-bucket prefetch over Python stdlib source files.

    Hashes real Python identifiers from standard library modules (`json`, `urllib`, `asyncio`,
    `argparse`, `pathlib`, `inspect`, `collections`, `email`) into 128 symbol-cache buckets,
    grouping 4 consecutive source lines per window and predicting the next window's active buckets.
    Zero external downloads, 100% real non-LLM sequential text/code data.
    """
    import argparse
    import collections
    import email
    import json
    import pathlib
    import urllib.request

    n_buckets = 128
    k = 6
    ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

    mods = [json, pathlib, argparse, collections, inspect, urllib.request, email]
    lines: list[str] = []
    for mod in mods:
        p = Path(inspect.getfile(mod))
        if p.is_file():
            try:
                lines.extend(p.read_text(encoding="utf-8", errors="ignore").splitlines())
            except OSError:
                continue
        if p.parent.is_dir() and mod in (json, email):
            for sub in sorted(p.parent.glob("*.py"))[:12]:
                try:
                    lines.extend(sub.read_text(encoding="utf-8", errors="ignore").splitlines())
                except OSError:
                    continue

    # Build sliding windows of 4 non-empty lines -> top-k hashed symbol buckets per window
    windows: list[list[int]] = []
    buf: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        buf.append(s)
        if len(buf) == 4:
            toks = ident_re.findall(" ".join(buf))
            buf.clear()
            if len(toks) < 3:
                continue
            counts: dict[int, int] = {}
            for tok in toks:
                b = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=2).hexdigest(), 16) % n_buckets
                counts[b] = counts.get(b, 0) + 1
            ranked = sorted(counts.keys(), key=lambda x: (-counts[x], x))
            if len(ranked) < k:
                for pad in range(k - len(ranked)):
                    cand = (ranked[0] + pad + 1) % n_buckets
                    while cand in ranked:
                        cand = (cand + 1) % n_buckets
                    ranked.append(cand)
            windows.append(sorted(ranked[:k]))
            if len(windows) >= max_windows + 3:
                break

    arr = np.asarray(windows, dtype=np.int32)
    return DomainDataset(
        name="real_code_stream",
        title="Real Python Stdlib Symbol-Cache Stream (384 -> 128)",
        n_step_features=n_buckets,
        n_outputs=n_buckets,
        k_active_per_step=k,
        min_conf=0.55,
        hot_conf=0.70,
        budget=2,
        ids_m2=arr[:-3],
        ids_m1=arr[1:-2],
        ids_cur=arr[2:-1],
        Y_next=to_multihot(arr[3:], n_buckets),
    )


def benchmark_domain(ds: DomainDataset, steps: int = 80, lam: float = 4.0) -> dict:
    """Evaluate Top-Hot, Markov-1, EXLT 1-step, and EXLT v2 (3-step) + native C99 latency on one domain."""
    n = len(ds.Y_next)
    split = int(n * 0.8)

    X_cur = to_multihot(ds.ids_cur, ds.n_step_features)
    X_m1 = to_multihot(ds.ids_m1, ds.n_step_features)
    X_m2 = to_multihot(ds.ids_m2, ds.n_step_features)
    X_3 = np.hstack([X_cur, X_m1, X_m2])
    Y_tr, Y_va = ds.Y_next[:split], ds.Y_next[split:]

    # 1. Static Top-Hot
    hot = StaticHotBaseline.fit(Y_tr)
    m_hot = compute_calibration_metrics(hot.predict_proba(len(Y_va)), Y_va, ds.min_conf, ds.hot_conf, ds.budget)

    # 2. Markov-1 (step t -> step t+1)
    mk = Markov1Baseline.fit(X_cur[:split], Y_tr)
    m_mk = compute_calibration_metrics(mk.predict_proba_from_ids(ds.ids_cur[split:]), Y_va, ds.min_conf, ds.hot_conf, ds.budget)

    # 3. EXLT 1-step (t -> t+1)
    mod1 = ContinuousCertaintyPredictor.fit(X_cur[:split], Y_tr, lam=lam, steps=steps, min_conf=ds.min_conf, hot_conf=ds.hot_conf)
    m_1s = mod1.evaluate(X_cur[split:], Y_va, min_conf=ds.min_conf, hot_conf=ds.hot_conf, budget=ds.budget)

    # 4. EXLT v2 3-step (t, t-1, t-2 -> t+1)
    mod3 = ContinuousCertaintyPredictor.fit(X_3[:split], Y_tr, lam=lam, steps=steps, min_conf=ds.min_conf, hot_conf=ds.hot_conf)
    m_3s = mod3.evaluate(X_3[split:], Y_va, min_conf=ds.min_conf, hot_conf=ds.hot_conf, budget=ds.budget)
    qdelta = mod3.quantization_delta(X_3[split:], Y_va, budget=ds.budget)

    # Native C99 latency on real held-out active index matrix
    val_active = np.hstack([
        ds.ids_cur[split:],
        ds.ids_m1[split:] + ds.n_step_features,
        ds.ids_m2[split:] + 2 * ds.n_step_features,
    ]).astype(np.int32)
    lat = bench_latency(
        mod3.sidecar,
        k_per_layer=ds.k_active_per_step,
        n_native_calls=50000,
        n_numpy_calls=2000,
        min_conf=ds.min_conf,
        active_indices=val_active,
    )

    return {
        "name": ds.name,
        "title": ds.title,
        "n_samples": n,
        "shape": f"{3 * ds.n_step_features} -> {ds.n_outputs}",
        "min_conf": ds.min_conf,
        "hot_conf": ds.hot_conf,
        "budget": ds.budget,
        "sidecar_kb": mod3.sidecar.summary()["size_kb"],
        "quantization_delta": qdelta,
        "latency": lat,
        "metrics": {
            "top_hot": asdict(m_hot),
            "markov_1": asdict(m_mk),
            "exlt_1step": asdict(m_1s),
            "exlt_3step": asdict(m_3s),
        },
    }


def run_cross_domain_benchmarks() -> list[dict]:
    """Run all 5 non-LLM cross-domain benchmarks and return structured results."""
    datasets = [
        make_storage_nvme_dataset(),
        make_cdn_api_dataset(),
        make_fraud_triage_dataset(),
        make_recsys_shards_dataset(),
        make_real_code_stream_dataset(),
    ]
    return [benchmark_domain(ds) for ds in datasets]


def format_cross_domain_markdown(rows: list[dict]) -> str:
    lines = [
        "## EXLT v2 Cross-Domain Benchmark (Non-LLM Workloads)",
        "",
        "| Domain | Shape | Sidecar | `Markov-1` Top-2 / ECE | **`EXLT v2` (3-step) Top-2 / ECE** | `EXLT v2` Prec / Rec | Ocean Skip | Native C99 Latency |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        mk = r["metrics"]["markov_1"]
        ex = r["metrics"]["exlt_3step"]
        lat = r["latency"]
        lat_str = f"**`{lat['native_cutoff_us']:.3f} µs`** ({lat['cutoff_speedup_x']:.2f}x)" if lat.get("native_available") else f"`{lat['numpy_cutoff_us']:.1f} µs` (NumPy)"
        lines.append(
            f"| **{r['title']}** | `{r['shape']}` | `{r['sidecar_kb']:.1f} KB` | "
            f"`{mk['topb_precision']:.1f}%` / `{mk['ece']:.4f}` | "
            f"**`{ex['topb_precision']:.1f}%`** / **`{ex['ece']:.4f}`** | "
            f"`{ex['precision']:.1f}%` / `{ex['recall']:.1f}%` | "
            f"`{ex['ocean_skip_pct']:.1f}%` | {lat_str} |"
        )
    return "\n".join(lines)
