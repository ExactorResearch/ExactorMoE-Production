# `exlt-v2` — Continuous Certainty Islands (`int8` Sub-Microsecond Sparse Predictor)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Sub-Microsecond C99](https://img.shields.io/badge/C99%20kernel-0.08–0.61%20µs-brightgreen.svg)](#verified-benchmarks)

**`exlt-v2`** (*Exactor Logistic Transition v2*) is a standalone, pip-installable library (requiring only `numpy>=1.24`) for building **Continuous Certainty Islands** — compact, calibrated, white-box predictors with explicit abstention in the *Ocean of Uncertainty*.

It provides **two clean predictors** sharing the exact same 3-zone philosophy:

1. **`ContinuousCertaintyPredictor` (`EXLT v2`, `int8`, `0.08–0.61 µs/call` in C99):**
   For **sparse binary / ID streams** (MoE LLM expert prefetching in `llama.cpp`, NVMe/DB pages, Edge CDN routes, RecSys shards, binary telemetry).
2. **`RealCertaintyPredictor` (`RealEXLT`, 100% White-Box):**
   For **continuous & mixed real-valued tabular data** ($x \in \mathbb{R}^d$: amounts, frequencies, sensors, credit/risk). Combines supervised 1D thermometer cuts + compact 2–3 condition geometric Box Islands + per-sample `.explain(x)` reason codes.

---

## Why Continuous Certainty Islands?

When running large MoE models (like `Qwen3-30B-A3B` or `DeepSeek-Coder-V2-Lite`) on VRAM-constrained GPUs (e.g., 4 GB laptop GPUs), inactive experts reside in system RAM and stream over PCIe into a bounded VRAM cache. Prefetching the wrong expert wastes precious PCIe bandwidth and evicts hot cache entries; prefetching nothing stalls the GPU on every miss.

Traditional discrete boolean cubes struggle with cross-layer neural routing because attention + residual streams between layer $L$ and $L+1$ make expert transitions **probabilistic and additive** rather than exact logic gates.

**`EXLT v2`** lifts the *"Islands of Certainty vs. Ocean of Uncertainty"* philosophy into **continuous, calibrated probability space**:

1. **Multi-layer sparse input:** Reads only the sparse active expert IDs of the last three layers `(L, L-1, L-2)` (e.g. `24` active bits out of `384` for a `top-8`, `128`-expert MoE — never touching hidden-state tensors or GPU compute).
2. **Symmetric `int8` weights + `int16` accumulation:** Compresses weights **`3.97×`** vs `fp32` (`48.5 KB/layer`, `2.2 MB` for all `47` transitions of `Qwen3-30B-A3B`) with **`0.00%` `Top-2` precision loss** and **`ECE = 0.0054`**.
3. **Three calibrated operational zones:**

```text
 (L, L-1, L-2) sparse IDs ──► int8 row gather ──► int16 sum ──► logit = b + scale·acc
                                                                       │
        ┌──────────────────────────────────────────────────────────────┼────────────────────────────┐
        ▼                                                              ▼                            ▼
  logit < ln(0.65/0.35)                                   p ∈ [0.65, 0.70)                   p ∈ [0.70, 1.00]
  ─────────────────────                                   ────────────────                   ────────────────
  OCEAN OF UNCERTAINTY                                    PCIE CERTAINTY ISLAND              HIGH-CERTAINTY ISLAND
  (~95.9% of outputs)                                     (default min_conf = 0.65)          (Hotness Guard >= 0.70)
  • Skip expf() completely (2.12x faster)                 • Issue async DMA prefetch         • Safe to evict warm
  • Defer to demand LRU cache                             • Evict cold slots only (c <= 1)     cache slots (c >= 2)
  • Zero wasted PCIe bandwidth                            • ~75–95% precision, budget B=2    • Maximizes VRAM hits
```

---

## Installation

Install directly from GitHub with `pip`:

```bash
pip install "git+https://github.com/ExactorResearch/ExactorMoE-Production.git#subdirectory=packages/exlt"
```

Or install locally from a cloned checkout:

```bash
cd packages/exlt
pip install -e .
```

- **Minimal dependencies:** Only `numpy>=1.24` (Python 3.10+).
- **Optional native C99 kernel:** Automatically compiles a portable `int8 -> int16` shared library on first use when `cc`/`gcc`/`clang` is present (**`0.61 µs/call`**, `~49×` faster than pure NumPy), and falls back seamlessly to pure NumPy if no C compiler is available.

---

## Quick Start

### 1. Train, Save, and Query Continuous Certainty Islands (Python)

```python
import numpy as np
from exlt import (
    ContinuousCertaintyPredictor,
    generate_synthetic_moe_trace,
    load_exlt,
    to_multihot,
)

# 1. Prepare 3-layer sparse routing history (L, L-1, L-2) -> L+1
ids_m2, ids_m1, ids_cur, ids_next = generate_synthetic_moe_trace(
    n_tokens=3000, n_experts=128, top_k=8
)
X = np.hstack([
    to_multihot(ids_cur, 128),
    to_multihot(ids_m1, 128),
    to_multihot(ids_m2, 128),
])
Y = to_multihot(ids_next, 128)

# 2. Fit calibrated int8 predictor & export llama.cpp-compatible .exlt sidecar (48.5 KB)
model = ContinuousCertaintyPredictor.fit(X[:2400], Y[:2400], min_conf=0.65, hot_conf=0.70)
model.save("L16.exlt")

# 3. Sub-microsecond sparse inference with early logit cutoff
sidecar = load_exlt("L16.exlt")
pred = sidecar.predict_islands(
    cur_ids=ids_cur[2405],
    prev_ids=ids_m1[2405],
    prev2_ids=ids_m2[2405],
    min_conf=0.65,
    hot_conf=0.70,
    budget=2,
)

print("Top-2 DMA Prefetch Candidates:", pred.candidates)           # [(expert_id, prob), ...]
print("PCIe Certainty Island (p>=0.65):", pred.certainty_island_ids)
print("Hotness Guard Island  (p>=0.70):", pred.high_certainty_ids)
print(f"Ocean Skipped (expf avoided): {pred.ocean_skip_pct:.1f}%")
```

### 2. Real-Valued Tabular Data in 100% White-Box (`RealCertaintyPredictor`)

For continuous/mixed features ($x \in \mathbb{R}^d$), `RealCertaintyPredictor` learns supervised thermometer thresholds + residual geometric Box Islands with zero extra dependencies:

```python
from exlt import RealCertaintyPredictor

model = RealCertaintyPredictor.fit(
    X_train, y_train,
    feature_names=["income", "debt_ratio", "age", "late_payments"],
    max_splits=6,
    n_islands=24,
    min_conf=0.65,
    hot_conf=0.85,
)

# 1. Partition into High-Certainty Fast-Path vs. Ocean of Uncertainty
zones = model.predict_zones(X_test)
print("Fast-path coverage:", zones["fast_path"].mean())

# 2. 100% White-Box per-sample audit explanation
exp = model.explain(X_test[0], top_k=3)
print(exp.zone, exp.prob, exp.top_positive_reasons, exp.top_negative_reasons)
```

### 3. Command-Line Interface (`exlt`)

```bash
# Run the built-in reproducible benchmark suite (MoE latency, baselines, int8 fidelity, sweep)
exlt bench

# Run the 5 non-LLM & general ML cross-domain benchmarks (NVMe, CDN, Fraud Triage, RecSys, Real Code)
exlt bench --domains

# Train L*.exlt sidecars directly from any llama.cpp MCT1 routing trace (architecture-agnostic)
exlt train --mct1 trace.mct1 --out-dir ./sidecars --workers 4

# Inspect an .exlt binary sidecar
exlt inspect ./sidecars/L16.exlt

# Evaluate trained sidecars against a held-out trace
exlt eval --mct1 trace.mct1 --sidecars ./sidecars --conf 0.65 --budget 2
```

---

## Verified Benchmarks

All microbenchmarks below were produced directly by `benchmarks/run_benchmarks.py` on an Intel Core Ultra 7 155H (WSL2, Python 3.12, GCC) using real `EXLT v2` sidecars and real held-out MoE routing traces.

### 1. Native C99 Kernel Latency & Early Logit Cutoff (`expf()` Rejection)

| Real Sidecar (`3`-layer history) | Size (`vs fp32`) | Full Sigmoid (`min_conf=0`) | Early Logit Cutoff (`min_conf`) | Speedup | Ocean Skipped | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3-30B-A3B` `L16.exlt`** (`384 → 128`, real held-out tokens) | `48.5 KB` (`3.97×`) | `1.296 µs/call` | **`0.612 µs/call`** (`@0.65`) | **`2.12×`** | **`95.9%`** | **`1.63M calls/s`** |
| **`DeepSeek-Coder-V2-Lite` `L16.exlt`** (`192 → 64`) | `12.3 KB` (`3.93×`) | `0.766 µs/call` | **`0.316 µs/call`** (`@0.55`) | **`2.42×`** | **`99.3%`** | **`3.16M calls/s`** |

> Pure NumPy fallback averages `14.6–30.0 µs/call`; the bundled C99 `int8 → int16` kernel runs **~25–49× faster** with zero external dependencies.

### 2. Real MoE Held-Out Baseline Ablation (`Top-Hot` vs `Markov-1` vs `1L / 2L / 3L`)

| Model (chronological 80/20 split) | Method | Prec | Rec | `Top-2` Prec (`B=2`) | Full Model Size |
|---|---|---:|---:|---:|---:|
| **`Qwen3-30B-A3B`** (`48L`, `128E`, `top-8`, `16,386` tok, `@0.65`) | `top_hot` (static prior) | `0.00%` | `0.00%` | `0.00%` | — |
| | `markov_1` (`L → L+1`) | `62.97%` | `35.81%` | `74.25%` | — |
| | `exlt_1l` / `exlt_2l` | `80.98%` / `83.26%` | `45.44%` / `52.73%` | `88.51%` / `91.70%` | — |
| | **`exlt_3l` (`EXLT v2`)** | **`84.17%`** | **`54.89%`** | **`92.45%`** | **`2.23 MB`** |
| **`DeepSeek-Coder-V2-Lite`** (`27L`, `64E+shared`, `top-6`, `@0.55`) | `top_hot` (static prior) | `0.00%` | `0.00%` | `0.00%` | — |
| | `markov_1` (`L → L+1`) | `51.87%` | `28.72%` | `58.66%` | — |
| | `exlt_1l` / `exlt_2l` | `71.44%` / `73.99%` | `38.54%` / `45.04%` | `77.37%` / `80.94%` | — |
| | **`exlt_3l` (`EXLT v2`)** | **`75.43%`** | **`46.37%`** | **`82.39%`** | **`294.7 KB`** |

### 3. `fp32 → int8` Quantization Fidelity & Calibration (`Qwen3-30B-A3B L16 → L17`, `3,278` held-out tokens)

- **Expected Calibration Error (ECE):** **`0.00536`** (`Brier = 0.02534`) — **~20× better calibrated** than empirical `Markov-1` (`ECE ≈ 0.106`).
- **Quantization error (`fp32` vs `int8`):** Mean `|Δp| = 0.000554`, Precision **`86.59% → 86.59%`** (`0.00%` loss), `Top-2` Precision **`94.58% → 94.58%`** (`0.00%` loss).

### 4. End-to-End `llama.cpp` GPU Impact (RTX 500 Ada 4 GB VRAM, `32k` ctx, 0% Quality Loss)

When integrated with `cudaHostRegister` + GPU stream-ordered DMA (`demand_done_event`, `budget=2`, `min_conf=0.65`) in `ExactorMoE-Production`:
- **`Qwen3-30B-A3B-Q3_K_S` (`1400 MiB` cache):** **`+9.2%`** (prose: `9.72 → 10.62 tok/s`) and **`+9.7%`** (strict out-of-domain Python code: `9.78 → 10.73 tok/s`, **`+26.5%`** over unpinned upstream) with **`74.3–75.0%`** live GPU precision and bit-exact identical output SHA-256.
- **Scales cleanly across cache pressure:** **`+10.8%`** (`8.33 → 9.23 tok/s` @ `1000 MiB`), **`+9.2%`** (`10.62 tok/s` @ `1400 MiB`), **`+7.1%`** (`11.23 → 12.03 tok/s` @ `1800 MiB`).

### 5. Beyond LLMs: General Machine Learning & Systems Domains (`exlt bench --domains`)

`EXLT v2` supports **any rectangular shape** (`n_inputs -> n_outputs`, via `predict_sparse()` or `step_stride`) and applies directly to **Selective Prediction / Model Cascading ML**, **Storage**, **CDN**, **Cyber/Fraud Triage**, and **RecSys**:

| Domain (non-LLM) | Shape | Sidecar | `Markov-1` Top-2 / ECE | **`EXLT v2` (3-step) Top-2 / ECE** | Ocean Skip | Native C99 Latency |
|---|---|---:|---:|---:|---:|---:|
| **Real-Time Cyber / Fraud Alert Triage** *(Selective ML)* | `384 → 32` | `12.1 KB` | `0.0%` / `0.0279` | **`87.2%`** / **`0.0073`** | `99.7%` | **`0.081 µs`** (`12.3M/s`, `2.72×`) |
| **RecSys Embedding Shard Prefetch** *(DLRM / Feature Store)* | `384 → 64` | `24.3 KB` | `0.0%` / `0.0795` | **`89.0%`** / **`0.0143`** | `98.3%` | **`0.153 µs`** (`6.5M/s`, `2.38×`) |
| **Edge CDN / Microservice Cache Pre-warming** | `288 → 96` | `27.4 KB` | `0.0%` / `0.0581` | **`81.0%`** / **`0.0082`** | `98.0%` | **`0.333 µs`** (`3.0M/s`, `2.02×`) |
| **NVMe / DB B-Tree Page Prefetch** | `384 → 128` | `48.5 KB` | `0.0%` / `0.0352` | **`77.2%`** / **`0.0083`** | `99.7%` | **`0.446 µs`** (`2.2M/s`, `1.92×`) |
| **Real Python Stdlib Symbol-Cache Stream** *(real non-LLM code)* | `384 → 128` | `48.5 KB` | `63.3%` / `0.0352` | **`70.9%`** / **`0.0101`** | `99.5%` | **`0.237 µs`** (`4.2M/s`, `3.40×`) |

> Why `Markov-1` scores `0.0%` on multi-step domains at `conf >= 0.65`: when single-step signals are noisy (e.g., decoy fraud flags or shared CDN entrypoints), no individual step-`t` feature alone exceeds `65%` certainty — certainty only emerges by combining additive evidence across `(t, t-1, t-2)`.

### 6. Real-Valued Public Datasets (`RealCertaintyPredictor` vs 250-Tree `GBDT`, OpenML)

Replacing blind quantile bins with **supervised thermometer cuts + 32 geometric Box Islands** closes the gap on continuous tabular data while staying **100% white-box**:

| Public OpenML Dataset | `EXLT v2` (blind quantiles) | **`RealCertaintyPredictor` (100% White-Box)** | 250-Tree `GBDT` (black-box) | 3-Stage Cascade (`RealEXLT → GBDT`) |
|---|---:|---:|---:|---|
| **`Spambase`** *(4,601 emails, 57 continuous)* | `88.06%` (`AUC 0.940`) | **`94.90%`** *(sup. cuts, `ECE 0.013`)* | `94.68%` (`ECE 0.022`) | **`94.68%`** (`88.9%` fast @ `97.68%`) |
| **`German Credit`** *(1,000 apps, mixed)* | `74.00%` (`AUC 0.755`) | **`78.50%`** *(+5.5 pp vs GBDT, `F1 85.0%`)* | `73.00%` (`ECE 0.151`) | `74.00%` (`37.0%` fast @ `86.49%`) |
| **`PhishingWebsites`** *(11,055 URLs, cyber)* | `93.89%` (`AUC 0.989`) | **`94.39%`** (`AUC 0.9892`, `ECE 0.015`) | **`97.33%`** (`AUC 0.997`) | **`97.01%`** (`85.6%` fast @ `98.57%`) |

---

## Examples & Documentation

| Resource | Description |
|---|---|
| [`docs/CONCEPTS.md`](docs/CONCEPTS.md) | Mathematical foundations of Continuous Certainty Islands, 3-zone partitioning, early logit cutoff, and stream-ordered DMA |
| [`docs/USE_CASES.md`](docs/USE_CASES.md) | General Machine Learning (Selective Prediction, Model Cascading, Real-Valued White-Box) & non-LLM Systems recipes |
| [`docs/WIRE_FORMAT.md`](docs/WIRE_FORMAT.md) | Byte-level `.exlt` v2 binary specification & reference C99 reader/evaluator |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Full reproducible benchmark tables across LLMs, real OpenML datasets, and 5 non-LLM domains |
| [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) | Complete Python API (`ContinuousCertaintyPredictor`, `RealCertaintyPredictor`) and `exlt` CLI docs |
| [`examples/quickstart_continuous_islands.py`](examples/quickstart_continuous_islands.py) | Self-contained 5-minute walkthrough of sparse training, saving, zone partitioning & calibration |
| [`examples/real_valued_whitebox.py`](examples/real_valued_whitebox.py) | Real-valued tabular `RealCertaintyPredictor` with `.explain(x)` white-box reason codes |
| [`examples/ml_selective_cascade.py`](examples/ml_selective_cascade.py) | General ML selective prediction & `< 0.5 µs` fast-path model cascade (Fraud/Cyber triage) |
| [`examples/hybrid_exactor_exlt_gbdt.py`](examples/hybrid_exactor_exlt_gbdt.py) | Hybrid `exactor.tech` XOR feature discovery + `EXLT v2` (`int8`) + 250-tree GBDT cascade |
| [`examples/cross_domain_showcase.py`](examples/cross_domain_showcase.py) | Runs all 5 non-LLM benchmarks (NVMe, CDN, Fraud, RecSys, Real Python Stdlib stream) |
| [`examples/moe_prefetch_simulation.py`](examples/moe_prefetch_simulation.py) | Bounded-cache LRU + Hotness Guard prefetch simulator (`LRU` vs `Markov-1` vs `EXLT v2`) |
| [`examples/llamacpp_mct1_workflow.py`](examples/llamacpp_mct1_workflow.py) | End-to-end `llama.cpp` `MCT1` trace → `.exlt` sidecars workflow |
| [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) | Script that reproduces all tables in this README and `docs/BENCHMARKS.md` |

---

## When to Use `exlt-v2` (and Honest Limits)

- **Ideal for:** Any ML or systems workload with sparse binary/categorical/binned features that needs **calibrated probabilities (`ECE < 0.015`)**, **clean abstention in the Ocean of Uncertainty**, **tiny L1/L2-cache footprint (`12–48 KB`)**, and **sub-microsecond CPU latency (`0.08–0.61 µs`)** — including MoE LLM prefetching, Selective Prediction / Model Cascading, NVMe/DB page prefetch, CDN pre-warming, real-time alert triage, and RecSys embedding caches.
- **Not designed for:** Exact formal boolean synthesis / hardware equivalence verification (ZK/FHE/EDA) where zero false positives/negatives are required — `EXLT v2` is a statistical predictor whose value comes from lossless advisory prefetching backed by the exact router.

## License

MIT License — see [`LICENSE`](LICENSE).
