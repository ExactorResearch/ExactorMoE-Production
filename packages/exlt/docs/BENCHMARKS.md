# Benchmarks & Reproducibility (`exlt-v2`)

Every metric reported here is generated directly by [`benchmarks/run_benchmarks.py`](../benchmarks/run_benchmarks.py) and saved to [`benchmarks/results/latest_benchmark.json`](../benchmarks/results/latest_benchmark.json).

## Reproduce Locally

```bash
# 1. Install exlt-v2
pip install -e packages/exlt

# 2. Quick standalone benchmark (works anywhere, no external model files needed)
exlt bench

# 3. Full benchmark suite (includes real sidecars & 16,386-token Qwen3 trace when present)
python packages/exlt/benchmarks/run_benchmarks.py
```

### Reference Test Hardware
- **CPU:** Intel Core Ultra 7 155H (22 logical threads, AVX2/VNNI)
- **RAM:** 15 GB host RAM
- **GPU (end-to-end `llama.cpp` runs):** NVIDIA RTX 500 Ada Laptop GPU (4,094 MiB VRAM, `sm_89`)
- **OS / Toolchain:** Ubuntu 24.04 on WSL2 (`Linux 6.18`), Python `3.12.3`, NumPy `2.5.5`, GCC (`-O3 -march=native`)

---

## 1. Kernel Latency & Early Logit Cutoff (Ocean Rejection)

Measured over **`100,000` calls** in a tight C99 batch loop (`exlt_eval_batch`, eliminating ctypes per-call overhead) and **`4,000` calls** in pure NumPy fallback.

| Workload | Shape (`in → out`) | Active Rows/Call | Sidecar Size | Native C99 (`min_conf=0`) | Native C99 (Early Cutoff) | Cutoff Speedup | Pure NumPy | Ocean Skipped (`expf` avoided) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-30B-A3B` `L16.exlt`** *(real held-out tokens, `@0.65`)* | `384 → 128` | `24` | `48.52 KB` | `1.296 µs` | **`0.612 µs`** (`1.63M/s`) | **`2.12×`** | `15.26–29.97 µs` | **`95.87%`** |
| **`DeepSeek-Coder-V2-Lite` `L16.exlt`** *(`@0.55`)* | `192 → 64` | `18` | `12.27 KB` | `0.766 µs` | **`0.316 µs`** (`3.16M/s`) | **`2.42×`** | `19.59–21.51 µs` | **`99.25%`** |
| **Standalone Synthetic 3L** *(held-out tokens, `@0.65`)* | `384 → 128` | `24` | `48.52 KB` | `1.050 µs` | **`0.578 µs`** (`1.73M/s`) | **`1.82×`** | `14.55–33.65 µs` | **`96.78%`** |

> **Why Pure NumPy doesn't speed up from the mask:** On 128 floats, NumPy's dense vectorized `np.exp` already runs inside one C call, whereas boolean indexing (`logits[mask]`) allocates a Python/NumPy sub-array. In native C99 (and `llama.cpp`), the scalar early logit check skips `expf()` in-place with zero allocation, delivering **`1.82×–2.42×` speedup** and **`~25–49×` faster inference than NumPy**.

---

## 2. Standalone Synthetic Benchmark (`exlt bench`, 4,000 tokens, 80/20 split)

### A. Baseline Comparison (`@ min_conf = 0.65, B = 2`)

| Method | Prec | Rec | F1 | `Top-2` Prec | `Top-2` Rec | ECE | Brier | `IO_Amp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `top_hot` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00000` | `0.05845` | `1.000` |
| `markov_1` | `71.66%` | `46.38%` | `56.31%` | `74.22%` | `18.53%` | `0.10584` | `0.05208` | `1.064` |
| `exlt_1l` | `80.98%` | `45.03%` | `57.88%` | `86.43%` | `20.91%` | `0.00428` | `0.03054` | `1.033` |
| `exlt_2l` | `88.97%` | `47.64%` | `62.05%` | `95.03%` | `23.31%` | `0.00708` | `0.02647` | `1.012` |
| **`exlt_3l` (`EXLT v2`)** | **`90.03%`** | `46.42%` | `61.26%` | **`96.01%`** | **`23.31%`** | **`0.00884`** | **`0.02571`** | **`1.010`** |

Notice the calibration contrast: empirical `Markov-1` (`max_a P(e | a)`) systematically over-estimates probability when aggregating over 8 active experts (`ECE = 0.10584`, `IO_Amp = 1.064`), whereas `EXLT v2` maintains **`ECE = 0.00884`** (**12× better calibrated**) and **`IO_Amp = 1.010`**.

---

## 3. Real `Qwen3-30B-A3B` Held-Out Trace (`L16 → L17`, `16,386` tokens, 80/20 split)

### A. `fp32 → int8` Quantization Fidelity (`3,278` held-out tokens)

| Metric | `fp32` (`192.5 KB`) | `int8` (`48.5 KB`, `3.97×` smaller) | Delta |
|---|---:|---:|---:|
| **Precision (`@0.65`)** | `86.59%` | **`86.59%`** | `0.00 pp` |
| **Recall (`@0.65`)** | `52.44%` | **`52.43%`** | `-0.01 pp` |
| **`Top-2` Precision (`B=2`)** | `94.58%` | **`94.58%`** | `0.00 pp` |
| **Mean / Max `|Δp|`** | — | `0.000554` / `0.03101` | negligible |

### B. Continuous Certainty Island Threshold Sweep (`L16 → L17`, `ECE = 0.00536`, `Brier = 0.02534`)

| `min_conf` | Operational Zone | Prec | Rec | F1 | `Top-2` Prec | Ocean Skipped | `IO_Amp` |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.35` | Aggressive / CPU-SSD paging | `73.51%` | `68.94%` | `71.15%` | `94.39%` | `94.14%` | `1.014` |
| `0.45` | CPU-SSD balanced | `78.58%` | `63.57%` | `70.28%` | `94.41%` | `94.94%` | `1.014` |
| `0.55` | Mid-bandwidth GPU | `82.92%` | `58.13%` | `68.34%` | `94.48%` | `95.62%` | `1.014` |
| **`0.65`** | **PCIe Certainty Island (GPU default)** | **`86.59%`** | **`52.43%`** | `65.31%` | **`94.58%`** | **`96.22%`** | **`1.013`** |
| **`0.70`** | **High-Certainty Hotness Guard** | **`88.53%`** | **`49.22%`** | `63.26%` | **`94.81%`** | **`96.53%`** | **`1.013`** |
| `0.75` | Conservative GPU | `90.16%` | `45.87%` | `60.81%` | `94.90%` | `96.82%` | `1.012` |
| `0.85` | Ultra-High Certainty | `93.44%` | `37.42%` | `53.43%` | `95.56%` | `97.50%` | `1.010` |

---

## 4. Full-Model Multi-Layer Ablation Across Two MoE Architectures

Averaged across **all** consecutive layer transitions (`47` transitions for `Qwen3-30B-A3B`, `25` transitions for `DeepSeek-Coder-V2-Lite`), chronological 80/20 held-out split:

| Model | Method | Prec | Rec | `Top-2` Prec (`B=2`) | `Top-2` Rec (`B=2`) | Total Sidecar Size |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-30B-A3B`** (`@0.65`) | `top_hot` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | — |
| | `markov_1` | `62.97%` | `35.81%` | `74.25%` | `17.89%` | — |
| | `exlt_1l` | `80.98%` | `45.44%` | `88.51%` | `21.49%` | — |
| | `exlt_2l` | `83.26%` | `52.73%` | `91.70%` | `22.72%` | — |
| | **`exlt_3l` (`EXLT v2`)** | **`84.17%`** | **`54.89%`** | **`92.45%`** | **`22.87%`** | **`2,232.4 KB`** |
| **`DeepSeek-Coder-V2-Lite`** (`@0.55`) | `top_hot` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | — |
| | `markov_1` | `51.87%` | `28.72%` | `58.66%` | `16.97%` | — |
| | `exlt_1l` | `71.44%` | `38.54%` | `77.37%` | `23.24%` | — |
| | `exlt_2l` | `73.99%` | `45.04%` | `80.94%` | `25.46%` | — |
| | **`exlt_3l` (`EXLT v2`)** | **`75.43%`** | **`46.37%`** | **`82.39%`** | **`25.96%`** | **`294.7 KB`** |

---

## 5. End-to-End `llama.cpp` GPU Results (`RTX 500 Ada 4 GB`, Bit-Exact Lossless)

Interleaved A-B-A-B runs (`--temp 0 --seed 42 -n 128 --ignore-eos -c 32768 -fa on -ctk q4_0 -ctv q4_0`) on `Qwen3-30B-A3B-Q3_K_S`:

| VRAM Cache | Workload | Pinned OFF (`tok/s` / hit) | Pinned + `EXLT v2` (`B=2, c=0.60–0.65`) | Pure EXLT v2 Gain | Live GPU Prec | Output SHA-256 Match |
|---:|---|---:|---:|---:|---:|:---:|
| `1000 MiB` | Prose (`1,506` tok) | `8.33` / `43.61%` | **`9.23`** / `56.52%` | **`+10.8%`** | `76.4%` | 100% identical |
| `1400 MiB` | Prose (`1,506` tok, mean of 2) | `9.72` / `53.43%` | **`10.62`** / `64.66%` | **`+9.2%`** | `74.3%` | 100% identical |
| `1400 MiB` | **OOD Python Code** (`1,315` tok, mean of 2) | `9.78` / `53.54%` | **`10.73`** / `65.48%` | **`+9.7%`** (`+26.5%` vs upstream) | **`75.0%`** | 100% identical |
| `1800 MiB` | Prose (`1,506` tok) | `11.23` / `62.16%` | **`12.03`** / `71.48%` | **`+7.1%`** | `68.2%` | 100% identical |

---

## 6. Non-LLM & General Machine Learning Cross-Domain Benchmarks (`exlt bench --domains`)

Reproduced directly via `exlt bench --domains` (results saved in [`benchmarks/results/cross_domain_benchmark.json`](../benchmarks/results/cross_domain_benchmark.json)):

| Domain | Shape (`in → out`) | Sidecar | `Markov-1` Top-2 / ECE | **`EXLT v2` (3-step) Top-2 / ECE** | `EXLT v2` Prec / Rec | Ocean Skip | Native C99 Latency (Cutoff Speedup) |
|---|---|---:|---:|---:|---:|---:|---:|
| **NVMe / DB B-Tree Page Prefetch** | `384 → 128` | `48.5 KB` | `0.0%` / `0.0352` | **`77.2%`** / **`0.0083`** | `77.4%` / `7.5%` | `99.7%` | **`0.446 µs`** (`1.92×`, `2.24M/s`) |
| **Edge CDN / Microservice Cache Pre-warming** | `288 → 96` | `27.4 KB` | `0.0%` / `0.0581` | **`81.0%`** / **`0.0082`** | `80.6%` / `30.3%` | `98.0%` | **`0.333 µs`** (`2.02×`, `3.00M/s`) |
| **Real-Time Cyber / Fraud Alert Triage** *(Selective ML)* | `384 → 32` | `12.1 KB` | `0.0%` / `0.0279` | **`87.2%`** / **`0.0073`** | `87.2%` / `17.7%` | `99.7%` | **`0.081 µs`** (`2.72×`, `12.3M/s`) |
| **RecSys Embedding Shard Prefetch** *(DLRM / Feature Store)* | `384 → 64` | `24.3 KB` | `0.0%` / `0.0795` | **`89.0%`** / **`0.0143`** | `87.4%` / `23.5%` | `98.3%` | **`0.153 µs`** (`2.38×`, `6.54M/s`) |
| **Real Python Stdlib Symbol-Cache Stream** *(real non-LLM data)* | `384 → 128` | `48.5 KB` | `63.3%` / `0.0352` | **`70.9%`** / **`0.0101`** | `70.6%` / `7.9%` | `99.5%` | **`0.232 µs`** (`3.57×`, `4.31M/s`) |

---

## 7. Real-Valued Public OpenML Datasets (`RealCertaintyPredictor` vs 250-Tree `GBDT`)

Evaluated on 80/20 stratified splits across 3 public OpenML benchmarks (`GBDT` trained on original unbinned features):

| Public Dataset | `EXLT v2` (quantiles) | `RealEXLT` Stage-1 (sup. cuts) | **`RealEXLT` + 32 Box Islands** *(100% White-Box)* | 250-Tree `GBDT` (black-box) | 3-Stage Cascade (`RealEXLT → GBDT`) |
|---|---:|---:|---:|---:|---|
| **`Spambase`** *(4,601 emails, 57 continuous)* | `88.06%` (`AUC 0.940`) | **`94.90%`** (`F1 93.46%`, `ECE 0.013`) | `94.03%` (`AUC 0.9835`, **`ECE 0.011`**) | `94.68%` (`F1 93.22%`, `ECE 0.022`) | **`94.68%`** (`88.9%` fast @ `97.68%`) |
| **`German Credit`** *(1,000 apps, mixed)* | `74.00%` (`AUC 0.755`) | `75.50%` (**`ECE 0.051`**) | **`78.50%`** (**+5.5 pp vs GBDT**, `F1 85.02%`) | `73.00%` (`F1 81.38%`, `ECE 0.151`) | `74.00%` (`37.0%` fast @ `86.49%`) |
| **`PhishingWebsites`** *(11,055 URLs, cyber)* | `93.89%` (`AUC 0.989`) | `93.98%` (`AUC 0.989`) | **`94.39%`** (`AUC 0.9892`, `ECE 0.015`) | **`97.33%`** (`AUC 0.9969`) | **`97.01%`** (`85.6%` fast @ `98.57%`) |
