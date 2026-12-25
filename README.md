# ExactorMoE: High-Speed Predictive MoE Expert Prefetching for `llama.cpp`

**ExactorMoE** adds an ultra-fast (~1.3–2.5 µs/call), compact (~4.2 MB total) cross-layer expert predictor (**`EXDR`** inverted-index boolean certainty islands + **`EXLT v2`** 3-layer calibrated `int8` logistic transitions) to `llama.cpp` for **true async RAM → VRAM prefetching** (inside `llama_moe_cache`) and **Disk → RAM prefetching** (`posix_madvise` / `PrefetchVirtualMemory`), with **0% quality loss** (lossless routing).

---

## Verified Benchmarks (A/B & Strict Out-of-Domain)

Hardware: **Intel Core Ultra 7 155H (15 GB RAM)** + **NVIDIA RTX 500 Ada Laptop (4 GB VRAM)** on WSL2, `Qwen3-30B-A3B-Q3_K_S.gguf` (13.3 GB).

### 1. Predictor Speed & Stall Reduction in Live `llama.cpp` (Lossless, 369,640 expert accesses)

#### A. Calibration Stream (`natural_calib.txt`, `cache_cap=80/128`, `budget=8`, `PPL = 10.4813`)

| Version | `sync_stalls` (Exactor vs LRU) | Stall Reduction | Hits / Precision | `IO_Amp` | Eval Latency |
|---|---:|---:|---:|---:|---:|
| **Phase 1 (`EXDR` linear scan)** | `6,701` / `7,743` (`2.09%`) | `+13.5%` | `1,860` / `81.5%` | `1.05` | `13.17 µs/call` |
| **Phase 2 (`EXDR + EXLT v1` 2L Ridge)** | `5,473` / `7,743` | `+29.3%` | `3,720` / `84.1%` | `1.08` | `11.53 µs/call` |
| **v3 (`Inverted EXDR + EXLT v2` 3L Logistic)** | **`4,619` / `7,743`** | **`+40.3%`** | **`4,634` / `86.2%`** | `1.08` | **`2.48 µs/call`** (**5.3× faster**) |
| **v3 (`EXLT v2` only, `EXACTOR_DISABLE_EXDR=1`)** | `4,732` / `7,743` | `+38.9%` | `4,012` / **`91.4%`** | **`1.04`** | **`1.93 µs/call`** |

> *Inverted-index `EXDR` alone takes only `0.55 µs/call` (`2.48 - 1.93 µs`), a **24× speedup** over linear scanning (`13.17 µs/call`).*

#### B. Strict Out-of-Domain Test (100% Unseen Python Source Code `islands.py`, `PPL = 4.4486`)
*Trained exclusively on English prose (`natural_calib.txt`), evaluated zero-shot on Python code:*

| Profile | `cache_cap` | `sync_stalls` (Exactor vs LRU) | Stall Reduction | Precision | `IO_Amp` | Eval Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`EXDR + EXLT v2` (`min_conf=0.35, B=8`)** | `24/128` (4 GB VRAM) | `59,939` / `96,269` (`26.04%`) | **`+37.7%`** | `57.2%` | `1.39` | `2.66 µs/call` |
| **`EXLT v2` only (`min_conf=0.45, B=4`)** | `24/128` (4 GB VRAM) | `62,692` / `96,269` (`26.04%`) | **`+34.9%`** | **`71.8%`** | **`1.17`** | **`1.34 µs/call`** |
| **`EXDR + EXLT v2` (`min_conf=0.40, B=4`)** | `48/128` (16 GB RAM) | `22,990` / `34,794` (`9.41%`) | **`+33.9%`** | `68.0%` | `1.23` | `2.71 µs/call` |

### 2. GPU RAM → VRAM (`llama_moe_cache`, RTX 500 Ada 4 GB)

| Configuration (`1600 MiB` VRAM, 63 generated tokens) | Generation | VRAM Hit Rate (`<=8` / `>8`) | Sync PCIe Uploads | Prefetch Hits / Precision |
|---|---:|---:|---:|---:|
| **Baseline (`llama_moe_cache`, Exactor OFF)** | `9.76 tok/s` | `62.82%` / `1.22%` | `21,973 MiB` | — |
| **Exactor `EXDR` (`B=8`, unpinned mmap)** | **`11.60 tok/s`** (**+18.9%**) | `72.17%` / `16.04%` | **`16,859 MiB`** (`-5.1 GB`) | `2,615` / `50.7%` |
| **Exactor `EXLT v1` (`min_conf=0.45, B=4`, unpinned)** | `11.02 tok/s` | `73.93%` / `9.64%` | `16,275 MiB` | `3,361` / **`57.2%`** |

* **True Async DMA Unlock (`cudaHostRegister` on `mmap` GGUF, added in v3):** Measured directly on RTX 500 Ada (WSL2) over `Qwen3-30B-A3B-Q3_K_S.gguf` (all 12 GB register with zero error):
  * Unpinned `mmap` H2D: `3.74 GB/s` (`534.4 µs` synchronous CPU block per 2 MiB expert — no real DMA overlap).
  * **Pinned `mmap` H2D (`GGML_CUDA_REGISTER_HOST=1` in v3):** **`9.44 GB/s` (2.52× bandwidth)** and **`6.9 µs` async submit (77× faster submit — true hardware compute/DMA overlap)**!
* **Live `llama-server` with 32k context (`-c 32768 -fa on -ctk q4_0 -ctv q4_0 --moe-cache-mib 1800`):** `1,387`-token prompt prefill at **`157.08 tok/s`** (`8.83 s`, `3,637 / 4,094 MiB` VRAM).

### 3. Offline Island Extraction Speed (`_fast_cube.c` + `ProcessPoolExecutor`)
* Native C sparse Hamming accelerator (`python/src/exactor_distill/_fast_cube.c`) verified **bit-for-bit identical** to NumPy `grow_soft_cube`:
  * `L16 -> L17` (16,386 tokens, 1,057 rules): **`126.2 s` → `4.86 s` (`26.0×` faster per core)**!

---

## Core Architecture (v3)

1. **`EXDR` Inverted Bit-Index (`src/models/exactor-exdr.cpp`):** Builds load-balanced rarest-positive-bit buckets once on load; an 8-hot expert mask evaluates only `8/128` buckets (`~6%` of rules) sorted by weight descending with early-out (`0.55 µs/call`).
2. **`EXLT v2` 3-Layer Calibrated Logistic (`python/scripts/build_qwen3_exlt.py`):** Quantized `int8` logistic weights over `(L, L-1, L-2) -> L+1` (`~48 KB/layer`, `2.2 MB` total). Evaluated with `alignas(32) int16_t` AVX2 accumulators and monotonic logit cutoff skipping `expf()` for ~92% of experts (`1.34–1.93 µs/call`).
3. **True Async RAM → VRAM Pipeline (`src/llama-moe-cache.cpp`):**
   * Auto-pins host expert `mmap` buffers via `ggml_backend_register_host_buffer` when model fits safely in physical RAM (`<= 88%` RAM).
   * Dedicated non-blocking GPU stream (`copy_backend` + `ggml_backend_event_t`).
   * **Hotness Guard:** Speculative prefetches (`p < 0.70`) never evict hot `ClassLRU` experts (`class >= 2`).
   * **Adaptive PCIe Slack Controller:** Measures `wait_us` on `prefetch_event` and automatically throttles `eff_budget` so prefetch DMA stays hidden behind GPU compute.

---

## Quick Start (Ubuntu / WSL2)

```bash
chmod +x install_ubuntu.sh download_model.sh run_qwen3.sh retrain_islands.sh

# 1. Clone & patch llama.cpp (base b12528) + build CUDA/CPU + Python env
./install_ubuntu.sh

# 2. Download Qwen3-30B-A3B Q3_K_S (13.3 GB — fits in 15-16 GB RAM)
./download_model.sh q3_k_s

# 3. Run OpenAI-compatible server on http://localhost:8080 (auto-detects GPU & pins experts)
./run_qwen3.sh --server --port 8080
# or CPU-only:
./run_qwen3.sh --server --cpu --port 8080
```

### Re-training Sidecars (`EXDR` + `EXLT v2`) on Your Own Domain

```bash
./retrain_islands.sh 60 no
```

---

## Honest Limits

* **Models larger than physical RAM still hit SSD bottlenecks:** Running `Qwen3-30B-A3B-Q4_K_M` (18.6 GB) on 15 GB RAM drops generation to `1.30–1.33 tok/s` (`52.11 tok/s` prefill) due to OS page-cache thrashing; `Q3_K_S` (13.3 GB) is the practical sweet spot for 15–16 GB RAM laptops.
* **Out-of-domain tuning:** On unseen code/languages with a 4 GB GPU, `EXACTOR_PREFETCH_MIN_CONF=0.42..0.45` (and optionally `EXACTOR_DISABLE_EXDR=1` for `EXLT v2` alone) gives the cleanest precision (`~72%`) and tightest `IO_Amp` (`1.17`).
