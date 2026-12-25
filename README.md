# ExactorMoE: High-Speed Predictive MoE Expert Prefetching for `llama.cpp`

**ExactorMoE** adds an ultra-fast (~1.3–2.5 µs/call), compact (~4.2 MB total) cross-layer expert predictor (**`EXDR`** inverted-index boolean certainty islands + **`EXLT v2`** 3-layer calibrated `int8` logistic transitions) to `llama.cpp` for **true async RAM → VRAM prefetching** (inside `llama_moe_cache`) and **Disk → RAM prefetching** (`posix_madvise` / `PrefetchVirtualMemory`), with **0% quality loss** (lossless routing).


Does your laptop have 16 GB of RAM and a 4 GB NVIDIA GPU? You can now run a 30B-parameter MoE model (Qwen3-30B-A3B) locally with a 32,000-token context window for coding in your IDE — with zero quality loss.
We just released ExactorMoE v3.1 on top of llama.cpp:
- Real speed on an everyday laptop: 10.6–12.0 tok/s generation and 210–255 tok/s prompt prefill (+26% to +46% faster than stock llama.cpp).
- 0% quality loss: Bit-exact identical output to running the full model in VRAM, with no model retraining.

What did we build on top of llama.cpp?

- Cross-layer expert prediction (EXLT v2 / EXDR, 2.2 MB): Predicts in ~1.5 µs which experts the next layer will need before a cache miss occurs.
- Pinned & GPU stream-ordered DMA (cudaHostRegister + demand_done_event): Prevents speculative transfers from contending with critical-path misses on the PCIe bus, hiding copies inside the GPU compute window.
- Architecture-agnostic training (MCT1) & zero-config launcher: Works across different MoE architectures (validated on both Qwen3-30B-A3B and DeepSeek-Coder-V2-Lite) and auto-tunes to your hardware.

Does your machine qualify? Try it in minutes:

- OS: Ubuntu or Windows with WSL2
- RAM: 15–16 GB or more (32 GB+ unlocks higher quantizations)
- GPU: NVIDIA with 4 GB VRAM or more (tested on RTX 500 Ada 4 GB; CPU-only mode also supported)
- Disk: ~15 GB free for Qwen3-30B-A3B-Q3_K_S (13.3 GB)

1. Install and launch the local server in 3 commands:

bash
git clone https://github.com/ExactorResearch/ExactorMoE-Production.git && cd ExactorMoE-Production
./install_ubuntu.sh && ./download_model.sh q3_k_s
./run_qwen3.sh --server --port 8080
Use code with caution.

2. Connect it to your IDE (Cline / Roo Code / Continue):

- API Provider: OpenAI Compatible
- Base URL: http://localhost:8080/v1
- API Key: sk-local (any string)
- Model ID: Qwen3-30B-A3B-Q3_K_S.gguf (or qwen3)
- Context Window: 32768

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

### 2. GPU RAM → VRAM 2×2 Ablation (`llama_moe_cache`, RTX 500 Ada 4 GB, `32k` Context)

Interleaved A-B-A-B runs (`--temp 0 --seed 42 -n 128 --ignore-eos -c 32768 -fa on -ctk q4_0 -ctv q4_0`) isolating **host pinning (`cudaHostRegister`)** from **Exactor v3.1 stream-ordered prefetching**. Every configuration produced **bit-for-bit identical output text** (Prose SHA-256 `0030b94f857c`, OOD Code SHA-256 `5eb8e6dbdbe6` — **0% quality loss**).

#### A. Long Technical Prose (`1,506` tok prefill + `127` tok gen, `moe_cache=1400 MiB`)

| Configuration | Prefill (`tok/s`) | Generation (`tok/s`) | Gain vs Pinned OFF | VRAM Hit (`<=8`) | Sync H2D Uploaded | Prefetch Prec / Vol |
|---|---:|---:|---:|---:|---:|---:|
| **Upstream (`llama_moe_cache`, unpinned, Exactor OFF)** | `54.82` *(cold)* | `7.27` | — | `53.43%` | `44,565 MiB` | — |
| **Pinned ONLY (`cudaHostRegister`, Exactor OFF)** *(mean of 2)* | `252.84` | `9.72` *(9.75 / 9.69)* | baseline | `53.43%` | `44,565 MiB` | — |
| **Pinned + `EXLT v2` (`c=0.65, B=2`, GPU stream-ordered)** *(mean of 2)* | **`254.87`** | **`10.62`** *(10.64 / 10.59)* | **`+9.2%`** | **`64.66%`** | **`33,817 MiB`** (`-10.7 GiB`) | **`74.3%`** / `14.7 GiB` |
| **Pinned + `EXLT v2` (`c=0.70, B=1`, GPU stream-ordered)** | `232.10` | **`10.63`** | **`+9.4%`** | `60.39%` | `37,908 MiB` | **`76.5%`** / `8.7 GiB` |
| **Pinned + `EXDR + EXLT v2` (`c=0.65, B=2`)** | `266.90` | `10.07` | `+3.6%` | `64.23%` | `34,234 MiB` | `54.6%` / `19.8 GiB` |

#### B. Strict Out-of-Domain Python Code (`islands.py`, `1,315` tok prefill + `127` tok gen, `moe_cache=1400 MiB`)
*Trained exclusively on English prose, evaluated zero-shot on unseen Python source code:*

| Configuration | Prefill (`tok/s`) | Generation (`tok/s`) | Gain vs Pinned OFF | Gain vs Upstream | VRAM Hit (`<=8`) | Sync H2D Uploaded | Prefetch Prec |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Upstream (`llama_moe_cache`, unpinned, Exactor OFF)** *(warm)* | `113.63` | `8.48` | — | baseline | `53.54%` | `44,455 MiB` | — |
| **Pinned ONLY (`cudaHostRegister`, Exactor OFF)** *(mean of 2)* | `210.39` | `9.78` *(9.78 / 9.78)* | baseline | `+15.3%` | `53.54%` | `44,455 MiB` | — |
| **Pinned + `EXLT v2` (`c=0.65, B=2`, stream-ordered)** *(mean of 2)* | **`207.96`** | **`10.73`** *(10.74 / 10.72)* | **`+9.7%`** | **`+26.5%`** | **`65.48%`** | **`33,034 MiB`** (`-11.4 GiB`) | **`75.0%`** |
| **Pinned + `EXDR + EXLT v2` (`c=0.65, B=2`)** | `205.59` | `10.32` | `+5.5%` | `+21.7%` | `65.31%` | `33,198 MiB` | `57.8%` |

#### C. Scaling Across VRAM Cache Budgets (Pinned DMA, Prose `1,506` tok)

| VRAM Cache Budget | Pinned OFF (`tok/s` / hit) | Pinned + `EXLT v2` (`B=2, c=0.60–0.65`) | Pure Exactor Speedup | Sync H2D Eliminated |
|---|---:|---:|---:|---:|
| **`1000 MiB`** *(tight VRAM)* | `8.33` / `43.61%` | **`9.23`** / `56.52%` (`76.4%` prec) | **`+10.8%`** | `-12.4 GiB` |
| **`1400 MiB`** *(4 GB laptop default)* | `9.72` / `53.43%` | **`10.62`** / `64.66%` (`74.3%` prec) | **`+9.2%`** | `-10.7 GiB` |
| **`1800 MiB`** *(dedicated 4 GB)* | `11.23` / `62.16%` | **`12.03`** / `71.48%` (`68.2%` prec) | **`+7.1%`** | `-8.9 GiB` |

* **Key Systems Findings:**
  1. **True Async DMA Unlock (`cudaHostRegister` on `mmap` GGUF):** Unpinned `mmap` silently forces synchronous CPU staging (`3.74 GB/s`, `534.4 µs` submit per 2 MiB expert). Auto-pinning (`<= 88%` RAM) unlocks **`9.44 GB/s` (2.52×)** and **`6.9 µs` async submit (77×)**, boosting prefill **+85% (`113.6 → 210.4 tok/s`)** and generation **+15.3%** even before prefetching.
  2. **GPU Stream Event Ordering (`demand_done_event` + non-blocking `prefetch_event` wait):** Without explicit stream ordering, `copy_backend` contends with `backend`'s critical-path demand fills on the single PCIe H2D engine — causing a `-1.9%` slowdown (`11.23 → 11.02 tok/s`) despite cutting misses by `-34.7%`. Ordering prefetch DMA strictly *after* `demand_done_event` and tuning `budget=2` (`~410 µs` DMA inside the `~550 µs` GPU compute window) flips this into a consistent **`+7.1%` to `+10.8%`** net speedup with zero prefill regression.
  3. **`EXLT v2` vs `EXDR` Role Separation:** On GPU, **`EXLT v2` alone** is the Pareto-optimal default (`74–76%` precision, `+9.2%` to `+10.8%` speedup), whereas adding `EXDR` adds `+5 GiB` of lower-precision speculative transfers (`55–58%` prec, `+3.6%` to `+5.5%` speedup). On CPU/NVMe paging (`posix_madvise`), where speculative hints are cheap, combining `EXDR + EXLT v2` maximizes stall reduction (`+37.7%` OOD, `+40.3%` in-domain).

### 3. Second Architecture & Academic Baseline Ablation (`DeepSeek-Coder-V2-Lite` + `Qwen3-30B-A3B`)

`python/scripts/train_from_mct1.py` is **architecture-agnostic**: it consumes any `LLAMA_MOE_CACHE_TRACE` (`MCT1`) binary trace from `llama_moe_cache` without model-specific C++ capture code.

#### A. Held-Out 80/20 Baseline Comparison (`Top-Hot`, `Markov-1`, `1L/2L/3L`)

| Model | Method | Prec | Rec | `Top-2` Prec (`B=2`) | Sidecar Size |
|---|---|---:|---:|---:|---:|
| **`Qwen3-30B-A3B`** *(48L, 128E, top-8, `@0.65`)* | `top_hot` (static prior) | `0.00%` | `0.00%` | `0.00%` | — |
| | `markov_1` (`L -> L+1` co-occ.) | `62.97%` | `35.81%` | `74.25%` | — |
| | `exlt_1l` / `exlt_2l` | `80.98%` / `83.26%` | `45.44%` / `52.73%` | `88.51%` / `91.70%` | — |
| | **`exlt_3l` (`EXLT v2`)** | **`84.17%`** | **`54.89%`** | **`92.45%`** | `2.2 MB` |
| **`DeepSeek-Coder-V2-Lite`** *(27L, 64E+shared, top-6, `@0.55`)* | `top_hot` (static prior) | `0.00%` | `0.00%` | `0.00%` | — |
| | `markov_1` (`L -> L+1` co-occ.) | `51.87%` | `28.72%` | `58.66%` | — |
| | `exlt_1l` / `exlt_2l` | `71.44%` / `73.99%` | `38.54%` / `45.04%` | `77.37%` / `80.94%` | — |
| | **`exlt_3l` (`EXLT v2`)** | **`75.43%`** | **`46.37%`** | **`82.39%`** | **`294.7 KB`** |

#### B. Live GPU Verification on `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (`800 MiB` cache, `-c 8192`)
*Trained in `9.0 s` from a `3,074`-token `MCT1` trace (`sidecars/deepseek-v2-lite`); bit-identical outputs (`7831394650f6` prose, `7a1427e92530` OOD code):*

| Workload | Upstream (unpinned) | Pinned OFF *(r1 / r2)* | Pinned + `EXLT v2` (`c=0.55, B=2`) | VRAM Hit (`<=8`) | Sync H2D Saved | Live GPU Prec |
|---|---:|---:|---:|---:|---:|---:|
| **Prose (`1,506` tok)** | `2.64 tok/s` | `3.47` (`3.30`/`3.63`) | **`3.52`** (`3.47`/`3.56`) *(+33% vs upstream)* | `17.79% →` **`24.75%`** | `-7.3 GiB` | **`77.7%`** |
| **OOD Python Code (`1,315` tok)** | `2.69 tok/s` | `2.67` (`3.33`/`2.00`) | **`3.78`** (`4.13`/`3.42`) *(+40.5% vs upstream)* | `16.39% →` **`23.30%`** | `-7.5 GiB` | **`76.7%`** |

### 4. Offline Island Extraction Speed (`_fast_cube.c` + `ProcessPoolExecutor`)
* Native C sparse Hamming accelerator (`python/src/exactor_distill/_fast_cube.c`) verified **bit-for-bit identical** to NumPy `grow_soft_cube`:
  * `L16 -> L17` (16,386 tokens, 1,057 rules): **`126.2 s` → `4.86 s` (`26.0×` faster per core)**!

---

## Core Architecture (v3.1)

1. **`EXDR` Inverted Bit-Index (`src/models/exactor-exdr.cpp`):** Builds load-balanced rarest-positive-bit buckets once on load; an 8-hot expert mask evaluates only `8/128` buckets (`~6%` of rules) sorted by weight descending with early-out (`0.55 µs/call`).
2. **`EXLT v2` 3-Layer Calibrated Logistic (`python/scripts/build_qwen3_exlt.py`):** Quantized `int8` logistic weights over `(L, L-1, L-2) -> L+1` (`~48 KB/layer`, `2.2 MB` total). Evaluated with `alignas(32) int16_t` AVX2 accumulators and monotonic logit cutoff skipping `expf()` for ~92% of experts (`1.34–1.93 µs/call`).
3. **Stream-Ordered Async RAM → VRAM Pipeline (`src/llama-moe-cache.cpp`):**
   * Auto-pins host expert `mmap` buffers via `ggml_backend_register_host_buffer` when model fits safely in physical RAM (`<= 88%` RAM).
   * Dedicated non-blocking GPU stream (`copy_backend`) strictly ordered via hardware events (`demand_done_event` → prefetch DMA during FFN+Attn compute → GPU-side `ggml_backend_event_wait(backend, prefetch_event)` with zero CPU blocking).
   * Decode-only guard (`n_tokens <= 8`) prevents any prefill overhead.
   * **Hotness Guard:** Speculative prefetches (`p < 0.70`) never evict hot `ClassLRU` experts (`class >= 2`).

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
* **Two MoE architectures & single GPU evaluated so far:** Verified across `Qwen3-30B-A3B` (fine-grained 128 experts) and `DeepSeek-Coder-V2-Lite` (64 experts + shared experts + MLA) on an NVIDIA RTX 500 Ada 4 GB laptop GPU (WSL2). Fine-grained MoEs (`Qwen3-30B-A3B`) are the 4 GB sweet spot (`10.6–12.0 tok/s`), whereas `DeepSeek-V2-Lite`'s larger per-expert footprint and shared-layer VRAM overhead leave only `800 MiB` for cache (`17%` base hit rate, `3.5–4.1 tok/s`). Native Linux desktop PCIe benchmarks on an 8–12 GB GPU are the next natural step.
* **GPU vs. CPU predictor defaults:** On GPU, `run_qwen3.sh` now defaults to `EXLT v2` alone (`EXACTOR_DISABLE_EXDR=1`, `budget=2`, `min_conf=0.65`, `moe_cache=1400 MiB`) because higher budgets or adding `EXDR` increase speculative PCIe/VRAM traffic faster than the compute window can hide it. On dedicated headless 4 GB GPUs, passing `--moe-cache-mib 1800` pushes generation to `12.03 tok/s`.
