# ExactorMoE: Lightweight Predictive MoE Expert Prefetching for `llama.cpp`

**ExactorMoE** adds a compact (~3.5 MB total), low-latency (~4 µs/call) cross-layer expert predictor (`EXDR` boolean certainty islands + `EXLT` int8 2-layer additive linear transitions) to `llama.cpp` for **predictive RAM → VRAM prefetching** (inside `llama_moe_cache`) and **Disk → RAM prefetching** (`posix_madvise` / `PrefetchVirtualMemory`), with **0% quality loss** (lossless routing).

---

## Key Verified Results (A/B)

Tested on a laptop with **Intel Core Ultra 7 155H (15 GB RAM)** and **NVIDIA RTX 500 Ada Laptop (4 GB VRAM)** running `Qwen3-30B-A3B-Q3_K_S.gguf` (13.3 GB):

### 1. GPU RAM → VRAM (`llama_moe_cache`, `1600 MiB` VRAM, 63 generated tokens)

| Configuration | Generation | VRAM Hit Rate (`<=8` / `>8`) | Sync PCIe Uploads | Prefetch Hits / Precision |
|---|---:|---:|---:|---:|
| **Baseline (`llama_moe_cache`, Exactor OFF)** | `9.76 tok/s` | `62.82%` / `1.22%` | `21,973 MiB` | — |
| **Exactor `EXDR` (clean islands, `B=8`)** | **`11.60 tok/s`** (**+18.9%**) | `72.17%` / `16.04%` | **`16,859 MiB`** (`-5.1 GB`) | `2,615` / `50.7%` |
| **Exactor `EXDR+EXLT` (`min_conf=0.35, B=8`)** | `8.60 tok/s` | **`78.29%`** / **`16.84%`** | `13,875 MiB` | `4,967` / `40.5%` |
| **Exactor `EXLT` (`min_conf=0.45, B=4`)** | `11.02 tok/s` | `73.93%` / `9.64%` | `16,275 MiB` | `3,361` / **`57.2%`** (`4.03 µs/call`) |

* **Live `llama-server` with 32k context (`-c 32768 -fa on -ctk q4_0 -ctv q4_0 --moe-cache-mib 1800`):** `1,387`-token prompt prefill at **`157.08 tok/s`** (`8.83 s`, `3,637 / 4,094 MiB` VRAM).

### 2. CPU (`llama-perplexity`, `cache_cap=80/128`, `budget=8`, 369,640 accesses)

| Stage | `sync_stalls` (Exactor vs LRU) | Stall Reduction vs LRU | Hits / Precision | `IO_Amp` |
|---|---:|---:|---:|---:|
| **Phase 1 (`EXDR` clean islands)** | `6,701` vs `7,743` (`2.09%`) | **`+13.5%`** | `1,860` / `81.5%` | `1.05` |
| **Phase 2 (`EXDR + EXLT`, `min_conf=0.35`)** | **`5,473` vs `7,743`** | **`+29.3%`** | **`3,720` / `84.1%`** | `1.08` |

---

## How It Works

1. **`EXDR` Boolean Certainty Islands (`sidecars/qwen3-30b-a3b/L*.exdr`, 2.0 MB):** 43,384 conjunctive rules over the 128-bit active expert bitmask of layer `L` predicting experts in `L+1`.
2. **`EXLT` 2-Layer Additive Linear Predictor (`sidecars/qwen3-30b-a3b/L*.exlt`, 1.5 MB):** Quantized `int8` Ridge predictor (`python/scripts/build_qwen3_exlt.py`) summing active expert rows from `(L, L-1)` to score `L+1` experts with calibrated probabilities.
3. **Async RAM → VRAM Pipeline (`src/llama-moe-cache.cpp`):** Dedicated non-blocking CUDA copy stream (`copy_backend` + `ggml_backend_event_t`) overlaps expert DMA with GPU compute of layer `L` FFN and layer `L+1` attention, while protecting active layer `L` slots from premature eviction.
4. **Circuit Defragmentation (`EXCP v1`, optional):** `python/scripts/pack_circuits.py` packs co-activated experts contiguously on disk for SSD/HDD paging workloads.

---

## Quick Start (Ubuntu / WSL2)

```bash
chmod +x install_ubuntu.sh download_model.sh run_qwen3.sh retrain_islands.sh

# 1. Clone & patch llama.cpp (base b12528) + build CUDA/CPU + Python env
./install_ubuntu.sh

# 2. Download Qwen3-30B-A3B Q3_K_S (13.3 GB — fits in 15-16 GB RAM)
./download_model.sh q3_k_s

# 3. Run OpenAI-compatible server on http://localhost:8080 (auto-detects GPU)
./run_qwen3.sh --server --port 8080
# or CPU-only:
./run_qwen3.sh --server --cpu --port 8080
```

### Re-training Sidecars on Your Own Domain

```bash
./retrain_islands.sh 60 no
.venv/bin/python python/scripts/build_qwen3_exlt.py \
  --work work/retrain_cap --out-dir sidecars/qwen3-30b-a3b
```

---

## Honest Limits & Lessons Learned

* **Models larger than physical RAM still hit SSD bottlenecks:** Testing `Qwen3-30B-A3B-Q4_K_M` (18.6 GB) on a 15 GB RAM machine drops generation to **`1.30–1.33 tok/s`** (`52.11 tok/s` prefill) due to OS page-cache thrashing across 48 layers. On 15–16 GB RAM + 4 GB VRAM, **`Q3_K_S` (13.3 GB)** is the practical sweet spot.
* **PCIe saturation on 4 GB GPUs:** Lowering `EXACTOR_PREFETCH_MIN_CONF` too aggressively (`0.35`, `budget=8`) pushes VRAM hit rate to `78.29%`, but `23.7 GB` of speculative PCIe transfers slow generation to `8.60 tok/s`. Keeping `EXACTOR_PREFETCH_MIN_CONF=0.45` (`budget=4`) or `EXDR` (`11.60 tok/s`) balances hit rate and PCIe bandwidth.
* **Non-contiguous `ggml_argsort_top_k` view bug:** In `llama.cpp`, `ggml_argsort_top_k` returns a strided view (`nb[1] = n_expert * 4`), not a packed `[k, n_tokens]` buffer. Fixing this in `src/models/qwen3moe.cpp` eliminated 93.75% corrupted training rows and lifted GPU prefetch hits nearly 3×.
