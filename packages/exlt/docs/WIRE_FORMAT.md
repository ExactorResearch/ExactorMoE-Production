# Binary Wire Format Specification (`.exlt` v2)

`EXLT v2` uses a minimal, zero-parsing, little-endian binary format designed to be `mmap`-ed or read in a single `fread()` directly into CPU L1/L2 cache by both Python (`exlt-v2`) and C/C++ (`llama.cpp`).

---

## 1. File Layout

All multi-byte integers and IEEE-754 floats are **little-endian (`<`)**.

| Offset (bytes) | Size (bytes) | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `4` | `char[4]` | `magic` | Exact ASCII bytes `"EXLT"` (`0x45 0x58 0x4C 0x54`) |
| `4` | `4` | `uint32` | `version` | Format version: `2` = calibrated logistic (sigmoid); `1` = legacy linear clamp |
| `8` | `4` | `uint32` | `n_outputs` | Number of target experts in layer `L+1` (e.g., `128` for Qwen3-MoE, `64` for DeepSeek-V2-Lite) |
| `12` | `4` | `uint32` | `n_inputs` | Number of input feature rows: `H * n_outputs`, where `H ∈ {1, 2, 3}` history layers |
| `16` | `4` | `float32` | `scale` | Symmetric dequantization scale `max(|W|) / 127.0` |
| `20` | `4 * n_outputs` | `float32[n_outputs]` | `bias` | Per-expert logistic intercept `b[0 .. n_outputs-1]` |
| `20 + 4 * n_outputs` | `n_inputs * n_outputs` | `int8[n_inputs, n_outputs]` | `weights_q` | Row-major quantized weights `W_q[input_idx * n_outputs + output_idx]` |

Total exact file size:
```text
total_bytes = 20 + 4 * n_outputs + n_inputs * n_outputs
```

### Concrete Sidecar Sizes

| Model | Transition | `n_inputs -> n_outputs` | Size per Layer | Full Model Total |
|---|---|---:|---:|---:|
| `Qwen3-30B-A3B` | `L0 -> L1` (1L) | `128 -> 128` | `16.5 KB` | `2,232.4 KB` (`47` layers) |
| `Qwen3-30B-A3B` | `L1 -> L2` (2L) | `256 -> 128` | `32.5 KB` | *(included above)* |
| `Qwen3-30B-A3B` | `L2..46 -> L+1` (3L) | `384 -> 128` | `48.5 KB` | *(included above)* |
| `DeepSeek-Coder-V2-Lite` | `L3..25 -> L+1` (3L) | `192 -> 64` | `12.3 KB` | `294.7 KB` (`25` layers) |

---

## 2. Input Row Indexing Convention

When `n_inputs = H * n_outputs`, input rows are stacked in reverse chronological order:

- **Block 0 (`0 .. n_outputs - 1`):** Active experts at **current layer `L`** (`cur_ids`)
- **Block 1 (`n_outputs .. 2 * n_outputs - 1`):** Active experts at **previous layer `L - 1`** (`prev_ids`), when `H >= 2`
- **Block 2 (`2 * n_outputs .. 3 * n_outputs - 1`):** Active experts at **layer `L - 2`** (`prev2_ids`), when `H >= 3`

For a `top-k` MoE (e.g., `k = 8`), evaluating one token touches at most `3 * k = 24` rows out of `384`.

---

## 3. Directory Naming Convention

Sidecars for a model are stored in a single directory (pointed to by `EXACTOR_PREFETCH_DIR` in `llama.cpp`):

```text
sidecars/<model-name>/
  L0.exlt   # predicts layer 1 from layer 0
  L1.exlt   # predicts layer 2 from layers (1, 0)
  L2.exlt   # predicts layer 3 from layers (2, 1, 0)
  ...
  L46.exlt  # predicts layer 47 from layers (46, 45, 44)
```

For architectures whose layer 0 is dense (such as `DeepSeek-Coder-V2-Lite`, where layers `1..26` are MoE), files simply start at `L1.exlt` through `L25.exlt`. Missing layers are cleanly skipped by the runtime.

---

## 4. Reference C99 Reader & Evaluator

```c
#include <math.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    char     magic[4];   // "EXLT"
    uint32_t version;    // 2
    uint32_t n_outputs;  // e.g. 128
    uint32_t n_inputs;   // e.g. 384
    float    scale;
} ExltHeader;

// Exact inference with int16 accumulation & early logit cutoff:
//   active_idx[0..n_active-1] holds offsets in [0, n_inputs)
void exlt_eval_ref(
    const ExltHeader * hdr,
    const float      * bias,
    const int8_t     * weights_q,
    const int32_t    * active_idx,
    int32_t            n_active,
    float              min_conf,
    float            * out_probs
) {
    int16_t acc[512] = {0}; // assumes n_outputs <= 512
    for (int32_t r = 0; r < n_active; ++r) {
        const int8_t * row = weights_q + (size_t) active_idx[r] * hdr->n_outputs;
        for (uint32_t j = 0; j < hdr->n_outputs; ++j) {
            acc[j] += (int16_t) row[j];
        }
    }
    const float cutoff = logf(min_conf / (1.0f - min_conf));
    for (uint32_t j = 0; j < hdr->n_outputs; ++j) {
        const float logit = bias[j] + hdr->scale * (float) acc[j];
        if (logit < cutoff) {
            out_probs[j] = 0.0f; // Ocean of Uncertainty: skip expf()
        } else {
            const float c = logit < -15.0f ? -15.0f : (logit > 15.0f ? 15.0f : logit);
            out_probs[j] = 1.0f / (1.0f + expf(-c));
        }
    }
}
```

### Overflow Safety Guarantee
Each quantized weight satisfies $w_q \in [-127, +127]$. Accumulating into signed `int16_t` (`[-32768, +32767]`) is guaranteed overflow-free for up to $\lfloor 32767 / 127 \rfloor = 257$ active rows per step — over `10×` larger than the `24` active rows of a 3-layer `top-8` MoE.
