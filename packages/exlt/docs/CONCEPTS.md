# Concepts: Continuous Certainty Islands (`EXLT v2`)

## 1. The Core Problem: Predictive Prefetching Under Tight Bandwidth

In sparse Mixture-of-Experts (MoE) inference (such as `Qwen3-30B-A3B` with `128` experts per layer, `top-8` active, or `DeepSeek-Coder-V2-Lite` with `64` routed experts, `top-6` active), total model weights often exceed GPU VRAM on laptops and edge workstations (e.g., 4 GB–8 GB VRAM). Experts live in host RAM and are streamed on demand over PCIe into a bounded VRAM cache.

Predictive prefetching tries to answer a single question after layer $L$ routes a token:

> **Which experts will layer $L+1$ need, before layer $L+1$'s router even runs?**

This problem has three unforgiving systems constraints:
1. **Microsecond latency budget:** A single transformer layer on a 4 GB GPU computes in roughly `450–600 µs`. The predictor must finish in **`~1 µs` on CPU** without touching GPU SMs or hidden-state tensors.
2. **Strict bandwidth discipline (`IO_Amp`):** Speculatively transferring a wrong expert wastes PCIe H2D bandwidth (~`205 µs` per 2 MiB expert at `9.44 GB/s`) and risks evicting a hot expert from VRAM.
3. **Zero quality loss (lossless routing):** The predictor is purely advisory — the model's exact router always executes unchanged, guaranteeing **bit-exact identical output**.

---

## 2. From Discrete Boolean Cubes to Continuous Certainty Islands

A natural first instinct is to mine **discrete boolean rules** (axis-aligned conjunction cubes over the active expert bitmask) that fire with near-100% purity — *discrete islands of certainty*.

However, cross-layer MoE routing is **inherently stochastic and additive**:
- Between layer $L$'s FFN and layer $L+1$'s router sits layer $L+1$'s attention block and residual stream.
- The true router computes continuous dot products over hidden states, not exact parity/XOR gates.
- Rigid boolean conjunctions struggle with the precision-vs-coverage trade-off: pure cubes cover too few accesses, while relaxed cubes introduce false positives that bloat speculative PCIe traffic (`IO_Amp`).

**`EXLT v2` (*Exactor Logistic Transition v2*)** preserves the exact same foundational philosophy — **act only inside certified certainty regions, and abstain completely in the Ocean of Uncertainty** — while lifting the geometry from rigid boolean cubes to **continuous, calibrated half-spaces**:

$$
p_e(x) = \sigma\!\left(b_e + \sum_{i \in \mathcal{A}(L, L-1, L-2)} w_{i, e}\right) \in (0, 1)
$$

where $\mathcal{A}(L, L-1, L-2)$ is the sparse set of active expert indices from the last three layers (only `24` indices out of `384` for a `top-8`, `128`-expert MoE — `93.75%` sparse!).

### The Three Operational Zones

Because L2-regularized logistic regression produces **well-calibrated probabilities** (measured `ECE ≈ 0.0054` on real `Qwen3-30B-A3B` held-out tokens, vs `ECE ≈ 0.106` for empirical Markov-1), a simple probability threshold carves three clean operational zones:

```text
  p ∈ [0.00, 0.65)        │ p ∈ [0.65, 0.70)        │ p ∈ [0.70, 1.00]
  ────────────────────────┼─────────────────────────┼─────────────────────────
  OCEAN OF UNCERTAINTY    │ PCIE CERTAINTY ISLAND   │ HIGH-CERTAINTY ISLAND
  (~95-96% of outputs)    │ (default min_conf=0.65) │ (Hotness Guard >= 0.70)
                          │                         │
  Early logit cutoff:     │ Issue async DMA prefetch│ Safe to evict even warm
  skip expf() completely, │ (up to budget B=2) into │ cache slots (class >= 2)
  defer to demand LRU.    │ cold cache slots only.  │ to guarantee VRAM hit.
```

1. **`p >= 0.65` — PCIe Certainty Island:**
   The accumulated multi-layer evidence certifies `~75–92%` hit probability (`~94–96%` `Top-2` precision). The runtime schedules up to `B=2` missing experts for asynchronous DMA on a dedicated copy stream.
2. **`p >= 0.70` — High-Certainty Island (Hotness Guard):**
   Inside a bounded VRAM cache (`ClassLRU`), evicting a frequently reused ("hot") expert for a speculative guess can hurt net hit rate. Only predictions inside the `p >= 0.70` high-certainty island are permitted to evict warm/hot classes; predictions in `[0.65, 0.70)` may only evict cold slots (`class <= 1`).
3. **`p < 0.65` — Ocean of Uncertainty (Zero-`expf()` Early Logit Cutoff):**
   Because the logistic sigmoid $\sigma(z) = (1 + e^{-z})^{-1}$ is strictly monotonic:
   $$
   \sigma(z) \ge \tau \iff z \ge \tau_{\text{logit}} = \ln\!\left(\frac{\tau}{1 - \tau}\right)
   $$
   For $\tau = 0.65$, $\tau_{\text{logit}} \approx +0.619039$. Every output whose accumulated logit falls below $+0.619039$ (~`96%` of all experts per call) is rejected with a **single floating-point comparison**, skipping `expf()` altogether. On our portable C99 kernel, this cuts `Qwen3-30B-A3B` evaluation latency by **~2×** (sub-microsecond per layer).

---

## 3. Why 3 Layers `(L, L-1, L-2) -> L+1`?

Residual connections in transformer architectures carry routing context across multiple layers, not just adjacent pairs:
- **1-layer (`L -> L+1`)** captures immediate expert co-activation but misses tokens whose semantic trajectory was already established at $L-1$ or $L-2$.
- **2-layer (`L, L-1 -> L+1`)** recovers multi-hop pathways (`+7.3 pp` recall on `Qwen3-30B-A3B` at `@0.65`).
- **3-layer (`L, L-1, L-2 -> L+1`)** saturates most of the recoverable cross-layer mutual information while keeping each sidecar at just **`48.5 KB`** (`384 × 128` `int8` weights + `128` `float32` biases — fits comfortably inside L1/L2 CPU cache!).

---

## 4. Symmetric `int8` Quantization & Sparse `int16` Accumulation

Instead of storing `fp32` weights (`192.5 KB/layer`), `EXLT v2` applies single-scale symmetric `int8` quantization:

$$
s = \frac{\max |W|}{127}, \qquad W_q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W}{s}\right), -127, 127\right) \in \mathbb{Z}_8
$$

At inference time, because the input vector $x$ is binary ($x_i \in \{0, 1\}$), matrix-vector multiplication reduces to **pure integer addition of at most 24 rows** into an `int16` SIMD accumulator (max possible magnitude $24 \times 127 = 3{,}048 \ll 32{,}767$, zero overflow risk), followed by a single `bias[j] + scale * acc[j]` FMA per output expert:
- **Compression:** `3.97×` smaller than `fp32` (`2.2 MB` total for all `47` transitions of `Qwen3-30B-A3B`; `295 KB` total for all `25` transitions of `DeepSeek-Coder-V2-Lite`).
- **Fidelity:** Mean probability difference `|Δp| = 0.00055`, **`0.00%` drop in `Top-2` precision** on real held-out `Qwen3-30B-A3B` traces.

---

## 5. Systems Synergy: Stream-Ordered Async DMA

Predicting the right expert is only half the battle on a 4 GB laptop GPU. Two systems properties are required to convert hit-rate gains into real wall-clock `tok/s`:
1. **Pinned host memory (`cudaHostRegister`):** Unpinned `mmap` silently degrades `cudaMemcpyAsync` into synchronous CPU staging (`3.74 GB/s`, `534 µs` submit). Pinning unlocks `9.44 GB/s` and `6.9 µs` non-blocking submit.
2. **Event-ordered streams (`demand_done_event` → `copy_backend` → `prefetch_event`):** Without explicit stream ordering, speculative prefetch DMA contends on the single PCIe H2D engine with the current layer's critical-path demand misses. Ordering prefetch strictly *after* demand fills hides `budget=2` (`~410 µs`) inside the GPU compute window (`~550 µs`), turning hit-rate reductions into consistent **`+7.1%` to `+10.8%`** real GPU speedups over pinned baselines.
