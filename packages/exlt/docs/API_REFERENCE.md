# API Reference (`exlt-v2`)

All public symbols are exported at the top level of `exlt`.

```python
import exlt
```

---

## 1. Core Predictor Classes

### `ContinuousCertaintyPredictor`

High-level trainer and evaluator for calibrated continuous certainty islands.

- **`ContinuousCertaintyPredictor.fit(X, Y, lam=4.0, steps=80, min_conf=0.65, hot_conf=0.70) -> ContinuousCertaintyPredictor`**
  Fits a multi-output L2-regularized logistic regression model using Nesterov accelerated gradient descent, quantizes weights to symmetric `int8`, and wraps the resulting `ExltSidecar`. Retains `fp32` weights in memory so `quantization_delta()` can be queried immediately after fitting.
- **`.predict_proba(X, use_fp32=False) -> np.ndarray`**
  Dense batch probability inference returning `(N, n_outputs)` `float32` probabilities in `[0, 1]`.
- **`.predict_sparse(active_ids, min_conf=None, hot_conf=None, budget=None, use_native=True) -> IslandPrediction`**
  Arbitrary rectangular sparse feature inference (`active_ids` in `[0, n_inputs)`), supporting any non-LLM ML or systems domain where input dimensionality differs from output classes (e.g., `384` telemetry flags → `32` alert classes).
- **`.predict_islands(cur_ids, prev_ids=None, prev2_ids=None, min_conf=None, hot_conf=None, budget=None, use_native=True, step_stride=None) -> IslandPrediction`**
  Sparse 1-to-3 step history inference partitioning outputs into Certainty Island (`p >= min_conf`), High-Certainty Island (`p >= hot_conf`), and Ocean of Uncertainty (`p < min_conf`, skipped via early logit cutoff). Pass `step_stride` when per-step input features differ from `n_outputs`.
- **`.evaluate(X, Y, min_conf=None, hot_conf=None, budget=2) -> CalibrationMetrics`**
  Computes precision, recall, F1, `Top-B` precision/recall, Hotness Guard precision, Ocean Skip %, ECE, Brier score, and `IO_Amp`.
- **`.calibrate_thresholds(X_val, Y_val, thresholds=(0.35, 0.45, 0.55, 0.65, 0.70, 0.75, 0.85), budget=2) -> list[CalibrationMetrics]`**
  Sweeps confidence boundaries on a validation set to choose optimal PCIe and Hotness Guard thresholds.
- **`.quantization_delta(X_val, Y_val, budget=2) -> dict[str, float]`**
  Compares `fp32` vs `int8` probability error (`max_abs_prob_diff`, `mean_abs_prob_diff`) and precision/recall parity.
- **`.save(path)` / `ContinuousCertaintyPredictor.load(path, min_conf=0.65, hot_conf=0.70)`**
  Persists or reloads `.exlt` binary files.

---

### `ExltSidecar`

Low-level representation of an `.exlt` v1/v2 binary sidecar (`llama.cpp` wire-compatible).

- **Fields:** `n_outputs: int`, `n_inputs: int`, `scale: float`, `bias: np.ndarray (float32)`, `weights_q: np.ndarray (int8)`, `version: int`.
- **Properties:** `n_history_layers -> int`, `size_bytes -> int`.
- **`ExltSidecar.load(path)` / `ExltSidecar.from_bytes(data)` / `.save(path)` / `.to_bytes()`**
- **`.summary() -> dict`**: Returns version, shape, history layers, scale, KB size, compression ratio vs `fp32`, zero-weight %, and bias range.
- **`.predict_logits(cur_ids, prev_ids=None, prev2_ids=None, step_stride=None) -> np.ndarray`**
- **`.predict_sparse(active_ids, min_conf=0.65, hot_conf=0.70, budget=None, use_native=True) -> IslandPrediction`**
- **`.predict_islands(cur_ids, prev_ids=None, prev2_ids=None, min_conf=0.65, hot_conf=0.70, budget=None, use_native=True, step_stride=None) -> IslandPrediction`**
- **`.predict_batch_indices(active_flat, min_conf=0.65, use_native=True) -> tuple[np.ndarray, int]`**
  Evaluates `(N, k_active)` index rows via the C99 `exlt_eval_batch` kernel (or NumPy fallback), returning `(probs, total_ocean_skipped)`.

---

### `IslandPrediction`

Dataclass returned by `predict_islands(...)`:

| Field / Property | Type | Meaning |
|---|---|---|
| `probs` | `np.ndarray (float32)` | Calibrated probabilities (`0.0` for entries skipped in the Ocean) |
| `candidates` | `list[tuple[int, float]]` | Top-`budget` `(expert_id, prob)` pairs inside `p >= min_conf`, sorted descending |
| `certainty_island_ids` | `list[int]` | All output IDs with `p >= min_conf` (PCIe Certainty Island) |
| `high_certainty_ids` | `list[int]` | All output IDs with `p >= hot_conf` (Hotness Guard Island) |
| `ocean_ids` | `list[int]` | All output IDs with `p < min_conf` (Ocean of Uncertainty) |
| `n_ocean_skipped` | `int` | Count of outputs rejected early before `expf()` |
| `ocean_skip_pct` | `float` | Percentage of outputs rejected early |

---

### `CalibrationMetrics`

Dataclass returned by `evaluate(...)` and `compute_calibration_metrics(...)`:
`min_conf`, `hot_conf`, `budget`, `precision`, `recall`, `f1`, `topb_precision`, `topb_recall`, `hot_precision`, `hot_recall`, `ocean_skip_pct`, `brier_score`, `ece`, `io_amp`.

---

### `RealCertaintyPredictor` (`x ∈ ℝ^d`, 100% White-Box)

For continuous or mixed real-valued tabular data (`income`, `frequencies`, `sensors`) with zero dependencies beyond NumPy:

- **`RealCertaintyPredictor.fit(X, y, feature_names=None, max_splits=8, n_islands=32, lam=6.0, steps=450, min_conf=0.65, hot_conf=0.85) -> RealCertaintyPredictor`**
  Learns supervised 1D thermometer cuts + standardized `signed log1p` + up to `n_islands` 2–3 condition geometric Box Islands on residuals, calibrated via Lipschitz-scaled L2 logistic regression.
- **`.predict_proba(X) -> np.ndarray`**: Calibrated probabilities in `[0, 1]`.
- **`.predict_zones(X, min_conf=None, hot_conf=None) -> dict[str, np.ndarray]`**: Returns masks for `high_certainty_pos`, `high_certainty_neg`, `certainty_pos`, `certainty_neg`, `ocean`, and `fast_path`.
- **`.explain(x, top_k=5) -> RealPredictionExplanation`**: Returns `prob`, `logit`, `zone`, `top_positive_reasons`, `top_negative_reasons`, and `active_islands` in human-readable form.
- **`.save(path)` / `RealCertaintyPredictor.load(path)`**: Clean JSON persistence (`RealEXLT-v1`).

---

## 2. Utilities, Traces & Baselines

- **`to_multihot(ids, n_features) -> np.ndarray`**: Converts `(N, top_k)` integer IDs to `(N, n_features)` `float32`.
- **`fit_logistic(X, Y, lam=4.0, steps=80) -> tuple[np.ndarray, np.ndarray]`**: Low-level multi-output L2 logistic solver.
- **`pack_exlt(W, b, n_outputs=None) -> bytes`** / **`load_exlt(path) -> ExltSidecar`**
- **`logit_threshold(prob) -> float`**: Returns $\ln(\text{prob} / (1 - \text{prob}))$.
- **`native_available() -> bool`**: Checks whether the bundled C99 `int8 -> int16` kernel is compiled and loaded. Set `EXLT_DISABLE_NATIVE=1` to force pure NumPy.
- **`parse_mct1(path) -> tuple[int, int, int, dict[int, np.ndarray]]`**: Parses `llama.cpp` `LLAMA_MOE_CACHE_TRACE` (`MCT1`) files.
- **`train_from_mct1(mct1_path, out_dir, lam=4.0, steps=80, workers=4) -> list[dict]`**: Trains all consecutive `L -> L+1` `.exlt` sidecars in parallel.
- **`load_raw_capture_dir(raw_dir, n_layers=48, top_k=8) -> dict[int, np.ndarray]`**: Loads `cap_L*_topk_ids.raw` dumps.
- **`StaticHotBaseline`**, **`Markov1Baseline`**, **`evaluate_baselines(...)`**: Reproducible baseline comparison (`top_hot`, `markov_1`, `exlt_1l`, `exlt_2l`, `exlt_3l`).
- **`generate_synthetic_moe_trace(...)`**, **`bench_latency(...)`**, **`run_full_benchmark(...)`**, **`format_markdown_report(...)`**: MoE & kernel benchmark helpers.
- **`DomainDataset`**, **`make_storage_nvme_dataset()`**, **`make_cdn_api_dataset()`**, **`make_fraud_triage_dataset()`**, **`make_recsys_shards_dataset()`**, **`make_real_code_stream_dataset()`**, **`benchmark_domain(...)`**, **`run_cross_domain_benchmarks()`**, **`format_cross_domain_markdown(...)`**: Non-LLM & general ML domain benchmarks.

---

## 3. CLI (`exlt`)

| Command | Purpose | Example |
|---|---|---|
| `exlt bench` | Run MoE latency, quantization, baseline & threshold-sweep benchmarks | `exlt bench --tokens 4000 --conf 0.65 --budget 2` |
| `exlt bench --domains` | Run 5 non-LLM & general ML benchmarks (NVMe, CDN, Fraud, RecSys, Real Code) | `exlt bench --domains` |
| `exlt train` | Train `L*.exlt` sidecars from `--mct1` or `--raw-dir` | `exlt train --mct1 trace.mct1 --out-dir ./sidecars` |
| `exlt inspect` | Inspect binary header, shape, size, compression & zero-weight % | `exlt inspect ./sidecars/L16.exlt --json` |
| `exlt eval` | Evaluate trained `.exlt` directory on a held-out trace | `exlt eval --mct1 trace.mct1 --sidecars ./sidecars --conf 0.65` |
