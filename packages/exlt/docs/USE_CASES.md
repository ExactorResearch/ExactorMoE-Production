# Beyond LLMs: General Machine Learning & Systems Use Cases (`exlt-v2`)

While **`exlt-v2`** was originally born to solve RAM→VRAM expert prefetching in Mixture-of-Experts LLMs, the underlying primitive — **Continuous Certainty Islands (`int8` calibrated sparse transitions with sub-microsecond early logit cutoff)** — is completely domain-agnostic.

Whenever a system or ML pipeline observes **sparse discrete/binned signals** over time or across layers and faces **asymmetric error costs** (where false positives waste I/O, evict hot cache items, trigger alert fatigue, or produce wrong automated decisions), `exlt-v2` fits directly as a `< 1 µs`, L1/L2-cache-resident gate.

---

## How Continuous Certainty Islands Map to General Machine Learning

| ML / Systems Paradigm | Ocean of Uncertainty (`p < min_conf`) | Certainty Island (`p ∈ [min_conf, hot_conf)`) | High-Certainty Island (`p >= hot_conf`) |
|---|---|---|---|
| **1. Selective Prediction / Reject-Option ML** | Abstain immediately (`0` `expf()` calls); avoid low-confidence mistakes | Soft flag / human-in-the-loop review | Automated high-precision action |
| **2. Model Cascading (`Fast-Path → Slow-Path`)** | Delegate input to heavy ML model (XGBoost, GNN, ResNet, Transformer) | Optional lightweight verifier | Resolve immediately in **`~0.3–0.6 µs`** on CPU, skipping the heavy model |
| **3. Storage / NVMe & Database Page Prefetch** | Do nothing; let demand OS/DB page cache handle it | Prefetch up to `B` pages into cold buffer frames | Allow evicting warm buffer frames to guarantee hit |
| **4. Edge CDN & Microservice Cache Pre-warming** | Do not pre-fetch; save egress bandwidth | Pre-warm cold edge cache slots | Prioritize hot edge cache replacement |
| **5. RecSys / DLRM / GNN Embedding Shards** | Demand-fetch from host RAM / feature store | Async DMA prefetch into GPU embedding cache | Protected high-priority shard prefetch |

---

## Concrete Domain Recipes

### A. Selective Prediction & Model Cascading (General ML)

Place a `12–48 KB` `exlt-v2` gate in front of a heavy downstream classifier (e.g., Fraud Detection, Cyber Alert Triage, Medical Triage, or Content Moderation). Inputs are sparse one-hot/multi-hot categorical flags or quantile-binned tabular features:

```python
from exlt import ContinuousCertaintyPredictor, load_exlt

# Rectangular shape: 384 sparse behavioral flags -> 32 alert classes (~12.1 KB int8)
model = ContinuousCertaintyPredictor.fit(X_train, Y_train, min_conf=0.65, hot_conf=0.75)
model.save("fraud_gate.exlt")

gate = load_exlt("fraud_gate.exlt")
pred = gate.predict_sparse(
    active_ids=event_flag_ids,   # arbitrary flat feature indices in [0, 384)
    min_conf=0.65,
    hot_conf=0.75,
)
if pred.high_certainty_ids:
    auto_block(pred.high_certainty_ids)          # resolved in < 0.5 us!
elif pred.certainty_island_ids:
    queue_fast_review(pred.certainty_island_ids)
else:
    delegate_to_heavy_ml_model(event_raw_features)  # Ocean of Uncertainty -> abstain
```

See runnable scripts: [`examples/ml_selective_cascade.py`](../examples/ml_selective_cascade.py) and [`examples/hybrid_exactor_exlt_gbdt.py`](../examples/hybrid_exactor_exlt_gbdt.py) (symbolic XOR feature discovery + `EXLT v2` + GBDT 3-stage cascade).

### B. NVMe / Database B-Tree Page Prefetching

When a database engine sees page accesses across the last 3 transactions `(t, t-1, t-2)`, `EXLT v2` predicts the next `B=2` leaf pages in **`< 0.6 µs`** — over `100×` faster than an NVMe read (`~50–100 µs`):

```python
pred = page_predictor.predict_islands(
    cur_ids=pages_t,
    prev_ids=pages_t_minus_1,
    prev2_ids=pages_t_minus_2,
    min_conf=0.65,
    hot_conf=0.75,
    budget=2,
)
for page_id, prob in pred.candidates:
    issue_io_uring_prefetch(page_id, allow_hot_evict=(prob >= 0.75))
```

### C. Edge CDN / Microservice API Pre-Warming & RecSys Embedding Shards

For rectangular problems where input feature vocabulary (`step_stride=128` item categories or telemetry flags) differs from output targets (`64` embedding shards or `32` alert rules), simply pass `step_stride`:

```python
pred = shard_predictor.predict_islands(
    cur_ids=user_items_t,
    prev_ids=user_items_t_minus_1,
    prev2_ids=user_items_t_minus_2,
    step_stride=128,   # 3 * 128 = 384 inputs -> 64 embedding shards
    min_conf=0.65,
    hot_conf=0.70,
    budget=2,
)
```

### D. Real-Valued Tabular Data in 100% White-Box (`RealCertaintyPredictor`)

When features are continuous or mixed real numbers ($x \in \mathbb{R}^d$, such as credit income, word frequencies, or telemetry sensors), blind quantile binning loses resolution. Use `RealCertaintyPredictor`, which learns supervised thermometer thresholds + residual geometric Box Islands + per-sample `.explain(x)` reason codes using pure NumPy:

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
zones = model.predict_zones(X_test)
exp = model.explain(X_test[0], top_k=3)
print(exp.zone, exp.prob, exp.top_positive_reasons)
```

See runnable script: [`examples/real_valued_whitebox.py`](../examples/real_valued_whitebox.py).

---

## Reproducing All Cross-Domain Benchmarks

Run all 5 non-LLM domains (`storage_nvme`, `cdn_api`, `fraud_triage`, `recsys_shards`, and `real_code_stream`) in one command:

```bash
exlt bench --domains
# or:
python packages/exlt/examples/cross_domain_showcase.py
```
