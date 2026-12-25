# exactor-distill

Distills MoE router decisions into compact EXACTOR GXOR/ESOP rules and prunes
GGUF expert tensors, producing smaller models with a low-latency CPU router.

## Pipeline

1. `collector.py` — PyTorch hooks capture router hidden states + top-k ids/weights.
2. `binarizer.py` — mutual-information dim selection + median thresholds -> B^64/128.
3. `distiller.py` — per-expert ON-set -> `exactor.simplify_esop` (GXOR/ESOP engine
   in exactor-core-v128) -> `PackedRule`s with calibrated gating weights.
   Temperature-based support pruning (micromind `temperature_to_params` pattern).
4. `gguf_surgeon.py` — slices `blk.{L}.*exps*.weight` tensors, injects
   `blk.{L}.exactor.{dims,thresholds,rules,meta}` tensors.
5. `benchmark.py` — top-k agreement, KLD vs original router, size report.

## Rule wire format

EXDR v1 (see `docs/router_runtime.md`): 48-byte fixed record + 24-byte XOR
factors, variable-indexed masks (bit i = variable i), optional EXAC compression
via `exac.py` (exactor-codec).

## Usage

```bash
# build the native binding once
cd ../exactor-py && maturin develop --release

# tests
cd ../exactor-distill && PYTHONPATH=src pytest tests

# end-to-end
python scripts/run_distillation.py --model <hf-id> --gguf model.gguf \
    --data calib.jsonl --out distilled.gguf --n-bits 64 --temperature 0.15
```
