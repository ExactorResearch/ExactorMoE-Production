#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$ROOT_DIR/llama.cpp/build/bin"
export LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}"

CHUNKS="${1:-60}"          # 60 chunks * 512 = ~30,720 tokens
BUILD_EXCP="${2:-yes}"     # "yes" to also build models/qwen3_circuits.excp
CORPUS="${3:-$ROOT_DIR/work/natural_calib.txt}"

MODEL="$(find "$ROOT_DIR/models" -maxdepth 2 -name "*.gguf" | head -n 1 || true)"
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
  echo "No GGUF model found in $ROOT_DIR/models. Run ./download_model.sh first."
  exit 1
fi
if [ ! -f "$CORPUS" ]; then
  echo "Corpus not found: $CORPUS"
  exit 1
fi

CORES="$(nproc)"
THREADS=$(( CORES > 2 ? CORES - 1 : CORES ))
if [ "$THREADS" -gt 12 ]; then THREADS=12; fi

CAP_DIR="$ROOT_DIR/work/retrain_cap"
rm -rf "$CAP_DIR"
mkdir -p "$CAP_DIR"

echo "=== [1/3] Capturing routing patterns ($CHUNKS chunks x 512 = ~$((CHUNKS * 512)) tokens) ==="
EXACTOR_MODE="prefetch" \
EXACTOR_PREFETCH_STATS="0" \
EXACTOR_PREFETCH_BUDGET="0" \
EXACTOR_PREFETCH_DIR="" \
EXACTOR_DUMP_DIR="$CAP_DIR" \
  "$BIN_DIR/llama-perplexity" -m "$MODEL" -ngl 0 -f "$CORPUS" -c 512 --chunks "$CHUNKS" -t "$THREADS"

echo "=== [2/3] Extracting 47 EXDR certainty-island sidecars ==="
source "$ROOT_DIR/.venv/bin/activate"
python "$ROOT_DIR/python/scripts/build_qwen3_sidecar.py" \
  --work "$CAP_DIR" \
  --out-dir "$ROOT_DIR/sidecars/qwen3-30b-a3b" \
  --n-layers 48 --n-experts 128 --top-k 8 \
  --min-purity 0.80 --max-islands 20 --min-support 12 \
  --max-train-rows 24000 --max-seeds 64 --workers "$((THREADS > 8 ? 8 : THREADS))"

echo "=== [2b/3] Training 47 EXLT v2 (3-layer calibrated logistic) sidecars ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python "$ROOT_DIR/python/scripts/build_qwen3_exlt.py" \
  --work "$CAP_DIR" \
  --out-dir "$ROOT_DIR/sidecars/qwen3-30b-a3b" \
  --n-layers 48 --n-experts 128 --top-k 8 --workers "$((THREADS > 8 ? 8 : THREADS))"

if [ "$BUILD_EXCP" = "yes" ]; then
  echo "=== [3/3] Packing circuit-defragmented EXCP file ==="
  python "$ROOT_DIR/python/scripts/pack_circuits.py" \
    --gguf "$MODEL" \
    --work "$CAP_DIR" \
    --sidecar-dir "$ROOT_DIR/sidecars/qwen3-30b-a3b" \
    --out "$ROOT_DIR/models/qwen3_circuits.excp"
fi

echo "Done! Run ./run_qwen3.sh --chat to use the expanded islands."
