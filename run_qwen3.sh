#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$ROOT_DIR/llama.cpp/build/bin"
export LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}"

MODE="chat"
PROMPT=""
MODEL=""
EXCP=""
PORT="8080"
USE_GPU="auto"
MOE_CACHE_MIB="${EXACTOR_MOE_CACHE_MIB:-}"
MOE_CPU_SHARE="${EXACTOR_MOE_CPU_SHARE:-0.0}"
CTX_OVERRIDE="${EXACTOR_CTX:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ctx)    CTX_OVERRIDE="$2"; shift 2 ;;
    --chat)   MODE="chat"; shift ;;
    --server) MODE="server"; shift ;;
    --bench)  MODE="bench"; shift ;;
    --gpu)    USE_GPU="yes"; shift ;;
    --cpu)    USE_GPU="no"; shift ;;
    --moe-cache-mib)       MOE_CACHE_MIB="$2"; shift 2 ;;
    --moe-cache-cpu-share) MOE_CPU_SHARE="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --model)  MODEL="$2"; shift 2 ;;
    --excp)   EXCP="$2"; shift 2 ;;
    --port)   PORT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Detect system RAM early so auto-detect picks the largest model that fits in RAM
RAM_GB="$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)"

# Auto-detect GGUF in models/ if not specified (prefer largest model that fits in system RAM)
if [ -z "$MODEL" ]; then
  BEST_FIT=""
  BEST_FIT_SZ=0
  FIRST_ANY=""
  while IFS= read -r f; do
    [ -z "$FIRST_ANY" ] && FIRST_ANY="$f"
    fsz="$(stat -c%s "$f")"
    fgb="$(( fsz / 1024 / 1024 / 1024 ))"
    if [ "$fgb" -lt "$RAM_GB" ] && [ "$fsz" -gt "$BEST_FIT_SZ" ]; then
      BEST_FIT="$f"
      BEST_FIT_SZ="$fsz"
    fi
  done < <(find "$ROOT_DIR/models" -maxdepth 2 -name "*.gguf" | sort)
  MODEL="${BEST_FIT:-$FIRST_ANY}"
fi
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
  echo "No GGUF model found in $ROOT_DIR/models. Run ./download_model.sh q8_0 first."
  exit 1
fi

# Auto-tune cache capacity, context, and threads from system RAM + model size
MODEL_GB="$(stat -c%s "$MODEL" | awk '{printf "%d", $1/1024/1024/1024}')"
CORES="$(nproc)"
THREADS=$(( CORES > 2 ? CORES - 1 : CORES ))
if [ "$THREADS" -gt 12 ]; then THREADS=12; fi

if [ "$RAM_GB" -le 10 ]; then
  CACHE_CAP=32
  CTX=1024
elif [ "$RAM_GB" -le 24 ]; then
  if [ "$MODEL_GB" -ge 24 ]; then
    # 32GB model on 16GB machine: keep ~48/128 hot experts (~11 GB) in RAM + page rest
    CACHE_CAP=48
    CTX=2048
  else
    CACHE_CAP=80
    CTX=32768
  fi
else
  CACHE_CAP=112
  CTX=8192
fi
if [ -n "$CTX_OVERRIDE" ]; then
  CTX="$CTX_OVERRIDE"
fi

# Detect CUDA build + NVIDIA GPU
HAS_CUDA_BIN="no"
if [ -f "$BIN_DIR/libggml-cuda.so" ] || ldd "$BIN_DIR/llama-server" 2>/dev/null | grep -qi "cuda"; then
  HAS_CUDA_BIN="yes"
fi

VRAM_MIB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo 0)"
fi

if [ "$USE_GPU" = "auto" ]; then
  if [ "$HAS_CUDA_BIN" = "yes" ] && [ "${VRAM_MIB:-0}" -ge 3000 ]; then
    USE_GPU="yes"
  else
    USE_GPU="no"
  fi
fi

GPU_ARGS=()
if [ "$USE_GPU" = "yes" ]; then
  if [ -z "$MOE_CACHE_MIB" ]; then
    if [ "${VRAM_MIB:-0}" -le 4500 ]; then
      # 4 GB VRAM (e.g. RTX 500 Ada): reserve headroom for non-expert weights (~663 MiB), q4_0 KV cache (~864 MiB @ 32k), VMM compute pool & WDDM desktop
      # Override with --moe-cache-mib 1800 on dedicated/headless 4 GB GPUs
      MOE_CACHE_MIB=1400
    elif [ "${VRAM_MIB:-0}" -le 8500 ]; then
      MOE_CACHE_MIB=$(( VRAM_MIB - 2400 ))
    else
      MOE_CACHE_MIB=$(( VRAM_MIB - 2800 ))
    fi
  fi
  GPU_ARGS=(-ngl 99 --cpu-moe --moe-cache-mib "$MOE_CACHE_MIB" --moe-cache-cpu-share "$MOE_CPU_SHARE")
  if [ "$MODEL_GB" -lt "$RAM_GB" ]; then
    # Pin mmap expert buffers when model fits in RAM -> 2.5x PCIe H2D & true async DMA overlap
    export GGML_CUDA_REGISTER_HOST="${GGML_CUDA_REGISTER_HOST:-1}"
  fi
else
  GPU_ARGS=(-ngl 0)
fi

KV_ARGS=()
if [ "$CTX" -ge 16384 ]; then
  KV_ARGS=(-fa on -ctk q4_0 -ctv q4_0)
fi

export EXACTOR_MODE="prefetch"
export EXACTOR_PREFETCH_DIR="$ROOT_DIR/sidecars/qwen3-30b-a3b"
export EXACTOR_CACHE_CAP="${EXACTOR_CACHE_CAP:-$CACHE_CAP}"
if [ "$USE_GPU" = "yes" ]; then
  # GPU Pareto-optimal defaults: EXLT v2 + stream-ordered DMA (B=2 fits compute window, ~75% precision)
  export EXACTOR_PREFETCH_BUDGET="${EXACTOR_PREFETCH_BUDGET:-2}"
  export EXACTOR_PREFETCH_MIN_CONF="${EXACTOR_PREFETCH_MIN_CONF:-0.65}"
  export EXACTOR_DISABLE_EXDR="${EXACTOR_DISABLE_EXDR:-1}"
else
  export EXACTOR_PREFETCH_BUDGET="${EXACTOR_PREFETCH_BUDGET:-8}"
fi
export EXACTOR_PREFETCH_STATS="${EXACTOR_PREFETCH_STATS:-1}"

if [ -z "$EXCP" ] && [ -f "$ROOT_DIR/models/qwen3_circuits.excp" ]; then
  EXCP="$ROOT_DIR/models/qwen3_circuits.excp"
fi
if [ -n "$EXCP" ] && [ -f "$EXCP" ]; then
  export EXACTOR_CIRCUIT_FILE="$EXCP"
fi

echo "=== ExactorMoE Runtime ==="
echo "  System RAM   : ${RAM_GB} GB | Model size: ~${MODEL_GB} GB"
if [ "$USE_GPU" = "yes" ]; then
  echo "  GPU Mode     : CUDA (${VRAM_MIB} MiB VRAM) | RAM->VRAM moe_cache=${MOE_CACHE_MIB} MiB (cpu_share=${MOE_CPU_SHARE})"
  echo "  Tuning       : budget=${EXACTOR_PREFETCH_BUDGET}, ctx=${CTX}, threads=${THREADS}"
else
  echo "  GPU Mode     : off (CPU-only)"
  echo "  Tuning       : cache_cap=${CACHE_CAP}/128, budget=${EXACTOR_PREFETCH_BUDGET}, ctx=${CTX}, threads=${THREADS}"
fi
echo "  Model        : $MODEL"
echo "  Sidecars     : $EXACTOR_PREFETCH_DIR"
echo "  Circuit EXCP : ${EXACTOR_CIRCUIT_FILE:-off}"

case "$MODE" in
  chat)
    if [ -n "$PROMPT" ]; then
      exec "$BIN_DIR/llama-completion" -m "$MODEL" "${GPU_ARGS[@]}" "${KV_ARGS[@]}" -p "$PROMPT" -no-cnv -c "$CTX" -t "$THREADS" -n 256 --temp 0.6
    else
      exec "$BIN_DIR/llama-completion" -m "$MODEL" "${GPU_ARGS[@]}" "${KV_ARGS[@]}" -c "$CTX" -t "$THREADS"
    fi
    ;;
  server)
    exec "$BIN_DIR/llama-server" -m "$MODEL" "${GPU_ARGS[@]}" "${KV_ARGS[@]}" -c "$CTX" -np 1 -t "$THREADS" --host 0.0.0.0 --port "$PORT"
    ;;
  bench)
    TEST_TXT="${PROMPT:-$ROOT_DIR/work/natural_calib.txt}"
    exec "$BIN_DIR/llama-perplexity" -m "$MODEL" "${GPU_ARGS[@]}" -f "$TEST_TXT" -c 512 --chunks 2 -t "$THREADS"
    ;;
esac
