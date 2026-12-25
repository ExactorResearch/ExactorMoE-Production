#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_DIR="$ROOT_DIR/llama.cpp"
PATCH_FILE="$ROOT_DIR/patches/exactor.patch"
BASE_COMMIT_FILE="$ROOT_DIR/patches/base_commit.txt"

echo "=== ExactorMoE Production Installer (Ubuntu/Linux) ==="

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y build-essential cmake ninja-build git curl python3 python3-venv python3-pip
fi

if [ -f "$BASE_COMMIT_FILE" ] && [ -f "$PATCH_FILE" ]; then
  BASE_COMMIT="$(tr -d '[:space:]' < "$BASE_COMMIT_FILE")"
  if [ ! -d "$LLAMA_DIR/.git" ]; then
    echo "[1/4] Cloning llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  fi

  echo "[2/4] Checking out base commit $BASE_COMMIT and applying EXACTOR patch..."
  cd "$LLAMA_DIR"
  git fetch origin || true
  git checkout -f "$BASE_COMMIT"
  git reset --hard "$BASE_COMMIT"
  git clean -fd src/models/exactor-exdr.* || true
  git apply --ignore-whitespace "$PATCH_FILE"
elif [ -f "$LLAMA_DIR/src/models/exactor-exdr.cpp" ]; then
  echo "[1/4] Using existing pre-patched llama.cpp in $LLAMA_DIR"
  echo "[2/4] Skipping patch (EXACTOR sources already present)"
  cd "$LLAMA_DIR"
else
  echo "Error: Neither $PATCH_FILE nor pre-patched $LLAMA_DIR found." >&2
  exit 1
fi

CMAKE_ARGS=(
  -B build -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DLLAMA_CURL=OFF
  -DGGML_NATIVE=ON
  -DLLAMA_BUILD_UI=OFF
  -DLLAMA_USE_PREBUILT_UI=OFF
)

if command -v nvcc >/dev/null 2>&1; then
  echo "[3/4] Building llama.cpp with CUDA support..."
  CMAKE_ARGS+=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native)
  if command -v g++-12 >/dev/null 2>&1; then
    CMAKE_ARGS+=(-DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-12)")
  fi
else
  echo "[3/4] Building llama.cpp (CPU-only; install nvidia-cuda-toolkit for GPU)..."
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build build --target llama-completion llama-server llama-perplexity -j8

echo "[4/4] Setting up Python environment (exactor-distill)..."
cd "$ROOT_DIR"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scikit-learn gguf pytest
pip install -e "$ROOT_DIR/python" --no-deps

echo ""
echo "Install complete!"
echo "Next steps:"
echo "  1) ./download_model.sh q3_k_s   # 13.3 GB (recommended for 16 GB RAM + 4 GB VRAM)"
echo "  2) ./run_qwen3.sh --server      # OpenAI-compatible API on http://localhost:8080"
