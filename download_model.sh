#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VARIANT="${1:-q8_0}"
MODEL_DIR="$ROOT_DIR/models"
mkdir -p "$MODEL_DIR"

case "$VARIANT" in
  q8_0|Q8_0)
    REPO="unsloth/Qwen3-30B-A3B-GGUF"
    FILE="Qwen3-30B-A3B-Q8_0.gguf"
    ;;
  coder_q8_0|CODER_Q8_0)
    REPO="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"
    FILE="Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"
    ;;
  q6_k|Q6_K)
    REPO="unsloth/Qwen3-30B-A3B-GGUF"
    FILE="Qwen3-30B-A3B-UD-Q6_K_XL.gguf"
    ;;
  q4_k_m|Q4_K_M)
    REPO="unsloth/Qwen3-30B-A3B-GGUF"
    FILE="Qwen3-30B-A3B-Q4_K_M.gguf"
    ;;
  q3_k_s|Q3_K_S)
    REPO="unsloth/Qwen3-30B-A3B-GGUF"
    FILE="Qwen3-30B-A3B-Q3_K_S.gguf"
    ;;
  *)
    echo "Usage: $0 [q8_0|coder_q8_0|q6_k|q4_k_m|q3_k_s]"
    echo "  q8_0       : 32.48 GB (Qwen3-30B-A3B Q8_0, default for 16GB paging / 32GB RAM)"
    echo "  coder_q8_0 : 32.48 GB (Qwen3-Coder-30B-A3B-Instruct Q8_0)"
    echo "  q6_k       : 26.34 GB (Qwen3-30B-A3B UD-Q6_K_XL)"
    echo "  q4_k_m     : 18.56 GB"
    echo "  q3_k_s     : 13.29 GB"
    exit 1
    ;;
esac

URL="https://huggingface.co/$REPO/resolve/main/$FILE"
OUT="$MODEL_DIR/$FILE"

echo "Downloading $FILE ($REPO) -> $OUT"
curl -L -C - --retry 5 --retry-delay 3 -o "$OUT" "$URL"
echo "Done: $OUT"
