#!/usr/bin/env bash
# Overnight 128-bit islands pipeline:
#   1. extract 128-bit islands for all layers
#   2. build olmoe-islas128.gguf
#   3. perplexity eval (rules + hybrid) on eval_small.txt
set -x
cd "$(dirname "$0")/.."
PY=/d/proyectos/rush/exactor-py/venv/Scripts/python.exe
LOG=overnight_128.log

$PY scripts/build_islands_128.py --work work \
    --meta-gguf models/olmoe-distilled-v2.gguf --workers 6 \
    > overnight_128_islands.log 2>&1
echo "islands done rc=$?" >> $LOG

$PY scripts/build_island_rules_128.py \
    --src models/olmoe-distilled-v2.gguf --work work \
    --out models/olmoe-islas128.gguf \
    > overnight_128_gguf.log 2>&1
echo "gguf done rc=$?" >> $LOG

PPL=/d/proyectos/rush/llama.cpp/build/bin/llama-perplexity.exe
for MODE in rules hybrid; do
  EXACTOR_MODE=$MODE EXACTOR_ALPHA=0.85 \
    $PPL -m models/olmoe-islas128.gguf -f eval_small.txt \
    > overnight_128_ppl_${MODE}.log 2>&1
  echo "ppl $MODE rc=$?" >> $LOG
done
echo "ALL DONE" >> $LOG
