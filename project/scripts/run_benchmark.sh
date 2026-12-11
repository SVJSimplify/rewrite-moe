#!/usr/bin/env bash
set -euo pipefail
DATASET="${1:-split_mnist}"
OUT="${2:-results/${DATASET}_final}"
if [[ "$DATASET" == "split_cifar100" ]]; then
  CONFIG="${3:-configs/split_cifar100.json}"
else
  CONFIG="${3:-configs/split_mnist.json}"
fi
python -m src.benchmark --dataset "$DATASET" \
  --methods frozen,finetune,replay,ewc,moe,moe_replay,moe_guard,moe_allocate,derpp,rewrite_moe \
  --seeds 17,23,41,59,71 --config "$CONFIG" --out-dir "$OUT"
python -m src.aggregate "$OUT/metrics.csv"
