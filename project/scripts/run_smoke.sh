#!/usr/bin/env bash
set -euo pipefail
python -m pytest -q
python -m src.benchmark --dataset synthetic \
  --methods frozen,finetune,replay,ewc,moe,moe_replay,moe_guard,moe_allocate,derpp,rewrite_moe \
  --seeds 17 --out-dir results/smoke
python -m src.aggregate results/smoke/metrics.csv
