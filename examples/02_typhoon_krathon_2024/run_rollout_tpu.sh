#!/usr/bin/env bash
# Example 02: Run Super Typhoon Krathon (2024) out-of-sample 32-member 0.25° ensembles
# on GCP Cloud TPU v6e-1 (~14s per 120h member) via wn-runtime.
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXAMPLE_DIR/../.." && pwd)"
CFG="$EXAMPLE_DIR/config.yaml"
OUT_DIR="${WN_OUT_DIR:-$REPO_ROOT/data/krathon_2024}"

export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "=== [1/2] Krathon 2024-09-28T12Z (WNC <2024, M=32, 120h + ERA5 + IBTrACS) ==="
wn-runtime rollout --config "$CFG" \
  --model wnc --init-time 2024-09-28T12:00:00 \
  --experiments ctrl --precision bf16 \
  --tpu-block-q 1024 --tpu-block-kv 512 \
  --save-era5-benchmark --out-dir "$OUT_DIR"

echo "=== [2/2] Krathon 2024-09-30T00Z (WNC <2024, M=32, 120h) ==="
wn-runtime rollout --config "$CFG" \
  --model wnc --init-time 2024-09-30T00:00:00 \
  --experiments ctrl --precision bf16 \
  --tpu-block-q 1024 --tpu-block-kv 512 \
  --out-dir "$OUT_DIR"
