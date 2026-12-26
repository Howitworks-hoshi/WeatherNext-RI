#!/usr/bin/env bash
# Example 01: Run Super Typhoon Yagi (2024) 32-member 0.25° ensembles + counterfactual
# initial-condition interventions on NVIDIA GPU (e.g. A100-40GB / H100) via wn-runtime.
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXAMPLE_DIR/../.." && pwd)"
CFG="$EXAMPLE_DIR/config.yaml"
OUT_DIR="${WN_OUT_DIR:-$REPO_ROOT/data}"

export TF_GPU_ALLOCATOR=cuda_malloc_async
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.88

echo "=== [1/5] Anchor 2024-09-03T00Z: WNC (<2024) ctrl + dry20 + shear5 + shear10 ==="
wn-runtime rollout --config "$CFG" \
  --model wnc --init-time 2024-09-03T00:00:00 \
  --experiments ctrl,dry20,shear5,shear10 \
  --save-era5-benchmark --out-dir "$OUT_DIR"

echo "=== [2/5] Pre-RI 2024-09-02T12Z: WNC (<2024) ctrl ==="
wn-runtime rollout --config "$CFG" \
  --model wnc --init-time 2024-09-02T12:00:00 \
  --experiments ctrl --out-dir "$OUT_DIR"

echo "=== [3/5] Early-RI 2024-09-03T12Z: WNC (<2024) ctrl ==="
wn-runtime rollout --config "$CFG" \
  --model wnc --init-time 2024-09-03T12:00:00 \
  --experiments ctrl --out-dir "$OUT_DIR"

echo "=== [4/5] Cutoff Ablation 2024-09-03T00Z: WNC (<2025) ctrl ==="
wn-runtime rollout --config "$CFG" \
  --model wnc25 --init-time 2024-09-03T00:00:00 \
  --experiments ctrl --out-dir "$OUT_DIR"

echo "=== [5/5] Cross-Model 2024-09-03T00Z: WeatherNext 2 (<2025, native 100m wind) ctrl ==="
wn-runtime rollout --config "$CFG" \
  --model wn2 --init-time 2024-09-03T00:00:00 \
  --experiments ctrl --out-dir "$OUT_DIR"
