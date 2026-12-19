#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="$HOME/wn_work/out/krathon_2024"
mkdir -p "$OUT_DIR"

echo "=== [1/2] Krathon 2024-09-28T12Z (WNC <2024, M=32, 120h + ERA5 + IBTrACS) ==="
date -u
python3 -u "$HOME/wn_proj/scripts/gcp/run_0p25_tpu.py" \
  --model wnc \
  --init-time 2024-09-28T12:00:00 \
  --experiments ctrl \
  --num-members 32 \
  --lead-steps 20 \
  --fgn-seed 20240928 \
  --storm-tag krathon_2024 \
  --region-tag wnp \
  --crop-lat-min 8 --crop-lat-max 38 \
  --crop-lon-min 108 --crop-lon-max 138 \
  --save-era5-scs \
  --era5-start 2024-09-28T00:00:00 \
  --era5-end 2024-10-04T18:00:00 \
  --ibtracs-start 2024-09-26 \
  --ibtracs-end 2024-10-06 \
  --precision bf16 \
  --tpu-block-size 1024 \
  --tpu-block-kv 512 \
  --out-dir "$OUT_DIR"

echo "=== [2/2] Krathon 2024-09-30T00Z (WNC <2024, M=32, 120h) ==="
date -u
python3 -u "$HOME/wn_proj/scripts/gcp/run_0p25_tpu.py" \
  --model wnc \
  --init-time 2024-09-30T00:00:00 \
  --experiments ctrl \
  --num-members 32 \
  --lead-steps 20 \
  --fgn-seed 20240928 \
  --storm-tag krathon_2024 \
  --region-tag wnp \
  --crop-lat-min 8 --crop-lat-max 38 \
  --crop-lon-min 108 --crop-lon-max 138 \
  --ibtracs-start 2024-09-26 \
  --ibtracs-end 2024-10-06 \
  --precision bf16 \
  --tpu-block-size 1024 \
  --tpu-block-kv 512 \
  --out-dir "$OUT_DIR"

echo "=== ALL KRATHON TPU RUNS COMPLETE ==="
date -u
ls -lh "$OUT_DIR"
