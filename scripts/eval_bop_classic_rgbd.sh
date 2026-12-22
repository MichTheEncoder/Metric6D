#!/usr/bin/env bash
# Reproduce Zero-Training RGB-D Extension (--use-depth) on BOP-Classic-Core (84.96 local AP_Core)
# Uses the exact same pure-RGB Metric6D.pt weights with zero RGB-D retraining.
# Usage:
#   METRIC6D_DATASETS_DIR=/path/to/bop_root bash scripts/eval_bop_classic_rgbd.sh [weights/Metric6D.pt]
set -euo pipefail

WEIGHTS="${1:-weights/Metric6D.pt}"
OUT_DIR="${METRIC6D_OUTPUT_DIR:-result/bop_classic_rgbd}"
SPLIT="${SPLIT:-test}"

for DS in lmo tless tudl icbin itodd hb ycbv; do
  echo "=== [Metric6D · BOP-Classic-Core Zero-Training RGB-D] Dataset: ${DS} (${SPLIT}) ==="
  python tools/eval_bop.py \
    --preset configs/bop_classic_rgbd.yaml \
    --dataset "${DS}" --split "${SPLIT}" \
    --weights "${WEIGHTS}" \
    --run-name "Metric6D-RGBD_${DS}-${SPLIT}" \
    --output-dir "${OUT_DIR}"
done

python tools/validate_bop_submission.py "${OUT_DIR}"/Metric6D-RGBD_*-"${SPLIT}".csv
