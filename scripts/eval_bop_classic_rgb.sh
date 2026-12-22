#!/usr/bin/env bash
# Reproduce Official BOP-Classic-Core #1 Pure RGB (Metric6D RGB Single-View, 72.2 AP_Core)
# Usage:
#   METRIC6D_DATASETS_DIR=/path/to/bop_root bash scripts/eval_bop_classic_rgb.sh [weights/Metric6D.pt]
set -euo pipefail

WEIGHTS="${1:-weights/Metric6D.pt}"
OUT_DIR="${METRIC6D_OUTPUT_DIR:-result/bop_classic_rgb}"
SPLIT="${SPLIT:-test}"

for DS in lmo tless tudl icbin itodd hb ycbv; do
  echo "=== [Metric6D · BOP-Classic-Core Pure RGB] Dataset: ${DS} (${SPLIT}) ==="
  python tools/eval_bop.py \
    --preset configs/bop_classic_rgb.yaml \
    --dataset "${DS}" --split "${SPLIT}" \
    --weights "${WEIGHTS}" \
    --run-name "Metric6D_${DS}-${SPLIT}" \
    --output-dir "${OUT_DIR}"
done

python tools/validate_bop_submission.py "${OUT_DIR}"/Metric6D_*-"${SPLIT}".csv
