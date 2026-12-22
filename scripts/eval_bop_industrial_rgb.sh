#!/usr/bin/env bash
# Reproduce Official BOP-Industrial #2 Overall (88.6 AP) & #1 Overall on XYZ-IBD (91.0 AP)
# Usage:
#   METRIC6D_DATASETS_DIR=/path/to/bop_root bash scripts/eval_bop_industrial_rgb.sh [weights/Metric6D.pt]
set -euo pipefail

WEIGHTS="${1:-weights/Metric6D.pt}"
OUT_DIR="${METRIC6D_OUTPUT_DIR:-result/bop_industrial_rgb}"
SPLIT="${SPLIT:-test}"

for DS in ipd xyzibd itoddmv; do
  echo "=== [Metric6D · BOP-Industrial Multi-View RGB] Dataset: ${DS} (${SPLIT}) ==="
  python tools/eval_bop.py \
    --preset configs/bop_industrial_rgb.yaml \
    --dataset "${DS}" --split "${SPLIT}" \
    --weights "${WEIGHTS}" \
    --run-name "Metric6D_${DS}-${SPLIT}" \
    --output-dir "${OUT_DIR}"
done

python tools/validate_bop_submission.py "${OUT_DIR}"/Metric6D_*-"${SPLIT}".csv
