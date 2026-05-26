#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_NAME="${MODEL_NAME:-ours}"

python "${PROJECT_ROOT}/src/inference/run_inference.py" \
  --model-name "${MODEL_NAME}" \
  --annotation-json "${PROJECT_ROOT}/data/report_generation/test.json" \
  --image-root "${PROJECT_ROOT}/data/raw/images" \
  --output-json "${PROJECT_ROOT}/outputs/inference/${MODEL_NAME}_test.json"
