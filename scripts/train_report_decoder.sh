#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKBONE="${BACKBONE:-ours}"
ENCODER_TYPE="${ENCODER_TYPE:-identity}"

python "${PROJECT_ROOT}/src/train_report_generation.py" \
  --stage finetune \
  --encoder_type "${ENCODER_TYPE}" \
  --image_feature_dim 768 \
  --train_manifest "${PROJECT_ROOT}/data/report_generation/train.json" \
  --val_manifest "${PROJECT_ROOT}/data/report_generation/validation.json" \
  --test_manifest "${PROJECT_ROOT}/data/report_generation/test.json" \
  --feature_root "${PROJECT_ROOT}/outputs/features/${BACKBONE}" \
  --default_root_dir "${PROJECT_ROOT}/outputs" \
  --save_folder_name "report_gen_decoder/finetune/${BACKBONE}" \
  --do_test
