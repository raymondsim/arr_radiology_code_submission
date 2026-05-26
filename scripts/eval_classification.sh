#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

python "${PROJECT_ROOT}/src/evaluation/classification_eval.py" \
  --train_json "${PROJECT_ROOT}/data/classification/train.json" \
  --test_json "${PROJECT_ROOT}/data/classification/test.json" \
  --image_root "${PROJECT_ROOT}/data/raw/images" \
  --checkpoint_path "${PROJECT_ROOT}/outputs/fgclip_ours/checkpoint-last" \
  --prompt_json "${PROJECT_ROOT}/configs/classification_prompts_chexpert.json" \
  --output_json "${PROJECT_ROOT}/outputs/classification/ours_metrics.json"
