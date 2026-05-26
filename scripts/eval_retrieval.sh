#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKBONE="${BACKBONE:-ours}"

python "${PROJECT_ROOT}/src/evaluation/retrieval_eval.py" \
  --image_embeddings "${PROJECT_ROOT}/outputs/retrieval/${BACKBONE}_image_embeddings.pt" \
  --text_embeddings "${PROJECT_ROOT}/outputs/retrieval/${BACKBONE}_text_embeddings.pt" \
  --output_json "${PROJECT_ROOT}/outputs/retrieval/${BACKBONE}_metrics.json"
