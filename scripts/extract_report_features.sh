#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKBONE="${BACKBONE:-medimageinsight}"
MANIFESTS=(
  "${PROJECT_ROOT}/data/report_generation/pretrain_train.json"
  "${PROJECT_ROOT}/data/report_generation/pretrain_val.json"
)

case "${BACKBONE}" in
  medclip) SCRIPT="${PROJECT_ROOT}/src/extract/extract_medclip.py" ;;
  pubmedclip) SCRIPT="${PROJECT_ROOT}/src/extract/extract_pubmedclip.py" ;;
  radclip) SCRIPT="${PROJECT_ROOT}/src/extract/extract_radclip.py" ;;
  raddino) SCRIPT="${PROJECT_ROOT}/src/extract/extract_raddino.py" ;;
  cxrclip) SCRIPT="${PROJECT_ROOT}/src/extract/extract_cxrclip.py" ;;
  gloria) SCRIPT="${PROJECT_ROOT}/src/extract/extract_gloria.py" ;;
  medimageinsight|ours) SCRIPT="${PROJECT_ROOT}/src/extract/extract_medimageinsight.py" ;;
  *) echo "Unsupported BACKBONE=${BACKBONE}" >&2; exit 1 ;;
esac

python "${SCRIPT}" \
  --manifest_paths "${MANIFESTS[@]}" \
  --image_root "${PROJECT_ROOT}/data/raw/images" \
  --output_root "${PROJECT_ROOT}/outputs/features/${BACKBONE}"
