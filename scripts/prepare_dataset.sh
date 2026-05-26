#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python "${PROJECT_ROOT}/src/dataset/split_sentences.py" \
  --num_chunks 1 \
  --chunk_id 0 \
  --input_file "${PROJECT_ROOT}/data/intermediate/all_disease_sentences.json" \
  --output_dir "${PROJECT_ROOT}/data/processed/sentence_splits"

python "${PROJECT_ROOT}/src/dataset/select_regions.py" \
  --num_chunks 1 \
  --chunk_id 0 \
  --input_file "${PROJECT_ROOT}/data/intermediate/all_disease_sentences.json" \
  --output_dir "${PROJECT_ROOT}/data/processed/selected_regions"

python "${PROJECT_ROOT}/src/dataset/generate_hard_negatives.py" \
  --num_chunks 1 \
  --chunk_id 0 \
  --input_file "${PROJECT_ROOT}/data/intermediate/observation_sentences.json" \
  --output_dir "${PROJECT_ROOT}/data/processed/hard_negatives"

python "${PROJECT_ROOT}/src/dataset/build_training_manifest.py" \
  --records_json "${PROJECT_ROOT}/data/intermediate/base_records.json" \
  --coordinates_json "${PROJECT_ROOT}/data/processed/region_coordinates.json" \
  --selected_regions_jsonl "${PROJECT_ROOT}/data/processed/selected_regions/v2a_chunk_0.jsonl" \
  --hard_negatives_jsonl "${PROJECT_ROOT}/data/processed/hard_negatives/chunk_0.jsonl" \
  --output_json "${PROJECT_ROOT}/data/processed/train_fgclip_manifest.json"
