#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export MEDIMAGEINSIGHT_PACKAGE_ROOT="${MEDIMAGEINSIGHT_PACKAGE_ROOT:-${PROJECT_ROOT}/external/MedImageInsights}"
export MEDIMAGEINSIGHT_MODEL_DIR="${MEDIMAGEINSIGHT_MODEL_DIR:-${PROJECT_ROOT}/external/MedImageInsights/model}"
export MEDIMAGEINSIGHT_VISION_MODEL="${MEDIMAGEINSIGHT_VISION_MODEL:-vision_model.pth}"
export MEDIMAGEINSIGHT_LANGUAGE_MODEL="${MEDIMAGEINSIGHT_LANGUAGE_MODEL:-language_model.pth}"

deepspeed "${PROJECT_ROOT}/src/fgclip_sim/train/train_mem.py" \
  --deepspeed "${PROJECT_ROOT}/configs/zero2.json" \
  --base_model openai/clip-vit-base-patch16 \
  --model_name_or_path openai/clip-vit-base-patch16 \
  --data_path "${PROJECT_ROOT}/data/processed/train_fgclip_manifest.json" \
  --output_dir "${PROJECT_ROOT}/outputs/fgclip_ours" \
  --train_use_word_size 8 \
  --add_box_loss True \
  --use_hard_neg True \
  --add_pathology_loss True \
  --from_openai True \
  --base_image_size 512 \
  --base_seq_length 77 \
  --max_seq_length 77 \
  --save_safetensors True \
  --num_train_epochs 10 \
  --bf16 True \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  --gradient_accumulation_steps 4 \
  --evaluation_strategy no \
  --save_strategy epoch \
  --save_total_limit 20 \
  --learning_rate 1e-6 \
  --weight_decay 0.001 \
  --warmup_steps 200 \
  --lr_scheduler_type cosine \
  --logging_steps 10 \
  --tf32 True \
  --gradient_checkpointing True \
  --dataloader_num_workers 8 \
  --dataloader_pin_memory True \
  --lazy_preprocess True \
  --report_to none
