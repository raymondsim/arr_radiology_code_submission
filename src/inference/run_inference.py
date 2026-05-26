from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pytorch_lightning as pl
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from report_gen_decoder.extraction_utils import resolve_image_path  # noqa: E402
from report_gen_decoder.modeling.image_encoder import (  # noqa: E402
    build_medclip_preprocess,
    build_medimageinsight_preprocess,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True
SEED_EVERYTHING_PARAMS = inspect.signature(pl.seed_everything).parameters
HAS_SEED_WORKERS = "workers" in SEED_EVERYTHING_PARAMS

DEFAULT_IMAGE_ROOT = "data/raw/images"
DEFAULT_ANNOTATION_JSON = "data/report_generation/test.json"


@dataclass(frozen=True)
class ModelDefaults:
    checkpoint_path: str
    image_root: str = DEFAULT_IMAGE_ROOT


MODEL_DEFAULTS: Dict[str, ModelDefaults] = {
    "medclip": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/medclip/checkpoints/last.ckpt"
    ),
    "pubmedclip": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/pubmedclip/checkpoints/last.ckpt"
    ),
    "radclip": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/radclip/checkpoints/last.ckpt"
    ),
    "raddino": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/raddino/checkpoints/last.ckpt"
    ),
    "cxrclip": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/cxrclip/checkpoints/last.ckpt"
    ),
    "medimageinsight": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/medimageinsight/checkpoints/last.ckpt"
    ),
    "gloria": ModelDefaults(
        checkpoint_path="outputs/report_gen_decoder/finetune/gloria/checkpoints/last.ckpt"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run report-generation inference for a trained image encoder.")
    parser.add_argument(
        "--model-name",
        required=True,
        choices=sorted(MODEL_DEFAULTS.keys()),
        help="Which trained encoder-decoder run to use.",
    )
    parser.add_argument(
        "--annotation-json",
        type=str,
        default=DEFAULT_ANNOTATION_JSON,
        help=(
            "Input annotation file. Supports split-based JSON like {'train': [...], 'val': [...], 'test': [...]} "
            f"(default: {DEFAULT_ANNOTATION_JSON})"
        ),
    )
    parser.add_argument("--output-json", required=True, type=str, help="Where to save generated captions.")
    parser.add_argument("--split", type=str, default="test", help="Which split to read from a split-based JSON.")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument("--image-root", type=str, default=None, help="Root directory prepended to relative image paths.")
    parser.add_argument("--tokenizer-name-or-path", type=str, default="bert-base-uncased")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-input-length", type=int, default=710)
    parser.add_argument("--max-output-length", type=int, default=None, help="Override checkpoint generation length.")
    parser.add_argument("--device", type=str, default="auto", help="Device to run on: auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ground-truth-placeholder", type=str, default="")
    parser.add_argument("--save-every", type=int, default=100, help="Rewrite the output JSON every N predictions.")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    if HAS_SEED_WORKERS:
        pl.seed_everything(seed, workers=True)
        return
    pl.seed_everything(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_tokenizer(tokenizer_name_or_path: str):
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name_or_path,
            use_fast=True,
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=True)

    special_tokens: Dict[str, str] = {}
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
        else:
            special_tokens["pad_token"] = "<pad>"
    if tokenizer.bos_token is None:
        if tokenizer.cls_token is not None:
            tokenizer.bos_token = tokenizer.cls_token
        else:
            special_tokens["bos_token"] = "<bos>"
    if tokenizer.eos_token is None:
        if tokenizer.sep_token is not None:
            tokenizer.eos_token = tokenizer.sep_token
        else:
            special_tokens["eos_token"] = "<eos>"

    if special_tokens:
        tokenizer.add_special_tokens(special_tokens)

    return tokenizer


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        try:
            if value != value:
                return ""
        except Exception:
            pass
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null"}:
        return ""
    return text


def _extract_first_path(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        for item in value:
            text = _normalize_text(item)
            if text:
                return text
        return ""
    return _normalize_text(value)


def _extract_image_path(record: Dict[str, Any]) -> str:
    for field_name in ("image_path", "image"):
        path = _extract_first_path(record.get(field_name))
        if path:
            return path

    anchor_scan = record.get("anchor_scan")
    if isinstance(anchor_scan, dict):
        for field_name in ("image_path", "image"):
            path = _extract_first_path(anchor_scan.get(field_name))
            if path:
                return path

    return ""


def _extract_study_id(record: Dict[str, Any], index: int) -> str:
    study_id = _normalize_text(record.get("study_id"))
    if study_id:
        return study_id
    sample_id = _normalize_text(record.get("id"))
    if sample_id:
        return sample_id
    return str(index)


def _extract_record_id(record: Dict[str, Any], index: int) -> str:
    sample_id = _normalize_text(record.get("id"))
    if sample_id:
        return sample_id
    return _extract_study_id(record, index)


def _extract_ground_truth(record: Dict[str, Any], placeholder: str) -> str:
    return _normalize_text(record.get("impression")) or placeholder


def build_prompt(record: Dict[str, Any]) -> str:
    parts: List[str] = []
    for field_name in ("indication", "history"):
        value = _normalize_text(record.get(field_name))
        if value:
            parts.append(f"{field_name.capitalize()}: {value}")
    return " ".join(parts)


def load_annotation_records(annotation_path: Path, split: str) -> List[Dict[str, Any]]:
    with annotation_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):
        if split in payload:
            records = payload[split]
            if not isinstance(records, list):
                raise ValueError(f"annotation_json['{split}'] must be a list.")
            return records
        if "records" in payload and isinstance(payload["records"], list):
            return payload["records"]

    raise ValueError(
        "Unsupported annotation format. Expected a list, a dict with the requested split, "
        "or a dict containing a 'records' list."
    )


class InferenceDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer,
        image_root: str,
        image_transform: Callable[[Image.Image], torch.Tensor],
        max_input_length: int,
        ground_truth_placeholder: str,
        max_samples: Optional[int] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.image_root = image_root
        self.image_transform = image_transform
        self.max_input_length = max_input_length
        self.ground_truth_placeholder = ground_truth_placeholder
        self.samples: List[Dict[str, Any]] = []

        source_records = list(records[:max_samples] if max_samples is not None else records)
        for index, record in enumerate(source_records):
            raw_image_path = _extract_image_path(record)
            if not raw_image_path:
                raise ValueError(
                    "Record at index "
                    f"{index} is missing a usable image path. Expected 'image_path' or 'image' at the top level, "
                    "or under 'anchor_scan.image_path' / 'anchor_scan.image'."
                )

            resolved_path = resolve_image_path(raw_image_path, image_root)
            prompt = build_prompt(record)
            ground_truth = _extract_ground_truth(record, ground_truth_placeholder)
            instruction_ids = tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_input_length,
            )["input_ids"]

            self.samples.append(
                {
                    "record_id": _extract_record_id(record, index),
                    "study_id": _extract_study_id(record, index),
                    "image_path": raw_image_path,
                    "resolved_image_path": str(resolved_path),
                    "input_prompt": prompt,
                    "ground_truth": ground_truth,
                    "instruction_ids": instruction_ids,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = dict(self.samples[index])
        image_path = Path(sample["resolved_image_path"])
        with Image.open(image_path) as image:
            sample["pixel_values"] = self.image_transform(image.convert("RGB"))
        return sample


class InferenceCollator:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        instruction_ids = self._pad_1d(
            [sample["instruction_ids"] for sample in batch],
            pad_value=self.tokenizer.pad_token_id,
        )
        return {
            "record_ids": [sample["record_id"] for sample in batch],
            "study_ids": [sample["study_id"] for sample in batch],
            "image_paths": [sample["image_path"] for sample in batch],
            "resolved_image_paths": [sample["resolved_image_path"] for sample in batch],
            "input_prompts": [sample["input_prompt"] for sample in batch],
            "ground_truths": [sample["ground_truth"] for sample in batch],
            "instruction_ids": instruction_ids,
            "instruction_attention_mask": (instruction_ids != self.tokenizer.pad_token_id).long(),
            "pixel_values": torch.stack([sample["pixel_values"] for sample in batch], dim=0),
        }

    @staticmethod
    def _pad_1d(sequences: List[List[int]], pad_value: int) -> torch.Tensor:
        max_length = max(len(sequence) for sequence in sequences) if sequences else 0
        padded = torch.full((len(sequences), max_length), pad_value, dtype=torch.long)
        for row_index, sequence in enumerate(sequences):
            if sequence:
                padded[row_index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return padded


def load_medclip_runtime(tokenizer, checkpoint_path: str):
    from report_gen_decoder.lightning_module import ReportGenerationModule

    module = ReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    preprocess = build_medclip_preprocess()
    return module, preprocess


def load_medimageinsight_runtime(tokenizer, checkpoint_path: str):
    from report_gen_decoder.lightning_module import ReportGenerationModule

    module = ReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    preprocess = build_medimageinsight_preprocess(
        package_root=module.hparams.medimageinsight_package_root,
        model_dir=module.hparams.medimageinsight_model_dir,
    )
    return module, preprocess


def load_gloria_runtime(tokenizer, checkpoint_path: str):
    from train_gloria import GloriaReportGenerationModule, build_gloria_preprocess

    module = GloriaReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    preprocess = build_gloria_preprocess(module.model.image_encoder.cfg)
    return module, preprocess


def load_pubmedclip_runtime(tokenizer, checkpoint_path: str):
    from train_pubmedclip import PubMedCLIPReportGenerationModule, build_pubmedclip_preprocess

    module = PubMedCLIPReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    preprocess = build_pubmedclip_preprocess(module.hparams.pubmedclip_model_name_or_path)
    return module, preprocess


def load_radclip_runtime(tokenizer, checkpoint_path: str):
    from train_radclip import RadCLIPReportGenerationModule, build_radclip_preprocess

    module = RadCLIPReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    preprocess = build_radclip_preprocess(module.hparams.radclip_model_name_or_path)
    return module, preprocess


def load_raddino_runtime(tokenizer, checkpoint_path: str):
    from train_raddino import RadDINOReportGenerationModule, build_raddino_preprocess

    module = RadDINOReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    preprocess = build_raddino_preprocess(image_size=224)
    return module, preprocess


def load_cxrclip_runtime(tokenizer, checkpoint_path: str):
    from train_cxrclip import CXRClipReportGenerationModule, build_cxrclip_preprocess, load_cxrclip_checkpoint

    module = CXRClipReportGenerationModule.load_from_checkpoint(
        checkpoint_path,
        tokenizer=tokenizer,
        map_location="cpu",
    )
    _, cfg = load_cxrclip_checkpoint(
        module.hparams.cxrclip_checkpoint_path,
        module.hparams.cxrclip_cache_dir,
    )
    preprocess = build_cxrclip_preprocess(cfg["transform"])
    return module, preprocess


RUNTIME_LOADERS: Dict[str, Callable[[Any, str], tuple[Any, Callable[[Image.Image], torch.Tensor]]]] = {
    "medclip": load_medclip_runtime,
    "pubmedclip": load_pubmedclip_runtime,
    "radclip": load_radclip_runtime,
    "raddino": load_raddino_runtime,
    "cxrclip": load_cxrclip_runtime,
    "medimageinsight": load_medimageinsight_runtime,
    "gloria": load_gloria_runtime,
}


def generate_batch(module, batch: Dict[str, Any], tokenizer) -> torch.Tensor:
    generate_signature = inspect.signature(module.model.generate)
    generate_kwargs: Dict[str, Any] = {
        "instruction_ids": batch["instruction_ids"],
        "instruction_attention_mask": batch["instruction_attention_mask"],
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_new_tokens": module.max_output_length,
    }

    for optional_key in ("pixel_values", "image_features", "image_attention_mask"):
        if optional_key in generate_signature.parameters and optional_key in batch:
            generate_kwargs[optional_key] = batch[optional_key]

    return module.model.generate(**generate_kwargs)


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            output[key] = value.to(device, non_blocking=True)
        else:
            output[key] = value
    return output


def write_output(output_path: Path, payload: Dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    temp_path.replace(output_path)


def build_timestamped_output_path(output_path: Path) -> Path:
    timestamp_prefix = datetime.now().strftime("%y%m%d-%H%M")
    return output_path.with_name(f"{timestamp_prefix}_{output_path.name}")


def build_output_payload(
    args: argparse.Namespace,
    checkpoint_path: str,
    image_root: str,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "model_name": args.model_name,
        "checkpoint_path": checkpoint_path,
        "annotation_json": args.annotation_json,
        "split": args.split,
        "image_root": image_root,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_predictions": len(records),
        "records": records,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    defaults = MODEL_DEFAULTS[args.model_name]
    checkpoint_path = args.checkpoint_path or defaults.checkpoint_path
    image_root = args.image_root or defaults.image_root
    device = resolve_device(args.device)

    annotation_path = Path(args.annotation_json)
    output_path = build_timestamped_output_path(Path(args.output_json))
    tokenizer = build_tokenizer(args.tokenizer_name_or_path)

    runtime_loader = RUNTIME_LOADERS[args.model_name]
    module, image_transform = runtime_loader(tokenizer, checkpoint_path)
    if args.max_output_length is not None:
        module.max_output_length = args.max_output_length
    module.eval()
    module.to(device)

    records = load_annotation_records(annotation_path, args.split)
    dataset = InferenceDataset(
        records=records,
        tokenizer=tokenizer,
        image_root=image_root,
        image_transform=image_transform,
        max_input_length=args.max_input_length,
        ground_truth_placeholder=args.ground_truth_placeholder,
        max_samples=args.max_samples,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=InferenceCollator(tokenizer),
    )

    generated_records: List[Dict[str, Any]] = []
    last_save_count = 0
    print(
        f"[report-gen-decoder] Running inference for {args.model_name} "
        f"on {len(dataset)} {args.split} samples using {checkpoint_path}"
    )

    progress_bar = tqdm(
        dataloader,
        desc=f"{args.model_name} inference",
        total=len(dataloader),
        unit="batch",
    )

    with torch.inference_mode():
        for batch in progress_bar:
            batch = move_batch_to_device(batch, device)
            generated_ids = generate_batch(module, batch, tokenizer)
            predictions = tokenizer.batch_decode(generated_ids[:, 1:], skip_special_tokens=True)

            for record_id, study_id, image_path, resolved_image_path, input_prompt, ground_truth, prediction in zip(
                batch["record_ids"],
                batch["study_ids"],
                batch["image_paths"],
                batch["resolved_image_paths"],
                batch["input_prompts"],
                batch["ground_truths"],
                predictions,
            ):
                generated_records.append(
                    {
                        "id": record_id,
                        "study_id": study_id,
                        "image_path": image_path,
                        "resolved_image_path": resolved_image_path,
                        "input_prompt": input_prompt,
                        "impression": ground_truth,
                        "ground_truth": ground_truth,
                        "generated_caption": prediction.strip(),
                    }
                )

            progress_bar.set_postfix(
                samples=len(generated_records),
                output=output_path.name,
            )

            if args.save_every > 0 and len(generated_records) - last_save_count >= args.save_every:
                write_output(
                    output_path,
                    build_output_payload(args, checkpoint_path, image_root, generated_records),
                )
                last_save_count = len(generated_records)

    write_output(
        output_path,
        build_output_payload(args, checkpoint_path, image_root, generated_records),
    )
    print(f"[report-gen-decoder] Saved {len(generated_records)} predictions to {output_path}")


if __name__ == "__main__":
    main()
