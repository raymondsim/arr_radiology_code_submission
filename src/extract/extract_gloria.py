from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

GLORIA_ROOT = (PROJECT_ROOT / "external" / "gloria").resolve()
if str(GLORIA_ROOT) not in sys.path:
    sys.path.insert(0, str(GLORIA_ROOT))

import gloria  # noqa: E402
from report_gen_decoder.extraction_utils import (  # noqa: E402
    append_failed_record,
    batched,
    image_id_from_path,
    load_manifest_records,
    resolve_image_path,
    save_feature_array,
)


FEATURE_SUBDIRS = {
    "image_global": "image_global",
    "image_local": "image_local",
    "text_global": "text_global",
    "text_local": "text_local",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract GLoRIA image and text features.")
    parser.add_argument("--manifest_paths", nargs="+", required=True)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "features" / "gloria"),
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/gloria/chexpert_resnet50.ckpt",
    )
    parser.add_argument(
        "--bert_type",
        type=str,
        default="emilyalsentzer/Bio_ClinicalBERT",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify_only", action="store_true")
    parser.add_argument("--missing_report_path", type=str, default=None)
    parser.add_argument("--failed_report_path", type=str, default=None)
    parser.add_argument("--save_dtype", choices=["float16", "float32"], default="float16")
    return parser.parse_args()


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return ""
    return " ".join(text.split())


def extract_gpt_conversation(record: Dict) -> str:
    conversations = record.get("conversations")
    if not isinstance(conversations, list):
        return ""

    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        role = normalize_text(turn.get("from") or turn.get("role")).lower()
        if role not in {"gpt", "assistant"}:
            continue
        value = normalize_text(turn.get("value") or turn.get("content"))
        if value:
            return value

    return ""


def build_report_text(record: Dict) -> str:
    impression = normalize_text(record.get("impression"))
    if impression:
        return impression

    report = normalize_text(record.get("report"))
    if report:
        return report

    gpt_conversation = extract_gpt_conversation(record)
    if gpt_conversation:
        return gpt_conversation

    sections: List[str] = []
    findings = normalize_text(record.get("findings"))
    impression = normalize_text(record.get("impression"))
    if findings:
        sections.append(f"Findings: {findings}")
    if impression:
        sections.append(f"Impression: {impression}")
    if sections:
        return " ".join(sections)

    for field in ("report", "findings", "impression"):
        value = normalize_text(record.get(field))
        if value:
            return value

    raise ValueError(
        "Each record must contain report text in 'impression', 'report', "
        "'findings', or a GPT/assistant response in 'conversations'."
    )


def get_raw_image_path(record: Dict) -> str:
    for field_name in ("image", "image_path"):
        value = record.get(field_name)
        if value is None:
            continue
        raw_path = str(value).strip()
        if raw_path and raw_path.lower() not in {"none", "nan", "null"}:
            return raw_path
    raise ValueError("Each record must contain an 'image' or 'image_path' field.")


def collect_unique_records(
    manifest_paths: Sequence[str],
    max_samples: int | None = None,
) -> List[Dict[str, str]]:
    unique_records: List[Dict[str, str]] = []
    seen_image_ids = set()

    for manifest_path_str in manifest_paths:
        records = load_manifest_records(Path(manifest_path_str))
        for record in records:
            try:
                raw_image_path = get_raw_image_path(record)
            except ValueError:
                continue

            image_id = image_id_from_path(raw_image_path)
            if image_id in seen_image_ids:
                continue

            study_id = normalize_text(record.get("study_id")) or image_id
            try:
                report_text = build_report_text(record)
            except ValueError:
                report_text = ""
            unique_records.append(
                {
                    "image_id": image_id,
                    "study_id": study_id,
                    "raw_image_path": raw_image_path,
                    "report_text": report_text,
                }
            )
            seen_image_ids.add(image_id)

            if max_samples is not None and len(unique_records) >= max_samples:
                return unique_records

    return unique_records


def select_record_shard(records: Sequence[Dict[str, str]], num_shards: int, shard_index: int) -> List[Dict[str, str]]:
    if num_shards < 1:
        raise ValueError("--num_shards must be at least 1.")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard_index must be in [0, num_shards).")
    return list(records[shard_index::num_shards])


def verify_feature_coverage(
    manifest_paths: Sequence[str],
    output_root: Path,
    missing_report_path: Path | None = None,
) -> List[Dict[str, object]]:
    missing_payloads: List[Dict[str, object]] = []
    records = collect_unique_records(manifest_paths)

    for record in records:
        image_id = record["image_id"]
        missing_feature_sets = [
            feature_name
            for feature_name, subdir_name in FEATURE_SUBDIRS.items()
            if not (output_root / subdir_name / f"{image_id}.npy").exists()
        ]
        if missing_feature_sets:
            missing_payloads.append(
                {
                    "image_id": image_id,
                    "study_id": record["study_id"],
                    "missing": missing_feature_sets,
                }
            )

    if missing_report_path is not None:
        missing_report_path.parent.mkdir(parents=True, exist_ok=True)
        with missing_report_path.open("w", encoding="utf-8") as handle:
            for payload in missing_payloads:
                handle.write(
                    f"{payload['image_id']}\t{payload['study_id']}\t{','.join(payload['missing'])}\n"
                )

    total = len(records)
    present = total - len(missing_payloads)
    print(f"Verification summary: {present}/{total} samples have all GLoRIA feature files in {output_root}")
    if missing_payloads:
        preview = ", ".join(payload["image_id"] for payload in missing_payloads[:10])
        print(f"Missing features for {len(missing_payloads)} samples. First few ids: {preview}")
    else:
        print("All expected GLoRIA feature files are present.")

    return missing_payloads


def build_model(args: argparse.Namespace):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gloria.load_gloria(
        name=args.checkpoint_path,
        device=device,
        bert_type=args.bert_type,
    ).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    image_transform = gloria.builder.build_transformation(model.cfg, split="test")
    return model, image_transform, device


def resize_with_padding(image: np.ndarray, scale: int) -> np.ndarray:
    size = image.shape
    max_dim = max(size)
    max_index = size.index(max_dim)

    if max_index == 0:
        width_ratio = scale / float(size[0])
        resized_size = (scale, int(float(size[1]) * width_ratio))
    else:
        height_ratio = scale / float(size[1])
        resized_size = (int(float(size[0]) * height_ratio), scale)

    resized = cv2.resize(image, resized_size[::-1], interpolation=cv2.INTER_AREA)

    if max_index == 0:
        pad_size = scale - resized.shape[1]
        left = int(np.floor(pad_size / 2))
        right = int(np.ceil(pad_size / 2))
        top = 0
        bottom = 0
    else:
        pad_size = scale - resized.shape[0]
        top = int(np.floor(pad_size / 2))
        bottom = int(np.ceil(pad_size / 2))
        left = 0
        right = 0

    return np.pad(resized, [(top, bottom), (left, right)], "constant", constant_values=0)


def load_image_tensor(image_path: Path, image_transform, image_size: int) -> torch.Tensor:
    image = cv2.imread(str(image_path), 0)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    image = resize_with_padding(image, image_size)
    pil_image = Image.fromarray(image).convert("RGB")
    return image_transform(pil_image)


def normalize_report_for_gloria(report_text: str) -> str:
    report_text = report_text.replace("\n", " ")
    report_text = report_text.replace("\ufffd\ufffd", " ")
    tokens = re.findall(r"\w+", report_text.lower())
    ascii_tokens = []
    for token in tokens:
        token = token.encode("ascii", "ignore").decode("ascii")
        if token:
            ascii_tokens.append(token)
    return " ".join(ascii_tokens)


def extract_image_features(model, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode():
        image_global_features, image_local_features = model.img_encoder.resnet_forward(
            pixel_values,
            extract_features=True,
        )
        image_global_embeddings, image_local_embeddings = model.img_encoder.generate_embeddings(
            image_global_features,
            image_local_features,
        )
    return image_global_embeddings.detach().cpu(), image_local_embeddings.detach().cpu()


def extract_text_features(model, report_texts: Sequence[str], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    processed_text = model.process_text(list(report_texts), device)
    with torch.inference_mode():
        text_local_embeddings, text_global_embeddings, _ = model.text_encoder_forward(
            processed_text["caption_ids"],
            processed_text["attention_mask"],
            processed_text["token_type_ids"],
        )
    attention_mask = processed_text["attention_mask"].detach().cpu()
    return (
        text_global_embeddings.detach().cpu(),
        text_local_embeddings.detach().cpu(),
        attention_mask,
    )


def format_image_global_features(features: torch.Tensor) -> np.ndarray:
    return features.unsqueeze(0).numpy()


def format_image_local_features(features: torch.Tensor) -> np.ndarray:
    return features.permute(1, 2, 0).reshape(-1, features.shape[0]).numpy()


def format_text_global_features(features: torch.Tensor) -> np.ndarray:
    return features.unsqueeze(0).numpy()


def format_text_local_features(features: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    valid_token_count = int(attention_mask.sum().item())
    return features[:, :valid_token_count].transpose(0, 1).contiguous().numpy()


def all_feature_paths(output_root: Path, image_id: str) -> Iterable[Path]:
    for subdir_name in FEATURE_SUBDIRS.values():
        yield output_root / subdir_name / f"{image_id}.npy"


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    save_dtype = np.float16 if args.save_dtype == "float16" else np.float32

    if args.verify_only:
        missing_report_path = Path(args.missing_report_path) if args.missing_report_path else None
        missing_payloads = verify_feature_coverage(args.manifest_paths, output_root, missing_report_path)
        raise SystemExit(1 if missing_payloads else 0)

    if args.image_root is None:
        raise ValueError("--image_root is required unless --verify_only is used.")

    records = collect_unique_records(args.manifest_paths, max_samples=args.max_samples)
    sharded_records = select_record_shard(records, args.num_shards, args.shard_index)
    if not sharded_records:
        print("No samples assigned to this shard.")
        return

    failed_report_path = (
        Path(args.failed_report_path)
        if args.failed_report_path
        else output_root / f"failed_samples_shard_{args.shard_index + 1}_of_{args.num_shards}.jsonl"
    )

    model, image_transform, device = build_model(args)
    image_size = int(model.cfg.data.image.imsize)
    progress_bar = tqdm(
        sharded_records,
        desc=f"Extracting GLoRIA shard {args.shard_index + 1}/{args.num_shards}",
    )
    failed = 0

    for batch_records in batched(sharded_records, args.batch_size):
        pending_records: List[Dict[str, str]] = []
        batch_image_tensors = []
        batch_report_texts = []

        for record in batch_records:
            image_id = record["image_id"]
            if not args.overwrite and all(path.exists() for path in all_feature_paths(output_root, image_id)):
                continue

            try:
                resolved_path = resolve_image_path(record["raw_image_path"], args.image_root)
                image_tensor = load_image_tensor(resolved_path, image_transform, image_size)
                normalized_report_text = normalize_report_for_gloria(record["report_text"])
                if not normalized_report_text:
                    raise ValueError("Report text became empty after GLoRIA preprocessing.")
            except (FileNotFoundError, OSError, ValueError) as exc:
                failed += 1
                append_failed_record(
                    failed_report_path,
                    {
                        "image_id": image_id,
                        "study_id": record["study_id"],
                        "relative_path": record["raw_image_path"],
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                progress_bar.set_postfix_str(f"skipped failed sample: {image_id}")
                continue

            pending_records.append(record)
            batch_image_tensors.append(image_tensor)
            batch_report_texts.append(normalized_report_text)

        if batch_image_tensors:
            pixel_values = torch.stack(batch_image_tensors, dim=0).to(device, non_blocking=True)
            image_global_batch, image_local_batch = extract_image_features(model, pixel_values)
            text_global_batch, text_local_batch, attention_mask_batch = extract_text_features(
                model,
                batch_report_texts,
                device,
            )

            for batch_index, record in enumerate(pending_records):
                image_id = record["image_id"]
                feature_arrays = {
                    "image_global": format_image_global_features(image_global_batch[batch_index]),
                    "image_local": format_image_local_features(image_local_batch[batch_index]),
                    "text_global": format_text_global_features(text_global_batch[batch_index]),
                    "text_local": format_text_local_features(
                        text_local_batch[batch_index],
                        attention_mask_batch[batch_index],
                    ),
                }

                for feature_name, feature_array in feature_arrays.items():
                    save_feature_array(
                        output_root / FEATURE_SUBDIRS[feature_name],
                        image_id,
                        feature_array.astype(save_dtype, copy=False),
                    )

        progress_bar.update(len(batch_records))

    progress_bar.close()
    print(f"Failed samples skipped: {failed}. Failure report: {failed_report_path}")


if __name__ == "__main__":
    main()
