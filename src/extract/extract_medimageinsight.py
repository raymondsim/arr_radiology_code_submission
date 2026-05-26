from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from report_gen_decoder.extraction_utils import resolve_image_path  # noqa: E402


class ImagePathDataset(Dataset):
    def __init__(self, image_paths: Sequence[str], image_root: str, preprocess) -> None:
        self.image_paths = list(image_paths)
        self.image_root = Path(image_root)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        relative_path = self.image_paths[index]
        resolved_path = resolve_image_path(relative_path, str(self.image_root))
        try:
            with Image.open(resolved_path) as image:
                image = image.convert("RGB")
                pixel_values = self.preprocess(image)
        except (FileNotFoundError, OSError, UnidentifiedImageError, ValueError) as exc:
            return {
                "image_id": Path(relative_path).stem,
                "relative_path": relative_path,
                "pixel_values": None,
                "error": f"{type(exc).__name__}: {exc}",
                "resolved_path": str(resolved_path),
            }

        return {
            "image_id": Path(relative_path).stem,
            "relative_path": relative_path,
            "pixel_values": pixel_values,
            "error": None,
            "resolved_path": str(resolved_path),
        }


def collate_image_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid_items = [item for item in batch if item["pixel_values"] is not None]
    failed_items = [
        {
            "image_id": item["image_id"],
            "relative_path": item["relative_path"],
            "resolved_path": item["resolved_path"],
            "error": item["error"],
        }
        for item in batch
        if item["pixel_values"] is None
    ]

    return {
        "image_ids": [item["image_id"] for item in valid_items],
        "relative_paths": [item["relative_path"] for item in valid_items],
        "pixel_values": (
            torch.stack([item["pixel_values"] for item in valid_items], dim=0) if valid_items else None
        ),
        "failed_items": failed_items,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract MedImageInsight features for report generation.")
    parser.add_argument("--manifest_paths", nargs="+", required=True, help="One or more JSON/JSONL manifests.")
    parser.add_argument("--image_root", type=str, default=None, help="Base directory for raw images.")
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "features" / "medimageinsight"),
        help="Directory where one .npy file per image will be saved.",
    )
    parser.add_argument(
        "--medimageinsight_package_root",
        type=str,
        default=str(PROJECT_ROOT / "external" / "MedImageInsights"),
    )
    parser.add_argument(
        "--medimageinsight_model_dir",
        type=str,
        default=str(PROJECT_ROOT / "external" / "MedImageInsights" / "model"),
    )
    parser.add_argument("--medimageinsight_vision_model_name", type=str, default="vision_model.pth")
    parser.add_argument("--medimageinsight_language_model_name", type=str, default="language_model.pth")
    parser.add_argument(
        "--fgclip_checkpoint_path",
        type=str,
        default=None,
        help=(
            "Optional FG-CLIP checkpoint directory or file. When set, the extractor loads the checkpoint's "
            "vision_model and visual_projection weights into the MedImageInsight wrapper before extraction."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=1, help="Total number of extraction shards.")
    parser.add_argument("--shard_index", type=int, default=0, help="Zero-based shard index for this worker.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify_only", action="store_true", help="Skip extraction and only verify feature coverage.")
    parser.add_argument(
        "--missing_report_path",
        type=str,
        default=None,
        help="Optional path to write missing image ids during verification.",
    )
    parser.add_argument(
        "--feature_type",
        choices=["projected_patches", "pooled_embedding"],
        default="projected_patches",
        help="projected_patches saves one token sequence per image; pooled_embedding saves a single token.",
    )
    parser.add_argument(
        "--save_dtype",
        choices=["float16", "float32"],
        default="float16",
        help="float16 is faster to read and smaller on disk; float32 is safer if you want full precision.",
    )
    parser.add_argument(
        "--failed_report_path",
        type=str,
        default=None,
        help="Optional JSONL path to record unreadable images skipped during extraction.",
    )
    return parser.parse_args()


def load_manifest_records(manifest_path: Path) -> List[Dict[str, Any]]:
    if manifest_path.suffix == ".jsonl":
        with manifest_path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    if manifest_path.suffix == ".json":
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and "records" in payload:
            return payload["records"]

    raise ValueError(f"Unsupported manifest format: {manifest_path}")


def collect_unique_image_paths(manifest_paths: Sequence[str], max_samples: int | None = None) -> List[str]:
    unique_image_paths: List[str] = []
    seen_image_ids = set()

    for manifest_path_str in manifest_paths:
        records = load_manifest_records(Path(manifest_path_str))
        for record in records:
            raw_path = ""
            for field_name in ("image", "image_path"):
                value = record.get(field_name)
                if value is not None:
                    raw_path = str(value).strip()
                if raw_path:
                    break

            if not raw_path or raw_path.lower() in {"none", "nan", "null"}:
                continue

            image_id = Path(raw_path).stem
            if image_id in seen_image_ids:
                continue

            seen_image_ids.add(image_id)
            unique_image_paths.append(raw_path)

            if max_samples is not None and len(unique_image_paths) >= max_samples:
                return unique_image_paths

    return unique_image_paths


def select_shard(items: Sequence[str], num_shards: int, shard_index: int) -> List[str]:
    if num_shards < 1:
        raise ValueError("--num_shards must be at least 1.")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard_index must be in [0, num_shards).")
    return list(items[shard_index::num_shards])


def verify_feature_coverage(
    manifest_paths: Sequence[str],
    output_root: Path,
    missing_report_path: Path | None = None,
) -> List[str]:
    missing_image_ids: List[str] = []
    image_paths = collect_unique_image_paths(manifest_paths)
    for image_path in image_paths:
        image_id = Path(image_path).stem
        if not (output_root / f"{image_id}.npy").exists():
            missing_image_ids.append(image_id)

    if missing_report_path is not None:
        missing_report_path.parent.mkdir(parents=True, exist_ok=True)
        with missing_report_path.open("w", encoding="utf-8") as handle:
            for image_id in missing_image_ids:
                handle.write(f"{image_id}\n")

    total = len(image_paths)
    present = total - len(missing_image_ids)
    print(f"Verification summary: {present}/{total} feature files present in {output_root}")
    if missing_image_ids:
        preview = ", ".join(missing_image_ids[:10])
        print(f"Missing {len(missing_image_ids)} features. First few ids: {preview}")
    else:
        print("All expected features are present.")
    return missing_image_ids


def build_medimageinsight_wrapper(args: argparse.Namespace):
    package_root = Path(args.medimageinsight_package_root).resolve()
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

    from medimageinsightmodel import MedImageInsight  # pylint: disable=import-error

    wrapper = MedImageInsight(
        model_dir=args.medimageinsight_model_dir,
        vision_model_name=args.medimageinsight_vision_model_name,
        language_model_name=args.medimageinsight_language_model_name,
    )
    wrapper.load_model()
    wrapper.model.eval()
    return wrapper


def resolve_checkpoint_path(checkpoint_path: str) -> Path:
    candidate = Path(checkpoint_path)
    if candidate.is_file():
        return candidate

    if candidate.is_dir():
        for filename in ("model.safetensors", "pytorch_model.bin", "model.bin"):
            resolved = candidate / filename
            if resolved.is_file():
                return resolved

    raise FileNotFoundError(
        "Could not resolve checkpoint file from "
        f"{checkpoint_path}. Expected a checkpoint file or a directory containing model.safetensors."
    )


def load_checkpoint_state_dict(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - depends on runtime env
            raise ImportError(
                "Loading .safetensors checkpoints requires the safetensors package."
            ) from exc
        return load_file(str(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]
    if isinstance(checkpoint, dict):
        return checkpoint

    raise ValueError(f"Unsupported checkpoint payload in {checkpoint_path}")


def remap_fgclip_visual_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    remapped_state_dict: Dict[str, torch.Tensor] = {}

    for raw_key, value in state_dict.items():
        key = raw_key[7:] if raw_key.startswith("module.") else raw_key

        if key.startswith("vision_model."):
            remapped_state_dict[f"image_encoder.{key[len('vision_model.'):]}"] = value
            continue

        if key == "visual_projection":
            remapped_state_dict["image_projection"] = value
            continue

        if key == "visual_projection.weight":
            remapped_state_dict["image_projection"] = value.transpose(0, 1)
            continue

        if key == "logit_scale":
            remapped_state_dict["logit_scale"] = value

    if "image_projection" not in remapped_state_dict:
        raise ValueError(
            "The provided FG-CLIP checkpoint does not contain a visual projection tensor. "
            "Expected `visual_projection` or `visual_projection.weight`."
        )

    if not any(key.startswith("image_encoder.") for key in remapped_state_dict):
        raise ValueError(
            "The provided FG-CLIP checkpoint does not contain any vision encoder weights. "
            "Expected keys starting with `vision_model.`."
        )

    return remapped_state_dict


def maybe_load_fgclip_visual_weights(wrapper, args: argparse.Namespace) -> None:
    if not args.fgclip_checkpoint_path:
        return

    checkpoint_path = resolve_checkpoint_path(args.fgclip_checkpoint_path)
    raw_state_dict = load_checkpoint_state_dict(checkpoint_path)
    remapped_state_dict = remap_fgclip_visual_state_dict(raw_state_dict)

    missing_keys, unexpected_keys = wrapper.model.load_state_dict(remapped_state_dict, strict=False)
    missing_visual_keys = [key for key in missing_keys if key.startswith(("image_encoder.", "image_projection"))]
    unexpected_visual_keys = [
        key for key in unexpected_keys if key.startswith(("image_encoder.", "image_projection", "logit_scale"))
    ]
    if missing_visual_keys or unexpected_visual_keys:
        raise RuntimeError(
            "Failed to align FG-CLIP visual weights with MedImageInsight wrapper. "
            f"Missing visual keys: {missing_visual_keys[:10]}. "
            f"Unexpected visual keys: {unexpected_visual_keys[:10]}."
        )

    print(
        f"Loaded FG-CLIP visual weights from {checkpoint_path}. "
        f"Applied {len(remapped_state_dict)} tensors to the MedImageInsight wrapper."
    )


def save_feature_array(output_root: Path, image_id: str, feature_array: np.ndarray) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    np.save(output_root / f"{image_id}.npy", feature_array)


def filter_pending_image_paths(image_paths: Sequence[str], output_root: Path, overwrite: bool) -> tuple[List[str], int]:
    if overwrite:
        return list(image_paths), 0

    pending_image_paths: List[str] = []
    skipped_existing = 0
    for image_path in image_paths:
        image_id = Path(image_path).stem
        if (output_root / f"{image_id}.npy").exists():
            skipped_existing += 1
            continue
        pending_image_paths.append(image_path)
    return pending_image_paths, skipped_existing


def append_failed_record(report_path: Path, payload: Dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    save_dtype = np.float16 if args.save_dtype == "float16" else np.float32

    if args.verify_only:
        missing_report_path = Path(args.missing_report_path) if args.missing_report_path else None
        missing_image_ids = verify_feature_coverage(
            args.manifest_paths,
            output_root=output_root,
            missing_report_path=missing_report_path,
        )
        raise SystemExit(1 if missing_image_ids else 0)

    image_paths = collect_unique_image_paths(args.manifest_paths, max_samples=args.max_samples)
    if not image_paths:
        raise ValueError("No image paths were found in the provided manifests.")
    if args.image_root is None:
        raise ValueError("--image_root is required unless --verify_only is used.")
    sharded_image_paths = select_shard(image_paths, args.num_shards, args.shard_index)
    if not sharded_image_paths:
        print(
            f"No images assigned to shard {args.shard_index} out of {args.num_shards} shards. "
            "Nothing to extract."
        )
        return
    pending_image_paths, skipped_existing = filter_pending_image_paths(
        sharded_image_paths,
        output_root=output_root,
        overwrite=args.overwrite,
    )
    if not pending_image_paths:
        print(
            f"Shard {args.shard_index + 1}/{args.num_shards} is already complete. "
            f"All {len(sharded_image_paths)} assigned images already have feature files in {output_root}."
        )
        return

    failed_report_path = (
        Path(args.failed_report_path)
        if args.failed_report_path
        else output_root / f"failed_images_shard_{args.shard_index + 1}_of_{args.num_shards}.jsonl"
    )

    wrapper = build_medimageinsight_wrapper(args)
    maybe_load_fgclip_visual_weights(wrapper, args)
    dataset = ImagePathDataset(
        image_paths=pending_image_paths,
        image_root=args.image_root,
        preprocess=wrapper.preprocess,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_image_batch,
    )

    image_projection = wrapper.model.image_projection
    skipped = skipped_existing
    failed = 0
    shard_desc = f"shard {args.shard_index + 1}/{args.num_shards}"
    progress_bar = tqdm(
        total=len(dataset),
        desc=f"Extracting MedImageInsight features ({shard_desc})",
        initial=0,
    )

    with torch.inference_mode():
        for batch in dataloader:
            for failed_item in batch["failed_items"]:
                failed += 1
                append_failed_record(
                    failed_report_path,
                    {
                        "image_id": failed_item["image_id"],
                        "relative_path": failed_item["relative_path"],
                        "resolved_path": failed_item["resolved_path"],
                        "error": failed_item["error"],
                    },
                )
                progress_bar.update(1)
                progress_bar.set_postfix_str(f"skipped unreadable: {failed_item['relative_path']}")

            if batch["pixel_values"] is None:
                continue

            pixel_values = batch["pixel_values"].to(wrapper.device, non_blocking=True)
            patch_tokens, pooled_tokens = wrapper.model.image_encoder.forward_features(
                pixel_values,
                both_avgpool=True,
            )

            if args.feature_type == "projected_patches":
                feature_batch = patch_tokens @ image_projection
            else:
                feature_batch = (pooled_tokens @ image_projection).unsqueeze(1)

            feature_batch = feature_batch.detach().cpu()
            for image_id, relative_path, feature_tensor in zip(
                batch["image_ids"],
                batch["relative_paths"],
                feature_batch,
            ):
                output_path = output_root / f"{image_id}.npy"
                if output_path.exists() and not args.overwrite:
                    skipped += 1
                    progress_bar.update(1)
                    continue

                feature_array = feature_tensor.numpy().astype(save_dtype, copy=False)
                save_feature_array(output_root, image_id, feature_array)
                progress_bar.update(1)
                progress_bar.set_postfix_str(relative_path)

    progress_bar.close()
    approx_total_per_shard = math.ceil(len(image_paths) / args.num_shards)
    print(
        f"Finished {shard_desc}. "
        f"Assigned {len(sharded_image_paths)} images, pending this run: {len(dataset)}, "
        f"approx target per shard {approx_total_per_shard}. "
        f"Saved features to {output_root}. "
        f"Skipped existing files: {skipped}. "
        f"Unreadable images skipped: {failed}. "
        f"Failure report: {failed_report_path}"
    )


if __name__ == "__main__":
    main()
